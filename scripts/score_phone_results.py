#!/usr/bin/env python3
"""Phase 3: score the phone app's test-set runs and compare them with the Python pipeline.

The Android app's "Run test set" button writes one JSON line per photo to
Android/data/com.indianmirage.bench/files/results/<settings>.jsonl, in the same format as
scripts/eval_pipeline.py --save-json. Pull that folder to the laptop, then:

    python scripts/score_phone_results.py outputs/phone/results/v6_tiny_det_1280_tauto_cpu.jsonl \\
        --images data/test_photos --python-json outputs/onnx_e2e/v6_tiny_1280/json

Prints matched CER and bag F1 (the Phase 1/2 scoring), the phone's time per photo, and,
with --python-json (a folder of <photo>.json from eval_pipeline.py --save-json with the same
detector, size and --rec-batch-size 1), how many boxes and texts are identical to Python.
Writes results.csv and summary.json next to the .jsonl unless --out-dir is given.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from baseline_paddleocr import evaluate, find_pairs, write_outputs  # noqa: E402


def load_jsonl(path: Path) -> dict[str, dict]:
    """Photo stem -> the app's result for that photo."""
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            out[Path(rec["file"]).stem] = rec
    return out


def compare(phone: dict[str, dict], python_dir: Path) -> dict:
    """Boxes and texts of the phone against the Python pipeline, photo by photo."""
    photos = same_photos = boxes = same_boxes = texts_on_same = same_texts = missing = 0
    differ = []
    for stem, rec in sorted(phone.items()):
        ref_file = python_dir / f"{stem}.json"
        if not ref_file.exists():
            missing += 1
            continue
        ref = json.loads(ref_file.read_text(encoding="utf-8"))
        photos += 1
        ours = [(b["box"], b["text"]) for b in rec["boxes"]]
        theirs = [(b["box"], b["text"]) for b in ref["boxes"]]
        boxes += len(theirs)
        ref_text = {json.dumps(box): text for box, text in theirs}
        photo_same = [box for box, _ in ours] == [box for box, _ in theirs]
        same_photos += photo_same
        for box, text in ours:
            key = json.dumps(box)
            if key in ref_text:
                same_boxes += 1
                texts_on_same += 1
                same_texts += text == ref_text[key]
        if not photo_same or [t for _, t in ours] != [t for _, t in theirs]:
            differ.append({"photo": stem, "boxes_phone": len(ours), "boxes_python": len(theirs)})
    return {"photos": photos, "photos_same_boxes": same_photos, "python_boxes": boxes,
            "identical_boxes": same_boxes, "identical_texts_on_identical_boxes": same_texts,
            "of_identical_boxes": texts_on_same, "missing_python_json": missing, "photos_differing": differ}


def timing(phone: dict[str, dict]) -> dict:
    keys = ["decode_ms", "det_ms", "det_model_ms", "crop_ms", "rec_ms", "rec_model_ms", "total_ms"]
    out = {}
    for k in keys:
        vals = sorted(r["timing_ms"].get(k, 0.0) for r in phone.values())
        if vals:
            p90 = vals[max(0, -(-9 * len(vals) // 10) - 1)]
            out[k] = {"median": round(statistics.median(vals), 1), "p90": round(p90, 1), "max": round(vals[-1], 1)}
    chars = sum(len(b["text"]) for r in phone.values() for b in r["boxes"])
    rec_model = sum(r["timing_ms"].get("rec_model_ms", 0.0) for r in phone.values())
    out["rec_model_ms_per_100_chars"] = round(rec_model / chars * 100, 1) if chars else None
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results", type=Path, help="a <settings>.jsonl written by the app")
    ap.add_argument("--images", required=True, type=Path, help="the labelled photos (data/test_photos)")
    ap.add_argument("--python-json", type=Path, default=None,
                    help="json/ folder of an eval_pipeline.py --save-json run with the same settings")
    ap.add_argument("--out-dir", type=Path, default=None)
    args = ap.parse_args(argv)

    phone = load_jsonl(args.results)
    pairs = find_pairs(args.images)
    if not pairs or not phone:
        print(f"Nothing to score: {len(pairs)} photos, {len(phone)} phone results", file=sys.stderr)
        return 1

    def predict(path: Path) -> str:
        if path.stem not in phone:
            raise KeyError(f"no phone result for {path.name}")
        return phone[path.stem]["text"]

    rows, score = evaluate(pairs, predict)
    out_dir = args.out_dir or args.results.with_suffix("")
    summary = write_outputs(rows, score, out_dir, {"engine": "Android app (ONNX Runtime Android)",
                                                   "results": args.results.name})
    summary["phone_timing_ms"] = timing(phone)
    if args.python_json:
        summary["vs_python"] = compare(phone, args.python_json)
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    t = summary["phone_timing_ms"]
    print(f"{args.results.name}: {len(phone)} phone results, {summary['labelled_images']} photos scored, "
          f"{summary['failed_images']} without a phone result")
    print(f"matched CER {summary['matched_cer']:.2%}, bag F1 {summary['bag_f1']:.2%}")
    print(f"phone ms per photo, median / p90: total {t['total_ms']['median']} / {t['total_ms']['p90']}, "
          f"detection {t['det_ms']['median']}, crops {t['crop_ms']['median']}, recognition {t['rec_ms']['median']}; "
          f"recognizer {t['rec_model_ms_per_100_chars']} ms per 100 characters")
    if args.python_json:
        c = summary["vs_python"]
        print(f"vs Python: {c['photos_same_boxes']}/{c['photos']} photos with identical boxes; "
              f"{c['identical_boxes']}/{c['python_boxes']} boxes identical; "
              f"{c['identical_texts_on_identical_boxes']}/{c['of_identical_boxes']} of their texts identical")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
