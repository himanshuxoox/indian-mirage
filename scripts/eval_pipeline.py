#!/usr/bin/env python3
"""Phase 2: score our own ONNX pipeline (no Paddle) end to end on labelled photos.

    python scripts/eval_pipeline.py --images data/test_photos \\
        --det-model models/onnx/v6_small_det.onnx --rec-model models/onnx/track_a_rec.onnx \\
        --det-max-side 1280 --rec-batch-size 1 --out-dir outputs/onnx_e2e/v6_small_1280

Writes results.csv and summary.json in the baseline format (matched CER etc.), plus
timing per stage, and with --save-json one JSON per photo (boxes, texts, lines).

--compare-boxes DIR checks the pipeline against a PaddleOCR run of the same models:
DIR is the boxes/ folder that cache_detections.py wrote (the Kaggle Phase 2 zip has one
per setup). Boxes must be identical; texts too when --rec-batch-size is 6, the batch
PaddleOCR's pipeline uses (batch 1 reads a few crops differently, because padding in a
batch changes readings).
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


def compare_with_cache(photo: str, out: dict, cache_boxes: Path) -> dict:
    """Same boxes (in the pipeline's order) and same texts as a cache_detections.py photo file?"""
    ref_file = cache_boxes / f"{Path(photo).stem}.json"
    if not ref_file.exists():
        return {"photo": photo, "missing": True}
    ref = json.loads(ref_file.read_text(encoding="utf-8"))
    ours = [b["box"] for b in out["boxes"]]
    texts = [b["text"] for b in out["boxes"]]
    same_boxes = ours == ref["polys"]
    same_texts = sum(a == b for a, b in zip(texts, ref["paddle_texts"])) if same_boxes else 0
    return {"photo": photo, "boxes": len(ours), "ref_boxes": len(ref["polys"]), "same_boxes": same_boxes,
            "same_texts": same_texts}


def timing_summary(timings: list[dict]) -> dict:
    keys = sorted({k for t in timings for k, v in t.items() if isinstance(v, (int, float))})
    out = {}
    for k in keys:
        vals = [t[k] for t in timings if isinstance(t.get(k), (int, float))]
        out[k] = {"median": round(statistics.median(vals), 1), "mean": round(statistics.fmean(vals), 1)}
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--det-model", required=True, type=Path)
    ap.add_argument("--rec-model", required=True, type=Path)
    ap.add_argument("--det-max-side", type=int, default=1280)
    ap.add_argument("--rec-batch-size", type=int, default=1, help="1 = each crop on its own (phone); 6 = PaddleOCR")
    ap.add_argument("--threads", type=int, default=0, help="ONNX Runtime threads (0 = its default)")
    ap.add_argument("--rec-min-width", type=int, default=0,
                    help="pad crops narrower than this (at 48 px high) to it; 0 = the model's setting (320)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/onnx_e2e"))
    ap.add_argument("--save-json", action="store_true", help="one <photo>.json per photo in OUT/json")
    ap.add_argument("--compare-boxes", type=Path, default=None, help="boxes/ folder of a cache_detections.py run")
    args = ap.parse_args(argv)

    import cv2
    from indian_mirage.onnx_ocr import OnnxOCR

    pairs = find_pairs(args.images)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        print(f"No images in {args.images}", file=sys.stderr)
        return 1
    ocr = OnnxOCR(args.det_model, args.rec_model, args.det_max_side, args.rec_batch_size, args.threads)
    if args.rec_min_width:
        ocr.recognizer.image_shape = [3, ocr.recognizer.image_shape[1], args.rec_min_width]
    print(f"{len(pairs)} photos; detector {ocr.detector.name} at {args.det_max_side} px, "
          f"recognizer {ocr.recognizer.settings['model_name']}, batch {args.rec_batch_size}")
    timings, checks = [], []
    json_dir = args.out_dir / "json"
    if args.save_json:
        json_dir.mkdir(parents=True, exist_ok=True)

    def predict(path: Path) -> str:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"cannot read {path}")
        out = ocr(img)
        timings.append(out["timing_ms"])
        if args.save_json:
            (json_dir / f"{path.stem}.json").write_text(json.dumps({"file": path.name, **out}, ensure_ascii=False,
                                                                  indent=1), encoding="utf-8")
        if args.compare_boxes:
            checks.append(compare_with_cache(path.name, out, args.compare_boxes))
        return out["text"]

    rows, score = evaluate(pairs, predict, progress_every=10)
    settings = {"engine": "indian_mirage.onnx_ocr (ONNX Runtime)", "det_model": str(args.det_model),
                "rec_model": str(args.rec_model), "det_max_side": args.det_max_side,
                "rec_batch_size": args.rec_batch_size, "threads": args.threads,
                "rec_min_width": ocr.recognizer.image_shape[2]}
    summary = write_outputs(rows, score, args.out_dir, settings)
    summary["timing_ms"] = timing_summary(timings)
    if checks:
        found = [c for c in checks if not c.get("missing")]
        summary["compare"] = {
            "photos": len(found), "photos_same_boxes": sum(c["same_boxes"] for c in found),
            "crops_in_same_box_photos": sum(c["boxes"] for c in found if c["same_boxes"]),
            "same_texts": sum(c["same_texts"] for c in found),
            "different_photos": [c for c in found if not c["same_boxes"]][:20]}
        print("vs PaddleOCR run:", {k: v for k, v in summary["compare"].items() if k != "different_photos"})
    (args.out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    t = summary["timing_ms"]
    print(f"matched CER {summary['matched_cer']:.2%}; median ms per photo: total {t['total_ms']['median']}, "
          f"detection {t['det_ms']['median']} (model {t['det_model_ms']['median']}), "
          f"recognition {t['rec_ms']['median']} (model {t['rec_model_ms']['median']})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
