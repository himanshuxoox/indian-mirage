#!/usr/bin/env python3
"""Phase 1: score a text-line recognizer on the cached detector crops of the test photos.

Run scripts/cache_detections.py once first. Then, for any recognizer:

    # PaddleOCR's own texts from the cache: must reproduce the end-to-end baseline exactly
    python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos --recognizer cached

    # PaddleOCR's recognizer reading the cached crops again: checks the crops (should match ~100%)
    python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos --recognizer paddle

    # a fine-tuned PaddleOCR recognizer (Track A), exported as an inference model folder
    python scripts/eval_fixed_det.py ... --recognizer paddle --rec-model-dir output/inference/rec_v2
    # the same recognizer as ONNX (scripts/export_onnx.py), on ONNX Runtime, no Paddle
    python scripts/eval_fixed_det.py ... --recognizer onnx --onnx-model models/onnx/track_a_rec.onnx --batch-size 6

Writes results.csv and summary.json in the same format as baseline_paddleocr.py, plus
crops.csv (one row per crop: what PaddleOCR read and what this recognizer read).
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from baseline_paddleocr import evaluate, write_outputs  # noqa: E402
from indian_mirage.fixed_det import CachedPhoto, join_texts, load_cache, load_crops  # noqa: E402
from indian_mirage.recognizers import PADDLE_REC_MODEL, PaddleRecognizer  # noqa: E402


def find_labels(folder: Optional[Path]) -> dict[str, Path]:
    """stem -> label .txt, searching subfolders (Kaggle nests uploads)."""
    if folder is None:
        return {}
    return {p.stem: p for p in sorted(Path(folder).rglob("*.txt"))}


def score_cache(cache_dir: Path, entries: list[CachedPhoto], labels: dict[str, Path],
                recognize: Optional[Callable] = None, progress_every: int = 0):
    """Score every cached photo. ``recognize=None`` uses the cached PaddleOCR texts.

    Returns (rows, score, crop_rows).
    """
    by_name = {e.file: e for e in entries}
    crop_rows: list[dict] = []

    def predict(path: Path) -> str:
        entry = by_name[path.name]
        texts = entry.paddle_texts if recognize is None else recognize(load_crops(cache_dir, entry))
        if len(texts) != len(entry.crops):
            raise ValueError(f"{entry.file}: {len(entry.crops)} crops but {len(texts)} texts")
        for rel, paddle_text, text in zip(entry.crops, entry.paddle_texts, texts):
            crop_rows.append({"file": entry.file, "crop": rel, "paddle_text": paddle_text, "text": text,
                              "same": int(paddle_text == text)})
        return join_texts(entry.polys, texts)

    pairs = [(Path(e.file), labels.get(e.stem)) for e in entries]
    rows, score = evaluate(pairs, predict, progress_every=progress_every)
    return rows, score, crop_rows


def write_crop_rows(crop_rows: list[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "crops.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["file", "crop", "same", "paddle_text", "text"])
        writer.writeheader()
        writer.writerows(crop_rows)


def eval_recognizer(cache_dir: Path, labels_dir: Path, recognize: Optional[Callable], name: str,
                    out_dir: Path, settings: Optional[dict] = None, progress_every: int = 0) -> tuple[dict, int]:
    """Score one recognizer (None = cached PaddleOCR texts) on the cache and write its outputs.

    Returns (summary, number of crops read the same as PaddleOCR's pipeline).
    """
    entries = load_cache(cache_dir)
    labels = find_labels(labels_dir)
    rows, score, crop_rows = score_cache(cache_dir, entries, labels, recognize, progress_every=progress_every)
    index_file = Path(cache_dir) / "index.json"
    cache_settings = json.loads(index_file.read_text(encoding="utf-8")) if index_file.exists() else {}
    settings = {"mode": "fixed detector", "recognizer": name, **(settings or {}), "cache": str(cache_dir),
                "cache_index": cache_settings}
    summary = write_outputs(rows, score, out_dir, settings)
    write_crop_rows(crop_rows, out_dir)
    same = sum(r["same"] for r in crop_rows)
    summary["crops"] = len(crop_rows)
    summary["crops_same_as_paddle"] = round(same / len(crop_rows), 4) if crop_rows else None
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary, same


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--cache", type=Path, default=Path("outputs/det_cache"))
    ap.add_argument("--labels", type=Path, required=True, help="folder with the <photo>.txt labels")
    ap.add_argument("--recognizer", choices=["cached", "paddle", "crnn", "onnx"], default="cached")
    ap.add_argument("--onnx-model", type=Path, help="recognizer .onnx from export_onnx.py (--recognizer onnx)")
    ap.add_argument("--crnn-model", type=Path, help="Track B checkpoint (--recognizer crnn)")
    ap.add_argument("--rec-model", default=PADDLE_REC_MODEL, help="PaddleOCR model name (--recognizer paddle)")
    ap.add_argument("--rec-model-dir", default=None, help="inference model folder of a fine-tuned PaddleOCR model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--enable-mkldnn", action="store_true")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="default 6 for paddle (what PaddleOCR's pipeline uses), 1 for crnn and onnx (each crop "
                         "on its own, as on a phone; padding in a batch changes a few readings)")
    ap.add_argument("--out-dir", type=Path, default=None, help="default outputs/fixed_det/<recognizer>")
    args = ap.parse_args(argv)

    entries = load_cache(args.cache)
    labels = find_labels(args.labels)
    if not entries:
        print(f"No cached photos in {args.cache}", file=sys.stderr)
        return 1
    missing = [e.file for e in entries if e.stem not in labels]
    print(f"{len(entries)} cached photos, {sum(len(e.crops) for e in entries)} crops, "
          f"{len(entries) - len(missing)} with labels")

    recognize, name = None, "cached PaddleOCR texts"
    if args.batch_size is None:
        args.batch_size = 1 if args.recognizer in ("crnn", "onnx") else 6
    if args.recognizer == "paddle":
        recognize = PaddleRecognizer(args.rec_model, args.rec_model_dir, args.device,
                                     args.enable_mkldnn, args.batch_size)
        name = recognize.name
    elif args.recognizer == "crnn":
        if not args.crnn_model:
            ap.error("--recognizer crnn needs --crnn-model")
        from indian_mirage.crnn import CRNNRecognizer
        recognize = CRNNRecognizer(args.crnn_model, args.device, args.batch_size)
        name = recognize.name
    elif args.recognizer == "onnx":
        if not args.onnx_model:
            ap.error("--recognizer onnx needs --onnx-model")
        from indian_mirage.onnx_ocr import OnnxRecognizer
        recognize = OnnxRecognizer(args.onnx_model, args.batch_size)
        name = recognize.name
    out_dir = args.out_dir or Path("outputs/fixed_det") / (
        Path(args.rec_model_dir).name if args.rec_model_dir
        else Path(args.crnn_model).stem if args.recognizer == "crnn"
        else Path(args.onnx_model).stem if args.recognizer == "onnx" else args.recognizer)

    summary, same = eval_recognizer(args.cache, args.labels, recognize, name, out_dir,
                                    {"batch_size": args.batch_size, "device": args.device}, progress_every=10)

    print(json.dumps({k: v for k, v in summary.items() if k not in ("settings",)}, ensure_ascii=False, indent=2))
    print(f"Crops read the same as PaddleOCR's pipeline: {same}/{summary['crops']}")
    print(f"Saved results.csv, crops.csv and summary.json in {out_dir}")
    return 0 if summary["failed_images"] == 0 else 2


if __name__ == "__main__":
    sys.exit(main())
