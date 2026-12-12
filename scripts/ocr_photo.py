#!/usr/bin/env python3
"""Read the text on a photo with our ONNX pipeline and print JSON (no Paddle needed).

    python scripts/ocr_photo.py board.jpg --det-model models/onnx/v6_small_det.onnx \\
        --rec-model models/onnx/track_a_rec.onnx > board.json

Output per photo: "lines" (text in reading order), "text" (lines joined), "boxes"
(4 corner points in photo pixels, text, recognizer score, detector score) and
"timing_ms". Needs numpy, opencv, onnxruntime and pyclipper.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("photos", nargs="+", type=Path)
    ap.add_argument("--det-model", required=True, type=Path)
    ap.add_argument("--rec-model", required=True, type=Path)
    ap.add_argument("--det-max-side", type=int, default=1280)
    ap.add_argument("--threads", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="write here instead of printing")
    args = ap.parse_args(argv)

    import cv2
    from indian_mirage.onnx_ocr import OnnxOCR

    ocr = OnnxOCR(args.det_model, args.rec_model, args.det_max_side, rec_batch_size=1, threads=args.threads)
    results = []
    for path in args.photos:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"cannot read {path}", file=sys.stderr)
            return 1
        results.append({"file": path.name, "image_size": [img.shape[1], img.shape[0]], **ocr(img)})
    text = json.dumps(results[0] if len(results) == 1 else results, ensure_ascii=False, indent=1)
    if args.out:
        args.out.write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
