#!/usr/bin/env python3
"""Phase 1: run PaddleOCR's pipeline once on the test photos and cache boxes + crops.

Every recognizer we train in Phase 1 is then scored on exactly these crops with
scripts/eval_fixed_det.py, so a better number can only come from a better recognizer.

The pipeline settings are the baseline's (PP-OCRv5, lang hi, no orientation
models, oneDNN off, photos above --det-max-side shrunk for detection only).
Photos are read with OpenCV, as the pipeline reads them, and cropped with
indian_mirage.crops, a copy of the pipeline's own crop code.

Example (about 30 s per photo on a Kaggle CPU, once):
    python scripts/cache_detections.py --images data/test_photos --out outputs/det_cache

Phase 2 (end to end with a phone-size detector and the Track A recognizer):
    python scripts/cache_detections.py --images data/test_photos --out outputs/e2e/v6_tiny \
        --det-model PP-OCRv6_tiny_det --rec-model-dir models/track_a \
        --textline-ori-model PP-LCNet_x0_25_textline_ori
Then ``eval_fixed_det.py --recognizer cached`` scores what the pipeline read (the cache's
"paddle_texts" are then Track A's texts), and ``--recognizer paddle --rec-model-dir
models/track_a`` on the same cache must read every crop the same way.

--check-paddlex compares every crop with PaddleX's own CropByPolys and fails if any differs.

The crops come from the private test photos: keep the cache private (no GitHub, no public Kaggle).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from baseline_paddleocr import find_pairs, make_paddle_ocr, pipeline_model_kwargs, run_paddle_ocr  # noqa: E402
from indian_mirage.fixed_det import cache_photo, join_texts, write_index  # noqa: E402


def paddlex_crop_check(image_bgr, polys, ours, angles=()) -> int:
    """Number of crops that differ from PaddleX's CropByPolys (+ its 180° turn) (0 = identical)."""
    import numpy as np
    from paddlex.inference.pipelines.components import CropByPolys
    from paddlex.inference.pipelines.components.common.warp_image import rotate_image

    theirs = CropByPolys(det_box_type="quad")(image_bgr, polys)
    theirs = [c for c in theirs if c.size and c.shape[0] and c.shape[1]]
    if angles:
        theirs = [rotate_image(c, 180) if a == 1 else c for c, a in zip(theirs, angles)]
    if len(theirs) != len(ours):
        return max(len(theirs), len(ours))
    return sum(not (a.shape == b.shape and np.array_equal(a, b)) for a, b in zip(theirs, ours))


def versions() -> dict:
    out = {}
    for name in ("paddleocr", "paddlex", "paddle", "cv2"):
        try:
            out[name] = __import__(name).__version__
        except Exception:  # not installed or no __version__
            out[name] = None
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder of test photos (+ .txt labels)")
    ap.add_argument("--out", type=Path, default=Path("outputs/det_cache"))
    ap.add_argument("--lang", default="hi")
    ap.add_argument("--ocr-version", default="PP-OCRv5")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--enable-mkldnn", action="store_true", help="off by default: broken in PaddlePaddle 3.3")
    ap.add_argument("--det-max-side", type=int, default=1280)
    ap.add_argument("--det-model", default=None, help="text detection model name, e.g. PP-OCRv6_tiny_det "
                    "(default: what lang + --ocr-version pick, PP-OCRv5_server_det)")
    ap.add_argument("--det-model-dir", default=None, help="local inference model folder of the detector")
    ap.add_argument("--rec-model", default=None, help="recognizer name (default devanagari_PP-OCRv5_mobile_rec)")
    ap.add_argument("--rec-model-dir", default=None, help="inference model folder, e.g. the Track A export")
    ap.add_argument("--textline-ori-model", default=None,
                    help="switch the text-line orientation step on with this model, "
                         "e.g. PP-LCNet_x0_25_textline_ori (off by default, as in the baseline)")
    ap.add_argument("--textline-ori-model-dir", default=None)
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (0 = all)")
    ap.add_argument("--check-paddlex", action="store_true", help="compare every crop with PaddleX's CropByPolys")
    ap.add_argument("--resume", action="store_true", help="skip photos already in the cache")
    args = ap.parse_args(argv)

    import cv2

    pairs = find_pairs(args.images)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        print(f"No images found in {args.images}", file=sys.stderr)
        return 1
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"{len(pairs)} photos -> {args.out}")

    models = dict(det_model=args.det_model, det_model_dir=args.det_model_dir, rec_model=args.rec_model,
                  rec_model_dir=args.rec_model_dir, textline_ori_model=args.textline_ori_model,
                  textline_ori_model_dir=args.textline_ori_model_dir)
    print("models:", pipeline_model_kwargs(args.lang, args.ocr_version or None, **models))
    ocr = make_paddle_ocr(args.lang, args.ocr_version or None, args.device, args.enable_mkldnn, **models)
    n_photos = n_crops = mismatched = n_turned = 0
    for k, (img_path, _) in enumerate(pairs, 1):
        box_file = args.out / "boxes" / f"{img_path.stem}.json"
        if args.resume and box_file.exists():
            data = json.loads(box_file.read_text(encoding="utf-8"))
            n_photos += 1
            n_crops += len(data["crops"])
            n_turned += sum(a == 1 for a in data.get("angles", []))
            continue
        image = cv2.imread(str(img_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"  cannot read {img_path}, skipped", file=sys.stderr)
            continue
        start = time.perf_counter()
        res = run_paddle_ocr(ocr, img_path, args.det_max_side)
        seconds = time.perf_counter() - start
        if res["image_size"] != [image.shape[1], image.shape[0]]:
            raise RuntimeError(f"{img_path.name}: PIL size {res['image_size']} != OpenCV size "
                               f"{[image.shape[1], image.shape[0]]} (EXIF rotation?)")
        entry = cache_photo(args.out, img_path.name, image, res, seconds)
        if args.check_paddlex:
            from indian_mirage.fixed_det import load_crops
            mismatched += paddlex_crop_check(image, entry.polys, load_crops(args.out, entry), entry.angles)
        n_photos += 1
        n_crops += len(entry.crops)
        n_turned += sum(a == 1 for a in entry.angles)
        if k % 10 == 0 or k == len(pairs):
            print(f"  {k}/{len(pairs)} photos, {n_crops} crops, {n_turned} turned 180°, last {seconds:.1f}s",
                  flush=True)

    settings = {"engine": "PaddleOCR pipeline", "lang": args.lang, "ocr_version": args.ocr_version,
                "device": args.device, "enable_mkldnn": args.enable_mkldnn, "det_max_side": args.det_max_side,
                **{k: (str(v) if v is not None else None) for k, v in models.items()},
                "crops_turned_180": n_turned, "versions": versions(), "images": str(args.images)}
    write_index(args.out, settings, n_photos, n_crops)
    print(f"Cached {n_photos} photos, {n_crops} crops ({n_turned} turned 180°) in {args.out}")
    if args.check_paddlex:
        print(f"PaddleX crop check: {mismatched} crops differ" + (" (OK)" if mismatched == 0 else ""))
        if mismatched:
            return 3
    # quick sanity line: the first photo's text as the baseline would print it
    first = sorted((args.out / "boxes").glob("*.json"))[:1]
    if first:
        data = json.loads(first[0].read_text(encoding="utf-8"))
        print(f"Example ({data['file']}): {join_texts(data['polys'], data['paddle_texts'])[:120]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
