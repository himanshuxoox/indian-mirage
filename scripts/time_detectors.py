#!/usr/bin/env python3
"""Phase 2: how long does each text detector take per photo, and how big is it?

Runs only the detection step (PaddleOCR's TextDetection module) on the test photos,
with the same input size and box settings the OCR pipeline uses in
cache_detections.py, and reports milliseconds per photo and the model's size on disk.

    python scripts/time_detectors.py --images data/test_photos \\
        --models PP-OCRv5_mobile_det PP-OCRv6_tiny_det PP-OCRv6_small_det --sides 1280 960 \\
        --out outputs/det_timing.json

Times are wall-clock on this machine's CPU (decode excluded: each photo is read once
before timing), so they compare detectors with each other; the phone number comes later
from the int8 models on a real phone. The first --warmup photos are run once untimed.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from baseline_paddleocr import det_size_kwargs, find_pairs  # noqa: E402

# PaddleX's OCR pipeline settings for text detection (configs/pipelines/OCR.yaml, PaddleX 3.7),
# used if that file cannot be read
FALLBACK_DET_PARAMS = {"limit_side_len": 64, "limit_type": "min", "max_side_limit": 4000,
                       "thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}


def pipeline_det_params() -> tuple[dict, str]:
    """The detection settings the installed OCR pipeline uses, and where they came from."""
    try:
        import paddlex
        import yaml
        path = Path(paddlex.__file__).parent / "configs" / "pipelines" / "OCR.yaml"
        cfg = yaml.safe_load(path.read_text(encoding="utf-8"))["SubModules"]["TextDetection"]
        return {k: cfg[k] for k in FALLBACK_DET_PARAMS}, str(path)
    except Exception as e:  # PaddleX layout changed: fall back to the 3.7 values
        return dict(FALLBACK_DET_PARAMS), f"fallback ({type(e).__name__})"


def photo_det_params(base: dict, image_size: tuple[int, int], side: int) -> dict:
    """``base`` with the pipeline's size limit for one photo, as cache_detections.py sets it."""
    params = dict(base)
    for key, value in det_size_kwargs(image_size, side).items():
        params[key.replace("text_det_", "")] = value
    return params


def folder_mb(folder: Optional[Path]) -> dict:
    """Size of an inference model folder: weights file and everything together."""
    if not folder or not Path(folder).is_dir():
        return {"model_dir": str(folder) if folder else None, "weights_mb": None, "folder_mb": None}
    files = [p for p in Path(folder).rglob("*") if p.is_file()]
    weights = sum(p.stat().st_size for p in files if p.suffix in (".pdiparams", ".onnx", ".safetensors"))
    return {"model_dir": str(folder), "weights_mb": round(weights / 1e6, 2),
            "folder_mb": round(sum(p.stat().st_size for p in files) / 1e6, 2)}


def summarize(ms: list[float], boxes: list[int]) -> dict:
    ms_sorted = sorted(ms)
    return {"photos": len(ms), "median_ms": round(statistics.median(ms), 1), "mean_ms": round(statistics.fmean(ms), 1),
            "p90_ms": round(ms_sorted[min(len(ms) - 1, int(0.9 * len(ms)))], 1),
            "median_boxes": statistics.median(boxes) if boxes else 0, "total_boxes": sum(boxes)}


def model_dir_of(model) -> Optional[Path]:
    """Where PaddleOCR put (or found) a module's inference files."""
    predictor = getattr(model, "paddlex_predictor", None)
    for obj in (predictor, model):
        folder = getattr(obj, "model_dir", None)
        if folder:
            return Path(folder)
    return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path)
    ap.add_argument("--models", nargs="+", required=True, help="text detection model names")
    ap.add_argument("--model-dirs", nargs="+", default=None,
                    help="local inference folders, one per --models entry (e.g. a fine-tuned detector)")
    ap.add_argument("--sides", nargs="+", type=int, default=[1280],
                    help="--det-max-side values to time (photos larger than this are shrunk for detection)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--enable-mkldnn", action="store_true", help="off by default: broken in PaddlePaddle 3.3")
    ap.add_argument("--warmup", type=int, default=3)
    ap.add_argument("--limit", type=int, default=0, help="only the first N photos (0 = all)")
    ap.add_argument("--out", type=Path, default=Path("outputs/det_timing.json"))
    args = ap.parse_args(argv)

    import cv2
    from paddleocr import TextDetection

    pairs = find_pairs(args.images)
    if args.limit:
        pairs = pairs[: args.limit]
    images = []
    for path, _ in pairs:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is None:
            print(f"  cannot read {path}, skipped", file=sys.stderr)
            continue
        images.append((path.name, img))
    if not images:
        print(f"No images found in {args.images}", file=sys.stderr)
        return 1
    base, source = pipeline_det_params()
    print(f"{len(images)} photos; pipeline detection settings from {source}: {base}")

    if args.model_dirs and len(args.model_dirs) != len(args.models):
        ap.error("--model-dirs needs one folder per --models entry")
    runs = []
    for k, name in enumerate(args.models):
        model_dir = args.model_dirs[k] if args.model_dirs else None
        model = TextDetection(model_name=name, model_dir=model_dir, device=args.device,
                              enable_mkldnn=args.enable_mkldnn)
        size = folder_mb(model_dir_of(model))
        for side in args.sides:
            def detect(img):
                params = photo_det_params(base, (img.shape[1], img.shape[0]), side)
                return list(model.predict(img, **params))[0]

            for _, img in images[: args.warmup]:
                detect(img)
            ms, boxes = [], []
            for _, img in images:
                start = time.perf_counter()
                res = detect(img)
                ms.append((time.perf_counter() - start) * 1000)
                boxes.append(len(res["dt_polys"]))
            run = {"model": name, "det_max_side": side, **summarize(ms, boxes), **size}
            runs.append(run)
            print(f"  {name:<22} side {side:>5}: median {run['median_ms']:>7.1f} ms, p90 {run['p90_ms']:>7.1f} ms, "
                  f"median boxes {run['median_boxes']}, weights {run['weights_mb']} MB", flush=True)
        del model

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"device": args.device, "enable_mkldnn": args.enable_mkldnn,
                                    "det_params": base, "det_params_source": source, "runs": runs},
                                   ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
