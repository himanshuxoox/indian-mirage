#!/usr/bin/env python3
"""Phase 0 baseline: run PaddleOCR on a folder of labelled images, report CER/WER.

Folder layout (same as data/test_photos and the output of peek_indicpixel.py):

    photos/
      news_001.jpg
      news_001.txt   <- exact transcription, UTF-8
      sign_002.png
      sign_002.txt

Images without a .txt are still run; their prediction is saved but not scored.

Example:
    python scripts/baseline_paddleocr.py --images data/test_photos --lang hi \
        --ocr-version PP-OCRv5 --device cpu --out-dir outputs/baseline_real

Hindi (lang "hi") is supported by PP-OCRv5 and PP-OCRv3 in PaddleOCR 3.x, not
PP-OCRv6, so PP-OCRv5 is the default here. That is about the recognizer: text
detection is not tied to a language, and Phase 2 also tries PP-OCRv6 detectors.

oneDNN (MKL-DNN) is OFF by default: PaddlePaddle 3.3 has a CPU regression where every
prediction fails with "ConvertPirAttribute2RuntimeAttribute not support". Pass
--enable-mkldnn only on a Paddle version without that bug (3.2.x and earlier).

Images whose prediction crashes are reported as failures and left out of CER/WER,
so a broken engine can never pass for a model that reads nothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indian_mirage.layout import reading_order  # noqa: E402
from indian_mirage.metrics import CorpusScore, cer, matched_cer, wer, word_bag_f1  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_pairs(folder: Path) -> list[tuple[Path, Optional[Path]]]:
    """(image, ground_truth_txt or None) for every image in ``folder``, sorted.

    Looks in subfolders too, because Kaggle sometimes nests an uploaded folder
    one level down (/kaggle/input/<dataset>/<folder>/...).
    """
    pairs = []
    for img in sorted(folder.rglob("*")):
        if img.is_file() and img.suffix.lower() in IMAGE_EXTS:
            gt = img.with_suffix(".txt")
            pairs.append((img, gt if gt.exists() else None))
    return pairs


def det_size_kwargs(image_size: tuple[int, int], det_max_side: int) -> dict:
    """Extra PaddleOCR.predict() arguments for one image.

    PP-OCRv5 detection by default keeps the full resolution (it only makes sure the
    short side is at least 64 px). A 12-megapixel phone photo then needs so much RAM
    that a Kaggle CPU session runs out of memory and restarts. For images whose long
    side is above ``det_max_side`` we tell the detector to shrink to that size; the
    recognizer still reads its crops from the full-resolution photo. Small images
    (our synthetic lines) keep PaddleOCR's default, so old numbers stay comparable.
    """
    if det_max_side and max(image_size) > det_max_side:
        return {"text_det_limit_side_len": det_max_side, "text_det_limit_type": "max"}
    return {}


# What PaddleOCR picks for lang "hi" + PP-OCRv5 when no model is named
DEFAULT_DET_MODEL = "PP-OCRv5_server_det"
DEFAULT_REC_MODEL = "devanagari_PP-OCRv5_mobile_rec"


def pipeline_model_kwargs(lang: str, ocr_version: Optional[str],
                          det_model: Optional[str] = None, det_model_dir: Optional[str] = None,
                          rec_model: Optional[str] = None, rec_model_dir: Optional[str] = None,
                          textline_ori_model: Optional[str] = None,
                          textline_ori_model_dir: Optional[str] = None) -> dict:
    """PaddleOCR() arguments that choose the models.

    With no model given this is lang + ocr_version, as in the baseline. Naming any
    detector or recognizer makes PaddleOCR ignore lang and ocr_version and fall back
    to its pipeline defaults (Chinese PP-OCRv6 models), so then both models are named,
    the missing one with the Hindi PP-OCRv5 default above. A text-line orientation
    model switches the orientation step on (it is off in the baseline).
    """
    kwargs: dict = {}
    if any((det_model, det_model_dir, rec_model, rec_model_dir)):
        kwargs["text_detection_model_name"] = det_model or DEFAULT_DET_MODEL
        kwargs["text_recognition_model_name"] = rec_model or DEFAULT_REC_MODEL
        if det_model_dir:
            kwargs["text_detection_model_dir"] = str(det_model_dir)
        if rec_model_dir:
            kwargs["text_recognition_model_dir"] = str(rec_model_dir)
    else:
        kwargs["lang"] = lang
        if ocr_version:
            kwargs["ocr_version"] = ocr_version
    if textline_ori_model or textline_ori_model_dir:
        kwargs["use_textline_orientation"] = True
        if textline_ori_model:
            kwargs["textline_orientation_model_name"] = textline_ori_model
        if textline_ori_model_dir:
            kwargs["textline_orientation_model_dir"] = str(textline_ori_model_dir)
    else:
        kwargs["use_textline_orientation"] = False
    return kwargs


def make_paddle_ocr(lang: str, ocr_version: Optional[str], device: str, enable_mkldnn: bool = False,
                    **models):
    """The PaddleOCR pipeline as the baseline uses it (no doc orientation or unwarping).

    ``models`` are the optional model choices of ``pipeline_model_kwargs`` (Phase 2:
    another detector, a fine-tuned recognizer, the text-line orientation step).
    """
    from paddleocr import PaddleOCR  # imported here so tests don't need paddle

    kwargs = dict(
        device=device,
        use_doc_orientation_classify=False,
        use_doc_unwarping=False,
        enable_mkldnn=enable_mkldnn,
        **pipeline_model_kwargs(lang, ocr_version, **models),
    )
    return PaddleOCR(**kwargs)


def _as_list(value) -> list:
    return value.tolist() if hasattr(value, "tolist") else list(value)


def run_paddle_ocr(ocr, path: Path, det_max_side: int = 1280) -> dict:
    """One photo through the pipeline: boxes, texts and scores, in PaddleOCR's own order.

    ``rec_polys[i]`` is the box of ``rec_texts[i]``. With the default score threshold
    (0.0) every detected box gets a text, so rec_polys equals dt_polys, and
    ``angles[i]`` is the orientation step's verdict for that box (1 = read upside
    down, 0 = upright, -1 = step off; empty when nothing was detected).
    """
    from PIL import Image

    with Image.open(path) as im:  # reads the header only
        size = im.size
    out = {"rec_texts": [], "rec_scores": [], "rec_polys": [], "dt_polys": [], "angles": []}
    for res in ocr.predict(str(path), **det_size_kwargs(size, det_max_side)):
        data = res.json["res"]
        out["rec_texts"].extend(data.get("rec_texts", []))
        out["rec_scores"].extend(float(s) for s in data.get("rec_scores", []))
        out["rec_polys"].extend(_as_list(p) for p in data.get("rec_polys", []))
        out["dt_polys"].extend(_as_list(p) for p in data.get("dt_polys", []))
        out["angles"].extend(int(a) for a in data.get("textline_orientation_angles", []))
    out["image_size"] = list(size)
    return out


def make_paddle_predictor(lang: str, ocr_version: Optional[str], device: str,
                          enable_mkldnn: bool = False,
                          det_max_side: int = 1280) -> Callable[[Path], str]:
    """Build a function image_path -> predicted text (lines in reading order)."""
    ocr = make_paddle_ocr(lang, ocr_version, device, enable_mkldnn)

    def predict(path: Path) -> str:
        res = run_paddle_ocr(ocr, path, det_max_side)
        return " ".join(reading_order(res["rec_polys"], res["rec_texts"]))

    return predict


def evaluate(pairs: list[tuple[Path, Optional[Path]]],
             predict: Callable[[Path], str],
             drop_zero_width: bool = True,
             progress_every: int = 0) -> tuple[list[dict], CorpusScore]:
    """Run ``predict`` on every image; score the ones that have ground truth.

    A crash is recorded in the row's "error" and the image is NOT scored: CER must
    measure what the model reads, not whether the engine ran.
    """
    rows, score = [], CorpusScore()
    for img, gt in pairs:
        start = time.perf_counter()
        try:
            hyp_raw, error = predict(img), ""
        except Exception as exc:  # keep going, record the failure
            hyp_raw, error = "", f"{type(exc).__name__}: {str(exc).strip()}"
        seconds = time.perf_counter() - start
        hyp = normalize(hyp_raw, drop_zero_width)
        row = {"file": img.name, "hypothesis": hyp, "seconds": round(seconds, 3), "error": error}
        if gt is not None and not error:
            # keep the label's lines: the matched CER compares line by line
            ref_lines = [line for line in (normalize(raw_line, drop_zero_width)
                                           for raw_line in gt.read_text(encoding="utf-8").splitlines()) if line]
            ref = " ".join(ref_lines)
            score.add(ref, hyp, ref_lines=ref_lines)
            row.update(reference=ref, matched_cer=round(matched_cer(ref_lines, hyp), 4),
                       cer=round(cer(ref, hyp), 4), wer=round(wer(ref, hyp), 4),
                       bag_f1=round(word_bag_f1(ref, hyp), 4))
        rows.append(row)
        if progress_every and (len(rows) % progress_every == 0 or len(rows) == len(pairs)):
            print(f"  {len(rows)}/{len(pairs)} done, last {seconds:.1f}s", flush=True)
    return rows, score


def write_outputs(rows: list[dict], score: CorpusScore, out_dir: Path, settings: dict) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    fields = ["file", "matched_cer", "cer", "wer", "bag_f1", "seconds", "reference", "hypothesis", "error"]
    with open(out_dir / "results.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)

    timings = [r["seconds"] for r in rows if not r["error"]]
    errors = [r["error"] for r in rows if r["error"]]
    summary = {
        **score.summary(),
        "images": len(rows),
        "labelled_images": score.samples,
        "failed_images": len(errors),
        "first_error": errors[0] if errors else None,
        "mean_seconds_per_image": round(sum(timings) / len(timings), 3) if timings else None,
        "settings": settings,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return summary


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--images", required=True, type=Path, help="folder of images (+ .txt labels)")
    ap.add_argument("--out-dir", type=Path, default=Path("outputs/baseline"))
    ap.add_argument("--lang", default="hi", help="PaddleOCR language code: hi, mr, ne, sa, en ...")
    ap.add_argument("--ocr-version", default="PP-OCRv5", help="PP-OCRv5 for Hindi; '' for the default")
    ap.add_argument("--device", default="cpu", help="cpu or gpu:0")
    ap.add_argument("--limit", type=int, default=0, help="only the first N images (0 = all)")
    ap.add_argument("--keep-zero-width", action="store_true", help="score ZWJ/ZWNJ instead of dropping them")
    ap.add_argument("--enable-mkldnn", action="store_true",
                    help="use oneDNN on CPU (off by default: broken in PaddlePaddle 3.3)")
    ap.add_argument("--det-max-side", type=int, default=1280,
                    help="shrink photos with a longer side than this for text detection "
                         "(saves RAM; 0 = PaddleOCR default, full resolution)")
    args = ap.parse_args(argv)

    pairs = find_pairs(args.images)
    if args.limit:
        pairs = pairs[: args.limit]
    if not pairs:
        print(f"No images found in {args.images}", file=sys.stderr)
        return 1
    print(f"{len(pairs)} images, {sum(gt is not None for _, gt in pairs)} with labels")

    predict = make_paddle_predictor(args.lang, args.ocr_version or None, args.device, args.enable_mkldnn,
                                    det_max_side=args.det_max_side)
    rows, score = evaluate(pairs, predict, drop_zero_width=not args.keep_zero_width, progress_every=10)
    settings = {"engine": "PaddleOCR", "lang": args.lang, "ocr_version": args.ocr_version or "default",
                "device": args.device, "enable_mkldnn": args.enable_mkldnn, "det_max_side": args.det_max_side,
                "drop_zero_width": not args.keep_zero_width}
    summary = write_outputs(rows, score, args.out_dir, settings)

    print(json.dumps({k: v for k, v in summary.items() if k != "settings"}, ensure_ascii=False, indent=2))
    worst = sorted((r for r in rows if "matched_cer" in r), key=lambda r: r["matched_cer"], reverse=True)[:10]
    if worst:
        print("\nWorst 10 by matched CER (plain CER in brackets):")
        for r in worst:
            print(f"  {r['matched_cer']:.3f}  ({r['cer']:.3f})  {r['file']}")
    print(f"\nSaved {args.out_dir / 'results.csv'} and {args.out_dir / 'summary.json'}")

    failed = summary["failed_images"]
    if failed:
        print(f"\nWARNING: {failed}/{len(rows)} images crashed and were not scored.\n"
              f"First error: {summary['first_error']}", file=sys.stderr)
    if failed == len(rows):
        print("ERROR: every image failed, so there is no baseline. Fix the engine error above first.",
              file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
