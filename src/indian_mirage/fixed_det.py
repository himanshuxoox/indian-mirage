"""Fixed-detector evaluation: detect once, then score any recognizer on the same crops.

End-to-end matched CER mixes two things: where the detector draws boxes and how
well the recognizer reads them. In Phase 1 we change only the recognizer, so we
run PaddleOCR's PP-OCRv5 pipeline once per test photo, keep its boxes, its own
texts and the exact crops it read, and store them in a cache folder:

    det_cache/
      index.json              settings + PaddleOCR/Paddle versions
      boxes/shop_001.json     one CachedPhoto per photo
      crops/shop_001/000.png  crop 0 of that photo (lossless PNG, BGR on disk as OpenCV writes it)

A recognizer then reads ``crops/<photo>/*.png``, its texts are put in reading
order with the cached boxes, and the photo is scored with the same matched CER
as the baseline. Reading the cache with PaddleOCR's own texts reproduces the
end-to-end baseline exactly; reading the crops again with PaddleOCR's
recognizer checks that the crops are the ones the pipeline used.

Phase 2 builds one cache per detector setup. When the pipeline's text-line
orientation step is on, a crop it judged upside down is stored turned by 180°,
as the recognizer saw it, and ``angles`` keeps the per-crop verdicts.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Sequence

import numpy as np

from .crops import apply_orientation, crop_quad, is_empty
from .layout import reading_order

CACHE_VERSION = 1


@dataclass
class CachedPhoto:
    file: str                       # image file name, e.g. "shop_001.jpg"
    image_size: list[int]           # [width, height]
    polys: list[list[list[float]]]  # one 4-point box per crop, PaddleOCR order
    crops: list[str]                # crop paths relative to the cache folder
    paddle_texts: list[str]         # what PaddleOCR's pipeline read in each box
    paddle_scores: list[float] = field(default_factory=list)
    seconds: float = 0.0            # pipeline time for this photo
    angles: list[int] = field(default_factory=list)  # orientation step per crop: 1 turned 180°, 0 upright, -1 off

    @property
    def stem(self) -> str:
        return Path(self.file).stem


def _write_png(path: Path, image: np.ndarray) -> None:
    import cv2
    path.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(path), np.ascontiguousarray(image)):
        raise OSError(f"could not write {path}")


def cache_photo(cache_dir: Path, file_name: str, image_bgr: np.ndarray, ocr_out: dict,
                seconds: float = 0.0) -> CachedPhoto:
    """Save the crops and boxes of one photo; ``ocr_out`` comes from ``run_paddle_ocr``.

    Boxes whose crop is empty are skipped, as PaddleOCR's pipeline skips them.
    ``ocr_out["angles"]`` (optional, one per box) turns upside-down crops as the pipeline did.
    """
    cache_dir = Path(cache_dir)
    stem = Path(file_name).stem
    texts = list(ocr_out.get("rec_texts", []))
    polys = list(ocr_out.get("rec_polys", []))
    scores = list(ocr_out.get("rec_scores", [])) or [float("nan")] * len(texts)
    angles = [int(a) for a in ocr_out.get("angles", [])]
    if not (len(texts) == len(polys) == len(scores)):
        raise ValueError(f"{file_name}: {len(polys)} boxes, {len(texts)} texts, {len(scores)} scores")
    if angles and len(angles) != len(polys):
        raise ValueError(f"{file_name}: {len(polys)} boxes but {len(angles)} orientation angles")

    entry = CachedPhoto(file=file_name, image_size=[int(image_bgr.shape[1]), int(image_bgr.shape[0])],
                        polys=[], crops=[], paddle_texts=[], paddle_scores=[], seconds=round(seconds, 3))
    for i, (poly, text, score) in enumerate(zip(polys, texts, scores)):
        crop = crop_quad(image_bgr, poly)
        if is_empty(crop):
            continue
        if angles:
            crop = apply_orientation(crop, angles[i])
            entry.angles.append(angles[i])
        rel = f"crops/{stem}/{i:03d}.png"
        _write_png(cache_dir / rel, crop)
        entry.polys.append([[float(x), float(y)] for x, y in poly])
        entry.crops.append(rel)
        entry.paddle_texts.append(text)
        entry.paddle_scores.append(float(score))

    boxes = cache_dir / "boxes"
    boxes.mkdir(parents=True, exist_ok=True)
    (boxes / f"{stem}.json").write_text(json.dumps(asdict(entry), ensure_ascii=False), encoding="utf-8")
    return entry


def write_index(cache_dir: Path, settings: dict, photos: int, crops: int) -> None:
    index = {"cache_version": CACHE_VERSION, "photos": photos, "crops": crops, "settings": settings}
    Path(cache_dir, "index.json").write_text(json.dumps(index, ensure_ascii=False, indent=2), encoding="utf-8")


def load_cache(cache_dir: Path) -> list[CachedPhoto]:
    """Every cached photo, sorted by file name."""
    cache_dir = Path(cache_dir)
    boxes = cache_dir / "boxes"
    if not boxes.is_dir():
        raise FileNotFoundError(f"{boxes} not found: run scripts/cache_detections.py first")
    entries = []
    for path in sorted(boxes.glob("*.json")):
        data = json.loads(path.read_text(encoding="utf-8"))
        entries.append(CachedPhoto(**data))
    return entries


def load_crops(cache_dir: Path, entry: CachedPhoto) -> list[np.ndarray]:
    """The crops of one photo as BGR uint8 arrays, exactly as PaddleOCR's pipeline had them."""
    import cv2
    crops = []
    for rel in entry.crops:
        img = cv2.imread(str(Path(cache_dir) / rel), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(Path(cache_dir) / rel)
        crops.append(img)
    return crops


def join_texts(polys: Sequence, texts: Sequence[str]) -> str:
    """Photo-level prediction: box texts in reading order, the same way the baseline joins them."""
    return " ".join(reading_order(polys, texts))
