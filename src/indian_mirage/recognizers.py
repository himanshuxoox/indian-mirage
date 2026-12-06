"""Text-line recognizers behind one interface, so the fixed-detector eval can compare them.

A recognizer is any callable that takes a list of crops (H x W x 3 uint8 arrays,
BGR as OpenCV loads them) and returns one string per crop. Phase 1 adds:

* ``paddle``  PaddleOCR's devanagari_PP-OCRv5_mobile_rec by name, or a fine-tuned
              copy exported as an inference model folder (Track A)
* later: our own CRNN checkpoint (Track B)
"""

from __future__ import annotations

from typing import Callable, Optional, Protocol

import numpy as np

PADDLE_REC_MODEL = "devanagari_PP-OCRv5_mobile_rec"


class Recognizer(Protocol):
    name: str

    def __call__(self, crops: list[np.ndarray]) -> list[str]: ...


def _rec_text(res) -> str:
    """The text of one PaddleX recognition result, whichever shape it comes in."""
    for getter in (lambda r: r["rec_text"], lambda r: r.json["res"]["rec_text"]):
        try:
            text = getter(res)
        except (KeyError, TypeError, AttributeError):
            continue
        return text[0] if isinstance(text, (tuple, list)) else str(text)
    raise ValueError(f"no rec_text in recognition result {type(res).__name__}")


def ratio_order(crops: list[np.ndarray]) -> list[int]:
    """Indices sorted by width / height, as PaddleOCR's pipeline orders crops before batching."""
    return sorted(range(len(crops)), key=lambda i: crops[i].shape[1] / float(crops[i].shape[0]))


class PaddleRecognizer:
    """PaddleOCR text recognition module, called the way the OCR pipeline calls it."""

    def __init__(self, model_name: str = PADDLE_REC_MODEL, model_dir: Optional[str] = None,
                 device: str = "cpu", enable_mkldnn: bool = False, batch_size: int = 6):
        from paddleocr import TextRecognition  # imported here so tests don't need paddle

        self.model = TextRecognition(model_name=model_name, model_dir=model_dir,
                                     device=device, enable_mkldnn=enable_mkldnn)
        self.batch_size = batch_size
        self.name = f"paddle:{model_dir or model_name}"

    def __call__(self, crops: list[np.ndarray]) -> list[str]:
        if not crops:
            return []
        order = ratio_order(crops)
        results = self.model.predict([crops[i] for i in order], batch_size=self.batch_size)
        texts = [""] * len(crops)
        for i, res in zip(order, results):
            texts[i] = _rec_text(res)
        return texts


class FunctionRecognizer:
    """Wrap a plain function (tests, quick experiments)."""

    def __init__(self, fn: Callable[[list[np.ndarray]], list[str]], name: str = "function"):
        self.fn, self.name = fn, name

    def __call__(self, crops: list[np.ndarray]) -> list[str]:
        return list(self.fn(crops))
