"""Text normalisation helpers for Indic OCR.

Why this matters: the same Hindi word can be stored as different Unicode
sequences (composed vs decomposed nukta, stray zero-width joiners, extra
spaces). If ground truth and prediction are not normalised the same way,
CER goes up for reasons that have nothing to do with the model.
"""

from __future__ import annotations

import re
import unicodedata

ZWJ = "‍"   # zero width joiner
ZWNJ = "‌"  # zero width non-joiner
_WHITESPACE = re.compile(r"\s+")


def normalize(text: str | None, drop_zero_width: bool = True) -> str:
    """Return a canonical form of ``text`` for training and scoring.

    Steps:
      1. Unicode NFC. Note: Devanagari nukta letters (U+0958-U+095F) are
         composition exclusions, so NFC keeps them as base letter + nukta.
         That is fine as long as ground truth and predictions both go
         through this function.
      2. Optionally drop ZWJ/ZWNJ. They change how a conjunct is drawn but
         rarely change the word, and they are invisible in the image.
      3. Collapse all whitespace (tabs, newlines, double spaces) to one space.
    """
    if not text:
        return ""
    text = unicodedata.normalize("NFC", text)
    if drop_zero_width:
        text = text.replace(ZWJ, "").replace(ZWNJ, "")
    return _WHITESPACE.sub(" ", text).strip()
