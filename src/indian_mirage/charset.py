"""Character set for the Devanagari + English recognizer.

The recognizer predicts one class per Unicode code point (plus the CTC blank).
Working at code-point level, not conjunct level, keeps the class count small
(~250) and lets the model spell any conjunct as consonant + halant + consonant.
"""

from __future__ import annotations

import json
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Iterable

from .text import ZWJ, ZWNJ

BLANK = "<blank>"  # CTC blank, always index 0

# Whole Devanagari block: vowels, consonants, matras, halant, nukta,
# anusvara, chandrabindu, visarga, danda, Devanagari digits, and so on.
DEVANAGARI_START, DEVANAGARI_END = 0x0900, 0x097F

# Printable ASCII: English letters, digits, punctuation and the space.
LATIN_START, LATIN_END = 0x20, 0x7E

# Symbols that show up a lot on Indian signboards, bills and documents.
EXTRA_SYMBOLS = [
    "₹",  # rupee sign
    "‘", "’", "“", "”",  # curly quotes
    "–", "—",  # en dash, em dash
    "•",  # bullet
    "°",  # degree
    "×",  # multiplication sign
]


def devanagari_chars() -> list[str]:
    """All assigned characters in the Devanagari block."""
    return [chr(cp) for cp in range(DEVANAGARI_START, DEVANAGARI_END + 1)
            if unicodedata.name(chr(cp), None)]


def latin_chars() -> list[str]:
    return [chr(cp) for cp in range(LATIN_START, LATIN_END + 1)]


def build_charset(include_zero_width: bool = False) -> list[str]:
    """Ordered class list: index 0 is the CTC blank, then every character.

    Keep ``include_zero_width=False`` when your labels go through
    ``normalize(..., drop_zero_width=True)``, which is the default.
    """
    chars: list[str] = []
    for ch in devanagari_chars() + latin_chars() + EXTRA_SYMBOLS:
        if ch not in chars:
            chars.append(ch)
    if include_zero_width:
        chars += [ZWJ, ZWNJ]
    return [BLANK] + chars


def save_charset(chars: list[str], path: str | Path) -> None:
    """Save as JSON so the space and invisible characters survive."""
    Path(path).write_text(json.dumps(chars, ensure_ascii=False, indent=0), encoding="utf-8")


def load_charset(path: str | Path) -> list[str]:
    chars = json.loads(Path(path).read_text(encoding="utf-8"))
    if not chars or chars[0] != BLANK:
        raise ValueError(f"{path}: first entry must be {BLANK!r}")
    return chars


def coverage(texts: Iterable[str], chars: list[str], top: int = 20) -> dict:
    """How much of a text corpus the charset can spell.

    Returns total characters, out-of-vocabulary (OOV) count and rate, and the
    most common OOV characters with their Unicode names, so you can decide
    whether to add them or clean them out of the labels.
    """
    vocab = set(chars)
    total = 0
    oov: Counter = Counter()
    for text in texts:
        for ch in text:
            total += 1
            if ch not in vocab:
                oov[ch] += 1
    oov_count = sum(oov.values())
    return {
        "total_chars": total,
        "oov_chars": oov_count,
        "oov_rate": round(oov_count / total, 6) if total else 0.0,
        "top_oov": [
            {"char": ch, "codepoint": f"U+{ord(ch):04X}",
             "name": unicodedata.name(ch, "UNKNOWN"), "count": n}
            for ch, n in oov.most_common(top)
        ],
    }
