"""Fonts for synthetic data v2: OFL families on Google Fonts.

data/fonts_v2.csv lists 128 files from 68 Devanagari families (31 sans, 22 serif, 11 display,
4 handwriting), all under the SIL Open Font License; 67 families also cover Latin.
data/fonts_latin.csv adds 43 files from 37 Latin-only OFL families (21 sans, 5 serif,
7 display, 4 handwriting) for English lines: signboards use many more Latin typefaces than
the Latin parts of Devanagari fonts. scripts/download_fonts.py fetches both into fonts/v2/<dir>/<file>.

Before a line is drawn we check that the font has a glyph for every character
in it. A missing glyph renders as an empty box (tofu), and the label would then
no longer match the picture.
"""

from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Optional

MANIFEST = Path(__file__).resolve().parents[2] / "data" / "fonts_v2.csv"
LATIN_MANIFEST = MANIFEST.with_name("fonts_latin.csv")
MANIFESTS = (MANIFEST, LATIN_MANIFEST)
CATEGORIES = ("sans_serif", "serif", "display", "handwriting")


@dataclass(frozen=True)
class FontEntry:
    path: Path
    family: str
    category: str
    weight: int
    variable: bool
    latin: bool
    codepoints: frozenset
    weight_axis: Optional[tuple] = None  # (min, default, max) of the wght axis, variable fonts only

    def supports(self, text: str) -> bool:
        """True when every non-space character of ``text`` has a glyph in this font."""
        return all(ord(ch) in self.codepoints for ch in text if not ch.isspace())

    def missing(self, text: str) -> list[str]:
        return sorted({ch for ch in text if not ch.isspace() and ord(ch) not in self.codepoints})


def read_manifest(path: Path = MANIFEST) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def font_file(font_dir: Path, row: dict) -> Path:
    return Path(font_dir) / row["dir"] / row["file"]


def read_font_info(path: Path) -> tuple[frozenset, Optional[tuple]]:
    """(code points with a glyph, wght axis) read with fontTools."""
    from fontTools.ttLib import TTFont

    font = TTFont(str(path), lazy=True)
    try:
        cmap = font.getBestCmap() or {}
        axis = None
        if "fvar" in font:
            for ax in font["fvar"].axes:
                if ax.axisTag == "wght":
                    axis = (float(ax.minValue), float(ax.defaultValue), float(ax.maxValue))
        return frozenset(cmap), axis
    finally:
        font.close()


def load_fonts(font_dir: Path, manifest: Optional[Iterable[dict]] = None) -> list[FontEntry]:
    """Every manifest font that is present in ``font_dir``, with its glyph coverage."""
    entries = []
    for row in manifest if manifest is not None else read_manifest():
        path = font_file(font_dir, row)
        if not path.exists():
            continue
        codepoints, axis = read_font_info(path)
        entries.append(FontEntry(path=path, family=row["family"], category=row["category"],
                                 weight=int(row["weight"]), variable=row["variable"] == "1",
                                 latin=row["latin"] == "1", codepoints=codepoints, weight_axis=axis))
    return entries
