"""Put detected text boxes in reading order (top to bottom, left to right).

OCR engines return boxes in no guaranteed order. To compare a full-photo
prediction with a ground-truth transcription, we group boxes into lines by
their vertical centre, sort lines top to bottom and boxes left to right.
This is simple on purpose: it is good enough for signboards, menus and
single-column pages. Multi-column newspapers need real layout analysis
(that is Phase 6).
"""

from __future__ import annotations

from statistics import median
from typing import Sequence


def _box_stats(poly: Sequence[Sequence[float]]) -> tuple[float, float, float]:
    xs = [p[0] for p in poly]
    ys = [p[1] for p in poly]
    return min(xs), (min(ys) + max(ys)) / 2, max(ys) - min(ys)


def reading_order(polys: Sequence[Sequence[Sequence[float]]],
                  texts: Sequence[str],
                  line_tolerance: float = 0.5) -> list[str]:
    """Return one string per visual line, in reading order.

    ``polys`` are 4-point polygons ([[x, y], ...]) matching ``texts``.
    Two boxes are on the same line when their vertical centres differ by less
    than ``line_tolerance`` x the median box height.
    """
    if len(polys) != len(texts):
        raise ValueError(f"{len(polys)} polygons but {len(texts)} texts")
    items = [(*_box_stats(poly), text) for poly, text in zip(polys, texts) if text]
    if not items:
        return []

    heights = [h for _, _, h, _ in items if h > 0]
    tol = line_tolerance * (median(heights) if heights else 1.0)

    items.sort(key=lambda it: it[1])  # by vertical centre
    lines: list[list[tuple]] = []
    line_centres: list[float] = []
    for item in items:
        if lines and abs(item[1] - line_centres[-1]) <= tol:
            lines[-1].append(item)
            # running mean keeps slightly tilted lines together
            line_centres[-1] = sum(it[1] for it in lines[-1]) / len(lines[-1])
        else:
            lines.append([item])
            line_centres.append(item[1])

    return [" ".join(it[3] for it in sorted(line, key=lambda it: it[0])) for line in lines]
