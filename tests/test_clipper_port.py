"""The Android app grows detector boxes with its own port of Clipper's round offset
(android/app/src/main/java/com/indianmirage/bench/ocr/ClipperOffset.kt) instead of pyclipper.
This file holds the same algorithm in Python, line by line, and checks it against pyclipper.
Run: python -m pytest -q tests/test_clipper_port.py
"""

import math
import random
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

cv2 = pytest.importorskip("cv2")
pyclipper = pytest.importorskip("pyclipper")

def _round(v):  # Clipper Round(): half away from zero, then truncate
    return int(v - 0.5) if v < 0 else int(v + 0.5)


def _area(poly):
    a = 0.0
    j = len(poly) - 1
    for i in range(len(poly)):
        a += (float(poly[j][0]) + poly[i][0]) * (float(poly[j][1]) - poly[i][1])
        j = i
    return -a * 0.5


def _unit_normal(p1, p2):
    if p1 == p2:
        return (0.0, 0.0)
    dx, dy = float(p2[0] - p1[0]), float(p2[1] - p1[1])
    f = 1.0 / math.sqrt(dx * dx + dy * dy)
    return (dy * f, -dx * f)


def offset_round(points, delta, arc_tolerance=0.25):
    """Points (floats, truncated to ints like pyclipper) -> offset polygon points (before Clipper's union)."""
    path = [(int(x), int(y)) for x, y in points]
    high = len(path) - 1
    while high > 0 and path[0] == path[high]:
        high -= 1
    contour = [path[0]]
    for i in range(1, high + 1):
        if contour[-1] != path[i]:
            contour.append(path[i])
    if len(contour) < 3:
        return []
    if _area(contour) < 0:  # FixOrientations: the (only) polygon must have Orientation() == true
        contour.reverse()
    if abs(delta) < 1e-20:
        return contour
    y = arc_tolerance if arc_tolerance > 0 else 0.25
    if y > abs(delta) * 0.25:
        y = abs(delta) * 0.25
    steps = math.pi / math.acos(1 - y / abs(delta))
    if steps > abs(delta) * math.pi:
        steps = abs(delta) * math.pi
    s, c = math.sin(2 * math.pi / steps), math.cos(2 * math.pi / steps)
    steps_per_rad = steps / (2 * math.pi)
    if delta < 0:
        s = -s
    n = len(contour)
    normals = [_unit_normal(contour[j], contour[j + 1]) for j in range(n - 1)]
    normals.append(_unit_normal(contour[n - 1], contour[0]))
    out = []
    k = n - 1
    for j in range(n):
        px, py = contour[j]
        sin_a = normals[k][0] * normals[j][1] - normals[j][0] * normals[k][1]
        if abs(sin_a * delta) < 1.0:
            cos_a = normals[k][0] * normals[j][0] + normals[j][1] * normals[k][1]
            if cos_a > 0:
                out.append((_round(px + normals[k][0] * delta), _round(py + normals[k][1] * delta)))
                k = j
                continue
        elif sin_a > 1.0:
            sin_a = 1.0
        elif sin_a < -1.0:
            sin_a = -1.0
        if sin_a * delta < 0:
            out.append((_round(px + normals[k][0] * delta), _round(py + normals[k][1] * delta)))
            out.append((px, py))
            out.append((_round(px + normals[j][0] * delta), _round(py + normals[j][1] * delta)))
        else:  # round join
            a = math.atan2(sin_a, normals[k][0] * normals[j][0] + normals[k][1] * normals[j][1])
            nsteps = max(_round(steps_per_rad * abs(a)), 1)
            x, yy = normals[k]
            for _ in range(nsteps):
                out.append((_round(px + x * delta), _round(py + yy * delta)))
                x2 = x
                x = x * c - s * yy
                yy = x2 * s + yy * c
            out.append((_round(px + normals[j][0] * delta), _round(py + normals[j][1] * delta)))
        k = j
    return out


def strip_collinear(poly):
    """What Clipper's union does to the offset polygon that matters here: drop repeated points and points
    exactly on a line between their neighbours (integer cross product 0)."""
    pts = list(poly)
    changed = True
    while changed and len(pts) > 2:
        changed = False
        out = []
        n = len(pts)
        for i in range(n):
            a, b, c = pts[i - 1], pts[i], pts[(i + 1) % n]
            if b == a:
                changed = True
                continue
            cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0])
            if cross == 0:
                changed = True
                continue
            out.append(b)
        if changed:
            pts = out
    return pts


def test_clipper_port_matches_pyclipper():
    from indian_mirage.onnx_ocr import get_mini_boxes
    rng = random.Random(1)
    total = same_points = same_box = 0
    for _ in range(3000):
        rect = ((rng.uniform(5, 2500), rng.uniform(5, 2500)), (rng.uniform(1, 600), rng.uniform(1, 150)),
                rng.uniform(-90, 90))
        box, sside = get_mini_boxes(cv2.boxPoints(rect).reshape(-1, 1, 2).astype(np.float32))
        if sside < 3:  # the detector drops these before growing them
            continue
        box = np.array(box)
        dist = cv2.contourArea(box) * rng.choice([1.4, 1.5, 2.0]) / cv2.arcLength(box, True)
        off = pyclipper.PyclipperOffset()
        off.AddPath(box, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
        ref = off.Execute(dist)[0]
        mine = strip_collinear(offset_round(box, dist))
        total += 1
        same_points += sorted(map(tuple, ref)) == sorted(mine)
        a = np.array(get_mini_boxes(np.array(ref, np.float32).reshape(-1, 1, 2))[0])
        b = np.array(get_mini_boxes(np.array(mine, np.float32).reshape(-1, 1, 2))[0])
        same_box += float(np.abs(a - b).max()) < 1e-3
    assert total > 2500 and same_points == total and same_box == total
