#!/usr/bin/env python3
"""Phase 4 option B: BSTD detection photos -> PaddleOCR detector label files, words joined into lines.

BSTD (Bharat Scene Text Dataset, IIT Jodhpur): Wikimedia Commons photos, CC BY-SA 4.0. Its detection
labels are one polygon per WORD (Detection/BSTD_v17.57.json). Our detector, pipeline and test labels work
per LINE, and on the phone every extra box costs ~7 ms, so words on the same text line are joined: two
words join when their directions differ by less than --angle degrees, their heights by less than
--height-ratio, their centres are less than --perp x height apart across the line, and the gap between
them along the line is less than --gap x height. Joined words become one rectangle in the line's own
direction; a word that joins nothing keeps its polygon. Words with no readable text ("", "###") are
marked "###" (PaddleOCR ignores them) and never joined.

    python scripts/prepare_bstd_det.py --data /tmp/bstd_det/Detection --out /tmp/bstd_det/paddle --preview 40

Writes <out>/images/<split>/<folder>_<file>.jpg (long side at most --max-side, labels scaled the same),
<out>/det_train.txt and det_test.txt ("<image path>\\t<json list of {transcription, points}>", the format
of PaddleOCR's icdar2015 example), <out>/report.json and, with --preview N, N train photos with the
lines (green) and words (red) drawn in <out>/preview/.
"""

from __future__ import annotations

import argparse
import json
import math
import random
from collections import Counter
from pathlib import Path
from typing import Optional

import numpy as np

IGNORE = "###"


def word_frame(points: np.ndarray) -> tuple[np.ndarray, np.ndarray, float, float, np.ndarray]:
    """Unit direction u (reading direction), unit normal n (towards the bottom of the text), length,
    height and centre of a word polygon. 4-point polygons are read as ICDAR order (top-left, top-right,
    bottom-right, bottom-left), so short words such as "A" keep their reading direction; others use
    the minimum-area rectangle's long side."""
    import cv2
    pts = np.asarray(points, np.float64)
    u = None
    if len(pts) == 4:
        d = (pts[1] - pts[0]) + (pts[2] - pts[3])
        if np.hypot(*d) > 1e-6:
            u = d / np.hypot(*d)
    if u is None:
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts.astype(np.float32))
        a = math.radians(ang if w >= h else ang + 90)
        u = np.array([math.cos(a), math.sin(a)])
        if u[0] < 0:
            u = -u
    n = np.array([-u[1], u[0]])
    along, perp = pts @ u, pts @ n
    centre = pts.mean(axis=0)
    return u, n, float(along.max() - along.min()), float(perp.max() - perp.min()), centre


def join_words(words: list[dict], gap: float = 1.0, perp: float = 0.5, height_ratio: float = 1.5,
               angle: float = 10.0) -> list[dict]:
    """words: [{"points": [[x, y], ...], "text": str}] -> lines in the same form (text joined by spaces)."""
    frames = [word_frame(w["points"]) for w in words]
    ok = [w["text"] != IGNORE for w in words]
    parent = list(range(len(words)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    cos_max = math.cos(math.radians(angle))
    for i in range(len(words)):
        ui, ni, li, hi, ci = frames[i]
        for j in range(i + 1, len(words)):
            if not (ok[i] and ok[j]):
                continue
            uj, nj, lj, hj, cj = frames[j]
            if float(ui @ uj) < cos_max or max(hi, hj) > height_ratio * min(hi, hj):
                continue
            h = (hi + hj) / 2
            d = cj - ci
            along = float(d @ ui)
            if abs(float(d @ ni)) > perp * h:
                continue
            g = abs(along) - (li + lj) / 2  # gap between the two words along the line (negative = overlap)
            if g <= gap * h:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(len(words)):
        groups.setdefault(find(i), []).append(i)
    lines = []
    for members in groups.values():
        if len(members) == 1:
            w = words[members[0]]
            lines.append({"points": [list(map(float, p)) for p in w["points"]], "text": w["text"], "words": 1})
            continue
        lengths = np.array([frames[k][2] for k in members])
        u = sum(frames[k][0] * frames[k][2] for k in members) / lengths.sum()
        u = u / np.hypot(*u)
        n = np.array([-u[1], u[0]])
        pts = np.concatenate([np.asarray(words[k]["points"], np.float64) for k in members])
        a, p = pts @ u, pts @ n
        corners = [u * x + n * y for x, y in ((a.min(), p.min()), (a.max(), p.min()), (a.max(), p.max()), (a.min(), p.max()))]
        order = sorted(members, key=lambda k: float(frames[k][4] @ u))
        lines.append({"points": [[float(c[0]), float(c[1])] for c in corners],
                      "text": " ".join(words[k]["text"] for k in order), "words": len(members)})
    return lines


def load_entries(data: Path) -> dict:
    files = sorted(data.glob("BSTD*.json")) or sorted(data.rglob("BSTD*.json"))
    if not files:
        raise FileNotFoundError(f"no BSTD*.json under {data}")
    return json.loads(files[0].read_text(encoding="utf-8")), files[0].parent


def clean_text(text) -> str:
    text = " ".join(str(text or "").split())
    return text if text and text != IGNORE else IGNORE


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="unzipped BSTD Detection folder")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--max-side", type=int, default=1280)
    ap.add_argument("--no-join", action="store_true", help="keep one box per word")
    ap.add_argument("--gap", type=float, default=1.0)
    ap.add_argument("--perp", type=float, default=0.5)
    ap.add_argument("--height-ratio", type=float, default=1.5)
    ap.add_argument("--angle", type=float, default=10.0)
    ap.add_argument("--preview", type=int, default=0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=4, help="threads reading and resizing photos")
    args = ap.parse_args(argv)

    import cv2
    from concurrent.futures import ThreadPoolExecutor
    entries, root = load_entries(args.data)
    labels = {"train": [], "test": []}
    report = {"source": "BSTD detection", "licence": "CC BY-SA 4.0 (Wikimedia Commons photos)",
              "joined": not args.no_join, "max_side": args.max_side,
              "rules": {"gap": args.gap, "perp": args.perp, "height_ratio": args.height_ratio, "angle": args.angle},
              "images": Counter(), "words": Counter(), "lines": Counter(), "skipped": Counter()}
    words_per_line = Counter()
    kept = []

    def one(item):
        """One photo: (split, name, scale, words, lines, bad polygons) or (None, reason, ...)."""
        key, e = item
        split = str(e.get("split", "")).strip().lower()
        if split not in labels:
            return None, "unknown_split", 0, None, None, 0
        src = root / e["image_name"]
        img = cv2.imread(str(src), cv2.IMREAD_COLOR)
        if img is None:
            return None, "unreadable_image", 0, None, None, 0
        words, bad = [], 0
        for ann in (e.get("annotations") or {}).values():
            pts = np.asarray(ann.get("coordinates") or [], np.float64).reshape(-1, 2)
            if len(pts) < 3 or cv2.contourArea(pts.astype(np.float32)) < 1:
                bad += 1
                continue
            words.append({"points": pts.tolist(), "text": clean_text(ann.get("text"))})
        if not words:
            return None, "no_words", 0, None, None, bad
        lines = ([dict(w, words=1) for w in words] if args.no_join else
                 join_words(words, args.gap, args.perp, args.height_ratio, args.angle))
        h, w = img.shape[:2]
        scale = min(1.0, args.max_side / max(h, w))
        if scale < 1.0:
            img = cv2.resize(img, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv2.INTER_AREA)
        name = f"images/{split}/{e.get('folderName', src.parent.name)}_{src.name}"
        name = str(Path(name).with_suffix(".jpg").as_posix())
        (args.out / name).parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.out / name), img, [cv2.IMWRITE_JPEG_QUALITY, 95])
        return split, name, scale, words, lines, bad

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        for split, name, scale, words, lines, bad in pool.map(one, sorted(entries.items())):
            report["skipped"]["bad_polygon"] += bad
            if split is None:
                report["skipped"][name] += 1
                continue
            items = [{"transcription": l["text"],
                      "points": [[round(x * scale, 1), round(y * scale, 1)] for x, y in l["points"]]} for l in lines]
            labels[split].append(f"{name}\t{json.dumps(items, ensure_ascii=False)}")
            report["images"][split] += 1
            report["words"][split] += len(words)
            report["lines"][split] += len(lines)
            words_per_line.update(min(l["words"], 6) for l in lines if l["text"] != IGNORE)
            if split == "train":
                kept.append((name, scale, words, lines))
    report["skipped"] = +report["skipped"]  # drop zero counts
    for split, rows in labels.items():
        (args.out / f"det_{split}.txt").write_text("".join(r + "\n" for r in rows), encoding="utf-8")
    report["words_per_line (6 = 6 or more)"] = dict(sorted(words_per_line.items()))
    for k in ("images", "words", "lines", "skipped"):
        report[k] = dict(report[k])
    if args.preview and kept:
        prev = args.out / "preview"
        prev.mkdir(parents=True, exist_ok=True)
        for name, scale, words, lines in random.Random(args.seed).sample(kept, min(args.preview, len(kept))):
            img = cv2.imread(str(args.out / name))
            for wd in words:
                cv2.polylines(img, [np.round(np.asarray(wd["points"]) * scale).astype(np.int32)], True, (0, 0, 255), 1)
            for l in lines:
                cv2.polylines(img, [np.round(np.asarray(l["points"]) * scale).astype(np.int32)], True, (0, 200, 0), 2)
            cv2.imwrite(str(prev / Path(name).name), img, [cv2.IMWRITE_JPEG_QUALITY, 80])
    (args.out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False))
    return 0 if labels["train"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
