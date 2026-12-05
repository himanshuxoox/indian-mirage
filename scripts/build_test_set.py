"""Build the real-photo test set from source photos + a labels file.

Each line of the labels file (JSON Lines) describes one test photo:

    {"name": "shop_001", "source": "hindi_text_sample_100/Datacluster Hindi Text Data (1).jpg",
     "rotate": 0, "crop": null, "text": "line 1\\nline 2", "note": "anything to double-check"}

    name    output file stem -> <out>/<name>.jpg and <out>/<name>.txt
    source  path of the original photo, relative to --src-root
    rotate  degrees counter-clockwise to make the text upright (0, 90, 180, 270)
    crop    optional [x0, y0, x1, y1] as fractions of the upright image, used to cut away
            number plates, faces or watermarks that are not part of the test
    text    the ground truth, one physical line per line, reading order top-to-bottom,
            left-to-right
    note    free text for the person checking the label
    checked optional date when a person checked the label against the photo

For every photo the script:
  * applies the EXIF orientation, then ``rotate`` and ``crop``
  * shrinks it so the long side is at most --max-side pixels
  * saves it as JPEG **without EXIF** (DataCluster photos can carry GPS coordinates)
  * writes the label as <name>.txt (Unicode NFC), unless that .txt already exists
    (so your hand corrections are never overwritten; use --force to rebuild them)
  * adds a row to manifest.csv (name, source, rotate, crop, size, checked, note), saved as
    UTF-8 with a BOM so Excel shows the Hindi text instead of garbled characters

The originals are only read, never changed.

Usage:
    python scripts/build_test_set.py --src-root "C:/Users/me/Downloads/hindi_text_sample_100" \\
        --labels data/test_photos/labels_draft.jsonl --out data/test_photos
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import unicodedata
from pathlib import Path
from typing import Optional

from PIL import Image, ImageOps

ALLOWED_ROTATIONS = {0, 90, 180, 270}


def load_entries(labels_path: Path) -> list[dict]:
    entries, names = [], set()
    for n, line in enumerate(labels_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        entry = json.loads(line)
        for key in ("name", "source", "text"):
            if not entry.get(key):
                raise ValueError(f"{labels_path}:{n}: missing '{key}'")
        if entry["name"] in names:
            raise ValueError(f"{labels_path}:{n}: duplicate name {entry['name']}")
        rotate = int(entry.get("rotate", 0)) % 360
        if rotate not in ALLOWED_ROTATIONS:
            raise ValueError(f"{labels_path}:{n}: rotate must be 0/90/180/270, got {entry['rotate']}")
        entry["rotate"] = rotate
        crop = entry.get("crop")
        if crop is not None:
            x0, y0, x1, y1 = crop
            if not (0 <= x0 < x1 <= 1 and 0 <= y0 < y1 <= 1):
                raise ValueError(f"{labels_path}:{n}: bad crop {crop}")
        names.add(entry["name"])
        entries.append(entry)
    return entries


def prepare_image(src: Path, rotate: int = 0, crop: Optional[list] = None, max_side: int = 2560) -> Image.Image:
    with Image.open(src) as im:
        im = ImageOps.exif_transpose(im).convert("RGB")
    if rotate:
        im = im.rotate(rotate, expand=True)
    if crop:
        w, h = im.size
        x0, y0, x1, y1 = crop
        im = im.crop((round(x0 * w), round(y0 * h), round(x1 * w), round(y1 * h)))
    if max(im.size) > max_side:
        im.thumbnail((max_side, max_side), Image.LANCZOS)
    return im


def clean_label(text: str) -> str:
    lines = [" ".join(line.split()) for line in unicodedata.normalize("NFC", text).splitlines()]
    return "\n".join(line for line in lines if line) + "\n"


def build(entries: list[dict], src_root: Path, out_dir: Path, max_side: int = 2560,
          force: bool = False, quality: int = 92) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    manifest, kept_labels, missing = [], 0, []
    for entry in entries:
        src = src_root / entry["source"]
        if not src.exists():
            missing.append(entry["source"])
            continue
        im = prepare_image(src, entry["rotate"], entry.get("crop"), max_side)
        im.save(out_dir / f"{entry['name']}.jpg", "JPEG", quality=quality, optimize=True)  # no exif= -> no EXIF
        txt = out_dir / f"{entry['name']}.txt"
        if txt.exists() and not force:
            kept_labels += 1
        else:
            txt.write_text(clean_label(entry["text"]), encoding="utf-8")
        manifest.append({
            "name": entry["name"], "source": entry["source"], "rotate": entry["rotate"],
            "crop": json.dumps(entry.get("crop")) if entry.get("crop") else "",
            "width": im.width, "height": im.height, "checked": entry.get("checked", ""),
            "note": entry.get("note", ""),
        })
    # utf-8-sig = UTF-8 with a BOM: without it Excel reads the file as ANSI and Hindi turns into "à¤..."
    with open(out_dir / "manifest.csv", "w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=["name", "source", "rotate", "crop", "width", "height", "checked", "note"])
        writer.writeheader()
        writer.writerows(manifest)
    return {"written": len(manifest), "labels_kept": kept_labels, "missing_sources": missing}


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src-root", required=True, type=Path, help="folder the 'source' paths are relative to")
    ap.add_argument("--labels", required=True, type=Path, help="labels file (JSON Lines)")
    ap.add_argument("--out", type=Path, default=Path("data/test_photos"))
    ap.add_argument("--max-side", type=int, default=2560, help="long side in pixels after resizing")
    ap.add_argument("--force", action="store_true", help="overwrite existing .txt labels")
    args = ap.parse_args(argv)

    result = build(load_entries(args.labels), args.src_root, args.out, args.max_side, args.force)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    if result["labels_kept"]:
        print(f"Kept {result['labels_kept']} existing .txt labels (use --force to overwrite them).")
    if result["missing_sources"]:
        print(f"ERROR: {len(result['missing_sources'])} source photos not found.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
