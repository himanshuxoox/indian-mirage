#!/usr/bin/env python3
"""Create an empty .txt next to every image that has no label yet.

Then open each .txt and type exactly what the photo says (see
data/test_photos/README.md for the labelling rules).

Example:
    python scripts/init_labels.py data/test_photos
"""

from __future__ import annotations

import sys
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def init_labels(folder: Path) -> tuple[int, int]:
    created = existing = 0
    for img in sorted(folder.iterdir()):
        if img.suffix.lower() not in IMAGE_EXTS:
            continue
        txt = img.with_suffix(".txt")
        if txt.exists():
            existing += 1
        else:
            txt.write_text("", encoding="utf-8")
            created += 1
    return created, existing


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 1
    folder = Path(sys.argv[1])
    created, existing = init_labels(folder)
    empty = [p.name for p in sorted(folder.glob("*.txt")) if not p.read_text(encoding="utf-8").strip()]
    print(f"Created {created} new label files, {existing} already existed.")
    print(f"{len(empty)} label files are still empty.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
