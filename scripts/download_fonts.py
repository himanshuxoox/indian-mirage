#!/usr/bin/env python3
"""Download the data v2 fonts (OFL families from Google Fonts) into fonts/v2/.

The lists are data/fonts_v2.csv (128 files, 68 Devanagari families) and data/fonts_latin.csv
(43 files, 37 Latin-only families for English lines), all SIL Open Font License, fetched from
github.com/google/fonts. Files already present are skipped.

Example:
    python scripts/download_fonts.py            # about 70 MB
    python scripts/download_fonts.py --report   # also list which signboard characters each font lacks

A missing glyph is not an error: the generator only gives a font the lines it can draw.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indian_mirage.fonts import MANIFEST, MANIFESTS, font_file, read_font_info, read_manifest  # noqa: E402

# Characters our labels use that some display fonts lack; reported per font with --report
WATCH = "०१२३४५६७८९ळॅॲऑॉऍ़ँ॥।₹" + "0123456789AZaz"
BASIC = [chr(cp) for cp in range(0x0905, 0x093A)]  # vowels and consonants


def download(url: str, path: Path, retries: int = 3) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".part")
    for attempt in range(1, retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=60) as resp, open(tmp, "wb") as out:
                out.write(resp.read())
            tmp.replace(path)
            return
        except Exception:
            if attempt == retries:
                raise
            time.sleep(2 * attempt)


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--manifest", type=Path, action="append",
                    help="font list (repeatable; default: data/fonts_v2.csv and data/fonts_latin.csv)")
    ap.add_argument("--out", type=Path, default=Path("fonts/v2"))
    ap.add_argument("--report", action="store_true", help="print the watched characters each font lacks")
    args = ap.parse_args(argv)

    manifests = args.manifest or [m for m in MANIFESTS if m.exists()]
    rows = [dict(r, _devanagari=Path(m).resolve() == MANIFEST.resolve()) for m in manifests for r in read_manifest(m)]
    fetched = failed = 0
    lacking: dict[str, list[str]] = {}
    for row in rows:
        path = font_file(args.out, row)
        if not path.exists():
            try:
                download(row["url"], path)
                fetched += 1
            except Exception as exc:
                failed += 1
                print(f"  FAILED {row['file']}: {exc}", file=sys.stderr)
                continue
        codepoints, _ = read_font_info(path)
        if row["_devanagari"] and sum(ord(ch) in codepoints for ch in BASIC) < len(BASIC) * 0.85:
            print(f"  WARNING {row['file']}: covers few Devanagari letters", file=sys.stderr)
        miss = [ch for ch in WATCH if ord(ch) not in codepoints]
        if miss:
            lacking[row["file"]] = miss

    present = [r for r in rows if font_file(args.out, r).exists()]
    cats = Counter(r["category"] for r in {r["family"]: r for r in present}.values())
    print(f"{len(present)}/{len(rows)} font files in {args.out} ({fetched} downloaded now, {failed} failed), "
          f"{len({r['family'] for r in present})} families: {dict(cats)}")
    print(f"{len(lacking)} files lack at least one watched character (the generator works around it)")
    if args.report:
        for name, miss in sorted(lacking.items()):
            print(f"  {name}: {' '.join(miss)}")
    (args.out / "fonts_report.json").write_text(json.dumps({"files": len(present), "lacking": lacking},
                                                           ensure_ascii=False, indent=1), encoding="utf-8")
    return 0 if present else 1


if __name__ == "__main__":
    sys.exit(main())
