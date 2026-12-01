#!/usr/bin/env python3
"""Make synthetic Hindi text-line images: image + .txt pairs, ready for the baseline script.

Text comes from Hindi Wikipedia (Hugging Face "wikimedia/wikipedia", config
"20231101.hi", CC BY-SA 3.0, not gated) or from your own UTF-8 text file.
Fonts are Noto Sans / Serif Devanagari (SIL Open Font License), downloaded once
into fonts/.

Rendering needs Pillow with Raqm (complex text layout). Without it, conjuncts
break and the i-matra lands on the wrong side, so the labels would be wrong;
the script stops instead of writing bad data.

Examples:
    python scripts/make_synthetic_lines.py --source wikipedia --n 300 --out data/synth_hindi_lines
    python scripts/make_synthetic_lines.py --source file --text-file hindi.txt --n 300 --out data/my_lines
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import sys
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Iterable, Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indian_mirage.charset import build_charset  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402

NOTO = "https://raw.githubusercontent.com/notofonts/notofonts.github.io/main/fonts"
FONT_URLS = {
    "NotoSansDevanagari-Regular.ttf": f"{NOTO}/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Regular.ttf",
    "NotoSansDevanagari-Bold.ttf": f"{NOTO}/NotoSansDevanagari/hinted/ttf/NotoSansDevanagari-Bold.ttf",
    "NotoSerifDevanagari-Regular.ttf": f"{NOTO}/NotoSerifDevanagari/hinted/ttf/NotoSerifDevanagari-Regular.ttf",
}

WIKI_DATASET, WIKI_CONFIG = "wikimedia/wikipedia", "20231101.hi"
# Split after sentence-ending marks but keep them (the model must learn the danda too)
SENTENCE_SPLIT = re.compile(r"(?<=[।॥!?])\s+|\n+")
ASCII_LETTERS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ")


# ---------- setup ----------
def check_raqm() -> None:
    from PIL import features
    if not features.check("raqm"):
        sys.exit("Pillow has no Raqm support, so Devanagari would render wrongly.\n"
                 "Fix on Kaggle/Colab/Ubuntu:  apt-get -qq install -y libfribidi0 libraqm0  then run again.")


def ensure_fonts(font_dir: Path) -> list[Path]:
    font_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for name, url in FONT_URLS.items():
        path = font_dir / name
        if not path.exists():
            print(f"Downloading {name}")
            urllib.request.urlretrieve(url, path)
        paths.append(path)
    return paths


# ---------- text ----------
def iter_wikipedia_texts(seed: int = 0, buffer_size: int = 5000) -> Iterator[str]:
    """Stream Hindi Wikipedia articles in shuffled order.

    Without shuffling, the stream starts with the same few articles every time, so
    the lines are repetitive (a run of puja mantras, for example).
    """
    from datasets import load_dataset
    ds = load_dataset(WIKI_DATASET, WIKI_CONFIG, split="train", streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=buffer_size):
        yield row["text"]


def iter_file_texts(path: Path) -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        yield from f


def allowed_chars() -> set[str]:
    """Charset minus English letters: the Devanagari fonts have no Latin glyphs."""
    return set(build_charset()[1:]) - ASCII_LETTERS


def is_clean(line: str, allowed: set[str], min_devanagari: float = 0.6) -> bool:
    """Every char is in the charset, and most of the line is Devanagari."""
    if not line or any(ch not in allowed for ch in line):
        return False
    letters = [ch for ch in line if not ch.isspace()]
    deva = sum(0x0900 <= ord(ch) <= 0x097F for ch in letters)
    return bool(letters) and deva / len(letters) >= min_devanagari


def split_into_lines(text: str, rng: random.Random, min_chars: int, max_chars: int) -> Iterator[str]:
    """Cut text into sentence pieces, then into word chunks of min..max characters."""
    for sentence in SENTENCE_SPLIT.split(text):
        words = normalize(sentence).split()
        chunk: list[str] = []
        target = rng.randint(min_chars, max_chars)
        for word in words:
            candidate = " ".join(chunk + [word])
            if chunk and len(candidate) > target:
                line = " ".join(chunk)
                if len(line) >= min_chars:
                    yield line
                chunk, target = [word], rng.randint(min_chars, max_chars)
            else:
                chunk.append(word)
        line = " ".join(chunk)
        if min_chars <= len(line) <= max_chars:
            yield line


def collect_lines(texts: Iterable[str], n: int, rng: random.Random,
                  min_chars: int = 12, max_chars: int = 48, max_per_text: int = 3) -> list[str]:
    """Clean, unique lines, at most ``max_per_text`` from each article for variety."""
    allowed, seen, lines = allowed_chars(), set(), []
    for text in texts:
        taken = 0
        for line in split_into_lines(text, rng, min_chars, max_chars):
            if taken >= max_per_text:
                break
            if line not in seen and is_clean(line, allowed):
                seen.add(line)
                lines.append(line)
                taken += 1
                if len(lines) >= n:
                    return lines
    return lines


# ---------- rendering ----------
def render_line(text: str, font_path: Path, rng: random.Random, augment: bool = True):
    """Draw one line of text on a light background, with mild phone-photo style noise."""
    from PIL import Image, ImageDraw, ImageFilter, ImageFont

    size = rng.randint(28, 48)
    font = ImageFont.truetype(str(font_path), size, layout_engine=ImageFont.Layout.RAQM)
    left, top, right, bottom = ImageDraw.Draw(Image.new("L", (1, 1))).textbbox((0, 0), text, font=font)
    pad_x, pad_y = rng.randint(6, 24), rng.randint(4, 14)
    width, height = right - left + 2 * pad_x, bottom - top + 2 * pad_y

    bg = rng.randint(200, 255)
    tint = [max(0, min(255, bg + rng.randint(-15, 15))) for _ in range(3)]
    ink = rng.randint(0, 70)
    img = Image.new("RGB", (width, height), tuple(tint))
    ImageDraw.Draw(img).text((pad_x - left, pad_y - top), text, font=font, fill=(ink, ink, ink))

    if augment:
        if rng.random() < 0.5:
            img = img.rotate(rng.uniform(-1.5, 1.5), resample=Image.BICUBIC, expand=True, fillcolor=tuple(tint))
        if rng.random() < 0.3:
            img = img.filter(ImageFilter.GaussianBlur(rng.uniform(0.3, 1.0)))
        if rng.random() < 0.2:
            w, h = img.size
            scale = rng.uniform(0.5, 0.8)
            img = img.resize((max(1, int(w * scale)), max(1, int(h * scale)))).resize((w, h))
        if rng.random() < 0.4:
            buf = io.BytesIO()
            img.save(buf, format="JPEG", quality=rng.randint(40, 90))
            img = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
    return img


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", choices=["wikipedia", "file"], default="wikipedia")
    ap.add_argument("--text-file", type=Path, help="UTF-8 Hindi text, used with --source file")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--out", type=Path, default=Path("data/synth_hindi_lines"))
    ap.add_argument("--fonts-dir", type=Path, default=Path("fonts"))
    ap.add_argument("--min-chars", type=int, default=12)
    ap.add_argument("--max-chars", type=int, default=48)
    ap.add_argument("--max-per-article", type=int, default=3, help="lines taken from one article/text line")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    check_raqm()
    rng = random.Random(args.seed)
    fonts = ensure_fonts(args.fonts_dir)

    if args.source == "file":
        if not args.text_file:
            ap.error("--source file needs --text-file")
        texts, source = iter_file_texts(args.text_file), str(args.text_file)
    else:
        texts, source = iter_wikipedia_texts(args.seed), f"{WIKI_DATASET} ({WIKI_CONFIG}), CC BY-SA 3.0"

    lines = collect_lines(texts, args.n, rng, args.min_chars, args.max_chars, args.max_per_article)
    if not lines:
        print("No clean lines found in the text source.", file=sys.stderr)
        return 1

    args.out.mkdir(parents=True, exist_ok=True)
    font_counts: Counter = Counter()
    for i, line in enumerate(lines):
        font = rng.choice(fonts)
        font_counts[font.name] += 1
        render_line(line, font, rng, augment=not args.no_augment).save(args.out / f"synth_{i:05d}.png")
        (args.out / f"synth_{i:05d}.txt").write_text(line, encoding="utf-8")

    report = {
        "lines": len(lines),
        "source": source,
        "mean_chars": round(sum(map(len, lines)) / len(lines), 1),
        "fonts": dict(font_counts),
        "max_per_article": args.max_per_article,
        "augment": not args.no_augment,
        "seed": args.seed,
    }
    (args.out / "synth_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"Saved {len(lines)} image + .txt pairs to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
