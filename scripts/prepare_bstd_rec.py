#!/usr/bin/env python3
"""Phase 4: BSTD cropped training words -> a label file PaddleOCR can train Track A on.

BSTD (Bharat Scene Text Dataset, IIT Jodhpur, github.com/Bhashini-IITJ/BharatSceneTextDataset):
photos from Wikimedia Commons under CC BY-SA 4.0. Anything trained on it credits BSTD and
Wikimedia Commons (README, model card). Only the train split is used for training; the test
split stays for evaluation (scripts/eval_words.py).

    python scripts/prepare_bstd_rec.py --data /tmp/bstd/Recognition --out data/synth_v2 \\
        --dict PaddleOCR/ppocr/utils/dict/ppocrv5_devanagari_dict.txt \\
        --languages hindi,english,marathi --repeat hindi=3,marathi=3

Writes <out>/<name> (default labels_bstd.txt) with lines "<link>/<split>/<language>/<file>\\t<text>",
where <link> (default "bstd") is a symlink in <out> to the Recognition folder, because PaddleOCR
reads every image as data_dir + path. Texts go through indian_mirage.text.normalize, like data v2
and the test labels. A word is dropped when it is empty, longer than --max-chars (the Track A
config skips longer labels), has a character the recognizer's dictionary lacks (PaddleOCR would
silently remove that character and train on a wrong label), or its image is missing or unreadable.
--repeat lang=N writes that language's lines N times (oversampling real words next to 150k
synthetic crops). Counts go to <name>.report.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from pathlib import Path
from typing import Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from eval_words import find_recognition_root, load_words  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402


def load_dict(path: Path, use_space_char: bool = True) -> set[str]:
    """Characters of a PaddleOCR dictionary file (one per line), plus space when the config uses it."""
    chars = {line for line in Path(path).read_text(encoding="utf-8").split("\n") if line}
    if use_space_char:
        chars.add(" ")
    return chars


def parse_repeat(text: str) -> dict[str, int]:
    out = {}
    for part in filter(None, (p.strip() for p in text.split(","))):
        lang, _, n = part.partition("=")
        out[lang.strip()] = int(n)
    return out


def check_word(text: str, allowed: set[str], max_chars: int) -> Optional[str]:
    """None if the word can be trained on, else the reason it is dropped."""
    if not text:
        return "empty"
    if len(text) > max_chars:
        return "too_long"
    if any(c not in allowed for c in text):
        return "char_not_in_dict"
    return None


def readable(path: Path) -> bool:
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_COLOR)
    return img is not None and img.shape[0] >= 4 and img.shape[1] >= 4


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="unzipped BSTD Recognition folder (or a folder above it)")
    ap.add_argument("--split", default="train")
    ap.add_argument("--languages", default="hindi,english,marathi")
    ap.add_argument("--repeat", default="", help="e.g. hindi=3,marathi=3 (others once)")
    ap.add_argument("--dict", type=Path, required=True, help="the recognizer's character dictionary")
    ap.add_argument("--no-space-char", action="store_true", help="the config has use_space_char: false")
    ap.add_argument("--max-chars", type=int, default=25)
    ap.add_argument("--out", type=Path, required=True, help="the training data folder (PaddleOCR data_dir)")
    ap.add_argument("--name", default="labels_bstd.txt")
    ap.add_argument("--link-name", default="bstd")
    ap.add_argument("--no-image-check", action="store_true", help="skip opening every image")
    args = ap.parse_args(argv)

    if args.split == "test":
        ap.error("the test split is for evaluation only")
    root = find_recognition_root(args.data, args.split).resolve()
    allowed = load_dict(args.dict, not args.no_space_char)
    repeat = parse_repeat(args.repeat)
    args.out.mkdir(parents=True, exist_ok=True)
    link = args.out / args.link_name
    if link.is_symlink() or link.exists():
        if Path(os.path.realpath(link)) != root:
            ap.error(f"{link} already points to {os.path.realpath(link)}")
    else:
        link.symlink_to(root, target_is_directory=True)

    report = {"source": "BSTD recognition " + args.split, "licence": "CC BY-SA 4.0 (Wikimedia Commons photos)",
              "languages": {}, "repeat": repeat, "max_chars": args.max_chars}
    lines = []
    dropped_chars = Counter()
    for lang in filter(None, (l.strip() for l in args.languages.split(","))):
        words = load_words(root, args.split, lang)
        kept, why = [], Counter()
        for path, text in words:
            text = normalize(text)
            reason = check_word(text, allowed, args.max_chars)
            if reason is None and not path.exists():
                reason = "missing_image"
            if reason is None and not args.no_image_check and not readable(path):
                reason = "unreadable_image"
            if reason:
                why[reason] += 1
                if reason == "char_not_in_dict":
                    dropped_chars.update(c for c in text if c not in allowed)
                continue
            rel = path.resolve().relative_to(root).as_posix()
            kept.append(f"{args.link_name}/{rel}\t{text}")
        n = repeat.get(lang, 1)
        lines += kept * n
        report["languages"][lang] = {"words": len(words), "kept": len(kept), "dropped": dict(why),
                                     "repeat": n, "lines": len(kept) * n}
        print(f"{lang}: {len(words)} words, kept {len(kept)}, dropped {dict(why)}, x{n} -> {len(kept) * n} lines")
    report["lines"] = len(lines)
    report["chars_not_in_dict"] = dict(dropped_chars.most_common(30))
    (args.out / args.name).write_text("".join(line + "\n" for line in lines), encoding="utf-8")
    (args.out / (args.name + ".report.json")).write_text(json.dumps(report, ensure_ascii=False, indent=1),
                                                         encoding="utf-8")
    print(f"{len(lines)} lines -> {args.out / args.name}")
    if dropped_chars:
        print("characters not in the dictionary:", dict(dropped_chars.most_common(15)))
    return 0 if lines else 1


if __name__ == "__main__":
    raise SystemExit(main())
