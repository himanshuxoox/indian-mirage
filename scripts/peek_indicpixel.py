#!/usr/bin/env python3
"""Download one IndicPixel shard and look inside it (Phase 0 data check).

IndicPixel (Hugging Face: Faizaniqbal/BhartiOCR, formerly Faizaniqbal/IndicOCR;
gated, licence shown as "other" on the dataset card) is stored as
WebDataset .tar shards. Each sample = a .webp image + a .json with the label
in its "text" field. This script:

  1. lists the shards for one language,
  2. downloads one shard (5,000 samples),
  3. saves N samples as image + .txt pairs, the same layout
     baseline_paddleocr.py reads, so you get a synthetic baseline for free,
  4. prints the JSON keys, tier/script counts and charset coverage.

Example:
    python scripts/peek_indicpixel.py --language hindi --n 300 --tier Line \
        --out data/indicpixel_hindi_lines
"""

from __future__ import annotations

import argparse
import io
import json
import sys
import tarfile
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from indian_mirage.charset import build_charset, coverage  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402

REPO_ID = "Faizaniqbal/BhartiOCR"  # renamed from Faizaniqbal/IndicOCR


def list_shards(language: str) -> list[str]:
    from huggingface_hub import list_repo_files
    files = list_repo_files(REPO_ID, repo_type="dataset")
    prefix = f"data/{language}/"
    return sorted(f for f in files if f.startswith(prefix) and f.endswith(".tar"))


def download_shard(filename: str) -> Path:
    from huggingface_hub import hf_hub_download
    return Path(hf_hub_download(REPO_ID, filename, repo_type="dataset"))


def iter_samples(tar_path: Path) -> Iterator[tuple[str, bytes, dict]]:
    """Yield (key, image_bytes, metadata) from a WebDataset shard.

    WebDataset groups files by key = path up to the first dot of the file name,
    e.g. "hin_000123.webp" + "hin_000123.json" -> key "hin_000123".
    """
    current_key, parts = None, {}
    with tarfile.open(tar_path, "r|*") as tar:  # streaming read
        for member in tar:
            if not member.isfile():
                continue
            directory, _, name = member.name.rpartition("/")
            stem, _, ext = name.partition(".")
            key = f"{directory}/{stem}" if directory else stem
            if key != current_key:
                if current_key is not None and "json" in parts and "webp" in parts:
                    yield current_key, parts["webp"], json.loads(parts["json"])
                current_key, parts = key, {}
            parts[ext.lower()] = tar.extractfile(member).read()
        if current_key is not None and "json" in parts and "webp" in parts:
            yield current_key, parts["webp"], json.loads(parts["json"])


def find_tier_key(meta: dict) -> Optional[str]:
    """The metadata key that holds the granularity (page / paragraph / line / word)."""
    for key in meta:
        if any(word in key.lower() for word in ("tier", "granularity", "level")):
            return key
    return None


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--language", default="hindi", help="config name, e.g. hindi, marathi, nepali")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--tar", type=Path, help="use a local shard instead of downloading")
    ap.add_argument("--n", type=int, default=200, help="samples to save")
    ap.add_argument("--tier", default="", help="keep only samples whose tier contains this text, e.g. Line")
    ap.add_argument("--out", type=Path, default=Path("data/indicpixel_peek"))
    args = ap.parse_args(argv)

    if args.tar:
        tar_path = args.tar
    else:
        try:
            shards = list_shards(args.language)
        except Exception as exc:
            print(f"Could not list shards ({type(exc).__name__}: {exc}).\n"
                  "If the dataset is gated, accept its terms on Hugging Face and set HF_TOKEN.",
                  file=sys.stderr)
            return 1
        if not shards:
            print(f"No shards found under data/{args.language}/", file=sys.stderr)
            return 1
        print(f"{len(shards)} shards for {args.language}; first: {shards[0]}")
        try:
            tar_path = download_shard(shards[args.shard_index])
        except Exception as exc:
            print(f"Download failed ({type(exc).__name__}). The dataset is gated: request access on\n"
                  f"https://huggingface.co/datasets/{REPO_ID}, wait for approval, and set HF_TOKEN.",
                  file=sys.stderr)
            return 1
        print(f"Downloaded {tar_path} ({tar_path.stat().st_size / 1e6:.1f} MB)")

    from PIL import Image

    args.out.mkdir(parents=True, exist_ok=True)
    keys_seen: Counter = Counter()
    tiers: Counter = Counter()
    scripts: Counter = Counter()
    texts, saved, scanned = [], 0, 0
    tier_key = None

    for key, img_bytes, meta in iter_samples(tar_path):
        scanned += 1
        keys_seen.update(meta.keys())
        tier_key = tier_key or find_tier_key(meta)
        tier = str(meta.get(tier_key, "")) if tier_key else ""
        tiers[tier or "unknown"] += 1
        scripts[str(meta.get("script", "unknown"))] += 1
        text = normalize(meta.get("text", ""))
        if not text or (args.tier and args.tier.lower() not in tier.lower()):
            continue
        if saved < args.n:
            name = f"{args.language}_{saved:05d}"
            Image.open(io.BytesIO(img_bytes)).convert("RGB").save(args.out / f"{name}.png")
            (args.out / f"{name}.txt").write_text(text, encoding="utf-8")
            texts.append(text)
            saved += 1

    report = {
        "shard": str(tar_path),
        "samples_scanned": scanned,
        "samples_saved": saved,
        "json_keys": dict(keys_seen),
        "tier_key": tier_key,
        "tiers": dict(tiers),
        "scripts": dict(scripts),
        "mean_text_chars": round(sum(map(len, texts)) / len(texts), 1) if texts else 0,
        "charset_coverage": coverage(texts, build_charset()),
    }
    (args.out / "peek_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if args.tier and tier_key is None:
        print("Warning: no tier field found in the metadata, so --tier filtered everything.", file=sys.stderr)
    print(f"\nSaved {saved} image + .txt pairs to {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
