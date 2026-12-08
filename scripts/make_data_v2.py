#!/usr/bin/env python3
"""Synthetic data v2: signboard-style Devanagari + English text-line crops for recognizer training.

What is new compared with make_synthetic_lines.py (data v1):
  * 68 OFL Devanagari font families (sans, serif, display, handwriting) instead of 2 Noto fonts;
    a line only goes to a font that has every glyph it needs
  * text mix: Hindi, Marathi and English Wikipedia chunks (1 word to a full line; English in
    signboard casing, mostly CAPITALS) and signboard lines (shop names, owners, phone numbers, addresses, timings, prices, doctors,
    notices, road signs) in Hindi, Marathi and English, with Devanagari digits and मो०-style
    abbreviations
  * board colours, outlines, shadows, cut-off neighbouring lines, perspective, blur, low
    resolution, dusk lighting, shadow bands, noise and JPEG artefacts
  * every sample is reproducible: its settings go to render_log.jsonl and the picture
    depends only on (text, font, --seed, sample index)

Output (PaddleOCR's recognition format, also read by our own CRNN):
    OUT/images/0000000.jpg ...
    OUT/labels.txt          "images/0000000.jpg<TAB>text" per line (labels_val.txt with --val)
    OUT/render_log.jsonl    text, source, font and every augmentation per sample
    OUT/report.json         counts by source / font / length, character coverage, drops
    OUT/preview.jpg         the first crops in a grid, to look at before training

Examples:
    python scripts/download_fonts.py
    python scripts/make_data_v2.py --n 2000 --out data/synth_v2_sample
    python scripts/make_data_v2.py --n 300000 --out data/synth_v2 --val 3000 \
        --exclude-labels data/test_photos --restrict-dict ppocrv5_devanagari_dict.txt

--exclude-labels drops every line that equals a test label line or contains one of 12+ characters,
so the test photos stay unseen. --restrict-dict keeps only lines whose characters are all in a
PaddleOCR dictionary (needed for Track A: PaddleOCR silently drops unknown characters from labels).
--matra-swap-rate swaps one े/ै/ो/ौ in that share of Devanagari lines (boards write सैक्टर, डैस्क),
so the model reads what is painted instead of the dictionary spelling.
Wikipedia text: CC BY-SA 3.0 (wikimedia/wikipedia 20231101.hi / .mr / .en). Fonts: SIL OFL.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Iterator, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from indian_mirage.charset import build_charset  # noqa: E402
from indian_mirage.fonts import MANIFESTS, load_fonts, read_manifest  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402
from indian_mirage.textgen import (SignTextGenerator, collect_wiki_lines, english_case,  # noqa: E402
                                   swap_matra, to_ascii_digits, word_span)

# Track A round 1 used wiki_hi .33, wiki_mr .14, sign .43, english .10; its English came only from
# templates (~150 words), so round 2 added English Wikipedia (wiki_hi .31, wiki_mr .13, sign .42,
# english .06, wiki_en .08). Track B round 1 still read English worst (13.8% vs Track A's 10.9%),
# so English is now 20% of the lines, plus English sign lines.
DEFAULT_MIX = "wiki_hi=0.29,wiki_mr=0.12,sign=0.39,english=0.08,wiki_en=0.12"
FONT_CATEGORY_WEIGHTS = {"sans_serif": 0.38, "serif": 0.22, "display": 0.28, "handwriting": 0.12}
WIKI_CONFIGS = {"wiki_hi": "20231101.hi", "wiki_mr": "20231101.mr", "wiki_en": "20231101.en"}
WATCH_CHARS = "ळॅॲऑॉ़ँ०१२३४५६७८९₹।॥"


def parse_mix(text: str) -> dict[str, float]:
    mix = {}
    for part in text.split(","):
        key, _, value = part.partition("=")
        key = key.strip()
        if key not in ("wiki_hi", "wiki_mr", "wiki_en", "sign", "english"):
            raise ValueError(f"unknown source {key!r} in --mix")
        mix[key] = float(value)
    total = sum(mix.values())
    if total <= 0:
        raise ValueError("--mix weights must add up to more than 0")
    return {k: v / total for k, v in mix.items()}


def load_exclusions(folder: Optional[Path], min_contained: int = 12) -> tuple[set, list]:
    """(exact test lines, test lines long enough to drop any text containing them)."""
    if not folder:
        return set(), []
    lines = set()
    for path in Path(folder).rglob("*.txt"):
        for raw in path.read_text(encoding="utf-8").splitlines():
            line = normalize(raw)
            if line:
                lines.add(line)
    return lines, sorted(line for line in lines if len(line) >= min_contained)


def load_dict_chars(path: Optional[Path]) -> Optional[set]:
    if not path:
        return None
    chars = {line.rstrip("\n") for line in Path(path).read_text(encoding="utf-8").splitlines() if line.rstrip("\n")}
    return {ch for ch in chars if len(ch) == 1} | {" "}


class TextFilter:
    """Keeps lines that are in the charset, the right length, and not from the test set."""

    def __init__(self, allowed: set, min_chars: int, max_chars: int, exact: set, contained: list):
        self.allowed, self.min_chars, self.max_chars = allowed, min_chars, max_chars
        self.exact, self.contained = exact, contained
        self.drops: Counter = Counter()

    def __call__(self, text: str) -> Optional[str]:
        text = normalize(text)
        if not (self.min_chars <= len(text) <= self.max_chars):
            self.drops["length"] += 1
            return None
        if any(ch not in self.allowed for ch in text):
            self.drops["charset"] += 1
            return None
        if text in self.exact or any(line in text for line in self.contained):
            self.drops["test_label"] += 1
            return None
        return text


def iter_wikipedia(config: str, seed: int) -> Iterator[str]:
    # We only read text. Without these, `datasets` imports PyTorch when it is installed, and on
    # Kaggle after `pip install paddlepaddle-gpu` that import fails (Paddle replaces NCCL).
    for var in ("USE_TORCH", "USE_TF", "USE_JAX"):
        os.environ.setdefault(var, "0")
    from datasets import load_dataset
    ds = load_dataset("wikimedia/wikipedia", config, split="train", streaming=True)
    for row in ds.shuffle(seed=seed, buffer_size=5000):
        yield row["text"]


def iter_text_file(path: Path) -> Iterator[str]:
    with open(path, encoding="utf-8") as f:
        yield from f


def collect_texts(counts: dict[str, int], rng: random.Random, keep: TextFilter, seed: int,
                  text_files: dict[str, Optional[Path]], span_rate: float = 0.0,
                  matra_swap_rate: float = 0.0, ascii_digit_rate: float = 0.0) -> tuple[list[tuple[str, str]], dict]:
    """[(text, source)] in shuffled order, plus notes on where text came from.

    With ``span_rate`` > 0 that share of lines is cut to a 1-3 word span (see textgen.SPAN_WEIGHTS),
    so crop lengths look like the detector's boxes. ``matra_swap_rate``: share of Devanagari lines
    with one े/ै/ो/ौ swapped (textgen.swap_matra; lines without these signs stay as they are).
    ``ascii_digit_rate``: share of Hindi/Marathi Wikipedia lines whose Devanagari digits become
    ASCII digits (Wikipedia writes १९४७, boards mostly 1947).
    """
    items: list[tuple[str, str]] = []
    notes: dict = {"matra_swapped": 0, "ascii_digits": 0}

    def digits(text: str) -> str:
        if ascii_digit_rate and rng.random() < ascii_digit_rate:
            new = to_ascii_digits(text)
            notes["ascii_digits"] += new != text
            return new
        return text
    counts = dict(counts)

    def span(text: str) -> str:
        return word_span(text, rng) if span_rate and rng.random() < span_rate else text

    def swap(text: str) -> str:
        if matra_swap_rate and rng.random() < matra_swap_rate:
            new = swap_matra(text, rng)
            notes["matra_swapped"] += new != text
            return new
        return text

    for source in ("wiki_hi", "wiki_mr", "wiki_en"):
        n = counts.get(source, 0)
        if not n:
            continue
        path = text_files.get(source)
        english = source == "wiki_en"
        notes[source] = str(path) if path else f"wikimedia/wikipedia {WIKI_CONFIGS[source]} (CC BY-SA 3.0)"
        # collect_wiki_lines checks the charset; keep() adds the length/test-label checks
        try:
            texts = iter_text_file(path) if path else iter_wikipedia(WIKI_CONFIGS[source], seed)
            found = collect_wiki_lines(texts, n * 2, rng, keep.allowed, keep.min_chars, keep.max_chars,
                                       min_devanagari=0.0 if english else 0.6, min_latin=0.6 if english else 0.0)
        except Exception as e:  # noqa: BLE001
            if not english:
                raise
            # English is a small share: a download problem should not stop a training run
            print(f"WARNING: English Wikipedia failed ({type(e).__name__}: {e}); "
                  f"using English sign templates instead", file=sys.stderr)
            notes[source] = f"failed: {type(e).__name__}"
            found = []
        if english:
            lines = [t for t in (keep(english_case(span(t), rng)) for t in found) if t][:n]
        else:
            lines = [t for t in (keep(swap(digits(span(t)))) for t in found) if t][:n]
        if len(lines) < n:
            print(f"WARNING: only {len(lines)}/{n} {source} lines found", file=sys.stderr)
            if english:
                counts["english"] = counts.get("english", 0) + n - len(lines)
        items += [(t, source) for t in lines]

    gen = SignTextGenerator(rng)
    for source, maker in (("sign", gen.line), ("english", lambda: (gen.english() if rng.random() < 0.7
                                                                    else gen.mixed(), "english"))):
        n = counts.get(source, 0)
        got, tries = [], 0
        while len(got) < n and tries < n * 20:
            tries += 1
            text, kind = maker()
            text = keep(swap(span(text)) if source == "sign" else span(text))
            if text:
                got.append((text, f"{source}:{kind}" if source == "sign" else source))
        items += got
    rng.shuffle(items)
    return items, notes


# ---------- rendering in worker processes ----------
_W: dict = {}


def _manifest_rows(manifests) -> list[dict]:
    return [row for m in manifests if Path(m).exists() for row in read_manifest(Path(m))]


def _init_worker(font_dir: str, manifests: tuple, out_dir: str, seed: int, augment: bool) -> None:
    fonts = load_fonts(Path(font_dir), _manifest_rows(manifests))
    by_cat: dict[str, list] = {}
    for f in fonts:
        by_cat.setdefault(f.category, []).append(f)
    _W.update(fonts=fonts, by_cat=by_cat, out=Path(out_dir), seed=seed, augment=augment)


def pick_font(text: str, rng: random.Random, fonts: list, by_cat: dict):
    cats = [c for c in FONT_CATEGORY_WEIGHTS if by_cat.get(c)]
    cat = rng.choices(cats, weights=[FONT_CATEGORY_WEIGHTS[c] for c in cats])[0]
    candidates = [f for f in by_cat[cat] if f.supports(text)] or [f for f in fonts if f.supports(text)]
    return rng.choice(candidates) if candidates else None


def _render_job(job: tuple) -> Optional[dict]:
    from indian_mirage.render import render_sample

    index, text, source, neighbours = job
    rng = random.Random(f"{_W['seed']}:{index}")
    entry = pick_font(text, rng, _W["fonts"], _W["by_cat"])
    if entry is None:
        return {"index": index, "dropped": "no_font"}
    neighbours = [n for n in neighbours if entry.supports(n)]
    img, params = render_sample(text, entry, rng, neighbours, do_augment=_W["augment"])
    rel = f"images/{index:07d}.jpg"
    img.save(_W["out"] / rel, quality=95)
    return {"index": index, "image": rel, "text": text, "source": source, **params}


def write_report(out: Path, logs: list[dict], drops: Counter, notes: dict, args, seconds: float) -> dict:
    charset = build_charset()[1:]
    chars = Counter(ch for log in logs for ch in log["text"])
    lengths = sorted(len(log["text"]) for log in logs)

    def pct(p):
        return lengths[min(len(lengths) - 1, int(p * len(lengths)))] if lengths else 0

    aug_counts = Counter(k for log in logs for k in log["aug"])
    report = {
        "samples": len(logs),
        "seconds": round(seconds, 1),
        "seed": args.seed,
        "augment": not args.no_augment,
        "sources": dict(Counter(log["source"].split(":")[0] for log in logs)),
        "sign_kinds": dict(Counter(log["source"].split(":", 1)[1] for log in logs if ":" in log["source"])),
        "text_from": notes,
        "font_categories": dict(Counter(log["category"] for log in logs)),
        "font_families": len({log["font"] for log in logs}),
        "length": {"mean": round(sum(lengths) / len(lengths), 1) if lengths else 0,
                   "p10": pct(0.1), "p50": pct(0.5), "p90": pct(0.9), "max": lengths[-1] if lengths else 0},
        "charset_classes_seen": sum(1 for ch in charset if chars[ch]),
        "charset_classes_seen_50x": sum(1 for ch in charset if chars[ch] >= 50),
        "watched_chars": {ch: chars[ch] for ch in WATCH_CHARS},
        "augment_rates": {k: round(v / len(logs), 3) for k, v in sorted(aug_counts.items())} if logs else {},
        "dropped": dict(drops),
        "settings": {k: str(v) for k, v in vars(args).items()},
    }
    (out / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n", type=int, default=2000, help="number of samples")
    ap.add_argument("--out", type=Path, default=Path("data/synth_v2"))
    ap.add_argument("--fonts-dir", type=Path, default=Path("fonts/v2"))
    ap.add_argument("--manifest", type=Path, action="append",
                    help="font list (repeatable; default: data/fonts_v2.csv and data/fonts_latin.csv)")
    ap.add_argument("--mix", default=DEFAULT_MIX, help=f"source weights (default {DEFAULT_MIX})")
    ap.add_argument("--hi-text", type=Path, help="Hindi text file instead of streaming Hindi Wikipedia")
    ap.add_argument("--mr-text", type=Path, help="Marathi text file instead of streaming Marathi Wikipedia")
    ap.add_argument("--en-text", type=Path, help="English text file instead of streaming English Wikipedia")
    ap.add_argument("--ascii-digit-rate", type=float, default=0.85,
                    help="share of Hindi/Marathi Wikipedia lines whose Devanagari digits become ASCII (0 = off)")
    ap.add_argument("--matra-swap-rate", type=float, default=0.2,
                    help="share of Devanagari lines with one े/ै/ो/ौ swapped, like board spellings (0 = off)")
    ap.add_argument("--min-chars", type=int, default=1)
    ap.add_argument("--max-chars", type=int, default=40, help="25 for PaddleOCR fine-tuning (its max_text_length)")
    ap.add_argument("--span-rate", type=float, default=0.75,
                    help="share of lines cut to a 1-3 word span, like detector boxes (0 = whole lines)")
    ap.add_argument("--exclude-labels", type=Path, help="folder of test labels (.txt) to keep out of training")
    ap.add_argument("--restrict-dict", type=Path, help="keep only lines whose characters are in this dictionary")
    ap.add_argument("--val", type=int, default=0, help="last N samples go to labels_val.txt")
    ap.add_argument("--no-augment", action="store_true")
    ap.add_argument("--preview", type=int, default=80, help="crops in preview.jpg (0 = none)")
    ap.add_argument("--workers", type=int, default=0, help="processes (0 = all CPUs)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from PIL import Image, features
    if not features.check("raqm"):
        print("Pillow has no Raqm support: Devanagari would render wrongly. On Kaggle/Ubuntu run\n"
              "  apt-get -qq install -y libfribidi0 libraqm0", file=sys.stderr)
        return 2
    manifests = tuple(str(m) for m in (args.manifest or MANIFESTS))
    present = load_fonts(args.fonts_dir, _manifest_rows(manifests))
    if not present:
        print(f"No fonts in {args.fonts_dir}. Run scripts/download_fonts.py first.", file=sys.stderr)
        return 2
    print(f"{len(present)} font files, {len({f.family for f in present})} families")

    start = time.perf_counter()
    rng = random.Random(args.seed)
    allowed = set(build_charset()[1:])
    dict_chars = load_dict_chars(args.restrict_dict)
    if dict_chars is not None:
        allowed &= dict_chars
    exact, contained = load_exclusions(args.exclude_labels)
    keep = TextFilter(allowed, args.min_chars, args.max_chars, exact, contained)
    mix = parse_mix(args.mix)
    counts = {k: round(args.n * w) for k, w in mix.items()}
    counts[max(counts, key=counts.get)] += args.n - sum(counts.values())
    items, notes = collect_texts(counts, rng, keep, args.seed,
                                 {"wiki_hi": args.hi_text, "wiki_mr": args.mr_text, "wiki_en": args.en_text},
                                 args.span_rate, args.matra_swap_rate, args.ascii_digit_rate)
    print(f"{len(items)} lines of text ({dict(Counter(s.split(':')[0] for _, s in items))}), "
          f"{sum(keep.drops.values())} dropped by the filter: {dict(keep.drops)}")

    (args.out / "images").mkdir(parents=True, exist_ok=True)
    pool_texts = [t for t, _ in items]
    jobs = [(i, text, source, [rng.choice(pool_texts) for _ in range(3)]) for i, (text, source) in enumerate(items)]
    init = (str(args.fonts_dir), manifests, str(args.out), args.seed, not args.no_augment)
    workers = args.workers or os.cpu_count() or 1
    logs, drops = [], Counter(keep.drops)
    if workers == 1:
        _init_worker(*init)
        results = map(_render_job, jobs)
        logs, drops = _collect(results, len(jobs), drops)
    else:
        import multiprocessing as mp
        with mp.get_context("spawn" if sys.platform == "win32" else "fork").Pool(
                workers, initializer=_init_worker, initargs=init) as pool:
            logs, drops = _collect(pool.imap(_render_job, jobs, chunksize=32), len(jobs), drops)

    n_val = min(args.val, len(logs))
    splits = {"labels.txt": logs[:len(logs) - n_val], "labels_val.txt": logs[len(logs) - n_val:]}
    for name, part in splits.items():
        if part or name == "labels.txt":
            (args.out / name).write_text("".join(f"{log['image']}\t{log['text']}\n" for log in part),
                                         encoding="utf-8")
    with open(args.out / "render_log.jsonl", "w", encoding="utf-8") as f:
        for log in logs:
            f.write(json.dumps(log, ensure_ascii=False) + "\n")
    if args.preview and logs:
        from indian_mirage.render import contact_sheet
        sheet = contact_sheet([Image.open(args.out / log["image"]) for log in logs[:args.preview]])
        sheet.save(args.out / "preview.jpg", quality=90)

    report = write_report(args.out, logs, drops, notes, args, time.perf_counter() - start)
    print(json.dumps({k: report[k] for k in ("samples", "seconds", "sources", "font_categories", "font_families",
                                             "length", "charset_classes_seen", "watched_chars", "dropped")},
                     ensure_ascii=False))
    print(f"Saved {len(logs)} crops to {args.out}")
    return 0 if logs else 1


def _collect(results, total: int, drops: Counter) -> tuple[list[dict], Counter]:
    logs = []
    for k, res in enumerate(results, 1):
        if res.get("dropped"):
            drops[res["dropped"]] += 1
        else:
            logs.append(res)
        if k % 5000 == 0 or k == total:
            print(f"  {k}/{total} rendered", flush=True)
    return logs, drops


if __name__ == "__main__":
    sys.exit(main())
