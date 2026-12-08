#!/usr/bin/env python3
"""Phase 1: score a recognizer on cropped word images (BSTD Hindi test words).

BSTD (Bharat Scene Text Dataset, IIT Jodhpur) has 4,846 cropped Hindi test words from
Wikimedia Commons photos (CC BY-SA 4.0). This is the second Phase 1 benchmark: unlike our
110 photos, nothing in Track A was tuned on it.

    python scripts/eval_words.py --data /path/to/Recognition --split test --language hindi \
        --recognizer paddle --out-dir outputs/bstd/official
    python scripts/eval_words.py ... --rec-model-dir outputs/track_a/inference/epoch_4 --out-dir outputs/bstd/track_a
    python scripts/eval_words.py ... --recognizer crnn --crnn-model outputs/track_b/model_epoch_20.pt --out-dir outputs/bstd/track_b

--data is the unzipped Recognition folder (with test_recognition_data.json and test/hindi/).
Crops are fed as they are (no rotation) and read one at a time by default (--batch-size 1):
PaddleOCR pads a batch to its widest crop, which changes a few readings, so with batches a
word's text would depend on which other words share its batch.

Writes results.csv (one row per word) and summary.json: word accuracy (exact match after
NFC + zero-width removal), CER (edits / reference characters over all words), and the same two
for the words whose characters are all in our 233-character charset.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path
from typing import Callable, Optional

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from indian_mirage.charset import build_charset  # noqa: E402
from indian_mirage.metrics import levenshtein  # noqa: E402
from indian_mirage.recognizers import PADDLE_REC_MODEL, PaddleRecognizer, ratio_order  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402


def find_recognition_root(path: Path, split: str) -> Path:
    """The folder that holds ``{split}_recognition_data.json`` (the given one or below it)."""
    name = f"{split}_recognition_data.json"
    if (path / name).exists():
        return path
    found = sorted(path.rglob(name))
    if not found:
        raise FileNotFoundError(f"{name} not found under {path}")
    return found[0].parent


def load_words(root: Path, split: str = "test", language: str = "hindi") -> list[tuple[Path, str]]:
    """[(image path, label)] for one language and split, sorted by file name.

    The JSON paths look like "Recognition/test/hindi/X.jpg"; they are resolved against ``root``
    (the Recognition folder) whatever the folder is called after unzipping.
    """
    data = json.loads((root / f"{split}_recognition_data.json").read_text(encoding="utf-8"))
    words = []
    for key, item in sorted(data.items()):
        if item.get("language") != language:
            continue
        parts = Path(item["path"]).parts
        if split in parts:  # drop whatever comes before "<split>/<language>/..."
            parts = parts[parts.index(split):]
        candidates = [root.joinpath(*parts), root / split / language / key]
        path = next((p for p in candidates if p.exists()), candidates[0])
        words.append((path, item["text"]))
    return words


def read_image(path: Path):
    import cv2
    return cv2.imread(str(path), cv2.IMREAD_COLOR)  # BGR, like the crops in the fixed-detector eval


def recognize_all(images: list, recognize: Callable[[list], list[str]], chunk: int = 600,
                  progress: bool = True) -> list[str]:
    """Texts for all images. Chunks follow the global width/height order, so the batches are
    the same as in one big call (``chunk`` must be a multiple of the batch size)."""
    texts = [""] * len(images)
    ok = [i for i, im in enumerate(images) if im is not None and im.size]
    order = [ok[j] for j in ratio_order([images[i] for i in ok])]
    start = time.time()
    for n in range(0, len(order), chunk):
        idx = order[n:n + chunk]
        for i, text in zip(idx, recognize([images[i] for i in idx])):
            texts[i] = text
        if progress:
            done = min(n + chunk, len(order))
            print(f"  {done}/{len(order)} words, {time.time() - start:.0f} s", flush=True)
    return texts


def score_words(refs: list[str], hyps: list[str], allowed: set) -> tuple[list[dict], dict]:
    """Per-word rows and the summary numbers (all words, and words inside our charset)."""
    rows = []
    for ref, hyp in zip(refs, hyps):
        ref, hyp = normalize(ref), normalize(hyp)
        edits = levenshtein(ref, hyp)
        rows.append({"reference": ref, "hypothesis": hyp, "edits": edits, "ref_chars": len(ref),
                     "correct": int(ref == hyp), "in_charset": int(set(ref) <= allowed)})

    def block(sel):
        chars = sum(r["ref_chars"] for r in sel)
        return {"words": len(sel),
                "word_accuracy": round(sum(r["correct"] for r in sel) / len(sel), 4) if sel else None,
                "cer": round(sum(r["edits"] for r in sel) / chars, 4) if chars else None,
                "ref_chars": chars}

    summary = block(rows)
    summary["in_charset"] = block([r for r in rows if r["in_charset"]])
    outside = {}
    for r in rows:
        for ch in set(r["reference"]) - allowed:
            outside[ch] = outside.get(ch, 0) + 1
    summary["chars_outside_charset"] = dict(sorted(outside.items(), key=lambda kv: -kv[1])[:30])
    return rows, summary


def write_outputs(out_dir: Path, files: list[Path], rows: list[dict], summary: dict) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "results.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["file", "reference", "hypothesis", "edits", "ref_chars",
                                          "correct", "in_charset"])
        w.writeheader()
        for path, row in zip(files, rows):
            w.writerow({"file": path.name, **row})
    (out_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")


def main(argv: Optional[list[str]] = None, recognizer: Optional[Callable] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="unzipped BSTD Recognition folder (or a folder above it)")
    ap.add_argument("--split", default="test")
    ap.add_argument("--language", default="hindi")
    ap.add_argument("--recognizer", choices=["paddle", "crnn"], default="paddle")
    ap.add_argument("--crnn-model", type=Path, help="Track B checkpoint (--recognizer crnn)")
    ap.add_argument("--rec-model", default=PADDLE_REC_MODEL)
    ap.add_argument("--rec-model-dir", help="exported inference model folder (Track A); default: the official model")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--enable-mkldnn", action="store_true", help="off by default: Paddle 3.3 + oneDNN crashes")
    ap.add_argument("--batch-size", type=int, default=1, help="1 = every word read on its own (default)")
    ap.add_argument("--limit", type=int, help="only the first N words (quick checks)")
    ap.add_argument("--out-dir", type=Path, required=True)
    args = ap.parse_args(argv)

    root = find_recognition_root(args.data, args.split)
    words = load_words(root, args.split, args.language)[: args.limit]
    if not words:
        print(f"no {args.language} words in {root}", file=sys.stderr)
        return 2
    missing = sum(not p.exists() for p, _ in words)
    print(f"{len(words)} {args.language} {args.split} words in {root} ({missing} image files missing)")

    if recognizer is None and args.recognizer == "crnn":
        if not args.crnn_model:
            ap.error("--recognizer crnn needs --crnn-model")
        from indian_mirage.crnn import CRNNRecognizer
        recognizer = CRNNRecognizer(args.crnn_model, args.device, args.batch_size)
    elif recognizer is None:
        recognizer = PaddleRecognizer(args.rec_model, args.rec_model_dir, args.device, args.enable_mkldnn,
                                      args.batch_size)
    name = getattr(recognizer, "name", "custom")
    images = [read_image(p) if p.exists() else None for p, _ in words]
    unreadable = sum(im is None for im in images)
    start = time.time()
    hyps = recognize_all(images, recognizer, chunk=args.batch_size * max(1, 600 // args.batch_size))
    seconds = time.time() - start

    rows, summary = score_words([t for _, t in words], hyps, set(build_charset()))
    summary = {"recognizer": name, "data": str(root), "split": args.split, "language": args.language,
               **summary, "unreadable_images": unreadable,
               "seconds_per_word": round(seconds / max(1, len(words) - unreadable), 4),
               "settings": {"batch_size": args.batch_size, "device": args.device, "limit": args.limit}}
    write_outputs(args.out_dir, [p for p, _ in words], rows, summary)
    print(json.dumps({k: summary[k] for k in ("recognizer", "words", "word_accuracy", "cer", "in_charset",
                                              "unreadable_images", "seconds_per_word")},
                     ensure_ascii=False, indent=2))
    print(f"Saved results.csv and summary.json in {args.out_dir}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
