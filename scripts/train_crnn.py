#!/usr/bin/env python3
"""Phase 1 Track B: train our own CRNN (src/indian_mirage/crnn.py) on data v2 crops.

    python scripts/make_data_v2.py --n 402000 --val 2000 --out /tmp/synth_v2 --exclude-labels data/test_photos
    python scripts/train_crnn.py --data /tmp/synth_v2 --out outputs/track_b --epochs 20 \
        --det-cache outputs/det_cache --labels data/test_photos

Data: a make_data_v2.py folder (labels.txt, labels_val.txt, images/; image sizes are read from
render_log.jsonl). Lines with a character outside our charset, or too long for their width
(fewer CTC steps than the label needs), are left out and counted.

Training: AdamW + one-cycle learning rate, CTC loss, mixed precision on a GPU, batches of
crops with similar width (little padding), augmentation on the fly on top of data v2's own:
--augment light = margin jitter, brightness/contrast, a little blur; --augment strong (default)
adds slant, noise, JPEG, low resolution, motion blur, channel shuffle and inversion, because
round 1 fitted the synthetic crops almost perfectly (train loss 0.004) while real crops stayed
at 16% matched CER. After every epoch:
  * accuracy and CER on labels_val.txt (synthetic),
  * matched CER on the cached detector crops of the test photos (with --det-cache and --labels),
  * model_epoch_N.pt (weights for the recognizer) and latest.pt (everything, for --resume),
  * history.json with all of the above.
The test photos are only scored, never trained on; report the last epoch, or say how one was picked.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]

from indian_mirage.charset import build_charset  # noqa: E402
from indian_mirage.crnn import (DEFAULT_CONFIG, CRNNRecognizer, CTCCodec, batch_tensor, build_crnn,  # noqa: E402
                                count_parameters, ctc_steps_needed, greedy_decode, load_checkpoint,
                                model_width, resize_crop, save_model, steps_for_width)
from indian_mirage.metrics import levenshtein  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402


# ---------- data ----------
def read_labels(path: Path) -> list[tuple[str, str]]:
    items = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if "\t" in line:
            rel, text = line.split("\t", 1)
            items.append((rel, normalize(text)))
    return items


def image_sizes(data_dir: Path, rels: list[str]) -> dict[str, tuple[int, int]]:
    """rel -> (width, height), from render_log.jsonl, else from the image headers."""
    sizes = {}
    log = data_dir / "render_log.jsonl"
    if log.exists():
        with open(log, encoding="utf-8") as f:
            for line in f:
                r = json.loads(line)
                if "width" in r and "height" in r:
                    sizes[r["image"]] = (int(r["width"]), int(r["height"]))
    missing = [r for r in rels if r not in sizes]
    if missing:
        from PIL import Image
        for r in missing:
            with Image.open(data_dir / r) as im:
                sizes[r] = im.size
    return sizes


def prepare(data_dir: Path, label_file: str, codec: CTCCodec) -> tuple[list, list[int], dict]:
    """[(rel, ids)], model widths, and counts of what was left out."""
    items = read_labels(data_dir / label_file)
    sizes = image_sizes(data_dir, [r for r, _ in items])
    kept, widths, dropped = [], [], {"charset": 0, "too_long": 0}
    for rel, text in items:
        if not codec.can_encode(text):
            dropped["charset"] += 1
            continue
        ids = codec.encode(text)
        w = model_width(*sizes[rel])
        if steps_for_width(w) < ctc_steps_needed(ids):
            dropped["too_long"] += 1
            continue
        kept.append((rel, ids))
        widths.append(w)
    return kept, widths, dropped


def light_augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Small changes on top of data v2's own augmentation: margins, brightness/contrast, blur."""
    import cv2
    h, w = img.shape[:2]
    m = max(1, int(0.06 * h))
    top, bottom, left, right = (rng.randint(-m, m) for _ in range(4))
    # negative = crop that many pixels, positive = add that many (edge colour)
    img = img[max(0, -top): h - max(0, -bottom), max(0, -left): w - max(0, -right)]
    if img.shape[0] < 4 or img.shape[1] < 4:
        img = img if img.size else np.zeros((4, 4, 3), np.uint8)
    img = cv2.copyMakeBorder(img, max(0, top), max(0, bottom), max(0, left), max(0, right), cv2.BORDER_REPLICATE)
    if rng.random() < 0.5:
        alpha, beta = rng.uniform(0.8, 1.2), rng.uniform(-20, 20)
        img = cv2.convertScaleAbs(img, alpha=alpha, beta=beta)
    if rng.random() < 0.1:
        img = cv2.GaussianBlur(img, (3, 3), 0)
    return img


def strong_augment(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """Extra changes on a crop already resized to the model height (cheap at 48 px)."""
    import cv2
    h, w = img.shape[:2]
    if rng.random() < 0.3:  # slant: shifts columns only, so no text leaves the crop vertically
        s = rng.uniform(-0.25, 0.25)
        pad = int(abs(s) * h) + 1
        img = cv2.copyMakeBorder(img, 0, 0, pad, pad, cv2.BORDER_REPLICATE)
        m = np.float32([[1, s, -s * h / 2], [0, 1, 0]])
        img = cv2.warpAffine(img, m, (img.shape[1], h), borderMode=cv2.BORDER_REPLICATE)
    if rng.random() < 0.2:  # low resolution: down and up again
        f = rng.uniform(0.35, 0.7)
        small = cv2.resize(img, (max(4, int(img.shape[1] * f)), max(4, int(h * f))), interpolation=cv2.INTER_AREA)
        img = cv2.resize(small, (img.shape[1], h), interpolation=cv2.INTER_LINEAR)
    if rng.random() < 0.1:  # horizontal motion blur
        k = rng.choice((3, 5))
        img = cv2.filter2D(img, -1, np.full((1, k), 1.0 / k, np.float32))
    if rng.random() < 0.2:
        noise = np.random.default_rng(rng.randrange(2**32)).normal(0, rng.uniform(2, 8), img.shape)
        img = np.clip(img.astype(np.float32) + noise, 0, 255).astype(np.uint8)
    if rng.random() < 0.2:
        ok, buf = cv2.imencode(".jpg", img[:, :, ::-1], [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 75)])
        if ok:
            img = cv2.imdecode(buf, cv2.IMREAD_COLOR)[:, :, ::-1]
    if rng.random() < 0.2:
        img = img[:, :, rng.sample(range(3), 3)]
    if rng.random() < 0.05:
        img = 255 - img
    return np.ascontiguousarray(img)


class LineDataset:
    """Crops as RGB uint8, resized to the model height, with their class ids.

    augment: "" (none), "light" or "strong" (light + strong_augment after resizing).
    """

    def __init__(self, data_dir: Path, items: list, augment="", seed: int = 0):
        augment = "light" if augment is True else "" if augment is False else augment
        self.data_dir, self.items, self.augment, self.seed = Path(data_dir), items, augment, seed
        self.rng = random.Random(seed)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        import cv2
        rel, ids = self.items[i]
        img = cv2.imread(str(self.data_dir / rel), cv2.IMREAD_COLOR)
        if img is None:
            raise FileNotFoundError(self.data_dir / rel)
        img = img[:, :, ::-1]
        if self.augment:
            img = light_augment(np.ascontiguousarray(img), self.rng)
        img = resize_crop(np.ascontiguousarray(img))
        if self.augment == "strong":
            img = strong_augment(img, self.rng)
        return img, ids


def worker_init(worker_id: int) -> None:
    import torch
    info = torch.utils.data.get_worker_info()
    info.dataset.rng = random.Random(torch.initial_seed() % 2**32)


def collate(batch):
    import torch
    images, ids = zip(*batch)
    x, widths = batch_tensor(images)
    targets = torch.tensor([i for seq in ids for i in seq], dtype=torch.long)
    lengths = torch.tensor([len(seq) for seq in ids], dtype=torch.long)
    return x, widths, targets, lengths, [list(seq) for seq in ids]


class BucketBatchSampler:
    """Shuffled batches of crops with similar width: shuffle, cut into chunks of 50 batches,
    sort each chunk by width, cut into batches, shuffle the batches."""

    def __init__(self, widths: list[int], batch_size: int, seed: int = 0, shuffle: bool = True,
                 drop_last: bool = True, chunk_batches: int = 50):
        self.widths, self.batch_size, self.seed = np.asarray(widths), batch_size, seed
        self.shuffle, self.drop_last, self.chunk = shuffle, drop_last, chunk_batches * batch_size
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = epoch

    def batches(self) -> list[list[int]]:
        n = len(self.widths)
        rng = np.random.default_rng(self.seed + 1000 * self.epoch)
        order = rng.permutation(n) if self.shuffle else np.arange(n)
        out = []
        for s in range(0, n, self.chunk):
            chunk = order[s:s + self.chunk]
            chunk = chunk[np.argsort(self.widths[chunk], kind="stable")]
            for b in range(0, len(chunk), self.batch_size):
                batch = chunk[b:b + self.batch_size].tolist()
                if len(batch) == self.batch_size or not self.drop_last:
                    out.append(batch)
        if self.shuffle:
            rng.shuffle(out)
        return out

    def __iter__(self):
        return iter(self.batches())

    def __len__(self):
        return len(self.batches())


# ---------- scoring ----------
def score_synthetic(model, loader, codec: CTCCodec, device: str) -> dict:
    import torch
    model.eval()
    edits = chars = correct = n = 0
    with torch.inference_mode():
        for x, widths, _, _, ids in loader:
            hyps = greedy_decode(model(x.to(device), widths), widths, codec)
            for hyp, seq in zip(hyps, ids):
                ref = "".join(codec.chars[i] for i in seq)
                e = levenshtein(ref, hyp)
                edits, chars, correct, n = edits + e, chars + len(ref), correct + (e == 0), n + 1
    return {"val_acc": round(correct / max(n, 1), 4), "val_cer": round(edits / max(chars, 1), 4), "val_lines": n}


def score_real(model, codec: CTCCodec, device: str, det_cache: Path, labels: Path, out_dir: Path) -> dict:
    """Matched CER on the cached detector crops (same scoring as Track A).

    Every crop is read on its own (batch 1), as a phone would: in a padded batch a few readings change
    (round 1, last epoch: 15.98% in batches of 32, 16.12% one by one, 11% of crops read differently).
    """
    from eval_fixed_det import eval_recognizer
    model.eval()
    rec = CRNNRecognizer.from_model(model, codec, device, batch_size=1, name=f"crnn:{out_dir.name}")
    summary, _ = eval_recognizer(det_cache, labels, rec, rec.name, out_dir, {"batch_size": 1, "device": device})
    return {"matched_cer": summary["matched_cer"], "bag_f1": summary["bag_f1"]}


# ---------- training ----------
def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", type=Path, required=True, help="make_data_v2.py output folder")
    ap.add_argument("--out", type=Path, default=Path("outputs/track_b"))
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3, help="peak learning rate (one-cycle)")
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--warmup", type=float, default=0.05, help="share of all steps spent warming up")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--device", default=None, help="default: cuda if available, else cpu")
    ap.add_argument("--no-amp", action="store_true", help="float32 only (mixed precision is used on a GPU)")
    ap.add_argument("--augment", choices=["strong", "light", "none"], default="strong")
    ap.add_argument("--no-augment", action="store_true", help="same as --augment none")
    ap.add_argument("--hidden", type=int, default=DEFAULT_CONFIG["hidden"])
    ap.add_argument("--channels", default=",".join(map(str, DEFAULT_CONFIG["channels"])))
    ap.add_argument("--det-cache", type=Path, help="score matched CER on these cached crops after each epoch")
    ap.add_argument("--labels", type=Path, help="test photo labels for --det-cache")
    ap.add_argument("--resume", action="store_true", help="continue from OUT/latest.pt if it exists")
    ap.add_argument("--max-steps", type=int, help="stop after this many steps in total (quick checks)")
    ap.add_argument("--time-limit-hours", type=float, help="stop after the epoch that passes this")
    ap.add_argument("--log-every", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    import torch
    import torch.nn.functional as F
    from torch.utils.data import DataLoader

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.startswith("cuda") and not args.no_amp
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.out.mkdir(parents=True, exist_ok=True)

    charset = build_charset()
    codec = CTCCodec(charset)
    config = {**DEFAULT_CONFIG, "hidden": args.hidden, "channels": [int(c) for c in args.channels.split(",")]}

    train_items, train_widths, train_dropped = prepare(args.data, "labels.txt", codec)
    val_items, val_widths, val_dropped = prepare(args.data, "labels_val.txt", codec) \
        if (args.data / "labels_val.txt").exists() else ([], [], {})
    print(f"train {len(train_items)} lines (left out: {train_dropped}), val {len(val_items)} (left out: {val_dropped})")
    if not train_items:
        print("no training lines", file=sys.stderr)
        return 2

    sampler = BucketBatchSampler(train_widths, args.batch, seed=args.seed)
    augment = "" if args.no_augment or args.augment == "none" else args.augment
    loader = DataLoader(LineDataset(args.data, train_items, augment=augment, seed=args.seed),
                        batch_sampler=sampler, num_workers=args.workers, collate_fn=collate,
                        worker_init_fn=worker_init if args.workers else None,
                        pin_memory=device.startswith("cuda"), persistent_workers=args.workers > 0)
    val_loader = DataLoader(LineDataset(args.data, val_items),
                            batch_sampler=BucketBatchSampler(val_widths, args.batch, shuffle=False, drop_last=False),
                            num_workers=min(args.workers, 2), collate_fn=collate) if val_items else None

    model = build_crnn(len(charset), config).to(device)
    print(f"CRNN: {count_parameters(model) / 1e6:.2f}M parameters, device {device}, mixed precision {use_amp}")
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(sampler)
    total_steps = steps_per_epoch * args.epochs
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps,
                                                pct_start=args.warmup, anneal_strategy="cos")
    try:
        scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    except (AttributeError, TypeError):  # older torch
        scaler = torch.cuda.amp.GradScaler(enabled=use_amp)

    start_epoch, step, history = 1, 0, []
    latest = args.out / "latest.pt"
    if args.resume and latest.exists():
        ckpt = load_checkpoint(latest, device)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        scaler.load_state_dict(ckpt["scaler"])
        start_epoch, step, history = ckpt["epoch"] + 1, ckpt["step"], ckpt["history"]
        if ckpt["scheduler"].get("total_steps") == total_steps:
            sched.load_state_dict(ckpt["scheduler"])
        else:  # --epochs changed: follow the new schedule from the step reached
            print(f"--epochs changed ({ckpt['scheduler'].get('total_steps')} -> {total_steps} steps): "
                  f"learning rate follows the new schedule from step {step}")
            for _ in range(min(step, total_steps - 1)):
                sched.step()
        print(f"resumed from {latest}: epoch {ckpt['epoch']} done, step {step}")
    (args.out / "settings.json").write_text(json.dumps(
        {**{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}, "config": config,
         "train_lines": len(train_items), "train_left_out": train_dropped, "val_lines": len(val_items),
         "steps_per_epoch": steps_per_epoch, "parameters": count_parameters(model)}, indent=2), encoding="utf-8")

    t_start = time.time()
    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        sampler.set_epoch(epoch)
        t_epoch, t_log, seen, loss_sum, loss_n, wait = time.time(), time.time(), 0, 0.0, 0, 0.0
        t_ready = time.time()
        for x, widths, targets, target_lengths, _ in loader:
            wait += time.time() - t_ready
            x = x.to(device, non_blocking=True)
            with torch.autocast(device_type="cuda" if use_amp else "cpu", dtype=torch.float16, enabled=use_amp):
                logits = model(x, widths)
            log_probs = logits.float().log_softmax(2).permute(1, 0, 2)  # T x N x C
            input_lengths = torch.tensor([min(logits.shape[1], steps_for_width(w)) for w in widths], dtype=torch.long)
            loss = F.ctc_loss(log_probs, targets, input_lengths, target_lengths, blank=0,
                              reduction="mean", zero_infinity=True)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(opt)
            scaler.update()
            if step < total_steps - 1:
                sched.step()
            step += 1
            seen += x.shape[0]
            loss_sum, loss_n = loss_sum + float(loss.detach()), loss_n + 1
            if step % args.log_every == 0:
                dt = time.time() - t_log
                print(f"epoch {epoch}/{args.epochs} step {step}/{total_steps} loss {loss_sum / loss_n:.4f} "
                      f"lr {sched.get_last_lr()[0]:.2e} {seen / max(time.time() - t_epoch, 1e-9):.0f} img/s "
                      f"data wait {wait / max(time.time() - t_epoch, 1e-9):.0%}", flush=True)
                t_log = time.time()
            if args.max_steps and step >= args.max_steps:
                break
            t_ready = time.time()

        record = {"epoch": epoch, "step": step, "train_loss": round(loss_sum / max(loss_n, 1), 4),
                  "minutes": round((time.time() - t_epoch) / 60, 1)}
        if val_loader is not None:
            record.update(score_synthetic(model, val_loader, codec, device))
        if args.det_cache and args.labels:
            record.update(score_real(model, codec, device, args.det_cache, args.labels,
                                     args.out / "real" / f"epoch_{epoch}"))
        history.append(record)
        save_model(args.out / f"model_epoch_{epoch}.pt", model, charset, config, {"epoch": epoch, "record": record})
        torch.save({"model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                    "scaler": scaler.state_dict(), "epoch": epoch, "step": step, "history": history,
                    "charset": charset, "config": config}, latest)
        (args.out / "history.json").write_text(json.dumps(history, indent=2), encoding="utf-8")
        print("EPOCH " + json.dumps(record), flush=True)
        if args.max_steps and step >= args.max_steps:
            break
        if args.time_limit_hours and (time.time() - t_start) / 3600 > args.time_limit_hours:
            print(f"time limit of {args.time_limit_hours} h reached after epoch {epoch}")
            break
    return 0


if __name__ == "__main__":
    sys.exit(main())
