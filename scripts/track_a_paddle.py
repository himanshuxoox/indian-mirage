#!/usr/bin/env python3
"""Phase 1 Track A: fine-tune PaddleOCR's Devanagari recognizer on synthetic data v2.

Starts from the official devanagari_PP-OCRv5_mobile_rec weights (7.5 MB, the baseline's
recognizer) and trains on data v2 with PaddleOCR's own training code. Every epoch is saved;
`export` turns checkpoints into inference models that scripts/eval_fixed_det.py scores on the
cached detector crops (--rec-model-dir), which is the number that decides.

Needs a clone of the PaddleOCR repo (training code is not in the pip package):
    git clone --depth 1 --filter=blob:none --sparse https://github.com/PaddlePaddle/PaddleOCR.git
    git -C PaddleOCR sparse-checkout set ppocr tools configs/rec/PP-OCRv5

Examples:
    python scripts/track_a_paddle.py train --repo PaddleOCR --data data/synth_v2 --out outputs/track_a --epochs 8
    python scripts/track_a_paddle.py train ... --gpus 2 --pretrained outputs/round1/iter_epoch_3   # round 2, both GPUs
    python scripts/track_a_paddle.py export --repo PaddleOCR --out outputs/track_a      # every iter_epoch_N
    python scripts/eval_fixed_det.py --cache outputs/det_cache --labels data/test_photos \
        --recognizer paddle --rec-model-dir outputs/track_a/inference/epoch_8 --device gpu:0

data v2 for this track must be made with --max-chars 25: the config's max_text_length is 25 and
PaddleOCR skips longer labels.

Memory: the official config's batch of 128 ran out of memory on a 15 GB T4 at the first step
(training-time PPLCNetV3 keeps several branches per block). Batch 80 used 10.0 GB (14.2 GB reserved)
on a T4 in round 1; the default here stays at a safe 48. The sampler keeps pixels per batch
constant, so the batch is the one at 32x320 and fewer images go into 48x320 and 64x320 batches.
With --gpus N the batch is per GPU, so each step sees N times as many images.

Round 1 on Kaggle (one T4, batch 80, 150k crops, 3 epochs, lr 1e-4): about 48 images/s, 51 min per
epoch; matched CER 19.17% (official) -> 16.42% / 15.59% / 15.30% after epochs 1 / 2 / 3.
"""

from __future__ import annotations

import argparse
import contextlib
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

CONFIG = "configs/rec/PP-OCRv5/multi_language/devanagari_PP-OCRv5_mobile_rec.yaml"
PRETRAINED = ("https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
              "devanagari_PP-OCRv5_mobile_rec_pretrained.pdparams")


def yaml_float(x: float) -> str:
    """A float written so PaddleOCR's yaml.load reads it back as a float: PyYAML takes '5e-05' (no dot) for a string."""
    text = f"{x:.12f}".rstrip("0")
    return text + "0" if text.endswith(".") else text


def train_overrides(data_dir: Path, out_dir: Path, epochs: int = 8, lr: float = 1e-4, batch: int = 48,
                    workers: int = 4, gpu: bool = True, eval_every: int = 2000,
                    pretrained: Optional[str] = PRETRAINED, warmup_epochs: float = 1.0,
                    distributed: bool = False, extra_labels: Optional[list[str]] = None) -> list[str]:
    """The -o overrides for PaddleOCR's tools/train.py (fine-tuning settings).

    ``extra_labels``: more label files in ``data_dir`` (e.g. labels_bstd.txt from
    prepare_bstd_rec.py) trained on together with labels.txt; every line of every file is used.
    """
    data_dir, out_dir = Path(data_dir).resolve(), Path(out_dir).resolve()
    train_list, val_list = data_dir / "labels.txt", data_dir / "labels_val.txt"
    train_lists = [train_list] + [data_dir / name for name in (extra_labels or [])]
    opts = [
        f"Global.use_gpu={str(gpu).lower()}",
        f"Global.distributed={str(distributed).lower()}",
        f"Global.epoch_num={epochs}",
        f"Global.save_model_dir={out_dir}",
        "Global.save_epoch_step=1",
        f"Global.eval_batch_step=[0, {eval_every}]",
        "Global.print_batch_step=100",
        f"Optimizer.lr.learning_rate={yaml_float(lr)}",
        f"Optimizer.lr.warmup_epoch={yaml_float(warmup_epochs)}",
        f"Train.dataset.data_dir={data_dir}",
        f"Train.dataset.label_file_list=[{', '.join(str(t) for t in train_lists)}]",
        f"Train.sampler.first_bs={batch}",
        f"Train.loader.batch_size_per_card={batch}",
        f"Train.loader.num_workers={workers}",
        f"Eval.dataset.data_dir={data_dir}",
        f"Eval.dataset.label_file_list=[{val_list if val_list.exists() else train_list}]",
        f"Eval.loader.batch_size_per_card={batch}",
        f"Eval.loader.num_workers={min(workers, 2)}",
    ]
    if pretrained:
        opts.append(f"Global.pretrained_model={pretrained}")
    return opts


def train_command(opts: list[str], gpus: int = 1, log_dir: Optional[Path] = None, config: str = CONFIG) -> list[str]:
    """tools/train.py on one device, or under paddle.distributed.launch on GPUs 0..gpus-1."""
    if gpus <= 1:
        return [sys.executable, "tools/train.py", "-c", str(config), "-o", *opts]
    launch = [sys.executable, "-m", "paddle.distributed.launch", "--gpus", ",".join(str(i) for i in range(gpus))]
    if log_dir:
        launch += ["--log_dir", str(Path(log_dir).resolve())]
    return [*launch, "tools/train.py", "-c", str(config), "-o", *opts]


def config_without_concat_aug(repo: Path, out_dir: Path) -> Path:
    """A copy of CONFIG without RecConAug, which glues two training crops and their labels with no space
    between them (with many short BSTD words, round 3 learned to drop spaces between words)."""
    import yaml
    config = yaml.safe_load((Path(repo) / CONFIG).read_text(encoding="utf-8"))
    transforms = config["Train"]["dataset"]["transforms"]
    config["Train"]["dataset"]["transforms"] = [t for t in transforms if "RecConAug" not in t]
    path = Path(out_dir).resolve() / "config_no_concat_aug.yml"
    path.write_text(yaml.safe_dump(config, allow_unicode=True, sort_keys=False), encoding="utf-8")
    return path


def export_overrides(checkpoint: Path, inference_dir: Path, gpu: bool = False) -> list[str]:
    return [f"Global.pretrained_model={Path(checkpoint).resolve()}",
            f"Global.save_inference_dir={Path(inference_dir).resolve()}",
            f"Global.use_gpu={str(gpu).lower()}", "Global.distributed=false"]


def epoch_checkpoints(out_dir: Path) -> list[tuple[int, Path]]:
    """[(epoch, checkpoint prefix)] for every iter_epoch_N.pdparams PaddleOCR saved, by epoch."""
    found = []
    for path in Path(out_dir).glob("iter_epoch_*.pdparams"):
        m = re.fullmatch(r"iter_epoch_(\d+)\.pdparams", path.name)
        if m:
            found.append((int(m.group(1)), path.with_suffix("")))
    return sorted(found)


def run(cmd: list[str], cwd: Path, log: Optional[Path] = None) -> int:
    """Run a command, stream its output, and keep a copy in ``log``."""
    print("$", " ".join(cmd), flush=True)
    sink = open(log, "a", encoding="utf-8") if log else contextlib.nullcontext()
    with subprocess.Popen(cmd, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                          bufsize=1) as proc, sink as f:
        for line in proc.stdout:
            sys.stdout.write(line)
            if f:
                f.write(line)
        return proc.wait()


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="stage", required=True)
    tr = sub.add_parser("train", help="fine-tune on data v2")
    tr.add_argument("--repo", type=Path, required=True, help="PaddleOCR repo clone")
    tr.add_argument("--data", type=Path, required=True, help="data v2 folder (labels.txt, labels_val.txt, images/)")
    tr.add_argument("--out", type=Path, default=Path("outputs/track_a"))
    tr.add_argument("--epochs", type=int, default=8)
    tr.add_argument("--lr", type=float, default=1e-4, help="peak learning rate (training from scratch uses 5e-4)")
    tr.add_argument("--batch", type=int, default=48,
                    help="batch per GPU at the smallest scale (32x320); 128 runs out of memory on a 15 GB T4, 80 fits")
    tr.add_argument("--gpus", type=int, default=1, help="GPUs to train on (more than 1 uses paddle.distributed.launch)")
    tr.add_argument("--workers", type=int, default=4)
    tr.add_argument("--eval-every", type=int, default=2000, help="iterations between synthetic-val evaluations")
    tr.add_argument("--warmup-epochs", type=float, default=1.0)
    tr.add_argument("--pretrained", default=PRETRAINED,
                    help="weights to start from: URL or checkpoint prefix such as round1/iter_epoch_3 ('' = from scratch)")
    tr.add_argument("--resume", action="store_true",
                    help="continue from OUT/latest (model, optimizer, epoch) if it exists, e.g. after a session restart")
    tr.add_argument("--extra-labels", default="",
                    help="comma-separated label files in --data to train on as well, e.g. labels_bstd.txt (Phase 4)")
    tr.add_argument("--no-concat-aug", action="store_true",
                    help="train without RecConAug (it joins two crops' labels without a space)")
    tr.add_argument("--cpu", action="store_true")
    tr.add_argument("--dry-run", action="store_true", help="print the command only")
    ex = sub.add_parser("export", help="export checkpoints to inference models")
    ex.add_argument("--repo", type=Path, required=True)
    ex.add_argument("--out", type=Path, default=Path("outputs/track_a"))
    ex.add_argument("--checkpoint", type=Path, help="one checkpoint prefix (default: every iter_epoch_N)")
    ex.add_argument("--name", help="inference folder name for --checkpoint (default: the checkpoint's name)")
    ex.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    repo = args.repo.resolve()
    if not (repo / "tools" / "train.py").exists() and not args.dry_run:
        print(f"{repo} has no tools/train.py: clone PaddleOCR first (see --help)", file=sys.stderr)
        return 2
    args.out.mkdir(parents=True, exist_ok=True)
    log = args.out / f"{args.stage}.log"

    if args.stage == "train":
        if not (args.data / "labels.txt").exists():
            print(f"{args.data}/labels.txt not found: make data v2 first", file=sys.stderr)
            return 2
        extra = [n for n in (x.strip() for x in args.extra_labels.split(",")) if n]
        missing = [n for n in extra if not (args.data / n).exists()]
        if missing:
            print(f"label files not found in {args.data}: {missing}", file=sys.stderr)
            return 2
        gpus = 1 if args.cpu else max(1, args.gpus)
        opts = train_overrides(args.data, args.out, args.epochs, args.lr, args.batch, args.workers,
                               not args.cpu, args.eval_every, args.pretrained or None, args.warmup_epochs,
                               distributed=gpus > 1, extra_labels=extra)
        latest = args.out / "latest.pdparams"
        if args.resume and latest.exists():
            opts.append(f"Global.checkpoints={latest.with_suffix('').resolve()}")
            print(f"Resuming from {latest}")
        config = config_without_concat_aug(repo, args.out) if args.no_concat_aug else CONFIG
        cmd = train_command(opts, gpus, args.out / "launch_log", config)
        (args.out / "train_command.txt").write_text(" ".join(cmd) + "\n", encoding="utf-8")
        return 0 if args.dry_run else run(cmd, repo, log)

    if args.checkpoint and not (Path(f"{args.checkpoint}.pdparams").exists() or args.dry_run):
        print(f"{args.checkpoint}.pdparams not found", file=sys.stderr)
        return 2
    targets = [(None, args.checkpoint)] if args.checkpoint else epoch_checkpoints(args.out)
    if not targets:
        print(f"No iter_epoch_N checkpoints in {args.out}", file=sys.stderr)
        return 2
    status = 0
    for epoch, ckpt in targets:
        name = f"epoch_{epoch}" if epoch is not None else (args.name or Path(ckpt).name)
        cmd = [sys.executable, "tools/export_model.py", "-c", CONFIG, "-o",
               *export_overrides(ckpt, args.out / "inference" / name)]
        if args.dry_run:
            print(" ".join(cmd))
            continue
        status = run(cmd, repo, log) or status
    return status


if __name__ == "__main__":
    sys.exit(main())
