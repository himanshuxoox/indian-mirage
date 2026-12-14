#!/usr/bin/env python3
"""Phase 4 option B: fine-tune PaddleOCR's PP-OCRv6 tiny text detector on BSTD lines.

    python scripts/det_paddle.py config --repo PaddleOCR --data /tmp/bstd_det/paddle --out outputs/det \\
        --epochs 30 --lr 0.0002 --batch 8 --workers 3 --pretrained PP-OCRv6_tiny_det_pretrained
    python scripts/det_paddle.py train  --repo PaddleOCR --config outputs/det/det_config.yml --gpus 2
    python scripts/det_paddle.py eval   --repo PaddleOCR --config outputs/det/det_config.yml --weights outputs/det/best_accuracy
    python scripts/det_paddle.py export --repo PaddleOCR --config outputs/det/det_config.yml --weights outputs/det/best_accuracy \\
        --out-dir outputs/det/inference/best

`config` writes one complete config file (no numbers through -o: PaddleOCR reads -o values with yaml.load,
where PyYAML takes '5e-05' for a string). Changes to CONFIG:
* data: <data>/det_train.txt and det_test.txt from prepare_bstd_det.py;
* scoring like the app: test photos resized to a long side of at most 960 (DetResizeForTest max 960),
  post-process thresh 0.3 / box_thresh 0.6 / unclip_ratio 1.5 (the PaddleX OCR pipeline values the app uses);
* shrink ratio fixed at 0.6: the official model ended its 500-epoch schedule (0.4 + 0.2 * epoch / 500) there,
  and the app's unclip ratio goes with it; total_epoch is removed so a short run does not restart at 0.4;
* epochs, peak learning rate, warmup, batch, loaders, saving every epoch, scoring every --eval-every epochs
  (PaddleOCR keeps the best hmean as best_accuracy), start weights.
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

sys.path.insert(0, str(Path(__file__).resolve().parent))
from track_a_paddle import train_command  # noqa: E402

CONFIG = "configs/det/PP-OCRv6/PP-OCRv6_tiny_det.yml"
APP_POST = {"thresh": 0.3, "box_thresh": 0.6, "unclip_ratio": 1.5}
SHRINK = 0.6
PRETRAINED_URL = ("https://paddle-model-ecology.bj.bcebos.com/paddlex/official_pretrained_model/"
                  "PP-OCRv6_tiny_det_pretrained.pdparams")


def det_config(base: dict, data: Path, out: Path, epochs: int, lr: float, batch: int, workers: int,
               warmup: float, steps_per_epoch: int, eval_every: int, pretrained: Optional[str]) -> dict:
    """The fine-tuning config, as a dict (see the module docstring)."""
    import copy
    cfg = copy.deepcopy(base)
    data, out = Path(data).resolve(), Path(out).resolve()
    g = cfg["Global"]
    g.update(epoch_num=epochs, save_model_dir=str(out), save_epoch_step=1, print_batch_step=50,
             eval_batch_step=[0, max(1, steps_per_epoch * eval_every)], pretrained_model=pretrained,
             checkpoints=None, use_visualdl=False)
    cfg["Optimizer"]["lr"].update(learning_rate=float(lr), warmup_epoch=float(warmup))
    cfg["PostProcess"].update(APP_POST)
    for part, labels in (("Train", "det_train.txt"), ("Eval", "det_test.txt")):
        ds = cfg[part]["dataset"]
        ds["data_dir"] = str(data)
        ds["label_file_list"] = [str(data / labels)]
        ds.pop("ratio_list", None)
    for t in cfg["Train"]["dataset"]["transforms"]:
        for name in ("MakeBorderMap", "MakeShrinkMap"):
            if name in t:
                t[name]["shrink_ratio"] = SHRINK
                t[name].pop("total_epoch", None)
    for i, t in enumerate(cfg["Eval"]["dataset"]["transforms"]):
        if "DetResizeForTest" in t:
            cfg["Eval"]["dataset"]["transforms"][i] = {"DetResizeForTest": {"limit_side_len": 960, "limit_type": "max"}}
    cfg["Train"]["loader"].update(batch_size_per_card=batch, num_workers=workers)
    cfg["Eval"]["loader"].update(num_workers=min(2, workers))
    return cfg


def parse_metrics(log: str) -> dict:
    """precision / recall / hmean / fps from the lines tools/eval.py prints after 'metric eval'."""
    tail = log.split("metric eval")[-1]
    out = {}
    for key in ("precision", "recall", "hmean", "fps"):
        m = re.search(rf"\b{key}:\s*([0-9.eE+-]+)", tail)
        if m:
            out[key] = float(m.group(1))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("config")
    c.add_argument("--repo", type=Path, required=True)
    c.add_argument("--data", type=Path, required=True, help="folder with det_train.txt / det_test.txt")
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--epochs", type=int, default=30)
    c.add_argument("--lr", type=float, default=2e-4)
    c.add_argument("--warmup", type=float, default=1.0, help="epochs")
    c.add_argument("--batch", type=int, default=8, help="per GPU")
    c.add_argument("--workers", type=int, default=3)
    c.add_argument("--gpus", type=int, default=1, help="to count steps per epoch")
    c.add_argument("--eval-every", type=int, default=2, help="epochs between scorings on det_test.txt")
    c.add_argument("--pretrained", default="", help="weights prefix (no .pdparams)")
    for name in ("train", "eval", "export"):
        p = sub.add_parser(name)
        p.add_argument("--repo", type=Path, required=True)
        p.add_argument("--config", type=Path, required=True)
        if name == "train":
            p.add_argument("--gpus", type=int, default=1)
        else:
            p.add_argument("--weights", required=True, help="checkpoint prefix (no .pdparams)")
        if name == "export":
            p.add_argument("--out-dir", type=Path, required=True)
        p.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    if args.cmd == "config":
        import yaml
        base = yaml.safe_load((args.repo / CONFIG).read_text(encoding="utf-8"))
        n_train = sum(1 for line in (args.data / "det_train.txt").read_text(encoding="utf-8").splitlines() if line.strip())
        steps = max(1, -(-n_train // (args.batch * max(1, args.gpus))))
        cfg = det_config(base, args.data, args.out, args.epochs, args.lr, args.batch, args.workers, args.warmup,
                         steps, args.eval_every, args.pretrained or None)
        args.out.mkdir(parents=True, exist_ok=True)
        path = args.out / "det_config.yml"
        path.write_text(yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding="utf-8")
        print(f"{path}: {n_train} training photos, {steps} steps per epoch, scoring every {args.eval_every} epochs")
        return 0

    config = str(Path(args.config).resolve())
    if args.cmd == "train":
        cmd = train_command(["Global.use_gpu=true", f"Global.distributed={'true' if args.gpus > 1 else 'false'}"],
                            args.gpus, Path(config).parent / "launch_log", config)
    elif args.cmd == "eval":
        cmd = [sys.executable, "tools/eval.py", "-c", config, "-o",
               f"Global.pretrained_model={Path(args.weights).resolve()}", "Global.use_gpu=true", "Global.distributed=false"]
    else:
        cmd = [sys.executable, "tools/export_model.py", "-c", config, "-o",
               f"Global.pretrained_model={Path(args.weights).resolve()}",
               f"Global.save_inference_dir={Path(args.out_dir).resolve()}", "Global.use_gpu=false",
               "Global.distributed=false"]
    print("$", " ".join(cmd), flush=True)
    if args.dry_run:
        return 0
    r = subprocess.run(cmd, cwd=args.repo, capture_output=args.cmd == "eval", text=True)
    if args.cmd == "eval":
        print(r.stdout[-4000:], r.stderr[-4000:])
        metrics = parse_metrics(r.stdout + r.stderr)
        print(json.dumps(metrics))
        out = Path(str(Path(args.weights).resolve()) + "_eval.json")
        out.write_text(json.dumps(metrics), encoding="utf-8")
        return r.returncode or (0 if "hmean" in metrics else 3)
    return r.returncode


if __name__ == "__main__":
    raise SystemExit(main())
