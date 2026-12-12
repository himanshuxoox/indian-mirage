#!/usr/bin/env python3
"""Phase 2: make an int8 copy of an ONNX detector or recognizer (ONNX Runtime quantization).

Modes:
* weights  int8 weights stored, turned back to float when the model loads: about a
           quarter of the file size, float32 speed and almost float32 accuracy
* dynamic  int8 weights, activations quantized on the fly (ConvInteger/MatMulInteger)
* static   int8 weights and activations (QDQ), calibrated: the fast path on phones,
           but the most accuracy loss without quantization-aware training

    # recognizer: weights and activations int8 (QDQ), calibrated on synthetic data v2 crops
    python scripts/quantize_onnx.py --model models/onnx/track_a_rec.onnx --out models/onnx/track_a_rec_int8.onnx \\
        --mode static --calib-images outputs/synth_v2/images --calib-count 300
    # weights-only int8, no calibration
    python scripts/quantize_onnx.py --model models/onnx/track_a_rec.onnx --out models/onnx/track_a_rec_w8.onnx --mode dynamic

Calibration never uses the test photos: recognizers get synthetic line crops
(make_data_v2.py), detectors get synthetic boards made of those crops pasted on plain
or noisy backgrounds (--calib-boards). The <out>.json copies the model's settings and
records how it was quantized.
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import tempfile
from pathlib import Path
from typing import Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def list_images(folder: Path, count: int, seed: int = 0) -> list[Path]:
    files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in (".jpg", ".jpeg", ".png"))
    random.Random(seed).shuffle(files)
    return files[:count]


def synthetic_board(crops: list[np.ndarray], rng: random.Random, long_side: int = 1280) -> np.ndarray:
    """A calibration image for a detector: line crops pasted on a plain, gradient or noisy background."""
    w = long_side
    h = rng.randint(int(long_side * 0.55), long_side)
    if rng.random() < 0.5:
        w, h = h, w
    kind = rng.random()
    base = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
    if kind < 0.4:
        board = np.tile(base, (h, w, 1))
    elif kind < 0.7:
        other = np.array([rng.randint(0, 255) for _ in range(3)], dtype=np.float32)
        t = np.linspace(0, 1, h, dtype=np.float32)[:, None, None]
        board = np.tile(base, (h, w, 1)) * (1 - t) + other * t
    else:
        board = np.tile(base, (h, w, 1)) + np.random.default_rng(rng.randint(0, 10**6)).normal(0, 25, (h, w, 3))
    board = np.clip(board, 0, 255).astype(np.uint8)
    import cv2
    y = rng.randint(0, h // 8)
    for crop in crops:
        scale = rng.uniform(0.6, 2.5)
        ch, cw = crop.shape[:2]
        nh, nw = max(8, int(ch * scale)), max(8, int(cw * scale))
        if nw >= w or y + nh >= h:
            continue
        x = rng.randint(0, w - nw - 1)
        board[y:y + nh, x:x + nw] = cv2.resize(crop, (nw, nh))
        y += nh + rng.randint(4, 60)
    return board


def int8_weights(model, min_size: int = 1024) -> int:
    """Store Conv and MatMul weights as int8 + per-output-channel scale behind DequantizeLinear.

    Symmetric, scale = max|w| / 127 per output channel (Conv: axis 0; MatMul [in, out]: axis 1).
    ONNX Runtime folds DequantizeLinear of a constant at load time, so the model computes in
    float32 with weights rounded to int8. Returns the number of tensors converted.
    """
    from onnx import helper, numpy_helper

    graph = model.graph
    inits = {i.name: i for i in graph.initializer}
    users = {}
    for node in graph.node:
        for k, name in enumerate(node.input):
            users.setdefault(name, []).append((node, k))
    count = 0
    new_nodes = []
    for name, init in list(inits.items()):
        uses = users.get(name, [])
        if not uses or not all((n.op_type == "Conv" and k == 1) or (n.op_type == "MatMul" and k == 1) for n, k in uses):
            continue
        w = numpy_helper.to_array(init).astype(np.float32)
        if w.size < min_size or w.ndim < 2:
            continue
        axis = 0 if uses[0][0].op_type == "Conv" else w.ndim - 1
        if any(n.op_type != uses[0][0].op_type for n, _ in uses):
            continue
        reduce_axes = tuple(i for i in range(w.ndim) if i != axis)
        scale = np.abs(w).max(axis=reduce_axes) / 127.0
        scale[scale == 0] = 1.0
        shape = [1] * w.ndim
        shape[axis] = -1
        q = np.clip(np.round(w / scale.reshape(shape)), -127, 127).astype(np.int8)
        graph.initializer.remove(init)
        graph.initializer.append(numpy_helper.from_array(q, name + "_int8"))
        graph.initializer.append(numpy_helper.from_array(scale.astype(np.float32), name + "_scale"))
        graph.initializer.append(numpy_helper.from_array(np.zeros(scale.shape, np.int8), name + "_zero"))
        new_nodes.append(helper.make_node("DequantizeLinear", [name + "_int8", name + "_scale", name + "_zero"],
                                          [name], name=name + "_dequant", axis=axis))
        count += 1
    nodes = new_nodes + list(graph.node)
    del graph.node[:]
    graph.node.extend(nodes)
    return count


class Feeder:
    """onnxruntime.quantization CalibrationDataReader over preprocessed inputs."""

    def __init__(self, name: str, tensors: list[np.ndarray]):
        self.name, self.items = name, iter(tensors)

    def get_next(self):
        x = next(self.items, None)
        return None if x is None else {self.name: x}

    def rewind(self):  # not needed for a single pass
        pass


def calibration_tensors(settings: dict, images: list[Path], boards: int, seed: int,
                        fixed_shape: bool = False) -> list[np.ndarray]:
    """Preprocessed calibration inputs. ``fixed_shape``: every recognizer input 48 x 320 (wider crops
    squeezed), every detector input 960 x 960, because ONNX Runtime's histogram calibrators
    (percentile, entropy) stack activations and need equal shapes."""
    import cv2
    from indian_mirage.onnx_ocr import det_limits, det_normalize, det_resize, rec_resize_norm

    crops = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in images]
    crops = [c for c in crops if c is not None]
    if settings["kind"] == "rec":
        shape = settings.get("image_shape", [3, 48, 320])
        if fixed_shape:
            crops = [cv2.resize(c, (shape[2], shape[1])) if c.shape[1] / c.shape[0] > shape[2] / shape[1] else c
                     for c in crops]
        return [rec_resize_norm(c, shape)[None] for c in crops]
    rng = random.Random(seed)
    out = []
    for _ in range(boards):
        board = synthetic_board(rng.sample(crops, min(len(crops), rng.randint(3, 12))), rng)
        if fixed_shape:
            board = cv2.resize(board, (960, 960))
        limit, kind = det_limits((board.shape[1], board.shape[0]), 1280)
        resized, _, _ = det_resize(board, limit, kind)
        out.append(det_normalize(resized, settings["mean"], settings["std"], settings["scale"]))
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--mode", choices=["weights", "static", "dynamic"], default="weights")
    ap.add_argument("--calib-images", type=Path, help="synthetic line crops (make_data_v2.py images/)")
    ap.add_argument("--calib-count", type=int, default=300, help="crops used (recognizer) or drawn from (detector)")
    ap.add_argument("--calib-boards", type=int, default=40, help="synthetic boards for a detector")
    ap.add_argument("--per-channel", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--calib-method", choices=["minmax", "percentile", "entropy"], default="minmax")
    ap.add_argument("--op-types", default="", help="only quantize these ONNX ops, e.g. Conv (default: all supported)")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)

    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_dynamic, quantize_static
    from onnxruntime.quantization.shape_inference import quant_pre_process

    settings = json.loads(args.model.with_suffix(".json").read_text(encoding="utf-8"))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        prepped = Path(tmp) / "prep.onnx"
        if args.mode != "weights":
            quant_pre_process(str(args.model), str(prepped), skip_symbolic_shape=True)
        if args.mode == "weights":
            import onnx
            model = onnx.load(str(args.model))
            n = int8_weights(model)
            onnx.save(model, str(args.out))
            info = {"mode": "weights", "weights": "int8 per output channel, symmetric", "tensors": n}
        elif args.mode == "dynamic":
            quantize_dynamic(str(prepped), str(args.out), weight_type=QuantType.QInt8, per_channel=args.per_channel)
            info = {"mode": "dynamic", "weights": "int8"}
        else:
            if not args.calib_images:
                ap.error("--mode static needs --calib-images")
            images = list_images(args.calib_images, args.calib_count, args.seed)
            import onnxruntime as ort
            name = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"]).get_inputs()[0].name
            tensors = calibration_tensors(settings, images, args.calib_boards, args.seed,
                                          fixed_shape=args.calib_method != "minmax")
            method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                      "entropy": CalibrationMethod.Entropy}[args.calib_method]
            op_types = [t for t in args.op_types.split(",") if t] or None
            quantize_static(str(prepped), str(args.out), Feeder(name, tensors), quant_format=QuantFormat.QDQ,
                            activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
                            per_channel=args.per_channel, calibrate_method=method, op_types_to_quantize=op_types)
            info = {"mode": "static QDQ", "weights": "int8", "activations": "uint8", "calibration": args.calib_method,
                    "op_types": op_types or "all", "calib_images": str(args.calib_images),
                    "calib_inputs": len(tensors)}
    info["per_channel"] = args.per_channel
    out_settings = {**settings, "onnx_file": args.out.name, "onnx_mb": round(args.out.stat().st_size / 1e6, 2),
                    "quantized_from": args.model.name, "quantization": info}
    args.out.with_suffix(".json").write_text(json.dumps(out_settings, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.out} ({out_settings['onnx_mb']} MB, from {settings.get('onnx_mb')} MB): {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
