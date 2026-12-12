#!/usr/bin/env python3
"""Phase 2: make an int8 copy of an ONNX detector or recognizer (ONNX Runtime quantization).

Modes:
* weights  int8 weights stored, turned back to float when the model loads: about a
           quarter of the file size, float32 speed and almost float32 accuracy
* dynamic  int8 weights, activations quantized on the fly (ConvInteger/MatMulInteger)
* static   int8 weights and activations (QDQ), calibrated: the fast path on phones,
           but the most accuracy loss without quantization-aware training

    # Phase 3 recognizer: Conv + weight MatMuls int8 (S8S8 QDQ), percentile 99.95 ranges from
    # 400 synthetic crops, half of them damaged like phone photos (blur, noise, JPEG, low-res)
    python scripts/quantize_onnx.py --model models/onnx/track_a_rec.onnx --out models/onnx/track_a_rec_q8.onnx \\
        --mode static --calib-images outputs/synth_v2/images --calib-count 400 \\
        --calib-method stream-percentile --percentile 99.95 --op-types Conv,MatMul --matmul-weights-only
    # Phase 3 detector: Conv + ConvTranspose int8, percentile 99.99, 40 synthetic boards at 960 px
    python scripts/quantize_onnx.py --model models/onnx/v6_tiny_det.onnx --out models/onnx/v6_tiny_det_q8.onnx \\
        --mode static --calib-images outputs/synth_v2/images --calib-count 600 --calib-boards 40 \\
        --calib-method stream-percentile --percentile 99.99 --op-types Conv,ConvTranspose --det-side 960
    # weights-only int8, no calibration
    python scripts/quantize_onnx.py --model models/onnx/track_a_rec.onnx --out models/onnx/track_a_rec_w8.onnx --mode dynamic

Calibration never uses the test photos: recognizers get synthetic line crops
(make_data_v2.py), detectors get synthetic boards made of those crops pasted on plain
or noisy backgrounds (--calib-boards). With --damaged (default 0.5) that share of the
calibration inputs is first damaged like a phone photo. The <out>.json copies the model's
settings and records how it was quantized.

stream-minmax / stream-percentile collect activation ranges one input at a time in two
passes (min/max, then a fixed 8192-bin histogram per tensor), so any number of crops of any
width fits in memory; ONNX Runtime's own percentile/entropy calibrators keep every activation
of every input and ran out of RAM. The ranges go to quantize_static through its calibration
cache.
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


def damage_crop(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """A line crop damaged like a phone photo: low resolution, blur, noise, low contrast, colour cast, JPEG."""
    import cv2
    h, w = img.shape[:2]
    s = rng.uniform(0.3, 0.6)
    img = cv2.resize(cv2.resize(img, (max(8, int(w * s)), max(8, int(h * s))), interpolation=cv2.INTER_AREA), (w, h))
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.6))
    x = img.astype(np.float32)
    x = (x - x.mean()) * rng.uniform(0.45, 1.0) + x.mean() + rng.uniform(-40, 40) \
        + np.array([rng.uniform(-25, 25) for _ in range(3)])
    x += np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(4, 14), x.shape)
    ok, enc = cv2.imencode(".jpg", np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(25, 60)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def damage_board(img: np.ndarray, rng: random.Random) -> np.ndarray:
    """A whole synthetic board damaged like a phone photo (milder than damage_crop)."""
    import cv2
    h, w = img.shape[:2]
    s = rng.uniform(0.45, 0.85)
    img = cv2.resize(cv2.resize(img, (int(w * s), int(h * s)), interpolation=cv2.INTER_AREA), (w, h))
    if rng.random() < 0.5:
        img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.6, 1.5))
    x = img.astype(np.float32)
    x = (x - x.mean()) * rng.uniform(0.5, 1.0) + x.mean() + rng.uniform(-35, 35)
    x += np.random.default_rng(rng.randint(0, 10**6)).normal(0, rng.uniform(3, 12), x.shape)
    ok, enc = cv2.imencode(".jpg", np.clip(x, 0, 255).astype(np.uint8), [cv2.IMWRITE_JPEG_QUALITY, rng.randint(30, 70)])
    return cv2.imdecode(enc, cv2.IMREAD_COLOR)


def stream_ranges(model_path: Path, op_types: list[str], name: str, inputs: list[np.ndarray],
                  percentile: Optional[float], bins: int = 8192):
    """Activation ranges for every tensor ONNX Runtime would calibrate for ``op_types``.

    Two passes, one input at a time: min/max, then a histogram over that fixed range.
    ``percentile`` None = min/max; else cut (100 - p) / 2 % of values at each end.
    """
    from onnxruntime.quantization import CalibrationMethod
    from onnxruntime.quantization.calibrate import TensorData, TensorsData, create_calibrator

    with tempfile.TemporaryDirectory() as tmp:
        cal = create_calibrator(Path(model_path), op_types, augmented_model_path=f"{tmp}/augmented.onnx",
                                calibrate_method=CalibrationMethod.Percentile)
        sess = cal.infer_session
        out_names = [o.name for o in sess.get_outputs()]
        keep = [i for i, n in enumerate(out_names) if n in cal.tensors_to_calibrate]
        lo = {out_names[i]: np.inf for i in keep}
        hi = {out_names[i]: -np.inf for i in keep}
        for x in inputs:
            outs = sess.run(None, {name: x})
            for i in keep:
                n = out_names[i]
                lo[n] = min(lo[n], float(outs[i].min()))
                hi[n] = max(hi[n], float(outs[i].max()))
        span = {n: max(hi[n] - lo[n], 1e-3 * max(1.0, abs(lo[n]))) for n in lo}
        hist = {n: np.zeros(bins) for n in lo}
        if percentile is not None:
            for x in inputs:
                outs = sess.run(None, {name: x})
                for i in keep:
                    n = out_names[i]
                    hist[n] += np.histogram(outs[i], bins=bins, range=(lo[n], lo[n] + span[n]))[0]
        del sess, cal
    data = {}
    for n in lo:
        a, b = lo[n], hi[n]
        if percentile is not None:
            cdf = np.cumsum(hist[n]) / hist[n].sum()
            edges = np.linspace(lo[n], lo[n] + span[n], bins + 1)
            cut = (100.0 - percentile) / 200.0
            a = max(edges[np.searchsorted(cdf, cut)], lo[n])
            b = min(edges[min(bins, np.searchsorted(cdf, 1 - cut) + 1)], hi[n])
        data[n] = TensorData(lowest=np.array(a, np.float32), highest=np.array(b, np.float32))
    return TensorsData(CalibrationMethod.MinMax, data)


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
                        fixed_shape: bool = False, damaged: float = 0.0, det_side: int = 1280,
                        rec_min_width: int = 0) -> list[np.ndarray]:
    """Preprocessed calibration inputs. ``fixed_shape``: every recognizer input 48 x 320 (wider crops
    squeezed), every detector input 960 x 960, because ONNX Runtime's histogram calibrators
    (percentile, entropy) stack activations and need equal shapes. ``damaged``: the last share of
    crops (recognizer) or every other board up to that share (detector) is damaged like a phone
    photo. ``rec_min_width``: pad crops to this width instead of the model's 320."""
    import cv2
    from indian_mirage.onnx_ocr import det_limits, det_normalize, det_resize, rec_resize_norm

    crops = [cv2.imread(str(p), cv2.IMREAD_COLOR) for p in images]
    crops = [c for c in crops if c is not None]
    if settings["kind"] == "rec":
        shape = list(settings.get("image_shape", [3, 48, 320]))
        if rec_min_width:
            shape[2] = rec_min_width
        if damaged:
            rng = random.Random(seed + 1)
            first = int(round(len(crops) * (1 - damaged)))
            crops = crops[:first] + [damage_crop(c, rng) for c in crops[first:]]
        if fixed_shape:
            crops = [cv2.resize(c, (shape[2], shape[1])) if c.shape[1] / c.shape[0] > shape[2] / shape[1] else c
                     for c in crops]
        return [rec_resize_norm(c, shape)[None] for c in crops]
    rng = random.Random(seed)
    out = []
    n_damaged = int(round(boards * damaged))
    for i in range(boards):
        board = synthetic_board(rng.sample(crops, min(len(crops), rng.randint(3, 12))), rng)
        if i % 2 == 1 and (i // 2) < n_damaged:
            board = damage_board(board, rng)
        if fixed_shape:
            board = cv2.resize(board, (960, 960))
        limit, kind = det_limits((board.shape[1], board.shape[0]), det_side)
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
    ap.add_argument("--calib-method", choices=["minmax", "percentile", "entropy", "stream-minmax", "stream-percentile"],
                    default="minmax", help="stream-*: our low-memory range collection (see above)")
    ap.add_argument("--percentile", type=float, default=99.99, help="for stream-percentile")
    ap.add_argument("--damaged", type=float, default=0.5, help="share of damaged calibration inputs (stream-*)")
    ap.add_argument("--activations", choices=["int8", "uint8"], default="int8",
                    help="activation type; int8 = S8S8, ONNX Runtime's recommended default")
    ap.add_argument("--op-types", default="", help="only quantize these ONNX ops, e.g. Conv (default: all supported)")
    ap.add_argument("--matmul-weights-only", action="store_true",
                    help="quantize only MatMuls with a constant input (not attention's activation x activation)")
    ap.add_argument("--det-side", type=int, default=1280, help="detector calibration: detection size (long side)")
    ap.add_argument("--rec-min-width", type=int, default=160, help="recognizer calibration: pad crops to this width")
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
            import onnx
            import onnxruntime as ort
            from onnxruntime.quantization.calibrate import save_tensors_data
            name = ort.InferenceSession(str(args.model), providers=["CPUExecutionProvider"]).get_inputs()[0].name
            stream = args.calib_method.startswith("stream-")
            tensors = calibration_tensors(settings, images, args.calib_boards, args.seed,
                                          fixed_shape=args.calib_method in ("percentile", "entropy"),
                                          damaged=args.damaged if stream else 0.0, det_side=args.det_side,
                                          rec_min_width=args.rec_min_width if stream else 0)
            op_types = [t for t in args.op_types.split(",") if t] or None
            nodes = None
            if args.matmul_weights_only:
                graph = onnx.load(str(prepped)).graph
                consts = {i.name for i in graph.initializer}
                wanted = set(op_types or [n.op_type for n in graph.node])
                nodes = [n.name for n in graph.node if n.op_type in wanted
                         and (n.op_type != "MatMul" or any(i in consts for i in n.input))]
            act = QuantType.QInt8 if args.activations == "int8" else QuantType.QUInt8
            common = dict(quant_format=QuantFormat.QDQ, activation_type=act, weight_type=QuantType.QInt8,
                          per_channel=args.per_channel, op_types_to_quantize=op_types, nodes_to_quantize=nodes)
            if stream:
                if not op_types:
                    ap.error("stream-* calibration needs --op-types")
                ranges = stream_ranges(prepped, op_types, name, tensors,
                                       args.percentile if args.calib_method == "stream-percentile" else None)
                cache = Path(tmp) / "ranges.json"
                save_tensors_data(ranges, cache)
                quantize_static(str(prepped), str(args.out), None, calibrate_method=CalibrationMethod.MinMax,
                                calibration_cache_path=cache, **common)
            else:
                method = {"minmax": CalibrationMethod.MinMax, "percentile": CalibrationMethod.Percentile,
                          "entropy": CalibrationMethod.Entropy}[args.calib_method]
                quantize_static(str(prepped), str(args.out), Feeder(name, tensors), calibrate_method=method, **common)
            info = {"mode": "static QDQ", "weights": "int8", "activations": args.activations,
                    "calibration": args.calib_method, "op_types": op_types or "all",
                    "matmul_weights_only": args.matmul_weights_only, "calib_images": str(args.calib_images),
                    "calib_inputs": len(tensors), "seed": args.seed}
            if stream:
                info.update(damaged=args.damaged, det_side=args.det_side if settings["kind"] == "det" else None,
                            rec_min_width=args.rec_min_width if settings["kind"] == "rec" else None)
                if args.calib_method == "stream-percentile":
                    info["percentile"] = args.percentile
    info["per_channel"] = args.per_channel
    out_settings = {**settings, "onnx_file": args.out.name, "onnx_mb": round(args.out.stat().st_size / 1e6, 2),
                    "quantized_from": args.model.name, "quantization": info}
    args.out.with_suffix(".json").write_text(json.dumps(out_settings, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.out} ({out_settings['onnx_mb']} MB, from {settings.get('onnx_mb')} MB): {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
