#!/usr/bin/env python3
"""Phase 2: turn a PaddleOCR inference model (detector or recognizer) into ONNX for our own pipeline.

    python scripts/export_onnx.py --model-dir models/track_a --out models/onnx/track_a_rec.onnx
    python scripts/export_onnx.py --model-dir models/PP-OCRv6_small_det --out models/onnx/v6_small_det.onnx

Writes <out>.onnx and <out>.json: what the pipeline needs from the model's inference.yml
(the recognizer's characters; the detector's box settings), so the phone app and
src/indian_mirage/onnx_ocr.py need no Paddle and no YAML at run time.

Needs paddle2onnx 2.x, which has wheels only up to Python 3.12 (December 2026); the
pipeline itself runs on any Python with onnxruntime. --check also needs paddlepaddle:
it feeds the same random inputs to Paddle and to ONNX Runtime and prints the largest
difference.

Paddle 3.3 can save a fused ``linear_v2`` operator (seen in our Track A export from a
Kaggle GPU) that paddle2onnx 2.1.0 does not know. It is x @ W + b, so it is rewritten
as matmul + add in a copy of the program before converting (same outputs, checked).
"""

from __future__ import annotations

import argparse
import copy
import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional


def rewrite_linear_v2(program: dict) -> int:
    """Replace every pd_op.linear_v2 in a PIR JSON program by matmul + add, in place; returns the count."""
    max_id = 0

    def scan(obj):
        nonlocal max_id
        if isinstance(obj, dict):
            if isinstance(obj.get("%"), int):
                max_id = max(max_id, obj["%"])
            for v in obj.values():
                scan(v)
        elif isinstance(obj, list):
            for v in obj:
                scan(v)

    scan(program)
    count = 0
    for region in program["program"]["regions"]:
        for block in region["blocks"]:
            new_ops = []
            for op in block["ops"]:
                if op.get("#") != "1.linear_v2":
                    new_ops.append(op)
                    continue
                attrs = {a["N"]: a["AT"]["D"] for a in op["A"]}
                if attrs.get("transpose_weight"):
                    raise ValueError("linear_v2 with transpose_weight=true is not handled")
                x, w, b = op["I"]
                out = op["O"][0]
                max_id += 1
                struct = [a for a in op["A"] if a["N"] == "struct_name"]
                new_ops.append({"#": "1.matmul",
                                "A": [{"AT": {"#": "0.a_bool", "D": False}, "N": "transpose_x"},
                                      {"AT": {"#": "0.a_bool", "D": False}, "N": "transpose_y"}] + struct,
                                "I": [x, w], "O": [{"%": max_id, "TT": copy.deepcopy(out["TT"])}],
                                "OA": copy.deepcopy(op["OA"])})
                new_ops.append({"#": "1.add", "A": copy.deepcopy(struct), "I": [{"%": max_id}, b], "O": [out],
                                "OA": copy.deepcopy(op["OA"])})
                count += 1
            block["ops"] = new_ops
    return count


def constants_to_initializers(model) -> tuple[int, int]:
    """paddle2onnx stores weights as Constant nodes (+ Identity). Make them graph initializers.

    ONNX Runtime's quantizer only quantizes weights that are initializers; without this
    an "int8" model keeps float weights and only gains quantize/dequantize nodes.
    Returns (constants moved, identities removed).
    """
    from onnx import helper, numpy_helper

    graph = model.graph
    inits = {i.name for i in graph.initializer}
    moved = removed = 0
    keep = []
    for node in graph.node:
        if node.op_type == "Constant" and len(node.output) == 1:
            attr = {a.name: a for a in node.attribute}
            if "value" in attr:
                tensor = attr["value"].t
                tensor.name = node.output[0]
                graph.initializer.append(tensor)
                inits.add(node.output[0])
                moved += 1
                continue
        keep.append(node)
    # Identity(initializer) -> a renamed copy of the initializer
    by_name = {i.name: i for i in graph.initializer}
    graph_outputs = {o.name for o in graph.output}
    final = []
    for node in keep:
        if (node.op_type == "Identity" and node.input[0] in by_name and node.output[0] not in graph_outputs):
            arr = numpy_helper.to_array(by_name[node.input[0]])
            graph.initializer.append(numpy_helper.from_array(arr, node.output[0]))
            removed += 1
            continue
        final.append(node)
    del graph.node[:]
    graph.node.extend(final)
    # drop initializers nothing uses any more
    used = {i for n in graph.node for i in n.input} | graph_outputs
    unused = [i for i in graph.initializer if i.name not in used]
    for i in unused:
        graph.initializer.remove(i)
    return moved, removed


def model_settings(yml: dict) -> dict:
    """What the ONNX pipeline needs from a PaddleOCR inference.yml."""
    name = yml.get("Global", {}).get("model_name", "")
    post = yml.get("PostProcess", {})
    img_mode = "BGR"  # PaddleX reads with DecodeImage's img_mode: BGR means crops go in as OpenCV loads them
    for op in yml.get("PreProcess", {}).get("transform_ops", []):
        if "DecodeImage" in op:
            img_mode = (op["DecodeImage"] or {}).get("img_mode", "BGR")
    out = {"model_name": name, "post_process": post.get("name"), "img_mode": img_mode}
    if post.get("name") == "CTCLabelDecode":
        shape = [3, 48, 320]
        for op in yml.get("PreProcess", {}).get("transform_ops", []):
            if "RecResizeImg" in op:
                shape = list(op["RecResizeImg"]["image_shape"])
        out.update(kind="rec", characters=list(post["character_dict"]),
                   use_space_char=bool(post.get("use_space_char", True)), image_shape=shape)
    elif post.get("name") == "DBPostProcess":
        norm = {}
        for op in yml.get("PreProcess", {}).get("transform_ops", []):
            if "NormalizeImage" in op:
                norm = op["NormalizeImage"] or {}
        scale = norm.get("scale", 1 / 255)
        if isinstance(scale, str):  # "1./255." in the yml
            num, den = scale.split("/")
            scale = float(num) / float(den)
        out.update(kind="det", mean=list(norm.get("mean", [0.485, 0.456, 0.406])),
                   std=list(norm.get("std", [0.229, 0.224, 0.225])), scale=float(scale),
                   max_candidates=int(post.get("max_candidates", 1000)),
                   use_dilation=bool(post.get("use_dilation", False)),
                   score_mode=post.get("score_mode", "fast"), box_type=post.get("box_type", "quad"),
                   model_thresh=post.get("thresh"), model_box_thresh=post.get("box_thresh"),
                   model_unclip_ratio=post.get("unclip_ratio"))
    else:
        raise ValueError(f"unknown PostProcess {post.get('name')!r} in {name}")
    return out


def check_against_paddle(model_dir: Path, onnx_file: Path, kind: str) -> float:
    """Largest |Paddle - ONNX Runtime| output difference on random inputs."""
    import numpy as np
    import onnxruntime as ort
    import paddle.inference as pi

    config = pi.Config(str(model_dir / "inference.json"), str(model_dir / "inference.pdiparams"))
    config.disable_gpu()
    config.disable_mkldnn()  # oneDNN fails on these models in PaddlePaddle 3.3 (ConvertPirAttribute2RuntimeAttribute)
    predictor = pi.create_predictor(config)
    sess = ort.InferenceSession(str(onnx_file), providers=["CPUExecutionProvider"])
    shapes = ([(1, 3, 48, 320), (2, 3, 48, 640), (1, 3, 48, 1600)] if kind == "rec"
              else [(1, 3, 320, 320), (1, 3, 640, 480)])
    rng = np.random.default_rng(0)
    worst = 0.0
    for shape in shapes:
        x = rng.uniform(-1, 1, shape).astype("float32")
        handle = predictor.get_input_handle(predictor.get_input_names()[0])
        handle.reshape(x.shape)
        handle.copy_from_cpu(x)
        predictor.run()
        ref = predictor.get_output_handle(predictor.get_output_names()[0]).copy_to_cpu()
        got = sess.run(None, {sess.get_inputs()[0].name: x})[0]
        worst = max(worst, float(np.abs(ref - got).max()))
    return worst


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model-dir", required=True, type=Path, help="folder with inference.json/.pdiparams/.yml")
    ap.add_argument("--out", required=True, type=Path, help="the .onnx file to write")
    ap.add_argument("--opset", type=int, default=14)
    ap.add_argument("--check", action="store_true", help="compare with Paddle on random inputs (needs paddle)")
    args = ap.parse_args(argv)

    import yaml
    import paddle2onnx

    model_dir = args.model_dir
    for f in ("inference.json", "inference.pdiparams", "inference.yml"):
        if not (model_dir / f).exists():
            print(f"missing {model_dir / f}", file=sys.stderr)
            return 1
    settings = model_settings(yaml.safe_load((model_dir / "inference.yml").read_text(encoding="utf-8")))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        program = json.loads((model_dir / "inference.json").read_text(encoding="utf-8"))
        rewritten = rewrite_linear_v2(program)
        (work / "inference.json").write_text(json.dumps(program, separators=(",", ":")), encoding="utf-8")
        shutil.copy(model_dir / "inference.pdiparams", work / "inference.pdiparams")
        print(f"{settings['model_name']} ({settings['kind']}): {rewritten} linear_v2 ops rewritten")
        paddle2onnx.export(str(work / "inference.json"), str(work / "inference.pdiparams"), str(args.out),
                           opset_version=args.opset, enable_onnx_checker=True, optimize_tool="None")
        import onnx
        model = onnx.load(str(args.out))
        moved, removed = constants_to_initializers(model)
        onnx.checker.check_model(model)
        onnx.save(model, str(args.out))
        print(f"{moved} constants made initializers, {removed} identity nodes removed")
        if args.check:
            settings["check_max_abs_diff"] = check_against_paddle(work, args.out, settings["kind"])
            print(f"Paddle vs ONNX Runtime, random inputs: max |diff| {settings['check_max_abs_diff']:.2e}")
    settings.update(onnx_file=args.out.name, onnx_mb=round(args.out.stat().st_size / 1e6, 2), opset=args.opset,
                    source=str(model_dir), linear_v2_rewritten=rewritten)
    args.out.with_suffix(".json").write_text(json.dumps(settings, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"Saved {args.out} ({settings['onnx_mb']} MB) and {args.out.with_suffix('.json').name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
