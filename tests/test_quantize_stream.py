"""scripts/quantize_onnx.py: low-memory range collection and static int8 through the calibration cache."""

import random
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

onnx = pytest.importorskip("onnx")
ort = pytest.importorskip("onnxruntime")

from quantize_onnx import damage_board, damage_crop, stream_ranges  # noqa: E402


def _conv_model(path: Path) -> None:
    from onnx import TensorProto, helper, numpy_helper
    rng = np.random.default_rng(0)
    w = numpy_helper.from_array(rng.normal(0, 0.5, (4, 3, 3, 3)).astype(np.float32), "w")
    b = numpy_helper.from_array(np.zeros(4, np.float32), "b")
    node = helper.make_node("Conv", ["x", "w", "b"], ["y"], pads=[1, 1, 1, 1], name="conv")
    graph = helper.make_graph([node], "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, None, None])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 4, None, None])], [w, b])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)])
    model.ir_version = 9
    onnx.save(model, str(path))


def test_ranges_minmax_and_percentile(tmp_path):
    path = tmp_path / "conv.onnx"
    _conv_model(path)
    rng = np.random.default_rng(1)
    xs = [rng.normal(0, 1, (1, 3, 8, w)).astype(np.float32) for w in (8, 12, 20)]  # widths differ
    full = stream_ranges(path, ["Conv"], "x", xs, None).data
    assert set(full) >= {"x", "y"}
    assert full["x"].lowest == pytest.approx(min(float(x.min()) for x in xs))
    assert full["x"].highest == pytest.approx(max(float(x.max()) for x in xs))
    cut = stream_ranges(path, ["Conv"], "x", xs, 99.0).data
    assert full["x"].lowest <= cut["x"].lowest < cut["x"].highest <= full["x"].highest
    assert cut["x"].highest < full["x"].highest


def test_static_int8_through_cache(tmp_path):
    from onnxruntime.quantization import CalibrationMethod, QuantFormat, QuantType, quantize_static
    from onnxruntime.quantization.calibrate import save_tensors_data
    path, out, cache = tmp_path / "conv.onnx", tmp_path / "conv_q8.onnx", tmp_path / "ranges.json"
    _conv_model(path)
    rng = np.random.default_rng(2)
    xs = [rng.normal(0, 1, (1, 3, 8, 8)).astype(np.float32) for _ in range(8)]
    save_tensors_data(stream_ranges(path, ["Conv"], "x", xs, None), cache)
    quantize_static(str(path), str(out), None, quant_format=QuantFormat.QDQ, activation_type=QuantType.QInt8,
                    weight_type=QuantType.QInt8, per_channel=True, op_types_to_quantize=["Conv"],
                    calibrate_method=CalibrationMethod.MinMax, calibration_cache_path=cache)
    ops = {n.op_type for n in onnx.load(str(out)).graph.node}
    assert {"QuantizeLinear", "DequantizeLinear", "Conv"} <= ops
    f = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    q = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    a, b = f.run(None, {"x": xs[0]})[0], q.run(None, {"x": xs[0]})[0]
    assert np.abs(a - b).max() < 0.1 * np.abs(a).max()


def test_damage_keeps_shape_and_type():
    rng = random.Random(0)
    crop = np.full((40, 200, 3), 200, np.uint8)
    crop[10:30, 20:180] = 30
    board = np.full((300, 400, 3), 120, np.uint8)
    for img, fn in ((crop, damage_crop), (board, damage_board)):
        out = fn(img, rng)
        assert out.shape == img.shape and out.dtype == np.uint8
        assert not np.array_equal(out, img)
