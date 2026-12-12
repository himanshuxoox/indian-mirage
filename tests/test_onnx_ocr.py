"""Unit tests for the Phase 2 ONNX pipeline, export and int8 helpers. Run: python -m pytest -q

Comparisons with PaddleX run only where PaddleX is installed; the rest needs numpy,
opencv, onnx, onnxruntime and pyclipper.
"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

cv2 = pytest.importorskip("cv2")


def _rng(seed=0):
    return np.random.default_rng(seed)


# ---------- detection pieces ----------
def test_det_limits_follow_the_cache_detections_rule():
    from baseline_paddleocr import det_size_kwargs
    from indian_mirage.onnx_ocr import det_limits
    for size in [(4000, 3000), (1281, 500), (1280, 960), (900, 700), (300, 2000)]:
        kw = det_size_kwargs(size, 1280)
        expected = (kw["text_det_limit_side_len"], kw["text_det_limit_type"]) if kw else (64, "min")
        assert det_limits(size, 1280) == expected


def test_det_resize_rounds_to_32_and_keeps_ratio():
    from indian_mirage.onnx_ocr import det_resize
    img = np.zeros((3000, 4000, 3), np.uint8)
    out, rh, rw = det_resize(img, 1280, "max")
    assert out.shape[:2] == (960, 1280) and abs(rh - 960 / 3000) < 1e-9 and abs(rw - 1280 / 4000) < 1e-9
    small = np.zeros((70, 100, 3), np.uint8)
    out, _, _ = det_resize(small, 64, "min")
    assert out.shape[0] % 32 == 0 and out.shape[1] % 32 == 0
    same = np.zeros((64, 96, 3), np.uint8)
    out, rh, rw = det_resize(same, 64, "min")
    assert out is same and rh == rw == 1.0


def test_det_pieces_match_paddlex_when_installed():
    procs = pytest.importorskip("paddlex.inference.models.text_detection.processors")
    sort_mod = pytest.importorskip("paddlex.inference.pipelines.components.common.sort_boxes")
    pytest.importorskip("pyclipper")
    from indian_mirage.onnx_ocr import db_boxes, det_normalize, det_resize, sort_quad_boxes
    rng = _rng(1)
    # resize
    resizer = procs.DetResizeForTest(limit_side_len=64, limit_type="min")
    for h, w in [(3000, 4000), (700, 900), (1250, 333), (40, 20)]:
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        for limit, kind in [(1280, "max"), (64, "min"), (960, "max")]:
            theirs, _ = resizer.resize_image_type0(img, limit, kind, 4000)
            ours, _, _ = det_resize(img, limit, kind)
            assert np.array_equal(theirs, ours)
    # normalise (PaddleX gives H x W x C, we give 1 x C x H x W)
    img = rng.integers(0, 255, (64, 96, 3), dtype=np.uint8)
    norm = procs.NormalizeImage(scale="1./255.", mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225], order="hwc")
    assert np.array_equal(norm([img])[0].transpose(2, 0, 1)[None],
                          det_normalize(img, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225], 1 / 255))
    # DB post-processing on maps with text-like blobs
    post = procs.DBPostProcess(thresh=0.3, box_thresh=0.6, unclip_ratio=1.5, max_candidates=1000)
    for seed in range(5):
        r = _rng(seed)
        pred = (r.random((320, 480)) * 0.2).astype(np.float32)
        for _ in range(12):
            y, x = r.integers(0, 300), r.integers(0, 440)
            pred[y:y + r.integers(4, 20), x:x + r.integers(6, 60)] = r.uniform(0.5, 1.0)
        theirs, tscores = post.process(pred[None], np.array([1500, 2000, 320 / 1500, 480 / 2000]), 0.3, 0.6, 1.5)
        ours, oscores = db_boxes(pred, 2000, 1500, 0.3, 0.6, 1.5)
        assert np.array_equal(np.array(theirs), np.array(ours)) and np.allclose(tscores, oscores)
    # box order
    boxes = [np.array(sorted_box) for sorted_box in
             (r.integers(0, 500, (4, 2)).astype(np.int16) for _ in range(30))]
    theirs = sort_mod.SortQuadBoxes()(boxes)
    assert all(np.array_equal(a, b) for a, b in zip(theirs, sort_quad_boxes(boxes)))


# ---------- recognition pieces ----------
def test_rec_resize_norm_shapes_and_values():
    from indian_mirage.onnx_ocr import rec_resize_norm, stack_padded
    narrow = np.full((30, 60, 3), 255, np.uint8)
    out = rec_resize_norm(narrow)
    assert out.shape == (3, 48, 320) and np.allclose(out[:, :, :96], 1.0) and np.all(out[:, :, 96:] == 0)
    wide = np.zeros((20, 400, 3), np.uint8)
    assert rec_resize_norm(wide).shape == (3, 48, 960)
    huge = np.zeros((10, 1000, 3), np.uint8)
    assert rec_resize_norm(huge).shape == (3, 48, 3200)
    batch = stack_padded([rec_resize_norm(narrow), rec_resize_norm(wide)])
    assert batch.shape == (2, 3, 48, 960) and np.all(batch[0, :, :, 320:] == 0)


def test_rec_resize_norm_matches_paddlex_when_installed():
    procs = pytest.importorskip("paddlex.inference.models.text_recognition.processors")
    from indian_mirage.onnx_ocr import rec_resize_norm
    op = procs.OCRReisizeNormImg(rec_image_shape=[3, 48, 320])
    rng = _rng(2)
    for h, w in [(30, 60), (48, 320), (20, 400), (71, 1000), (10, 1000), (100, 30)]:
        img = rng.integers(0, 255, (h, w, 3), dtype=np.uint8)
        assert np.array_equal(op([img])[0], rec_resize_norm(img))


def test_ctc_decode_merges_repeats_and_drops_blank():
    from indian_mirage.onnx_ocr import ctc_decode
    chars = ["blank", "क", "ा", " "]
    seq = [1, 1, 0, 1, 2, 2, 0, 0, 3]  # क क _ क ा ा _ _ space -> "कका "
    probs = np.full((1, len(seq), 4), 0.01, np.float32)
    for t, c in enumerate(seq):
        probs[0, t, c] = 0.9 if c else 0.97
    text, score = ctc_decode(probs, chars)[0]
    assert text == "कका " and abs(score - 0.9) < 1e-6
    empty = np.zeros((1, 3, 4), np.float32)
    empty[0, :, 0] = 1
    assert ctc_decode(empty, chars)[0] == ("", 0.0)


# ---------- tiny ONNX models, so the classes run without real weights ----------
def _save(model, path: Path, settings: dict) -> Path:
    import onnx
    onnx.save(model, str(path))
    path.with_suffix(".json").write_text(json.dumps(settings), encoding="utf-8")
    return path


def _tiny_det(tmp_path: Path) -> Path:
    """prob = sigmoid(20 * (0.2 - mean over channels)): dark pixels are 'text'."""
    from onnx import TensorProto, helper
    nodes = [helper.make_node("ReduceMean", ["x"], ["m"], axes=[1], keepdims=1),
             helper.make_node("Sub", ["c", "m"], ["d"]),
             helper.make_node("Mul", ["d", "k"], ["z"]),
             helper.make_node("Sigmoid", ["z"], ["y"])]
    graph = helper.make_graph(
        nodes, "det", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, "h", "w"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", 1, "h", "w"])],
        [helper.make_tensor("c", TensorProto.FLOAT, [1], [-1.5]), helper.make_tensor("k", TensorProto.FLOAT, [1], [20.0])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    return _save(model, tmp_path / "det.onnx", {"kind": "det", "model_name": "tiny_det", "mean": [0.485, 0.456, 0.406],
                                                "std": [0.229, 0.224, 0.225], "scale": 1 / 255, "max_candidates": 1000})


def _tiny_rec(tmp_path: Path, n_chars: int = 3) -> Path:
    """One CTC step per 4 px; class scores from the column means through a fixed matrix."""
    from onnx import TensorProto, helper
    classes = n_chars + 2  # blank + chars + space
    w = _rng(3).normal(0, 3, (3, classes)).astype(np.float32)
    nodes = [helper.make_node("AveragePool", ["x"], ["p"], kernel_shape=[48, 4], strides=[48, 4]),
             helper.make_node("Squeeze", ["p", "ax"], ["s"]),
             helper.make_node("Transpose", ["s"], ["t"], perm=[0, 2, 1]),
             helper.make_node("MatMul", ["t", "W"], ["l"]),
             helper.make_node("Softmax", ["l"], ["y"], axis=-1)]
    graph = helper.make_graph(
        nodes, "rec", [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", 3, 48, "w"])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["n", "t", classes])],
        [helper.make_tensor("ax", TensorProto.INT64, [1], [2]),
         helper.make_tensor("W", TensorProto.FLOAT, [3, classes], w.flatten().tolist())])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)], ir_version=9)
    return _save(model, tmp_path / "rec.onnx", {"kind": "rec", "model_name": "tiny_rec", "img_mode": "BGR",
                                                "characters": ["क", "ख", "ग"][:n_chars], "use_space_char": True,
                                                "image_shape": [3, 48, 320]})


def test_onnx_pipeline_runs_end_to_end(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("pyclipper")
    from indian_mirage.onnx_ocr import OnnxOCR, OnnxRecognizer
    photo = np.full((900, 1600, 3), 230, np.uint8)
    cv2.rectangle(photo, (100, 100), (700, 160), (10, 10, 10), -1)      # two dark "lines"
    cv2.rectangle(photo, (120, 400), (1400, 470), (20, 20, 20), -1)
    ocr = OnnxOCR(_tiny_det(tmp_path), _tiny_rec(tmp_path), det_max_side=1280, rec_batch_size=1)
    out = ocr(photo)
    assert len(out["boxes"]) == 2
    top, bottom = out["boxes"]
    assert top["box"][0][1] < bottom["box"][0][1]  # sorted top to bottom
    assert all(0 <= x <= 1600 and 0 <= y <= 900 for b in out["boxes"] for x, y in b["box"])
    from indian_mirage.layout import reading_order
    assert out["lines"] == reading_order([b["box"] for b in out["boxes"]], [b["text"] for b in out["boxes"]])
    assert out["text"] == " ".join(out["lines"])
    for key in ("det_model_ms", "rec_model_ms", "total_ms"):
        assert out["timing_ms"][key] >= 0
    assert out["timing_ms"]["det_input"] == [704, 1280]  # 720 rounds to 704 (round half to even)
    # batch size does not change readings of crops that need no padding
    rec1, rec6 = OnnxRecognizer(tmp_path / "rec.onnx", 1), OnnxRecognizer(tmp_path / "rec.onnx", 6)
    crops = [_rng(i).integers(0, 255, (48, 320, 3), dtype=np.uint8) for i in range(7)]
    assert rec1(crops) == rec6(crops)
    with pytest.raises(ValueError):
        OnnxRecognizer(tmp_path / "det.onnx")


def test_eval_pipeline_scores_and_compares(tmp_path):
    pytest.importorskip("onnxruntime")
    pytest.importorskip("onnx")
    pytest.importorskip("pyclipper")
    import eval_pipeline
    from indian_mirage.onnx_ocr import OnnxOCR
    photos = tmp_path / "photos"
    photos.mkdir()
    img = np.full((400, 700, 3), 230, np.uint8)
    cv2.rectangle(img, (50, 50), (600, 110), (10, 10, 10), -1)
    cv2.imwrite(str(photos / "a.jpg"), img)
    (photos / "a.txt").write_text("कख\n", encoding="utf-8")
    det, rec = _tiny_det(tmp_path), _tiny_rec(tmp_path)
    expected = OnnxOCR(det, rec)(cv2.imread(str(photos / "a.jpg")))
    boxes = tmp_path / "boxes"
    boxes.mkdir()
    (boxes / "a.json").write_text(json.dumps({"polys": [b["box"] for b in expected["boxes"]],
                                              "paddle_texts": [b["text"] for b in expected["boxes"]]}),
                                  encoding="utf-8")
    out = tmp_path / "out"
    assert eval_pipeline.main(["--images", str(photos), "--det-model", str(det), "--rec-model", str(rec),
                               "--out-dir", str(out), "--compare-boxes", str(boxes), "--save-json"]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["compare"]["photos_same_boxes"] == 1 and summary["images"] == 1
    assert (out / "json" / "a.json").exists() and (out / "results.csv").exists()


# ---------- export and int8 helpers ----------
def test_rewrite_linear_v2_into_matmul_and_add():
    from export_onnx import rewrite_linear_v2
    tt = {"#": "0.t_dtensor", "D": [{"#": "0.t_f32"}, [-1, 4], "NCHW", [], 0]}
    program = {"program": {"regions": [{"blocks": [{"ops": [
        {"#": "1.data", "O": [{"%": 3, "TT": tt}]},
        {"#": "1.linear_v2", "A": [{"AT": {"#": "0.a_bool", "D": False}, "N": "transpose_weight"},
                                   {"AT": {"#": "0.a_str", "D": "/L/"}, "N": "struct_name"}],
         "I": [{"%": 3}, {"%": 2}, {"%": 1}], "O": [{"%": 5, "TT": tt}], "OA": []},
        {"#": "1.fetch", "I": [{"%": 5}], "O": [{"%": 6, "TT": tt}]}]}]}]}}
    assert rewrite_linear_v2(program) == 1
    ops = program["program"]["regions"][0]["blocks"][0]["ops"]
    assert [o["#"] for o in ops] == ["1.data", "1.matmul", "1.add", "1.fetch"]
    matmul, add = ops[1], ops[2]
    assert matmul["I"] == [{"%": 3}, {"%": 2}] and matmul["O"][0]["%"] == 7
    assert add["I"] == [{"%": 7}, {"%": 1}] and add["O"][0]["%"] == 5


def test_model_settings_from_inference_yml():
    from export_onnx import model_settings
    rec = model_settings({"Global": {"model_name": "r"}, "PreProcess": {"transform_ops": [
        {"DecodeImage": {"channel_first": False, "img_mode": "BGR"}},
        {"RecResizeImg": {"image_shape": [3, 48, 320]}}]},
        "PostProcess": {"name": "CTCLabelDecode", "character_dict": ["क", "a"]}})
    assert rec["kind"] == "rec" and rec["characters"] == ["क", "a"] and rec["img_mode"] == "BGR"
    det = model_settings({"Global": {"model_name": "d"}, "PreProcess": {"transform_ops": [
        {"NormalizeImage": {"mean": [0.5, 0.5, 0.5], "std": [0.5, 0.5, 0.5], "scale": "1./255.", "order": "hwc"}}]},
        "PostProcess": {"name": "DBPostProcess", "thresh": 0.2, "box_thresh": 0.45, "max_candidates": 3000}})
    assert det["kind"] == "det" and abs(det["scale"] - 1 / 255) < 1e-12 and det["max_candidates"] == 3000
    with pytest.raises(ValueError):
        model_settings({"PostProcess": {"name": "Other"}})


def test_constants_to_initializers_and_int8_weights(tmp_path):
    onnx = pytest.importorskip("onnx")
    ort = pytest.importorskip("onnxruntime")
    from onnx import TensorProto, helper, numpy_helper
    from export_onnx import constants_to_initializers
    from quantize_onnx import int8_weights
    w = _rng(4).normal(0, 1, (8, 3, 3, 3)).astype(np.float32)
    nodes = [helper.make_node("Constant", [], ["w0"], value=numpy_helper.from_array(w, "w0")),
             helper.make_node("Identity", ["w0"], ["w"]),
             helper.make_node("Conv", ["x", "w"], ["y"], pads=[1, 1, 1, 1])]
    graph = helper.make_graph(nodes, "g", [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 16, 16])],
                              [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 8, 16, 16])])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 14)], ir_version=9)
    x = _rng(5).normal(0, 1, (1, 3, 16, 16)).astype(np.float32)
    ref = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert constants_to_initializers(model) == (1, 1)
    onnx.checker.check_model(model)
    assert [n.op_type for n in model.graph.node] == ["Conv"] and model.graph.initializer[0].name == "w"
    assert int8_weights(model, min_size=10) == 1
    onnx.checker.check_model(model)
    q = next(i for i in model.graph.initializer if i.name == "w_int8")
    assert numpy_helper.to_array(q).dtype == np.int8
    got = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"]).run(None, {"x": x})[0]
    assert np.abs(got - ref).max() < 0.05 * np.abs(ref).max()
