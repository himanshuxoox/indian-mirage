"""Unit tests for Phase 2: detector choice, orientation step, detector timing. Run: python -m pytest -q"""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

cv2 = pytest.importorskip("cv2")


def _test_image(h=120, w=240, seed=0):
    return np.random.default_rng(seed).integers(1, 256, (h, w, 3), dtype=np.uint8)


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ---------- which models the pipeline gets ----------
def test_pipeline_model_kwargs_baseline_is_unchanged():
    from baseline_paddleocr import pipeline_model_kwargs
    assert pipeline_model_kwargs("hi", "PP-OCRv5") == {"lang": "hi", "ocr_version": "PP-OCRv5",
                                                       "use_textline_orientation": False}
    assert pipeline_model_kwargs("hi", None) == {"lang": "hi", "use_textline_orientation": False}


def test_pipeline_model_kwargs_names_both_models_when_one_is_given():
    from baseline_paddleocr import pipeline_model_kwargs
    kw = pipeline_model_kwargs("hi", "PP-OCRv5", det_model="PP-OCRv6_tiny_det")
    # lang would be ignored by PaddleOCR, so the Hindi recognizer is named explicitly
    assert kw == {"text_detection_model_name": "PP-OCRv6_tiny_det",
                  "text_recognition_model_name": "devanagari_PP-OCRv5_mobile_rec",
                  "use_textline_orientation": False}
    kw = pipeline_model_kwargs("hi", "PP-OCRv5", rec_model_dir=Path("models/track_a"))
    assert kw["text_detection_model_name"] == "PP-OCRv5_server_det"
    assert kw["text_recognition_model_dir"] == str(Path("models/track_a")) and "lang" not in kw


def test_pipeline_model_kwargs_orientation_step():
    from baseline_paddleocr import pipeline_model_kwargs
    kw = pipeline_model_kwargs("hi", "PP-OCRv5", textline_ori_model="PP-LCNet_x0_25_textline_ori")
    assert kw["use_textline_orientation"] is True and kw["lang"] == "hi"
    assert kw["textline_orientation_model_name"] == "PP-LCNet_x0_25_textline_ori"


def test_run_paddle_ocr_collects_orientation_angles(tmp_path):
    from PIL import Image
    from baseline_paddleocr import run_paddle_ocr

    class FakeRes:
        def __init__(self, data):
            self.json = {"res": data}

    class FakeOCR:
        def predict(self, path, **kwargs):
            polys = [np.array(_rect(1, 2, 30, 12)), np.array(_rect(1, 20, 30, 32))]
            return [FakeRes({"rec_texts": ["क", "ख"], "rec_scores": [0.5, 0.6], "rec_polys": polys,
                             "dt_polys": polys, "textline_orientation_angles": [np.int64(1), 0]})]

    path = tmp_path / "small.jpg"
    Image.new("RGB", (100, 50), "white").save(path)
    out = run_paddle_ocr(FakeOCR(), path)
    assert out["angles"] == [1, 0] and all(type(a) is int for a in out["angles"])


# ---------- the 180° turn ----------
def test_apply_orientation_turns_like_the_pipeline():
    from indian_mirage.crops import apply_orientation, rotate_like_paddlex
    crop = _test_image(20, 50)
    assert apply_orientation(crop, 0) is crop and apply_orientation(crop, -1) is crop
    turned = apply_orientation(crop, 1)
    assert turned.shape == crop.shape
    # PaddleX's 180° warp: a flip shifted by one pixel, black first row and column
    assert (turned[0] == 0).all() and (turned[:, 0] == 0).all()
    assert np.array_equal(turned[1:, 1:], np.rot90(crop, 2)[:-1, :-1])
    assert np.array_equal(rotate_like_paddlex(crop, 0), crop)
    with pytest.raises(ValueError):
        rotate_like_paddlex(crop, 360)


def test_rotate_like_paddlex_matches_paddlex_when_installed():
    warp = pytest.importorskip("paddlex.inference.pipelines.components.common.warp_image")
    from indian_mirage.crops import rotate_like_paddlex
    for seed, (h, w) in enumerate([(1, 1), (7, 300), (48, 33), (31, 90)]):
        img = _test_image(h, w, seed)
        for angle in (0, 90, 180):
            assert np.array_equal(rotate_like_paddlex(img, angle), warp.rotate_image(img, angle))


# ---------- cache with angles ----------
def _ocr_out(angles=None):
    out = {"rec_polys": [_rect(120, 60, 220, 90), _rect(10, 10, 110, 40)],
           "rec_texts": ["दूसरी लाइन", "पहली"], "rec_scores": [0.9, 0.8]}
    if angles is not None:
        out["angles"] = angles
    return out


def test_cache_photo_stores_turned_crops_and_angles(tmp_path):
    from indian_mirage.crops import apply_orientation, crop_quad
    from indian_mirage.fixed_det import cache_photo, load_cache, load_crops
    img = _test_image()
    entry = cache_photo(tmp_path, "shop_002.jpg", img, _ocr_out(angles=[1, 0]))
    assert entry.angles == [1, 0]
    loaded = load_cache(tmp_path)[0]
    assert loaded.angles == [1, 0]
    crops = load_crops(tmp_path, loaded)
    polys = _ocr_out()["rec_polys"]
    assert np.array_equal(crops[0], apply_orientation(crop_quad(img, polys[0]), 1))
    assert not np.array_equal(crops[0], crop_quad(img, polys[0]))
    assert np.array_equal(crops[1], crop_quad(img, polys[1]))


def test_cache_photo_without_angles_and_old_cache_files(tmp_path):
    from indian_mirage.fixed_det import cache_photo, load_cache
    entry = cache_photo(tmp_path, "a.jpg", _test_image(), _ocr_out())
    assert entry.angles == []
    # a Phase 1 cache file has no "angles" key and must still load
    path = tmp_path / "boxes" / "a.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    data.pop("angles")
    path.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
    assert load_cache(tmp_path)[0].angles == []
    with pytest.raises(ValueError):
        cache_photo(tmp_path, "b.jpg", _test_image(), _ocr_out(angles=[1]))


def test_cache_detections_passes_models_and_counts_turned_crops(tmp_path, monkeypatch):
    import cache_detections
    photos = tmp_path / "photos"
    photos.mkdir()
    for i, name in enumerate(["a.jpg", "b.jpg"]):
        cv2.imwrite(str(photos / name), _test_image(seed=i))
    seen = {}

    def fake_make(lang, ocr_version, device, enable_mkldnn, **models):
        seen.update(models)
        return object()

    monkeypatch.setattr(cache_detections, "make_paddle_ocr", fake_make)
    monkeypatch.setattr(cache_detections, "run_paddle_ocr",
                        lambda ocr, path, det_max_side: {**_ocr_out(angles=[1, 0]), "image_size": [240, 120]})
    out = tmp_path / "cache"
    assert cache_detections.main(["--images", str(photos), "--out", str(out), "--det-model", "PP-OCRv6_tiny_det",
                                  "--rec-model-dir", "models/track_a",
                                  "--textline-ori-model", "PP-LCNet_x0_25_textline_ori"]) == 0
    assert seen["det_model"] == "PP-OCRv6_tiny_det" and seen["rec_model_dir"] == "models/track_a"
    assert seen["textline_ori_model"] == "PP-LCNet_x0_25_textline_ori"
    settings = json.loads((out / "index.json").read_text(encoding="utf-8"))["settings"]
    assert settings["det_model"] == "PP-OCRv6_tiny_det" and settings["crops_turned_180"] == 2
    # --resume counts the turned crops from the saved files
    monkeypatch.setattr(cache_detections, "run_paddle_ocr", lambda *a, **k: pytest.fail("ran again"))
    assert cache_detections.main(["--images", str(photos), "--out", str(out), "--resume"]) == 0
    assert json.loads((out / "index.json").read_text(encoding="utf-8"))["settings"]["crops_turned_180"] == 2


# ---------- detector timing ----------
def test_photo_det_params_follow_the_pipeline_size_rule():
    from time_detectors import FALLBACK_DET_PARAMS, photo_det_params
    base = dict(FALLBACK_DET_PARAMS)
    big = photo_det_params(base, (4000, 3000), 960)
    assert big["limit_side_len"] == 960 and big["limit_type"] == "max" and big["thresh"] == 0.3
    small = photo_det_params(base, (900, 700), 960)
    assert small == base and base["limit_type"] == "min"  # base not changed in place


def test_pipeline_det_params_reads_paddlex_or_falls_back():
    from time_detectors import FALLBACK_DET_PARAMS, pipeline_det_params
    params, source = pipeline_det_params()
    assert set(params) == set(FALLBACK_DET_PARAMS) and source


def test_summarize_and_folder_size(tmp_path):
    from time_detectors import folder_mb, summarize
    s = summarize([10.0, 30.0, 20.0, 40.0], [3, 5, 4, 0])
    assert s["median_ms"] == 25.0 and s["mean_ms"] == 25.0 and s["p90_ms"] == 40.0
    assert s["median_boxes"] == 3.5 and s["total_boxes"] == 12
    (tmp_path / "inference.pdiparams").write_bytes(b"x" * 2_000_000)
    (tmp_path / "inference.json").write_bytes(b"x" * 500_000)
    assert folder_mb(tmp_path) == {"model_dir": str(tmp_path), "weights_mb": 2.0, "folder_mb": 2.5}
    assert folder_mb(None)["weights_mb"] is None
