"""Unit tests for Phase 1: fixed-detector eval and data v2. Run: python -m pytest -q"""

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
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


def _rect(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


# ---------- crops ----------
def test_crop_quad_axis_aligned_box_is_a_plain_slice():
    from indian_mirage.crops import crop_quad
    img = _test_image()
    crop = crop_quad(img, _rect(10, 20, 110, 50))
    assert crop.shape == (30, 100, 3)
    assert np.array_equal(crop, img[20:50, 10:110])


def test_crop_quad_turns_tall_boxes():
    from indian_mirage.crops import crop_quad
    crop = crop_quad(_test_image(), _rect(30, 5, 50, 105))  # 20 wide, 100 tall
    assert crop.shape[:2] == (20, 100)


def test_crop_quad_straightens_a_rotated_box():
    from indian_mirage.crops import crop_quad
    img = np.full((200, 300, 3), 255, np.uint8)
    angle = np.deg2rad(10)
    c, s = np.cos(angle), np.sin(angle)
    corners = np.array([[-60, -12], [60, -12], [60, 12], [-60, 12]]) @ np.array([[c, s], [-s, c]]) + [150, 100]
    cv2.fillPoly(img, [corners.astype(np.int32)], (0, 0, 0))
    crop = crop_quad(img, corners.round().tolist())
    assert abs(crop.shape[1] - 120) <= 2 and abs(crop.shape[0] - 24) <= 2
    assert crop.mean() < 60  # the warp lands on the dark box, not on the white page


# ---------- cache ----------
def _fake_ocr_out():
    return {"rec_polys": [_rect(120, 60, 220, 90), _rect(10, 10, 110, 40)],
            "rec_texts": ["दूसरी लाइन", "पहली"], "rec_scores": [0.9, 0.8]}


def test_cache_photo_round_trip(tmp_path):
    from indian_mirage.crops import crop_quad
    from indian_mirage.fixed_det import cache_photo, join_texts, load_cache, load_crops
    img = _test_image()
    entry = cache_photo(tmp_path, "shop_001.jpg", img, _fake_ocr_out(), seconds=1.234)
    assert entry.crops == ["crops/shop_001/000.png", "crops/shop_001/001.png"]
    loaded = load_cache(tmp_path)
    assert len(loaded) == 1 and loaded[0].paddle_texts == ["दूसरी लाइन", "पहली"]
    crops = load_crops(tmp_path, loaded[0])
    for crop, poly in zip(crops, _fake_ocr_out()["rec_polys"]):
        assert np.array_equal(crop, crop_quad(img, poly))  # PNG keeps every pixel
    assert join_texts(loaded[0].polys, loaded[0].paddle_texts) == "पहली दूसरी लाइन"


def test_cache_photo_rejects_mismatched_lengths(tmp_path):
    from indian_mirage.fixed_det import cache_photo
    bad = _fake_ocr_out()
    bad["rec_texts"] = bad["rec_texts"][:1]
    with pytest.raises(ValueError):
        cache_photo(tmp_path, "x.jpg", _test_image(), bad)


def test_ratio_order_matches_pipeline_sort():
    from indian_mirage.recognizers import ratio_order
    crops = [np.zeros((10, 50, 3)), np.zeros((10, 20, 3)), np.zeros((20, 40, 3)), np.zeros((10, 100, 3))]
    assert ratio_order(crops) == [1, 2, 0, 3]  # ratios 5, 2, 2, 10; ties keep their order


def test_run_paddle_ocr_collects_boxes_texts_scores(tmp_path):
    from PIL import Image
    from baseline_paddleocr import run_paddle_ocr

    class FakeRes:
        def __init__(self, data):
            self.json = {"res": data}

    class FakeOCR:
        def __init__(self):
            self.kwargs = None

        def predict(self, path, **kwargs):
            self.kwargs = kwargs
            poly = np.array(_rect(1, 2, 30, 12))
            return [FakeRes({"rec_texts": ["क"], "rec_scores": [np.float32(0.5)],
                             "rec_polys": [poly], "dt_polys": [poly]})]

    path = tmp_path / "big.jpg"
    Image.new("RGB", (2000, 1000), "white").save(path)
    ocr = FakeOCR()
    out = run_paddle_ocr(ocr, path, det_max_side=1280)
    assert out["rec_texts"] == ["क"] and out["rec_scores"] == [0.5]
    assert out["rec_polys"] == [_rect(1, 2, 30, 12)] and out["image_size"] == [2000, 1000]
    assert ocr.kwargs == {"text_det_limit_side_len": 1280, "text_det_limit_type": "max"}


def _make_photos(folder, names):
    folder.mkdir(parents=True, exist_ok=True)
    for i, name in enumerate(names):
        cv2.imwrite(str(folder / name), _test_image(seed=i))


def test_cache_detections_main_with_fake_pipeline(tmp_path, monkeypatch):
    import cache_detections
    photos = tmp_path / "photos"
    _make_photos(photos, ["a.jpg", "b.jpg"])
    (photos / "a.txt").write_text("पहली\nदूसरी लाइन\n", encoding="utf-8")
    monkeypatch.setattr(cache_detections, "make_paddle_ocr", lambda *a, **k: object())
    monkeypatch.setattr(cache_detections, "run_paddle_ocr",
                        lambda ocr, path, det_max_side: {**_fake_ocr_out(), "image_size": [240, 120]})
    out = tmp_path / "cache"
    assert cache_detections.main(["--images", str(photos), "--out", str(out)]) == 0
    index = json.loads((out / "index.json").read_text(encoding="utf-8"))
    assert index["photos"] == 2 and index["crops"] == 4
    assert sorted(p.name for p in (out / "boxes").glob("*.json")) == ["a.json", "b.json"]
    # --resume does not run the pipeline again
    monkeypatch.setattr(cache_detections, "run_paddle_ocr", lambda *a, **k: pytest.fail("ran again"))
    assert cache_detections.main(["--images", str(photos), "--out", str(out), "--resume"]) == 0


def test_eval_fixed_det_cached_and_custom_recognizer(tmp_path):
    from indian_mirage.fixed_det import cache_photo, load_cache
    from indian_mirage.recognizers import FunctionRecognizer
    from eval_fixed_det import find_labels, main, score_cache

    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "shop_001.txt").write_text("पहली\nदूसरी लाइन\n", encoding="utf-8")
    cache = tmp_path / "cache"
    cache_photo(cache, "shop_001.jpg", _test_image(), _fake_ocr_out())
    entries, labels = load_cache(cache), find_labels(photos)

    rows, score, crop_rows = score_cache(cache, entries, labels)
    assert rows[0]["matched_cer"] == 0.0 and rows[0]["hypothesis"] == "पहली दूसरी लाइन"
    assert all(r["same"] == 1 for r in crop_rows)

    # a recognizer that drops the last character of every crop
    seen_shapes = []

    def chop(crops):
        seen_shapes.extend(c.shape for c in crops)
        return [t[:-1] for t in entries[0].paddle_texts]

    rows, score, crop_rows = score_cache(cache, entries, labels, FunctionRecognizer(chop))
    assert seen_shapes == [(30, 100, 3), (30, 100, 3)]
    assert rows[0]["hypothesis"] == "पहल दूसरी लाइ"
    assert score.matched_edits == 2 and [r["same"] for r in crop_rows] == [0, 0]

    out = tmp_path / "out"
    assert main(["--cache", str(cache), "--labels", str(photos), "--out-dir", str(out)]) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    assert summary["matched_cer"] == 0.0 and summary["crops"] == 2 and summary["crops_same_as_paddle"] == 1.0
    assert (out / "crops.csv").read_text(encoding="utf-8").count("\n") == 3


# ---------- data v2: text ----------
def test_devanagari_digits():
    from indian_mirage.textgen import to_devanagari_digits
    assert to_devanagari_digits("मो. 98765-43210") == "मो. ९८७६५-४३२१०"


def test_sign_generator_is_reproducible_and_in_charset():
    import random
    from collections import Counter
    from indian_mirage.charset import build_charset
    from indian_mirage.textgen import SignTextGenerator
    a = [SignTextGenerator(random.Random(1)).line() for _ in range(3)]
    gen1, gen2 = SignTextGenerator(random.Random(1)), SignTextGenerator(random.Random(1))
    lines1 = [gen1.line() for _ in range(3000)]
    assert lines1 == [gen2.line() for _ in range(3000)] and a[0] == lines1[0]
    allowed = set(build_charset()[1:])
    assert all(ch in allowed for text, _ in lines1 for ch in text)
    kinds = Counter(kind.rsplit("_", 1)[-1] for _, kind in lines1)
    assert kinds["hi"] and kinds["mr"] and kinds["english"] and kinds["mixed"]
    joined = "".join(t for t, _ in lines1)
    for ch in "ळॅॲ०९₹":
        assert ch in joined, ch


def test_wiki_chunks_and_collect():
    import random
    from indian_mirage.charset import build_charset
    from indian_mirage.textgen import collect_wiki_lines, wiki_chunks
    text = "भारत एक विशाल देश है। यहाँ अनेक भाषाएँ बोली जाती हैं। " * 5 + "English only sentence here."
    chunks = list(wiki_chunks(text, random.Random(0), min_chars=2, max_chars=20))
    assert chunks and all(2 <= len(c) <= 20 for c in chunks)
    lines = collect_wiki_lines([text, text], 50, random.Random(0), set(build_charset()[1:]), max_per_text=3)
    assert len(lines) == len(set(lines)) <= 6
    assert all("English" not in line for line in lines)  # mostly-Latin chunks are skipped


def test_text_filter_keeps_test_labels_out(tmp_path):
    from indian_mirage.charset import build_charset
    from make_data_v2 import TextFilter, load_dict_chars, load_exclusions, parse_mix
    (tmp_path / "shop_001.txt").write_text("गुप्ता मेडिकल स्टोर\nमो. 98\n", encoding="utf-8")
    exact, contained = load_exclusions(tmp_path)
    keep = TextFilter(set(build_charset()[1:]), 1, 40, exact, contained)
    assert keep("मो. 98") is None                        # equals a test line
    assert keep("न्यू गुप्ता मेडिकल स्टोर") is None        # contains a long test line
    assert keep("शर्मा मेडिकल स्टोर") == "शर्मा मेडिकल स्टोर"
    assert keep("x" * 41) is None and keep("Ω") is None
    assert dict(keep.drops) == {"test_label": 2, "length": 1, "charset": 1}
    assert parse_mix("sign=3,english=1") == {"sign": 0.75, "english": 0.25}
    with pytest.raises(ValueError):
        parse_mix("tamil=1")
    d = tmp_path / "dict.txt"
    d.write_text("क\nख\n", encoding="utf-8")
    assert load_dict_chars(d) == {"क", "ख", " "}


def test_font_manifest_lists_68_ofl_families():
    from collections import Counter
    from indian_mirage.fonts import read_manifest
    rows = read_manifest()
    families = {r["family"]: r["category"] for r in rows}
    assert len(rows) == 128 and len(families) == 68
    assert Counter(families.values()) == {"sans_serif": 31, "serif": 22, "display": 11, "handwriting": 4}
    assert all(r["url"].startswith("https://raw.githubusercontent.com/google/fonts/main/ofl/") for r in rows)


# ---------- data v2: rendering (needs fonts: python scripts/download_fonts.py) ----------
FONT_DIR = ROOT / "fonts" / "v2"
HAVE_V2_FONTS = (FONT_DIR / "hind" / "Hind-Regular.ttf").exists()


@pytest.mark.skipif(not HAVE_V2_FONTS, reason="data v2 fonts not downloaded")
def test_render_sample_is_reproducible():
    import random
    from PIL import features
    if not features.check("raqm"):
        pytest.skip("Pillow without Raqm")
    from indian_mirage.fonts import load_fonts, read_manifest
    from indian_mirage.render import MIN_CONTRAST, render_sample
    fonts = load_fonts(FONT_DIR, [r for r in read_manifest() if r["family"] in ("Hind", "Baloo 2")])
    hind = next(f for f in fonts if f.family == "Hind")
    assert hind.supports("मो० ९८७६५ ₹ ळ") and not hind.supports("Ω")
    for seed in range(20):
        img1, p1 = render_sample("जय मल्हार किराणा दुकान", hind, random.Random(seed), ["पुढे शाळा आहे"])
        img2, p2 = render_sample("जय मल्हार किराणा दुकान", hind, random.Random(seed), ["पुढे शाळा आहे"])
        assert np.array_equal(np.asarray(img1), np.asarray(img2)) and p1 == p2
        assert img1.mode == "RGB" and img1.height <= 80 and json.dumps(p1)
        assert p1["contrast"] >= MIN_CONTRAST or p1["attempts"] == 3
    baloo = next(f for f in fonts if f.family == "Baloo 2")
    _, params = render_sample("बाळासाहेब", baloo, random.Random(0), do_augment=False)
    assert baloo.variable and baloo.weight_axis and params["aug"] == {}


@pytest.mark.skipif(not HAVE_V2_FONTS, reason="data v2 fonts not downloaded")
def test_make_data_v2_end_to_end(tmp_path):
    from PIL import features
    if not features.check("raqm"):
        pytest.skip("Pillow without Raqm")
    from make_data_v2 import main
    hi, mr = tmp_path / "hi.txt", tmp_path / "mr.txt"
    hi.write_text("भारत एक विशाल देश है। यहाँ अनेक भाषाएँ बोली जाती हैं। गंगा हिमालय से निकलती है।\n" * 3,
                  encoding="utf-8")
    mr.write_text("महाराष्ट्र हे मोठे राज्य आहे. शेतकरी ज्वारी व डाळी पिकवतात.\n" * 3, encoding="utf-8")
    en = tmp_path / "en.txt"
    en.write_text("The light of the sun falls on the river near the old market road.\n" * 3, encoding="utf-8")
    out = tmp_path / "v2"
    args = ["--n", "40", "--out", str(out), "--fonts-dir", str(FONT_DIR), "--hi-text", str(hi),
            "--mr-text", str(mr), "--en-text", str(en), "--workers", "1", "--val", "5", "--preview", "10"]
    assert main(args) == 0
    train = (out / "labels.txt").read_text(encoding="utf-8").splitlines()
    val = (out / "labels_val.txt").read_text(encoding="utf-8").splitlines()
    assert len(val) == 5 and len(train) + 5 == len((out / "render_log.jsonl").read_text(encoding="utf-8").splitlines())
    for line in train + val:
        rel, text = line.split("\t")
        assert (out / rel).exists() and text and "\t" not in text
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["samples"] == len(train) + 5 and (out / "preview.jpg").exists()
    # same seed, same data
    out2 = tmp_path / "v2b"
    assert main(args[:3] + [str(out2)] + args[4:]) == 0
    assert (out2 / "labels.txt").read_text(encoding="utf-8") == "\n".join(train) + "\n"
    assert report["sources"].get("wiki_en") and "matra_swapped" in report["text_from"]


def test_matra_swap_english_case_and_latin_filter():
    import random
    from indian_mirage.textgen import collect_wiki_lines, english_case, latin_share, swap_matra
    from indian_mirage.charset import build_charset
    rng = random.Random(0)
    outs = {swap_matra("सेक्टर नोएडा", rng) for _ in range(50)}
    assert outs == {"सैक्टर नोएडा", "सेक्टर नौएडा"}  # ए is a vowel letter, not a sign: never swapped
    assert swap_matra("राम", rng) == "राम"
    cases = {english_case("greater noida road", rng) for _ in range(200)}
    assert cases == {"GREATER NOIDA ROAD", "Greater Noida Road", "greater noida road"}
    assert latin_share("NOIDA 12") == 5 / 7 and latin_share("नोएडा") == 0
    allowed = set(build_charset()[1:])
    text = "Welcome to Noida. नोएडा में आपका स्वागत है। Sector 62 market road and the main gate."
    en = collect_wiki_lines([text], 50, random.Random(0), allowed, min_devanagari=0.0, min_latin=0.6)
    assert en and all(latin_share(t) >= 0.6 for t in en)


def test_english_wikipedia_failure_falls_back_to_templates(tmp_path, capsys):
    import random
    from collections import Counter
    from make_data_v2 import TextFilter, collect_texts
    from indian_mirage.charset import build_charset
    keep = TextFilter(set(build_charset()[1:]), 1, 25, set(), [])
    items, notes = collect_texts({"wiki_en": 20, "sign": 10}, random.Random(0), keep, 0,
                                 {"wiki_en": tmp_path / "missing.txt"}, matra_swap_rate=0.5)
    sources = Counter(s.split(":")[0] for _, s in items)
    assert sources["english"] == 20 and sources["sign"] == 10 and "wiki_en" not in sources
    assert notes["wiki_en"].startswith("failed") and "English Wikipedia failed" in capsys.readouterr().err


def test_word_span_cuts_lines_to_detector_sized_pieces():
    import random
    from indian_mirage.textgen import word_span
    rng = random.Random(0)
    line = "शर्मा मेडिकल स्टोर एंड संस"
    spans = [word_span(line, rng) for _ in range(300)]
    assert all(s in line and 1 <= len(s.split()) <= 3 for s in spans)
    assert {len(s.split()) for s in spans} == {1, 2, 3}
    assert word_span("दूध", rng) == "दूध"


# ---------- Track A (PaddleOCR fine-tune) ----------
def test_track_a_overrides_and_checkpoints(tmp_path):
    from track_a_paddle import PRETRAINED, epoch_checkpoints, export_overrides, main, train_overrides
    data = tmp_path / "data"
    data.mkdir()
    (data / "labels.txt").write_text("images/0.jpg\tक\n", encoding="utf-8")
    (data / "labels_val.txt").write_text("images/1.jpg\tख\n", encoding="utf-8")
    opts = dict(o.split("=", 1) for o in train_overrides(data, tmp_path / "out", epochs=3, lr=2e-4, batch=64))
    assert opts["Global.epoch_num"] == "3" and opts["Optimizer.lr.learning_rate"] == "0.0002"
    assert opts["Train.dataset.label_file_list"] == f"[{(data / 'labels.txt').resolve()}]"
    assert opts["Eval.dataset.label_file_list"] == f"[{(data / 'labels_val.txt').resolve()}]"
    assert opts["Global.pretrained_model"] == PRETRAINED and opts["Global.use_gpu"] == "true"
    assert "Global.pretrained_model" not in dict(o.split("=", 1) for o in train_overrides(data, tmp_path, pretrained=None))
    assert export_overrides(tmp_path / "c", tmp_path / "i")[0] == f"Global.pretrained_model={(tmp_path / 'c').resolve()}"

    out = tmp_path / "out"
    out.mkdir()
    for name in ("iter_epoch_10.pdparams", "iter_epoch_2.pdparams", "latest.pdparams", "iter_epoch_2.pdopt"):
        (out / name).write_bytes(b"")
    assert [(e, p.name) for e, p in epoch_checkpoints(out)] == [(2, "iter_epoch_2"), (10, "iter_epoch_10")]
    assert main(["train", "--repo", str(tmp_path), "--data", str(data), "--out", str(out), "--dry-run"]) == 0
    command = (out / "train_command.txt").read_text(encoding="utf-8")
    assert "tools/train.py" in command and "Global.checkpoints" not in command
    (out / "latest.pdparams").write_bytes(b"")
    assert main(["train", "--repo", str(tmp_path), "--data", str(data), "--out", str(out), "--dry-run", "--resume"]) == 0
    assert f"Global.checkpoints={(out / 'latest').resolve()}" in (out / "train_command.txt").read_text(encoding="utf-8")
    assert "Global.distributed=false" in command and "paddle.distributed.launch" not in command

    # round 2: two GPUs, starting from a round-1 checkpoint
    start = tmp_path / "round1" / "iter_epoch_3"
    assert main(["train", "--repo", str(tmp_path), "--data", str(data), "--out", str(out), "--dry-run",
                 "--gpus", "2", "--pretrained", str(start)]) == 0
    command = (out / "train_command.txt").read_text(encoding="utf-8")
    assert "-m paddle.distributed.launch --gpus 0,1 --log_dir" in command
    assert command.index("paddle.distributed.launch") < command.index("tools/train.py")
    assert "Global.distributed=true" in command and f"Global.pretrained_model={start}" in command
    assert main(["train", "--repo", str(tmp_path), "--data", str(data), "--out", str(out), "--dry-run",
                 "--gpus", "2", "--cpu"]) == 0
    assert "paddle.distributed.launch" not in (out / "train_command.txt").read_text(encoding="utf-8")


def test_track_a_export_named_checkpoint(tmp_path, capsys):
    from track_a_paddle import main
    start = tmp_path / "round1" / "iter_epoch_3"
    (tmp_path / "tools").mkdir()
    (tmp_path / "tools" / "train.py").write_text("", encoding="utf-8")
    assert main(["export", "--repo", str(tmp_path), "--out", str(tmp_path / "out"), "--checkpoint", str(start)]) == 2
    assert "iter_epoch_3.pdparams not found" in capsys.readouterr().err
    start.parent.mkdir()
    Path(f"{start}.pdparams").write_bytes(b"")
    capsys.readouterr()
    assert main(["export", "--repo", str(tmp_path), "--out", str(tmp_path / "out"), "--checkpoint", str(start),
                 "--name", "start", "--dry-run"]) == 0
    printed = capsys.readouterr().out
    assert f"Global.save_inference_dir={(tmp_path / 'out' / 'inference' / 'start').resolve()}" in printed


# ---------- BSTD cropped-word eval ----------
def test_eval_words_on_a_small_bstd_tree(tmp_path):
    import csv
    import cv2
    from eval_words import main, recognize_all
    from indian_mirage.recognizers import FunctionRecognizer
    rec = tmp_path / "unzipped" / "Recognition"
    data, images = {}, {}
    words = {"A_img_1_0.jpg": ("hindi", "दिल्ली", 60), "A_img_1_1.jpg": ("hindi", "सड़क", 40),
             "B_img_2_0.jpg": ("hindi", "मार्ग‍", 90), "B_img_2_1.jpg": ("english", "ROAD", 50),
             "C_img_3_0.jpg": ("hindi", "§", 20)}  # § is outside our charset
    for name, (lang, text, width) in words.items():
        (rec / "test" / lang).mkdir(parents=True, exist_ok=True)
        img = np.full((20, width, 3), 255, np.uint8)
        cv2.imwrite(str(rec / "test" / lang / name), img)
        data[name] = {"path": f"Recognition/test/{lang}/{name}", "language": lang, "text": text}
        images[width] = text
    (rec / "test" / "hindi" / "C_img_3_0.jpg").write_bytes(b"not an image")
    (rec / "test_recognition_data.json").write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    # fake reader: knows each word by its image width, gets सड़क wrong by one character
    def read(crops):
        out = [images[c.shape[1]] for c in crops]
        return ["सडक" if t == "सड़क" else t for t in out]

    out = tmp_path / "out"
    assert main(["--data", str(tmp_path / "unzipped"), "--out-dir", str(out)], FunctionRecognizer(read, "fake")) == 0
    summary = json.loads((out / "summary.json").read_text(encoding="utf-8"))
    rows = list(csv.DictReader(open(out / "results.csv", encoding="utf-8")))
    assert summary["words"] == 4 and summary["unreadable_images"] == 1  # English word left out
    assert [r["file"] for r in rows] == ["A_img_1_0.jpg", "A_img_1_1.jpg", "B_img_2_0.jpg", "C_img_3_0.jpg"]
    assert rows[2]["reference"] == "मार्ग" and rows[2]["correct"] == "1"  # zero-width joiner dropped
    assert rows[3]["hypothesis"] == "" and rows[3]["in_charset"] == "0"
    assert summary["word_accuracy"] == 0.5 and summary["cer"] == round((1 + 1) / (6 + 4 + 5 + 1), 4)
    assert summary["in_charset"]["words"] == 3 and summary["in_charset"]["cer"] == round(1 / 15, 4)
    assert summary["chars_outside_charset"] == {"§": 1}

    # chunks follow one global width/height order, so batches match a single call
    seen = []
    recognize_all([np.zeros((10, w, 3), np.uint8) for w in (50, 10, 30, 20, 40)],
                  lambda crops: seen.append([c.shape[1] for c in crops]) or [""] * len(crops), chunk=2, progress=False)
    assert seen == [[10, 20], [30, 40], [50]]


# ---------- Track B: our own CRNN ----------
def _tiny_line_data(folder, n_train=24, n_val=8):
    """A make_data_v2-like folder with printed ASCII lines (labels.txt, labels_val.txt, images/)."""
    import cv2
    rng = np.random.default_rng(0)
    (folder / "images").mkdir(parents=True)
    words = ["SALE", "ROAD", "SHOP 12", "TEA", "DR. RAM", "OPEN", "BANK", "GATE 4"]
    for name, n, start in (("labels.txt", n_train, 0), ("labels_val.txt", n_val, n_train)):
        lines = []
        for i in range(start, start + n):
            text = words[i % len(words)]
            img = np.full((40, 24 * len(text) + 16, 3), 255, np.uint8)
            cv2.putText(img, text, (8, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.9, tuple(int(v) for v in rng.integers(0, 90, 3)), 2)
            rel = f"images/{i:07d}.jpg"
            cv2.imwrite(str(folder / rel), img)
            lines.append(f"{rel}\t{text}")
        (folder / name).write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_crnn_model_codec_and_widths():
    torch = pytest.importorskip("torch")
    from indian_mirage.charset import build_charset
    from indian_mirage.crnn import (CTCCodec, batch_tensor, build_crnn, count_parameters, ctc_steps_needed,
                                    model_width, resize_crop, steps_for_width)
    charset = build_charset()
    codec = CTCCodec(charset)
    ids = codec.encode("सड़क")
    assert codec.decode([0] + [ids[0]] * 3 + [0] + ids) == "स" + "सड़क"  # repeats merge, a blank splits them
    assert not codec.can_encode("§") and not codec.can_encode("")
    assert ctc_steps_needed(codec.encode("BOOK")) == 5 and steps_for_width(51) == 12
    model = build_crnn(len(charset)).eval()
    assert 4.5e6 < count_parameters(model) < 5e6
    crops = [np.zeros((30, 100, 3), np.uint8), np.zeros((96, 96, 3), np.uint8)]
    images = [resize_crop(c) for c in crops]
    assert [im.shape for im in images] == [(48, 160, 3), (48, 48, 3)] and model_width(100, 30) == 160
    x, widths = batch_tensor(images)
    with torch.no_grad():
        logits = model(x, widths)
    assert logits.shape == (2, 40, len(charset))


def test_train_crnn_end_to_end_and_crnn_evals(tmp_path):
    pytest.importorskip("torch")
    from indian_mirage.fixed_det import cache_photo
    from indian_mirage.crnn import CRNNRecognizer
    from train_crnn import BucketBatchSampler, main as train_main
    import eval_fixed_det
    import eval_words

    data = tmp_path / "data"
    _tiny_line_data(data)
    photos = tmp_path / "photos"
    photos.mkdir()
    (photos / "shop_001.txt").write_text("पहली\nदूसरी लाइन\n", encoding="utf-8")
    cache = tmp_path / "cache"
    cache_photo(cache, "shop_001.jpg", _test_image(), _fake_ocr_out())

    out = tmp_path / "track_b"
    args = ["--data", str(data), "--out", str(out), "--epochs", "2", "--batch", "4", "--workers", "0",
            "--channels", "8,8,16,16,16", "--hidden", "16", "--det-cache", str(cache), "--labels", str(photos),
            "--log-every", "2"]
    assert train_main(args + ["--max-steps", "9"]) == 0  # 6 steps per epoch: stops inside epoch 2
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    assert [(h["epoch"], h["step"]) for h in history] == [(1, 6), (2, 9)]
    assert {"train_loss", "val_acc", "val_cer", "matched_cer", "bag_f1"} <= set(history[0])
    assert (out / "model_epoch_1.pt").exists() and (out / "latest.pt").exists()
    assert (out / "real" / "epoch_1" / "summary.json").exists()

    rec = CRNNRecognizer(out / "model_epoch_2.pt", batch_size=2)
    texts = rec([np.zeros((30, 100, 3), np.uint8), np.zeros((20, 50, 3), np.uint8), np.zeros((0, 0, 3), np.uint8)])
    assert len(texts) == 3 and all(isinstance(t, str) for t in texts) and texts[2] == ""

    # both evals take a Track B checkpoint
    assert eval_fixed_det.main(["--cache", str(cache), "--labels", str(photos), "--recognizer", "crnn",
                                "--crnn-model", str(out / "model_epoch_2.pt"), "--out-dir", str(tmp_path / "fd")]) == 0
    assert "crnn:model_epoch_2.pt" in (tmp_path / "fd" / "summary.json").read_text(encoding="utf-8")
    bstd = tmp_path / "Recognition"
    (bstd / "test" / "hindi").mkdir(parents=True)
    import cv2
    cv2.imwrite(str(bstd / "test" / "hindi" / "A_1_0.jpg"), np.full((30, 90, 3), 200, np.uint8))
    (bstd / "test_recognition_data.json").write_text(json.dumps(
        {"A_1_0.jpg": {"path": "Recognition/test/hindi/A_1_0.jpg", "language": "hindi", "text": "राम"}},
        ensure_ascii=False), encoding="utf-8")
    assert eval_words.main(["--data", str(bstd), "--recognizer", "crnn", "--crnn-model",
                            str(out / "model_epoch_2.pt"), "--out-dir", str(tmp_path / "bw")]) == 0

    # resume with more epochs: continues at epoch 3 from latest.pt, learning rate on the new schedule
    assert train_main(args[:5] + ["3"] + args[6:] + ["--resume"]) == 0
    history = json.loads((out / "history.json").read_text(encoding="utf-8"))
    assert [(h["epoch"], h["step"]) for h in history] == [(1, 6), (2, 9), (3, 15)]

    # width buckets: every batch is sorted by width inside its chunk, same batches for the same epoch
    widths = [5, 1, 4, 2, 3, 9, 8, 7, 6, 0]
    s = BucketBatchSampler(widths, 2, seed=1, chunk_batches=5)
    s.set_epoch(3)
    a = s.batches()
    s.set_epoch(3)
    assert a == s.batches() and len(s) == 5
    assert all(widths[b[0]] <= widths[b[1]] for b in a)
    assert sorted(i for b in a for i in b) == list(range(10))


def test_ascii_digits_and_latin_font_list(tmp_path):
    import csv as _csv
    import random
    from make_data_v2 import TextFilter, collect_texts
    from indian_mirage.charset import build_charset
    from indian_mirage.fonts import LATIN_MANIFEST, MANIFEST, read_manifest
    from indian_mirage.textgen import to_ascii_digits, to_devanagari_digits
    assert to_ascii_digits("सन् १९४७ में 12") == "सन् 1947 में 12"
    assert to_ascii_digits(to_devanagari_digits("0123456789")) == "0123456789"

    hi = tmp_path / "hi.txt"
    hi.write_text("".join(f"सन् {to_devanagari_digits(str(1900 + i))} में मेला लगा।\n" for i in range(60)), encoding="utf-8")
    keep = TextFilter(set(build_charset()[1:]), 1, 40, set(), [])
    for rate, expect_ascii in ((1.0, True), (0.0, False)):
        items, notes = collect_texts({"wiki_hi": 20}, random.Random(0), keep, 0, {"wiki_hi": hi}, ascii_digit_rate=rate)
        text = "".join(t for t, _ in items)
        assert any(c.isdigit() and c.isascii() for c in text) is expect_ascii
        assert (notes["ascii_digits"] > 0) is expect_ascii

    latin = read_manifest(LATIN_MANIFEST)
    assert len(latin) == 43 and len({r["family"] for r in latin}) == 37
    assert not {r["family"] for r in latin} & {r["family"] for r in read_manifest(MANIFEST)}
    assert all(r["url"].startswith("https://raw.githubusercontent.com/google/fonts/main/ofl/") for r in latin)
    assert open(LATIN_MANIFEST, "rb").read().count(b"\r") == 0
