"""Unit tests for Phase 0 utilities. Run: python -m pytest -q"""

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))

from indian_mirage.charset import BLANK, build_charset, coverage, load_charset, save_charset  # noqa: E402
from indian_mirage.layout import reading_order  # noqa: E402
from indian_mirage.metrics import CorpusScore, cer, levenshtein, wer  # noqa: E402
from indian_mirage.text import normalize  # noqa: E402


# ---------- metrics ----------
def test_levenshtein_basic():
    assert levenshtein("kitten", "sitting") == 3
    assert levenshtein("", "abc") == 3
    assert levenshtein("same", "same") == 0


def test_cer_hindi_matra_counts_as_one_char():
    # "नमस्ते" vs the same word missing the e-matra at the end
    ref = "नमस्ते"
    hyp = "नमस्त"
    assert cer(ref, hyp) == pytest.approx(1 / len(ref))


def test_wer_and_corpus_micro_average():
    assert wer("mera naam ram", "mera nam ram") == pytest.approx(1 / 3)
    score = CorpusScore()
    score.add("abcd", "abcd")      # 0 edits / 4
    score.add("ab", "xy")          # 2 edits / 2
    assert score.cer == pytest.approx(2 / 6)  # micro, not mean of 0 and 1
    assert score.summary()["samples"] == 2
    assert score.summary()["exact_match_rate"] == 0.5


def test_empty_reference():
    assert cer("", "") == 0.0
    assert cer("", "x") == 1.0


# ---------- text ----------
def test_normalize_whitespace_and_zero_width():
    assert normalize("  राम \n  श्याम\t") == "राम श्याम"
    with_zwj = "क्‍ष"
    assert normalize(with_zwj) == "क्ष"
    assert normalize(with_zwj, drop_zero_width=False) == with_zwj


def test_normalize_nukta_forms_match():
    composed = "क़"            # क़ as a single code point
    decomposed = "क़"    # क + nukta
    assert normalize(composed) == normalize(decomposed)


# ---------- charset ----------
def test_charset_shape(tmp_path):
    chars = build_charset()
    assert chars[0] == BLANK
    assert len(chars) == len(set(chars))
    assert 200 <= len(chars) <= 300
    for ch in "अआकखक्षािीुूेैोौंःँ़्०९AZaz09 ₹":
        assert ch in chars, ch
    path = tmp_path / "charset.json"
    save_charset(chars, path)
    assert load_charset(path) == chars


def test_coverage_reports_oov():
    report = coverage(["राम ₹50", "ÿ"], build_charset())
    assert report["oov_chars"] == 1
    assert report["top_oov"][0]["codepoint"] == "U+00FF"


# ---------- layout ----------
def box(x, y, w=40, h=20):
    return [[x, y], [x + w, y], [x + w, y + h], [x, y + h]]


def test_reading_order_groups_lines_and_sorts_left_to_right():
    polys = [box(100, 52), box(10, 10), box(10, 50), box(60, 12)]
    texts = ["world", "मेरा", "hello", "नाम"]
    assert reading_order(polys, texts) == ["मेरा नाम", "hello world"]


def test_reading_order_skips_empty_and_checks_lengths():
    assert reading_order([box(0, 0)], [""]) == []
    with pytest.raises(ValueError):
        reading_order([box(0, 0)], [])


# ---------- baseline evaluate (no PaddleOCR needed) ----------
def test_evaluate_with_fake_predictor(tmp_path):
    from baseline_paddleocr import evaluate, find_pairs, write_outputs
    from PIL import Image

    for name, label in [("a", "राम"), ("b", "श्याम"), ("c", None)]:
        Image.new("RGB", (8, 8)).save(tmp_path / f"{name}.png")
        if label is not None:
            (tmp_path / f"{name}.txt").write_text(label, encoding="utf-8")

    predictions = {"a.png": "राम", "b.png": "शाम", "c.png": "x"}
    pairs = find_pairs(tmp_path)
    assert [p[0].name for p in pairs] == ["a.png", "b.png", "c.png"]
    assert pairs[2][1] is None

    rows, score = evaluate(pairs, lambda p: predictions[p.name])
    assert score.samples == 2
    assert rows[0]["cer"] == 0.0 and rows[1]["cer"] > 0
    assert "cer" not in rows[2]

    summary = write_outputs(rows, score, tmp_path / "out", {"engine": "fake"})
    assert summary["labelled_images"] == 2 and summary["images"] == 3
    assert (tmp_path / "out" / "results.csv").exists()


def test_evaluate_failures_are_reported_not_scored(tmp_path):
    from baseline_paddleocr import evaluate, find_pairs, write_outputs
    from PIL import Image

    for name in ("a", "b"):
        Image.new("RGB", (8, 8)).save(tmp_path / f"{name}.png")
        (tmp_path / f"{name}.txt").write_text("राम", encoding="utf-8")

    def flaky(path):
        if path.name == "a.png":
            raise RuntimeError("engine crashed")
        return "राम"

    rows, score = evaluate(find_pairs(tmp_path), flaky)
    assert rows[0]["error"].startswith("RuntimeError") and "cer" not in rows[0]
    assert score.samples == 1 and score.cer == 0.0     # the crash does not count as CER 1.0
    summary = write_outputs(rows, score, tmp_path / "out", {})
    assert summary["failed_images"] == 1
    assert summary["first_error"].startswith("RuntimeError: engine crashed")


def test_main_exits_nonzero_when_every_image_fails(tmp_path, monkeypatch):
    import baseline_paddleocr
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "a.png")
    (tmp_path / "a.txt").write_text("राम", encoding="utf-8")

    def broken_factory(*args, **kwargs):
        def predict(_):
            raise NotImplementedError("ConvertPirAttribute2RuntimeAttribute not support")
        return predict

    monkeypatch.setattr(baseline_paddleocr, "make_paddle_predictor", broken_factory)
    code = baseline_paddleocr.main(["--images", str(tmp_path), "--out-dir", str(tmp_path / "out")])
    assert code == 2


# ---------- IndicPixel shard reader ----------
def make_fake_shard(path: Path, samples):
    from PIL import Image
    with tarfile.open(path, "w") as tar:
        for key, meta in samples:
            buf = io.BytesIO()
            Image.new("RGB", (32, 12), "white").save(buf, format="WEBP")
            for ext, data in (("webp", buf.getvalue()), ("json", json.dumps(meta).encode())):
                info = tarfile.TarInfo(f"{key}.{ext}")
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))


def test_iter_samples_and_peek_main(tmp_path):
    from peek_indicpixel import iter_samples, main

    shard = tmp_path / "hin_train_00000.tar"
    make_fake_shard(shard, [
        ("hin_0", {"text": "राम", "script": "Deva", "tier": "Tier_3_Line"}),
        ("hin_1", {"text": "क", "script": "Deva", "tier": "Tier_4_Word"}),
        ("hin_2", {"text": "श्याम घर", "script": "Deva", "tier": "Tier_3_Line"}),
    ])
    samples = list(iter_samples(shard))
    assert [s[0] for s in samples] == ["hin_0", "hin_1", "hin_2"]
    assert samples[0][2]["text"] == "राम"

    out = tmp_path / "peek"
    assert main(["--tar", str(shard), "--tier", "Line", "--n", "10", "--out", str(out)]) == 0
    saved = sorted(p.name for p in out.glob("*.txt"))
    assert saved == ["hindi_00000.txt", "hindi_00001.txt"]
    report = json.loads((out / "peek_report.json").read_text(encoding="utf-8"))
    assert report["tier_key"] == "tier"
    assert report["tiers"] == {"Tier_3_Line": 2, "Tier_4_Word": 1}
    assert report["charset_coverage"]["oov_chars"] == 0


def test_init_labels(tmp_path):
    from init_labels import init_labels
    from PIL import Image

    Image.new("RGB", (8, 8)).save(tmp_path / "a.jpg")
    Image.new("RGB", (8, 8)).save(tmp_path / "b.png")
    (tmp_path / "b.txt").write_text("done", encoding="utf-8")
    assert init_labels(tmp_path) == (1, 1)
    assert (tmp_path / "a.txt").read_text(encoding="utf-8") == ""


# ---------- synthetic line generator ----------
import os  # noqa: E402
import random  # noqa: E402

FONT_DIR = Path(os.environ.get("INDIAN_MIRAGE_FONTS", ROOT / "fonts"))
HAVE_FONTS = (FONT_DIR / "NotoSansDevanagari-Regular.ttf").exists()


def test_split_and_clean_lines():
    from make_synthetic_lines import allowed_chars, collect_lines, is_clean, split_into_lines

    rng = random.Random(0)
    text = "दिल्ली भारत की राजधानी है। यहाँ बहुत लोग रहते हैं! Google ने फ़ोन बनाया।"
    lines = list(split_into_lines(text, rng, 5, 30))
    assert all(5 <= len(line) <= 30 for line in lines)
    assert any(line.endswith("।") for line in lines)  # danda kept
    allowed = allowed_chars()
    assert is_clean("दिल्ली भारत की राजधानी है।", allowed)
    assert not is_clean("Google ने फ़ोन बनाया।", allowed)    # English letters: no Latin glyphs
    assert not is_clean("123 456", allowed)                 # not Devanagari enough
    picked = collect_lines([text, text], 10, random.Random(0), 5, 30)
    assert len(picked) == len(set(picked))                  # deduplicated
    capped = collect_lines([text], 10, random.Random(0), 5, 30, max_per_text=1)
    assert len(capped) == 1                                 # per-article cap
    assert not any("Google" in line for line in picked)


@pytest.mark.skipif(not HAVE_FONTS, reason="Noto Devanagari fonts not downloaded")
def test_generator_end_to_end(tmp_path):
    from PIL import features
    if not features.check("raqm"):
        pytest.skip("Pillow without Raqm")
    from make_synthetic_lines import main

    text_file = tmp_path / "hi.txt"
    text_file.write_text("भारत एक विशाल देश है जहाँ अनेक भाषाएँ बोली जाती हैं। "
                         "पुस्तकालय सुबह 9 बजे से शाम 6 बजे तक खुला रहता है।", encoding="utf-8")
    out = tmp_path / "out"
    assert main(["--source", "file", "--text-file", str(text_file), "--n", "5",
                 "--out", str(out), "--fonts-dir", str(FONT_DIR)]) == 0
    pngs = sorted(out.glob("*.png"))
    assert pngs and len(pngs) == len(list(out.glob("*.txt")))
    report = json.loads((out / "synth_report.json").read_text(encoding="utf-8"))
    assert report["lines"] == len(pngs)
