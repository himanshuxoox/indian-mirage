"""Phase 4 option B: BSTD word polygons joined into lines (prepare_bstd_det.py)."""

import json
import math
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

cv2 = pytest.importorskip("cv2")

from prepare_bstd_det import IGNORE, join_words, main  # noqa: E402


def word(x, y, w, h, text, angle=0.0):
    """A w x h word box with its top-left at (x, y), turned by angle degrees about that corner, ICDAR order."""
    a = math.radians(angle)
    u, n = np.array([math.cos(a), math.sin(a)]), np.array([-math.sin(a), math.cos(a)])
    o = np.array([x, y], float)
    return {"points": [list(o), list(o + u * w), list(o + u * w + n * h), list(o + n * h)], "text": text}


def texts(lines):
    return sorted(l["text"] for l in lines)


def test_words_on_one_line_join_in_reading_order():
    words = [word(140, 100, 50, 20, "तीन"), word(10, 100, 50, 20, "एक"), word(75, 101, 50, 20, "दो")]
    lines = join_words(words)
    assert texts(lines) == ["एक दो तीन"]
    pts = np.array(lines[0]["points"])
    assert pts[:, 0].min() == pytest.approx(10) and pts[:, 0].max() == pytest.approx(190)
    assert lines[0]["words"] == 3


def test_stacked_lines_columns_and_sizes_stay_apart():
    words = [word(10, 100, 60, 20, "a1"), word(80, 100, 60, 20, "a2"),        # line a
             word(10, 140, 60, 20, "b1"), word(80, 140, 60, 20, "b2"),        # line b, 1 line height below
             word(230, 100, 60, 20, "c1"),                                     # far right column (gap 4.5 h)
             word(150, 90, 80, 50, "BIG")]                                     # 2.5x taller, next to a2
    assert texts(join_words(words)) == ["BIG", "a1 a2", "b1 b2", "c1"]


def test_turned_line_and_short_word():
    a = math.radians(20)
    u = np.array([math.cos(a), math.sin(a)])
    w1 = word(50, 50, 60, 20, "turned", 20)
    x2 = np.array([50, 50]) + u * 75
    w2 = word(x2[0], x2[1], 12, 20, "A", 20)  # taller than wide: direction comes from the point order
    lines = join_words([w1, w2])
    assert texts(lines) == ["turned A"]
    p = np.array(lines[0]["points"])
    top = p[1] - p[0]
    assert math.degrees(math.atan2(top[1], top[0])) == pytest.approx(20, abs=0.5)
    # a word at 60 degrees next to it does not join
    assert len(join_words([w1, word(x2[0], x2[1], 40, 20, "steep", 60)])) == 2


def test_unreadable_words_are_never_joined():
    words = [word(10, 100, 50, 20, "एक"), word(65, 100, 50, 20, IGNORE), word(120, 100, 50, 20, "दो")]
    lines = join_words(words)
    assert IGNORE in texts(lines) and len(lines) == 3  # "एक" and "दो" are 2 heights apart once ### is out


def _fake_bstd(root: Path) -> Path:
    det = root / "Detection"
    (det / "A").mkdir(parents=True)
    cv2.imwrite(str(det / "A" / "image_1.jpg"), np.full((1000, 2000, 3), 180, np.uint8))
    cv2.imwrite(str(det / "A" / "image_2.png"), np.full((400, 600, 3), 180, np.uint8))
    entries = {
        "A_image_1": {"image_name": "A/image_1.jpg", "split": "train", "folderName": "A", "annotations": {
            "polygon_0": {"coordinates": word(100, 200, 200, 50, "x")["points"], "text": "दिल्ली", "script_language": "Hindi"},
            "polygon_1": {"coordinates": word(330, 200, 200, 50, "x")["points"], "text": "गेट", "script_language": "Hindi"},
            "polygon_2": {"coordinates": [[1, 1], [2, 2]], "text": "bad", "script_language": "Hindi"},
            "polygon_3": {"coordinates": word(100, 600, 300, 60, "x")["points"], "text": "", "script_language": "Others"}}},
        "A_image_2": {"image_name": "A/image_2.png", "split": "test", "folderName": "A", "annotations": {
            "polygon_0": {"coordinates": word(10, 10, 100, 30, "x")["points"], "text": "OPEN", "script_language": "English"}}},
        "A_image_3": {"image_name": "A/missing.jpg", "split": "train", "folderName": "A", "annotations": {}},
    }
    (det / "BSTD_v17.57.json").write_text(json.dumps(entries, ensure_ascii=False), encoding="utf-8")
    return det


def test_prepare_end_to_end(tmp_path):
    det = _fake_bstd(tmp_path)
    out = tmp_path / "paddle"
    assert main(["--data", str(det), "--out", str(out), "--preview", "1"]) == 0
    train = (out / "det_train.txt").read_text(encoding="utf-8").splitlines()
    test = (out / "det_test.txt").read_text(encoding="utf-8").splitlines()
    assert len(train) == 1 and len(test) == 1
    path, items = train[0].split("\t")
    assert path == "images/train/A_image_1.jpg"
    img = cv2.imread(str(out / path))
    assert img.shape[:2] == (640, 1280)                      # long side 2000 -> 1280, scale 0.64
    items = json.loads(items)
    assert sorted(i["transcription"] for i in items) == [IGNORE, "दिल्ली गेट"]
    line = next(i for i in items if i["transcription"] != IGNORE)
    xs = [p[0] for p in line["points"]]
    assert min(xs) == pytest.approx(100 * 0.64) and max(xs) == pytest.approx(530 * 0.64)
    tpath, titems = test[0].split("\t")
    assert tpath == "images/test/A_image_2.jpg" and cv2.imread(str(out / tpath)).shape[:2] == (400, 600)
    assert json.loads(titems)[0]["points"][0] == [10.0, 10.0]  # small photo: not resized
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["skipped"] == {"bad_polygon": 1, "unreadable_image": 1}
    assert report["images"] == {"train": 1, "test": 1} and report["lines"] == {"train": 2, "test": 1}
    assert len(list((out / "preview").glob("*.jpg"))) == 1
    # one box per word when asked
    assert main(["--data", str(det), "--out", str(tmp_path / "words"), "--no-join"]) == 0
    items = json.loads((tmp_path / "words" / "det_train.txt").read_text(encoding="utf-8").split("\t")[1])
    assert len(items) == 3


def test_det_config_on_the_real_config(tmp_path):
    yaml = pytest.importorskip("yaml")
    repo = Path("/tmp/ppocr_chk")
    from det_paddle import APP_POST, CONFIG, det_config, main as det_main, parse_metrics
    if not (repo / CONFIG).exists():
        pytest.skip("PaddleOCR checkout not available")
    data = tmp_path / "data"
    data.mkdir()
    (data / "det_train.txt").write_text("a\tx\n" * 330, encoding="utf-8")
    (data / "det_test.txt").write_text("b\tx\n", encoding="utf-8")
    assert det_main(["config", "--repo", str(repo), "--data", str(data), "--out", str(tmp_path / "o"),
                     "--epochs", "30", "--lr", "0.00005", "--batch", "8", "--gpus", "2",
                     "--pretrained", "/x/PP-OCRv6_tiny_det_pretrained"]) == 0
    base = yaml.load((repo / CONFIG).read_text(encoding="utf-8"), Loader=yaml.Loader)
    cfg = yaml.load((tmp_path / "o" / "det_config.yml").read_text(encoding="utf-8"), Loader=yaml.Loader)  # as PaddleOCR reads it
    assert cfg["Global"]["epoch_num"] == 30 and cfg["Global"]["eval_batch_step"] == [0, 2 * 21]  # 330 / 16 -> 21 steps
    lr = cfg["Optimizer"]["lr"]
    assert isinstance(lr["learning_rate"], float) and lr["learning_rate"] == pytest.approx(5e-5) and lr["warmup_epoch"] == 1.0
    assert {k: cfg["PostProcess"][k] for k in APP_POST} == APP_POST
    assert cfg["Train"]["dataset"]["label_file_list"] == [str((data / "det_train.txt").resolve())]
    assert cfg["Eval"]["dataset"]["label_file_list"] == [str((data / "det_test.txt").resolve())]
    maps = {list(t)[0]: list(t.values())[0] for t in cfg["Train"]["dataset"]["transforms"]}
    assert maps["MakeShrinkMap"] == {"shrink_ratio": 0.6, "min_text_size": 8}
    assert maps["MakeBorderMap"] == {"shrink_ratio": 0.6, "thresh_min": 0.3, "thresh_max": 0.7}
    ev = {list(t)[0]: list(t.values())[0] for t in cfg["Eval"]["dataset"]["transforms"]}
    assert ev["DetResizeForTest"] == {"limit_side_len": 960, "limit_type": "max"}
    # everything else is untouched
    for key in ("Architecture", "Loss", "Metric"):
        assert cfg[key] == base[key]
    assert [list(t)[0] for t in cfg["Train"]["dataset"]["transforms"]] == [list(t)[0] for t in base["Train"]["dataset"]["transforms"]]
    assert cfg["Optimizer"]["regularizer"] == base["Optimizer"]["regularizer"]
    assert cfg["Global"]["use_ema"] == base["Global"]["use_ema"] and cfg["Global"]["ema_decay"] == base["Global"]["ema_decay"]
    # commands
    cfgp = str(tmp_path / "o" / "det_config.yml")
    assert det_main(["train", "--repo", str(repo), "--config", cfgp, "--gpus", "2", "--dry-run"]) == 0
    assert det_main(["export", "--repo", str(repo), "--config", cfgp, "--weights", "w", "--out-dir", str(tmp_path / "i"), "--dry-run"]) == 0
    log = "noise hmean:0.1\n[x] ppocr INFO: metric eval ***************\n[x] ppocr INFO: precision:0.81\n" \
          "[x] ppocr INFO: recall:0.62\n[x] ppocr INFO: hmean:0.7023\n[x] ppocr INFO: fps:40.5\n"
    assert parse_metrics(log) == {"precision": 0.81, "recall": 0.62, "hmean": 0.7023, "fps": 40.5}
