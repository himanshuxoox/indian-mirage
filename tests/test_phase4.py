"""Phase 4: BSTD training words for Track A (prepare_bstd_rec.py) and extra label files in track_a_paddle.py."""

import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

cv2 = pytest.importorskip("cv2")

from prepare_bstd_rec import check_word, load_dict, main as prepare_main, parse_repeat  # noqa: E402


def _fake_bstd(root: Path) -> Path:
    rec = root / "Recognition"
    items = {}
    words = [("train", "hindi", "a.jpg", "नमस्ते"), ("train", "hindi", "b.jpg", "दि‍ल्ली"),  # ZWJ dropped by normalize
             ("train", "hindi", "c.jpg", "தமிழ்"), ("train", "hindi", "d.jpg", "क" * 30),
             ("train", "hindi", "e.jpg", ""), ("train", "english", "f.jpg", "HOTEL"),
             ("train", "marathi", "g.jpg", "पुणे"), ("train", "hindi", "missing.jpg", "घर")]
    for split, lang, name, text in words:
        folder = rec / split / lang
        folder.mkdir(parents=True, exist_ok=True)
        if name != "missing.jpg":
            cv2.imwrite(str(folder / name), np.full((24, 60, 3), 200, np.uint8))
        items[name] = {"path": f"Recognition/{split}/{lang}/{name}", "language": lang, "text": text}
    (rec / "train_recognition_data.json").write_text(json.dumps(items, ensure_ascii=False), encoding="utf-8")
    return rec


def _dict(path: Path) -> Path:
    chars = sorted(set("नमस्तेदिल्लीकपुणेघर" + "HOTEL"))
    path.write_text("\n".join(chars) + "\n", encoding="utf-8")
    return path


def test_helpers(tmp_path):
    d = load_dict(_dict(tmp_path / "dict.txt"))
    assert " " in d and "न" in d and "த" not in d
    assert " " not in load_dict(tmp_path / "dict.txt", use_space_char=False)
    assert parse_repeat("hindi=3, marathi=2") == {"hindi": 3, "marathi": 2}
    assert check_word("", d, 25) == "empty"
    assert check_word("क" * 26, d, 25) == "too_long"
    assert check_word("தமிழ்", d, 25) == "char_not_in_dict"
    assert check_word("नमस्ते", d, 25) is None


def test_prepare_bstd(tmp_path):
    rec = _fake_bstd(tmp_path / "bstd")
    out = tmp_path / "data"
    code = prepare_main(["--data", str(tmp_path / "bstd"), "--dict", str(_dict(tmp_path / "dict.txt")),
                         "--out", str(out), "--repeat", "hindi=3"])
    assert code == 0
    assert (out / "bstd").is_symlink() and Path(os.path.realpath(out / "bstd")) == rec.resolve()
    lines = (out / "labels_bstd.txt").read_text(encoding="utf-8").splitlines()
    hindi = [l for l in lines if "/hindi/" in l]
    assert sorted(set(hindi)) == ["bstd/train/hindi/a.jpg\tनमस्ते", "bstd/train/hindi/b.jpg\tदिल्ली"]
    assert len(hindi) == 6  # 2 kept words x 3
    assert "bstd/train/english/f.jpg\tHOTEL" in lines and "bstd/train/marathi/g.jpg\tपुणे" in lines
    for line in set(lines):  # every path resolves from the data folder, as PaddleOCR reads it
        assert (out / line.split("\t")[0]).exists()
    report = json.loads((out / "labels_bstd.txt.report.json").read_text(encoding="utf-8"))
    assert report["languages"]["hindi"]["dropped"] == {"char_not_in_dict": 1, "too_long": 1, "empty": 1,
                                                       "missing_image": 1}
    assert report["lines"] == len(lines) == 8 and report["licence"].startswith("CC BY-SA 4.0")
    # running again with the same link works; the test split is refused
    assert prepare_main(["--data", str(rec), "--dict", str(tmp_path / "dict.txt"), "--out", str(out)]) == 0
    with pytest.raises(SystemExit):
        prepare_main(["--data", str(rec), "--dict", str(tmp_path / "dict.txt"), "--out", str(out), "--split", "test"])


def test_track_a_extra_labels(tmp_path):
    yaml = pytest.importorskip("yaml")
    from track_a_paddle import main, train_overrides
    data = tmp_path / "data"
    data.mkdir()
    (data / "labels.txt").write_text("images/0.jpg\tक\n", encoding="utf-8")
    (data / "labels_bstd.txt").write_text("bstd/train/hindi/a.jpg\tख\n", encoding="utf-8")
    opts = dict(o.split("=", 1) for o in train_overrides(data, tmp_path / "out", extra_labels=["labels_bstd.txt"]))
    value = opts["Train.dataset.label_file_list"]
    assert yaml.safe_load(value) == [str((data / "labels.txt").resolve()), str((data / "labels_bstd.txt").resolve())]
    assert yaml.safe_load(opts["Eval.dataset.label_file_list"]) == [str((data / "labels.txt").resolve())]
    repo = tmp_path / "repo"
    assert main(["train", "--repo", str(repo), "--data", str(data), "--out", str(tmp_path / "o"),
                 "--extra-labels", "nope.txt", "--dry-run"]) == 2
    assert main(["train", "--repo", str(repo), "--data", str(data), "--out", str(tmp_path / "o"),
                 "--extra-labels", "labels_bstd.txt", "--dry-run"]) == 0
    assert "labels_bstd.txt" in (tmp_path / "o" / "train_command.txt").read_text(encoding="utf-8")


def test_track_a_no_concat_aug(tmp_path):
    yaml = pytest.importorskip("yaml")
    from track_a_paddle import CONFIG, main
    repo, data = tmp_path / "repo", tmp_path / "data"
    (repo / CONFIG).parent.mkdir(parents=True)
    (repo / CONFIG).write_text(
        "Global:\n  max_text_length: &max_text_length 25\n"
        "Train:\n  dataset:\n    transforms:\n    - DecodeImage:\n        img_mode: BGR\n"
        "    - RecConAug:\n        prob: 0.5\n        max_text_length: *max_text_length\n"
        "    - RecAug: null\n", encoding="utf-8")
    data.mkdir()
    (data / "labels.txt").write_text("images/0.jpg\tक\n", encoding="utf-8")
    assert main(["train", "--repo", str(repo), "--data", str(data), "--out", str(tmp_path / "o"),
                 "--no-concat-aug", "--dry-run"]) == 0
    new = tmp_path / "o" / "config_no_concat_aug.yml"
    cfg = yaml.safe_load(new.read_text(encoding="utf-8"))
    assert [list(t)[0] for t in cfg["Train"]["dataset"]["transforms"]] == ["DecodeImage", "RecAug"]
    assert cfg["Global"]["max_text_length"] == 25
    assert str(new.resolve()) in (tmp_path / "o" / "train_command.txt").read_text(encoding="utf-8")
    assert main(["train", "--repo", str(repo), "--data", str(data), "--out", str(tmp_path / "p"), "--dry-run"]) == 0
    assert f"-c {CONFIG}" in (tmp_path / "p" / "train_command.txt").read_text(encoding="utf-8")


def test_track_a_float_overrides_parse_as_numbers(tmp_path):
    """PaddleOCR reads every -o value with yaml.load; PyYAML reads '5e-05' (no dot) as a string,
    which crashed round 4's first run (TypeError: learning rate must be float)."""
    yaml = pytest.importorskip("yaml")
    from track_a_paddle import train_overrides
    for lr, warmup in ((5e-5, 0.2), (1e-4, 0.3), (2e-6, 1e-5), (0.001, 1.0)):
        opts = dict(o.split("=", 1) for o in train_overrides(tmp_path, tmp_path / "out", lr=lr, warmup_epochs=warmup))
        got_lr = yaml.load(opts["Optimizer.lr.learning_rate"], Loader=yaml.Loader)
        got_warmup = yaml.load(opts["Optimizer.lr.warmup_epoch"], Loader=yaml.Loader)
        assert isinstance(got_lr, float) and got_lr == pytest.approx(lr), opts["Optimizer.lr.learning_rate"]
        assert isinstance(got_warmup, float) and got_warmup == pytest.approx(warmup), opts["Optimizer.lr.warmup_epoch"]
