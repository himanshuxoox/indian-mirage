"""scripts/score_phone_results.py: reading the app's .jsonl and comparing it with Python."""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

from score_phone_results import compare, load_jsonl, timing  # noqa: E402


def _rec(name, boxes, total=100.0):
    return {"file": name, "boxes": [{"box": b, "text": t, "score": 0.9, "det_score": 0.8} for b, t in boxes],
            "lines": [t for _, t in boxes], "text": " ".join(t for _, t in boxes),
            "timing_ms": {"decode_ms": 5.0, "det_ms": 40.0, "det_model_ms": 30.0, "crop_ms": 2.0,
                          "rec_ms": 50.0, "rec_model_ms": 45.0, "total_ms": total}}


A = [[0, 0], [10, 0], [10, 5], [0, 5]]
B = [[0, 9], [10, 9], [10, 14], [0, 14]]


def test_load_and_compare(tmp_path):
    jsonl = tmp_path / "run.jsonl"
    jsonl.write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in [
        _rec("a.jpg", [(A, "नमस्ते"), (B, "दिल्ली")]),
        _rec("b.jpg", [(A, "x")]),
    ]) + "\n", encoding="utf-8")
    py = tmp_path / "py"
    py.mkdir()
    (py / "a.json").write_text(json.dumps(_rec("a.jpg", [(A, "नमस्ते"), (B, "दिल्ली")]), ensure_ascii=False),
                               encoding="utf-8")
    moved = [[1, 0], [10, 0], [10, 5], [0, 5]]
    (py / "b.json").write_text(json.dumps(_rec("b.jpg", [(moved, "x")])), encoding="utf-8")

    phone = load_jsonl(jsonl)
    assert sorted(phone) == ["a", "b"]
    c = compare(phone, py)
    assert c["photos"] == 2 and c["photos_same_boxes"] == 1
    assert c["python_boxes"] == 3 and c["identical_boxes"] == 2
    assert c["identical_texts_on_identical_boxes"] == 2
    assert [d["photo"] for d in c["photos_differing"]] == ["b"]


def test_timing_summary():
    phone = {str(i): _rec(f"{i}.jpg", [(A, "abcd")], total=float(t)) for i, t in enumerate([100, 200, 300, 400])}
    t = timing(phone)
    assert t["total_ms"]["median"] == 250.0
    assert t["total_ms"]["p90"] == 400.0 and t["total_ms"]["max"] == 400.0
    assert t["rec_model_ms_per_100_chars"] == round(4 * 45.0 / 16 * 100, 1)
