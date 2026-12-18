import json

import pytest
from PIL import Image

from rxreader.data.gold import gold_status, main


def _gold(root, pid, labelled=True, generic="paracetamol"):
    root.mkdir(exist_ok=True)
    data = {"page_id": pid, "source": "own", "lines": [{"drug": "Dolo 650", "generic": generic}], "labelled": labelled}
    (root / f"{pid}.json").write_text(json.dumps(data))


def test_gold_status_buckets(tmp_path):
    _gold(tmp_path, "p1")
    _gold(tmp_path, "p2", labelled=False)
    _gold(tmp_path, "p3", generic="")
    (tmp_path / "p4.json").write_text("{not json")
    _gold(tmp_path, "x9")
    s = gold_status(["p1", "p2", "p3", "p4", "p5"], tmp_path)
    assert s == {"done": ["p1"], "unlabelled": ["p2"], "invalid": ["p3", "p4"],
                 "missing": ["p5"], "orphan": ["x9"]}


def test_status_cli_exit_code(tmp_path, capsys):
    raw, gold = tmp_path / "raw", tmp_path / "gold"
    (raw / "own").mkdir(parents=True)
    for name in ("a", "b"):
        Image.new("RGB", (8, 8)).save(raw / "own" / f"{name}.jpg")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": ["own_a"], "test": ["own_b"]}))
    args = ["--status", "--splits", str(splits), "--raw", str(raw), "--out", str(gold)]
    _gold(gold, "own_a")
    _gold(gold, "own_b", labelled=False)
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code == 1
    out = capsys.readouterr().out
    assert "unlabelled" in out and "own_b.json" in out and str(raw / "own" / "b.jpg") in out
    _gold(gold, "own_b")
    main(args)  # everything done: returns normally (exit 0)


def test_status_flags_mismatched_id_or_source(tmp_path):
    _gold(tmp_path, "own_a")  # source own: fine
    d = {"page_id": "own_b", "source": "mirage", "lines": [], "labelled": True}
    (tmp_path / "own_b.json").write_text(json.dumps(d))
    d = {"page_id": "own_x", "source": "own", "lines": [], "labelled": True}
    (tmp_path / "own_c.json").write_text(json.dumps(d))
    s = gold_status(["own_a", "own_b", "own_c"], tmp_path)
    assert s["done"] == ["own_a"] and s["invalid"] == ["own_b", "own_c"]


def test_status_counts_split_pages_whose_image_is_gone(tmp_path, capsys):
    raw, gold = tmp_path / "raw", tmp_path / "gold"
    (raw / "own").mkdir(parents=True)
    Image.new("RGB", (8, 8)).save(raw / "own" / "a.jpg")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": ["own_a", "own_gone"], "test": []}))
    _gold(gold, "own_a")
    with pytest.raises(SystemExit) as e:
        main(["--status", "--splits", str(splits), "--raw", str(raw), "--out", str(gold)])
    assert e.value.code == 1
    assert "no_image" in capsys.readouterr().out
