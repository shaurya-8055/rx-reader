import json

from rxreader.train.sft import load_mix, mask_prompt, val_page_gold


def _write(d, name, rows):
    d.mkdir(parents=True, exist_ok=True)
    (d / name).write_text("".join(json.dumps(r) + "\n" for r in rows))


def test_load_mix_resolves_paths_against_jsonl_dir(tmp_path):
    t = '{"lines":[{"drug":"Pan"}]}'
    _write(tmp_path / "train", "pages.jsonl", [{"image": "pages/1.jpg", "target": t}] * 2)
    _write(tmp_path / "train", "words.jsonl", [{"image": "words/1.png", "target": "Dolo"}])
    _write(tmp_path / "val", "pages.jsonl", [{"image": "pages/1.jpg", "target": t}] * 3)
    _write(tmp_path / "val", "words.jsonl", [])
    train = load_mix(tmp_path, "train")
    assert [r["task"] for r in train] == ["page", "page", "word"]
    assert train[2] == {"image": str(tmp_path / "train/words/1.png"), "target": "Dolo", "task": "word"}
    assert len(load_mix(tmp_path, "val")) == 3
    gold = val_page_gold(tmp_path, 2)
    assert len(gold) == 2 and gold[0][1][0].drug == "Pan"


def test_mask_prompt_keeps_only_reply():
    marker = [7, 8]
    assert mask_prompt([1, 7, 8, 5, 7, 8, 9, 2], marker) == [-100] * 6 + [9, 2]
    assert mask_prompt([1, 2, 3], marker) == [-100] * 3
