import json
import random
from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from rxreader.data.gold import load_gold, write_gold_templates
from rxreader.data.sources import (
    Page,
    dedupe_pages,
    load_bd_crops,
    load_mirage,
    load_own,
    load_rxhandbd,
    load_split,
    split_pages,
)


def make_img(path: Path, seed: int, quality: int | None = None) -> Path:
    rnd = random.Random(seed)
    im = Image.new("L", (256, 256), 255)
    d = ImageDraw.Draw(im)
    for _ in range(25):
        x, y = rnd.randrange(256), rnd.randrange(256)
        d.rectangle([x, y, x + rnd.randrange(10, 120), y + rnd.randrange(10, 120)], fill=rnd.randrange(256))
    if quality is None:
        im.save(path)
    else:
        im.convert("RGB").save(path, "JPEG", quality=quality)
    return path


def test_dedupe_drops_near_duplicate(tmp_path):
    a = make_img(tmp_path / "a.png", 1)
    a_jpg = make_img(tmp_path / "a70.jpg", 1, quality=70)
    b = make_img(tmp_path / "b.png", 2)
    pages = [Page("m1", "mirage", a_jpg, []), Page("h1", "hmr65", a, []), Page("h2", "hmr65", b, [])]
    kept = {p.page_id for p in dedupe_pages(pages)}
    assert kept == {"h1", "h2"}  # hmr65 outranks mirage


def test_dedupe_priority_own_first(tmp_path):
    a = make_img(tmp_path / "a.png", 1)
    b = make_img(tmp_path / "b.png", 1)
    kept = dedupe_pages([Page("h", "hmr65", a, []), Page("o", "own", b, [])])
    assert [p.page_id for p in kept] == ["o"]


def pages_for_split(tmp_path):
    img = make_img(tmp_path / "x.png", 3)
    return [Page(f"{s}{i}", s, img, []) for s in ("hmr65", "mirage", "own") for i in range(10)]


def test_splits_disjoint_and_stable(tmp_path):
    pages = pages_for_split(tmp_path)
    s1, s2 = split_pages(pages, seed=5), split_pages(list(reversed(pages)), seed=5)
    assert s1 == s2
    assert not set(s1["dev"]) & set(s1["test"])
    assert set(s1["dev"]) | set(s1["test"]) == {p.page_id for p in pages}
    assert len(s1["dev"]) == 9  # 3 per source at 0.3


def test_split_rejects_duplicate_page_ids(tmp_path):
    img = make_img(tmp_path / "x.png", 3)
    with pytest.raises(ValueError, match="dup"):
        split_pages([Page("dup", "own", img, []), Page("dup", "own", img, [])])


def test_load_own(tmp_path):
    make_img(tmp_path / "b.PNG", 1)
    make_img(tmp_path / "a.jpg", 2)
    (tmp_path / "notes.txt").write_text("x")
    pages = load_own(tmp_path)
    assert [(p.page_id, p.source, p.known_drugs) for p in pages] == [("own_a", "own", []), ("own_b", "own", [])]


def test_load_split_roundtrip(tmp_path):
    raw = tmp_path / "raw"
    (raw / "own").mkdir(parents=True)
    for i in range(4):
        make_img(raw / "own" / f"p{i}.png", 10 + i)
    ids = [p.page_id for p in load_own(raw / "own")]
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": ids[:1], "test": ids[1:]}))
    assert [p.page_id for p in load_split("dev", splits, raw)] == ids[:1]
    assert len(load_split("test", splits, raw)) == 3


def test_template_prefills_only_names(tmp_path):
    page = Page("p1", "own", tmp_path / "x.png", ["Dolo 650", "Azithral"])
    assert write_gold_templates([page], tmp_path / "gold") == 1
    d = json.loads((tmp_path / "gold" / "p1.json").read_text())
    assert d["page_id"] == "p1" and d["source"] == "own"
    assert [(l["drug"], l["generic"]) for l in d["lines"]] == [("Dolo 650", ""), ("Azithral", "")]
    for l in d["lines"]:
        assert all(l[k] is None for k in ("strength", "form", "dose_pattern", "duration_days", "instructions"))


def test_template_never_overwrites(tmp_path):
    out = tmp_path / "gold"
    out.mkdir()
    (out / "p1.json").write_text("KEEP")
    assert write_gold_templates([Page("p1", "own", tmp_path / "x.png", ["A"])], out) == 0
    assert (out / "p1.json").read_text() == "KEEP"


def test_unlabelled_gold_rejected(tmp_path):
    out = tmp_path / "gold"
    write_gold_templates([Page("p1", "own", tmp_path / "x.png", ["A"])], out)
    with pytest.raises(ValueError):
        load_gold("p1", out)
    d = json.loads((out / "p1.json").read_text())
    d["labelled"] = True
    with pytest.raises(ValueError):  # labelled but generic still empty
        (out / "p1.json").write_text(json.dumps(d))
        load_gold("p1", out)
    d["lines"][0]["generic"] = "paracetamol"
    (out / "p1.json").write_text(json.dumps(d))
    assert load_gold("p1", out).lines[0].generic == "paracetamol"


def test_zero_line_template_rejected_until_labelled(tmp_path):
    out = tmp_path / "gold"
    write_gold_templates([Page("own_a", "own", tmp_path / "x.png", [])], out)
    with pytest.raises(ValueError):
        load_gold("own_a", out)
    d = json.loads((out / "own_a.json").read_text())
    assert d["labelled"] is False
    d["labelled"] = True
    (out / "own_a.json").write_text(json.dumps(d))
    assert load_gold("own_a", out).lines == []


def test_load_mirage_reads_images_only(tmp_path):
    root = tmp_path / "mirage"
    (root / ".cache" / "huggingface").mkdir(parents=True)
    make_img(root / "a1.jpg", 1, quality=90)
    make_img(root / "B2.JPG", 2, quality=90)
    make_img(root / ".cache" / "huggingface" / "x.jpg", 3, quality=90)
    (root / ".gitattributes").write_text("*.jpg filter=lfs")
    pages = load_mirage(root)
    assert [p.page_id for p in pages] == ["mirage_B2", "mirage_a1"]
    assert all(p.source == "mirage" and p.known_drugs == [] for p in pages)


def _labels(path: Path, header: str, rows: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join([header, *rows]) + "\n")


def test_load_bd_crops_reads_layout(tmp_path):
    root = tmp_path / "bd"
    for part, name in (("Training", "training"), ("Validation", "validation"), ("Testing", "testing")):
        (root / "Dataset" / part / f"{name}_words").mkdir(parents=True)
        make_img(root / "Dataset" / part / f"{name}_words" / "0.png", 1)
        _labels(root / "Dataset" / part / f"{name}_labels.csv", "IMAGE,MEDICINE_NAME,GENERIC_NAME", [f"0.png,Napa {name},Paracetamol"])
    (root / "Dataset.zip").write_text("zip")
    crops = sorted(load_bd_crops(root), key=lambda c: c.text)
    assert [(c.text, c.generic, c.split) for c in crops] == [
        ("Napa testing", "Paracetamol", "test"), ("Napa training", "Paracetamol", "train"), ("Napa validation", "Paracetamol", "train")]
    assert all(c.image.exists() for c in crops)


def test_load_rxhandbd_keeps_its_split(tmp_path):
    root = tmp_path / "rxhandbd"
    (root / "Train_Set").mkdir(parents=True)
    (root / "Test_Set").mkdir()
    make_img(root / "Train_Set" / "P1116.jpg", 1, quality=90)
    make_img(root / "Test_Set" / "P0001.jpg", 2, quality=90)
    _labels(root / "Train_Label.csv", "Images,Text", ["P1116.jpg,Clavusef sw "])
    _labels(root / "Test_Labels.csv", "Images,Text", ["P0001.jpg,Nexcital"])
    crops = sorted(load_rxhandbd(root), key=lambda c: c.split)
    assert [(c.text, c.generic, c.split, c.image.name) for c in crops] == [
        ("Nexcital", None, "test", "P0001.jpg"), ("Clavusef sw", None, "train", "P1116.jpg")]
