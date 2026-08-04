import json
from pathlib import Path

import pytest
from PIL import Image

from rxreader.data.sources import Crop
from rxreader.schema import Prescription
from rxreader.synth import build as B
from rxreader.train.format import to_chat

ROOT = Path(__file__).parent.parent
CATALOG = ROOT / "tests" / "fixtures" / "catalog.csv"


def _crops(d, tag, splits):
    out = []
    for i, s in enumerate(splits):
        p = d / f"{tag}{i}.png"
        Image.new("RGB", (160, 40), "white").save(p)
        out.append(Crop(p, f"Tab {tag}{i}", None, s))
    return out


@pytest.fixture
def fake(tmp_path, monkeypatch):
    d = tmp_path / "crops"
    d.mkdir()
    bd = _crops(d, "bd", ["train"] * 3)
    rx = _crops(d, "rx", ["train", "train", "test", "test"])
    monkeypatch.setattr(B, "load_bd_crops", lambda root: bd)
    monkeypatch.setattr(B, "load_rxhandbd", lambda root: rx)
    return tmp_path


def _rows(p):
    return [json.loads(x) for x in p.read_text().splitlines()]


def test_build_small(fake):
    out = fake / "synth"
    B.build(CATALOG, 5, 2, 7, out, fake / "raw")
    for split, n, w in (("train", 5, 5), ("val", 2, 2)):
        pages = _rows(out / split / "pages.jsonl")
        words = _rows(out / split / "words.jsonl")
        assert len(pages) == n and len(words) == w
        for r in pages + words:
            assert (out / split / r["image"]).is_file()
        for r in pages:
            assert 1 <= len(Prescription.model_validate_json(r["target"]).lines) <= 8
            assert max(Image.open(out / split / r["image"]).size) <= 1280
    assert {r["target"] for r in _rows(out / "val" / "words.jsonl")} == {"Tab rx2", "Tab rx3"}


def test_deterministic_and_splits_differ(fake):
    B.build(CATALOG, 3, 3, 7, fake / "a", fake / "raw")
    B.build(CATALOG, 3, 3, 7, fake / "b", fake / "raw")
    t = lambda o, s: [r["target"] for r in _rows(o / s / "pages.jsonl")]
    assert t(fake / "a", "train") == t(fake / "b", "train")
    assert t(fake / "a", "train") != t(fake / "a", "val")


def test_no_real_pages_read(fake, monkeypatch):
    seen = []
    orig_path_open, orig_img_open = Path.open, Image.open

    def path_open(self, *a, **k):
        seen.append(Path(self))
        return orig_path_open(self, *a, **k)

    def img_open(fp, *a, **k):
        seen.append(Path(fp) if isinstance(fp, (str, Path)) else Path("<buf>"))
        return orig_img_open(fp, *a, **k)

    monkeypatch.setattr(Path, "open", path_open)
    monkeypatch.setattr(Image, "open", img_open)
    raw = fake / "raw"
    B.build(CATALOG, 2, 1, 7, fake / "synth", raw)
    assert seen
    banned = [raw / n for n in ("hmr65", "mirage", "own")]
    assert not [p for p in seen if any(b in p.parents for b in banned)]


def test_chat_format():
    for task in ("page", "word"):
        m = to_chat("pages/1.jpg", "x", task)["messages"]
        assert [r["role"] for r in m] == ["system", "user", "assistant"]
        assert {"type": "image", "image": "pages/1.jpg"} in m[1]["content"]
        assert m[2]["content"] == [{"type": "text", "text": "x"}]
