import io
import random
from pathlib import Path

import pytest
from PIL import Image

from rxreader.catalog import Catalog, load_catalog
from rxreader.data.sources import Crop
from rxreader.normalize import normalize_dose, normalize_duration, normalize_strength
from rxreader.synth.augment import phone_photo
from rxreader.synth.render import render_page, sample_lines
from rxreader.synth.vocab import DOSE_WRITTEN, DURATION_WRITTEN

ROOT = Path(__file__).parent.parent
FONTS = sorted((ROOT / "assets" / "fonts").glob("*/*.ttf"))


@pytest.fixture(scope="module")
def catalog():
    return Catalog(load_catalog(ROOT / "tests" / "fixtures" / "catalog.csv"))


def make_crops(tmp_path, split="train", n=3):
    crops = []
    for i in range(n):
        p = tmp_path / f"{split}{i}.png"
        Image.new("RGB", (160, 40), "white").save(p)
        crops.append(Crop(p, f"Tab Crop{split}{i}", None, split))
    return crops


def test_written_vocab_all_normalizes():
    assert all(normalize_dose(d) is not None for d in DOSE_WRITTEN)
    assert all(normalize_duration(d) is not None for d in DURATION_WRITTEN)


def test_labels_round_trip(catalog, tmp_path):
    lines = sample_lines(catalog, make_crops(tmp_path), random.Random(1), 200)
    assert len(lines) == 200
    assert any(l.crop for l in lines) and any(not l.crop for l in lines)
    for l in lines:
        w = l.written
        assert l.label.strength == normalize_strength(w["strength"])
        assert l.label.dose_pattern == normalize_dose(w["dose"])
        assert l.label.duration_days == normalize_duration(w["duration"])
        assert l.label.instructions == w["instructions"]
        if l.crop:
            assert l.label.drug == l.crop.text
        else:
            assert w["drug"] in l.text and l.label.form is not None


def test_no_strength_product_has_no_strength(catalog):
    only = Catalog([p for p in catalog.products if p.name == "Ointment Soothe"])
    assert all(l.label.strength is None for l in sample_lines(only, [], random.Random(0), 20))


def test_only_train_crops_used(catalog, tmp_path):
    crops = make_crops(tmp_path, "test") + make_crops(tmp_path, "train", 1)
    lines = sample_lines(catalog, crops, random.Random(2), 100, crop_frac=0.9)
    assert {l.crop.split for l in lines if l.crop} == {"train"}


def png_bytes(seed, tmp_path, photo):
    rng = random.Random(seed)
    img = render_page(sample_lines(Catalog(load_catalog(ROOT / "tests/fixtures/catalog.csv")), make_crops(tmp_path), rng, 5), rng, FONTS)
    if photo:
        img = phone_photo(img, rng)
    buf = io.BytesIO()
    img.save(buf, "PNG")
    return buf.getvalue()


def test_deterministic(tmp_path):
    assert FONTS
    for photo in (False, True):
        assert png_bytes(7, tmp_path, photo) == png_bytes(7, tmp_path, photo)
    assert png_bytes(7, tmp_path, False) != png_bytes(8, tmp_path, False)


def test_render_size(catalog, tmp_path):
    rng = random.Random(3)
    img = phone_photo(render_page(sample_lines(catalog, make_crops(tmp_path), rng, 6), rng, FONTS), rng)
    assert img.mode == "RGB" and max(img.size) <= 1280


def _long_lines():
    from rxreader.schema import RxLine
    from rxreader.synth.render import SynthLine

    w = {"drug": "Syp. Amoxicillin and Potassium Clavulanate Oral Suspension Forte", "strength": "500 mg/5 ml",
         "dose": "1-1-1-1", "duration": "for 2 weeks", "instructions": "empty stomach"}
    return [SynthLine(" ".join(w.values()), RxLine(drug="x"), None, w) for _ in range(12)]


def _ink(img):
    import numpy as np

    g = np.asarray(img.convert("L"))
    return g < np.median(g) - 70  # darker than the paper, robust to brightness/contrast


def test_long_names_not_truncated_on_right():
    for seed in range(5):
        img = render_page(_long_lines(), random.Random(seed), FONTS)
        assert not _ink(img)[:, 900 - 30 :].any()


def test_phone_photo_keeps_ink_off_the_edges():
    for seed in range(30):
        rng = random.Random(seed)
        page = render_page(_long_lines(), rng, FONTS)
        ink = _ink(phone_photo(page, rng))
        assert ink.any() and not (ink[:8].any() or ink[-8:].any() or ink[:, :8].any() or ink[:, -8:].any())


def test_pasted_crop_is_trimmed_to_its_ink():
    from PIL import Image, ImageDraw

    from rxreader.synth.render import fit_crop

    im = Image.new("RGB", (128, 128), (235, 235, 230))  # square crop, word in the middle, wide margins
    ImageDraw.Draw(im).rectangle((34, 54, 93, 73), fill=(20, 20, 20))  # 60 x 20 px of ink
    out = fit_crop(im, 40)
    assert out.height == 40
    assert 95 <= out.width <= 125  # ink aspect 3:1 plus a small margin (~107 px), not the 40 px square
    dark = out.convert("L").point(lambda v: 255 if v < 128 else 0).getbbox()
    assert dark[3] - dark[1] >= 30  # the ink fills most of the height
