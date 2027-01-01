import random
from dataclasses import dataclass
from pathlib import Path

from PIL import Image, ImageChops, ImageDraw, ImageFont

from rxreader.catalog import Catalog
from rxreader.data.sources import Crop
from rxreader.normalize import normalize_dose, normalize_duration, normalize_strength
from rxreader.schema import RxLine
from rxreader.synth.vocab import (
    CLINICS,
    DOSE_WRITTEN,
    DURATION_WRITTEN,
    FORM_PREFIX,
    INSTRUCTIONS,
    PATIENTS,
)

W, H = 900, 1200
FORMS = ("tablet", "capsule", "syrup", "injection", "drops", "ointment")


@dataclass
class SynthLine:
    text: str
    label: RxLine
    crop: Crop | None
    written: dict[str, str | None]  # raw drawn strings; label is derived from these


def _form(dosage_form: str | None) -> str:
    low = (dosage_form or "").lower()
    return next((f for f in FORMS if f in low), "other")


def sample_lines(catalog: Catalog, crops: list[Crop], rng: random.Random, n: int, crop_frac: float = 0.3) -> list[SynthLine]:
    products = [p for p in catalog.products if p.name.strip()]
    train = [c for c in crops if c.split == "train"]
    out = []
    for _ in range(n):
        crop = rng.choice(train) if train and rng.random() < crop_frac else None
        w: dict[str, str | None] = {
            "strength": None,
            "dose": rng.choice(DOSE_WRITTEN),
            "duration": rng.choice(DURATION_WRITTEN) if rng.random() < 0.8 else None,
            "instructions": rng.choice(INSTRUCTIONS) if rng.random() < 0.4 else None,
        }
        if crop:
            w["drug"], form = crop.text, None
        else:
            p = rng.choice(products)
            form = _form(p.dosage_form)
            w["drug"] = f"{FORM_PREFIX.get(form, 'Tab.')} {p.name}"
            if p.strength and rng.random() < 0.6:
                w["strength"] = p.strength
        drug = crop.text if crop else p.name
        label = RxLine(
            drug=drug,
            strength=normalize_strength(w["strength"]),
            form=form,
            dose_pattern=normalize_dose(w["dose"]),
            duration_days=normalize_duration(w["duration"]),
            instructions=w["instructions"],
        )
        text = " ".join(v for k in ("drug", "strength", "dose", "duration", "instructions") if (v := w[k]))
        out.append(SynthLine(text, label, crop, w))
    return out


def _ink_text(page, text, font, xy, ink, slant, rng):
    """Draw text on its own layer, shear it for slant, then composite."""
    x, y = xy
    layer = Image.new("L", (W, int(font.size * 2)), 0)
    ImageDraw.Draw(layer).text((10, font.size * 0.3), text, font=font, fill=rng.randint(200, 255))
    layer = layer.transform(layer.size, Image.AFFINE, (1, slant, -slant * layer.size[1] / 2, 0, 1, 0), Image.BICUBIC)
    page.paste(Image.new("RGB", layer.size, ink), (x - 10, y), layer)
    bbox = layer.getbbox()
    return x - 10 + (bbox[2] if bbox else 10)


def fit_crop(crop: Image.Image, h: int, max_w: int = 380) -> Image.Image:
    """Trim a word crop to its ink (dataset crops carry wide blank margins), then scale it to height h."""
    gray = crop.convert("L")
    hist, half = gray.histogram(), gray.width * gray.height / 2
    paper = next(v for v in range(256) if sum(hist[: v + 1]) >= half)  # median: the background is most of the crop
    bbox = gray.point(lambda v: 255 if v < min(200, paper - 40) else 0).getbbox()
    if bbox:
        m = max(2, round(0.06 * (bbox[3] - bbox[1])))
        crop = crop.crop((max(0, bbox[0] - m), max(0, bbox[1] - m),
                          min(crop.width, bbox[2] + m), min(crop.height, bbox[3] + m)))
    return crop.resize((min(max_w, max(1, round(crop.width * h / crop.height))), h))


def render_page(lines: list[SynthLine], rng: random.Random, fonts: list[Path]) -> Image.Image:
    if len(lines) > 12:
        raise ValueError("at most 12 lines fit on a page")
    path = rng.choice(fonts)
    ink = rng.choice([(25, 35, 120), (20, 20, 30), (40, 50, 140)])
    tone = rng.randint(238, 252)
    page = Image.new("RGB", (W, H), (tone, tone, tone - rng.randint(0, 8)))

    def font(size):
        return ImageFont.truetype(str(path), int(size * rng.uniform(0.9, 1.1)))

    def fit(size, widths, maxw):
        """Largest font <= size whose rendered strings (measured at that font) fit maxw."""
        f = ImageFont.truetype(str(path), max(int(size), 8))
        while f.size > 8 and sum(wf(f) for wf in widths) > maxw:
            f = ImageFont.truetype(str(path), f.size - 1)
        return f

    draw = ImageDraw.Draw(page)
    draw.text((W // 2, 50), rng.choice(CLINICS), font=font(44), fill=ink, anchor="mm")
    draw.line((40, 90, W - 40, 90), fill=ink, width=2)
    _ink_text(page, f"Name: {rng.choice(PATIENTS)}", font(30), (50, 110), ink, 0.0, rng)
    date = f"{rng.randint(1, 28)}/{rng.randint(1, 12)}/{rng.randint(2023, 2026)}"
    _ink_text(page, f"Date: {date}", font(30), (W - 300, 110), ink, 0.0, rng)
    draw.line((40, 165, W - 40, 165), fill=ink, width=1)
    _ink_text(page, "Rx", font(80), (50, 180), ink, 0.1, rng)

    top, row = 290, min(110, (H - 290 - 100) // max(len(lines), 1))
    for i, line in enumerate(lines):
        y = top + i * row + rng.randint(-4, 4)
        slant = rng.uniform(-0.25, 0.1)
        size = min(row * 0.38, 40) * rng.uniform(0.85, 1.1)
        x = 70 + rng.randint(0, 20)
        w = line.written
        crop_w = 0
        if line.crop:
            h = int(row * 0.45)
            crop = fit_crop(Image.open(line.crop.image).convert("RGB"), h)
            crop_w = crop.width + 10
        rest = " ".join(v for k in ("dose", "duration", "instructions") if (v := w[k]))
        x2 = 110 + rng.randint(0, 25)
        right = W - 50
        f1 = fit(
            size,
            [lambda f: crop_w + (0 if line.crop else f.getlength(w["drug"])), lambda f: f.getlength(w["strength"]) + 15 if w["strength"] else 0],
            right - x - 15,
        )
        f2 = fit(size, [lambda f: f.getlength(rest)], right - x2)
        if line.crop:
            box = (x, y + 5, x + crop.width, y + 5 + h)
            page.paste(ImageChops.multiply(page.crop(box), crop), box)
            x += crop_w
        else:
            x = _ink_text(page, w["drug"], f1, (x, y), ink, slant, rng) + 15
        if w["strength"]:
            _ink_text(page, w["strength"], f1, (x, y), ink, slant, rng)
        _ink_text(page, rest, f2, (x2, y + int(row * 0.42)), ink, slant, rng)
    return page
