import argparse
import json
import random
import shutil
from pathlib import Path

from rxreader.catalog import Catalog, load_catalog
from rxreader.data.sources import Crop, load_bd_crops, load_rxhandbd
from rxreader.schema import Prescription
from rxreader.synth.augment import phone_photo
from rxreader.synth.render import render_page, sample_lines

FONTS = sorted((Path(__file__).parents[3] / "assets" / "fonts").glob("*/*.ttf"))


def _write_pages(catalog: Catalog, crops: list[Crop], n: int, rng: random.Random, fonts: list[Path], out: Path) -> None:
    (out / "pages").mkdir(parents=True, exist_ok=True)
    with (out / "pages.jsonl").open("w") as f:
        for i in range(1, n + 1):
            lines = sample_lines(catalog, crops, rng, rng.randint(2, 8))
            img = phone_photo(render_page(lines, rng, fonts), rng).convert("RGB")
            img.thumbnail((1280, 1280))
            rel = f"pages/{i:06d}.jpg"
            img.save(out / rel, quality=95)
            target = Prescription(lines=[sl.label for sl in lines]).model_dump_json(exclude_none=True)
            f.write(json.dumps({"image": rel, "target": target}) + "\n")


def _write_words(crops: list[Crop], out: Path) -> None:
    (out / "words").mkdir(parents=True, exist_ok=True)
    with (out / "words.jsonl").open("w") as f:
        for i, c in enumerate(crops, 1):
            rel = f"words/{i:06d}{c.image.suffix.lower()}"
            shutil.copyfile(c.image, out / rel)
            f.write(json.dumps({"image": rel, "target": c.text}) + "\n")


def build(catalog_path: Path, pages: int, val_pages: int, seed: int, out: Path, raw: Path = Path("data/raw"), fonts: list[Path] = FONTS) -> None:
    catalog = Catalog(load_catalog(catalog_path))
    crops = load_bd_crops(raw / "bd") + load_rxhandbd(raw / "rxhandbd")
    train_crops = [c for c in crops if c.split == "train"]
    val_words = [c for c in load_rxhandbd(raw / "rxhandbd") if c.split == "test"]
    _write_pages(catalog, crops, pages, random.Random(seed), fonts, out / "train")
    _write_pages(catalog, crops, val_pages, random.Random(seed + 1), fonts, out / "val")
    _write_words(train_crops, out / "train")
    _write_words(val_words, out / "val")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
    ap.add_argument("--pages", type=int, default=4000)
    ap.add_argument("--val-pages", type=int, default=300)
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", type=Path, default=Path("data/synth"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    a = ap.parse_args()
    build(a.catalog, a.pages, a.val_pages, a.seed, a.out, a.raw)


if __name__ == "__main__":
    main()
