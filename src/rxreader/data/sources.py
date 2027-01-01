import argparse
import csv
import json
import random
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import imagehash
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp"}
PRIORITY = {"own": 0, "hmr65": 1, "mirage": 2}


def source_of(page_id: str) -> str | None:
    """The source a page id belongs to: every loader prefixes ids with "<source>_"."""
    prefix = page_id.split("_", 1)[0]
    return prefix if prefix in PRIORITY else None


@dataclass
class Page:
    page_id: str
    source: str
    image: Path
    known_drugs: list[str]  # medicine names the source dataset itself labels


@dataclass
class Crop:
    image: Path
    text: str
    generic: str | None
    split: Literal["train", "test"]


def _blocked(name: str, root: Path):
    raise NotImplementedError(
        f"{name}: write this loader against the downloaded dataset layout under {root}"
    )


def load_hmr65(root: Path) -> list[Page]:
    _blocked("load_hmr65", root)


def _images(root: Path) -> list[Path]:
    """Top-level image files only (skips hf download's .cache/ and .gitattributes)."""
    return sorted(p for p in root.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)


def load_mirage(root: Path) -> list[Page]:
    # the released records come without a labels file: every line is labelled by hand
    return [Page("mirage_" + p.stem, "mirage", p, []) for p in _images(root)]


def _rows(path: Path) -> list[dict[str, str]]:
    with path.open(newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_bd_crops(root: Path) -> list[Crop]:
    """Doctor's Handwritten Prescription BD: <Part>/<part>_words/*.png + <part>_labels.csv.

    Training and Validation are used for training; Testing is kept as the held-out split.
    """
    crops: list[Crop] = []
    for labels in sorted(root.rglob("*_labels.csv")):
        part = labels.name.removesuffix("_labels.csv")  # training / validation / testing
        words = labels.parent / f"{part}_words"
        split = "test" if part == "testing" else "train"
        crops += [Crop(words / r["IMAGE"], r["MEDICINE_NAME"].strip(), r["GENERIC_NAME"].strip() or None, split)
                  for r in _rows(labels)]
    return crops


def load_rxhandbd(root: Path) -> list[Crop]:
    """RxHandBD: Train_Set/ + Train_Label.csv and Test_Set/ + Test_Labels.csv (columns Images, Text)."""
    crops: list[Crop] = []
    for labels, folder, split in (("Train_Label.csv", "Train_Set", "train"), ("Test_Labels.csv", "Test_Set", "test")):
        crops += [Crop(root / folder / r["Images"], r["Text"].strip(), None, split) for r in _rows(root / labels)]
    return crops


def load_own(root: Path) -> list[Page]:
    return [Page("own_" + p.stem, "own", p, []) for p in _images(root)]


def dedupe_pages(pages: list[Page], max_hamming: int = 6) -> list[Page]:
    kept: list[tuple[Page, imagehash.ImageHash]] = []
    # sorted() is stable: input order is kept within a source
    for page in sorted(pages, key=lambda p: PRIORITY[p.source]):
        with Image.open(page.image) as im:
            h = imagehash.phash(im)
        if all(h - kh > max_hamming for _, kh in kept):
            kept.append((page, h))
    return [p for p, _ in kept]


def split_pages(pages: list[Page], dev_frac: float = 0.3, seed: int = 13) -> dict[str, list[str]]:
    dupes = sorted(i for i, n in Counter(p.page_id for p in pages).items() if n > 1)
    if dupes:
        raise ValueError(f"duplicate page ids: {dupes}")
    rng = random.Random(seed)
    dev: list[str] = []
    test: list[str] = []
    for source in sorted({p.source for p in pages}):
        ids = sorted(p.page_id for p in pages if p.source == source)
        rng.shuffle(ids)
        n = round(len(ids) * dev_frac)
        dev += ids[:n]
        test += ids[n:]
    assert not set(dev) & set(test), "dev and test splits overlap"
    return {"dev": sorted(dev), "test": sorted(test)}


def load_raw_pages(raw: Path) -> list[Page]:
    loaders = {"hmr65": load_hmr65, "mirage": load_mirage, "own": load_own}
    pages: list[Page] = []
    for name, loader in loaders.items():
        if (raw / name).is_dir():
            pages += loader(raw / name)
    return pages


def load_split(
    name: Literal["dev", "test"],
    splits: Path = Path("data/splits.json"),
    raw: Path = Path("data/raw"),
) -> list[Page]:
    ids = set(json.loads(splits.read_text())[name])
    return [p for p in load_raw_pages(raw) if p.page_id in ids]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = ap.parse_args()
    pages = dedupe_pages(load_raw_pages(args.raw))
    splits = split_pages(pages)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(splits, indent=1))
    source_of = {p.page_id: p.source for p in pages}
    for source in sorted({p.source for p in pages}):
        counts = {k: sum(source_of[i] == source for i in ids) for k, ids in splits.items()}
        print(f"{source}: total={sum(counts.values())} dev={counts['dev']} test={counts['test']}")
    print(f"all: dev={len(splits['dev'])} test={len(splits['test'])}")


if __name__ == "__main__":
    main()
