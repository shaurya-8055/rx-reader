import argparse
import json
from pathlib import Path

from rxreader.data.sources import Page, load_split
from rxreader.schema import GoldLine, GoldPage


def write_gold_templates(pages: list[Page], out: Path) -> int:
    """Write one template per page; existing files are never overwritten."""
    out.mkdir(parents=True, exist_ok=True)
    written = 0
    for page in pages:
        path = out / f"{page.page_id}.json"
        if path.exists():
            continue
        gold = GoldPage(
            page_id=page.page_id,
            source=page.source,
            lines=[GoldLine(drug=d, generic="") for d in page.known_drugs],
        )
        # owner sets "labelled": true after filling in every line (zero lines is valid for blank pages)
        path.write_text(json.dumps({**gold.model_dump(), "labelled": False}, indent=1))
        written += 1
    return written


def load_gold(page_id: str, root: Path = Path("data/gold")) -> GoldPage:
    data = json.loads((root / f"{page_id}.json").read_text())
    if data.pop("labelled", False) is not True:
        raise ValueError(f"{page_id}: gold file is not marked \"labelled\": true")
    gold = GoldPage.model_validate(data)
    unlabelled = [l.drug for l in gold.lines if not l.generic.strip()]
    if unlabelled:
        raise ValueError(f"{page_id}: {len(unlabelled)} line(s) have no generic label yet")
    return gold


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/gold"))
    args = ap.parse_args()
    pages = load_split("dev", args.splits, args.raw) + load_split("test", args.splits, args.raw)
    print(f"wrote {write_gold_templates(pages, args.out)} templates ({len(pages)} pages)")


if __name__ == "__main__":
    main()
