import argparse
import json
from pathlib import Path

from rxreader.data.sources import Page, load_split, source_of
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


def gold_status(page_ids: list[str], root: Path) -> dict[str, list[str]]:
    """Bucket each split page by the state of its gold file; files for pages outside the list are orphans."""
    out: dict[str, list[str]] = {k: [] for k in ("done", "unlabelled", "invalid", "missing", "orphan")}
    for pid in page_ids:
        path = root / f"{pid}.json"
        if not path.exists():
            out["missing"].append(pid)
            continue
        try:
            if json.loads(path.read_text()).get("labelled") is not True:
                out["unlabelled"].append(pid)
                continue
            gold = load_gold(pid, root)
            if gold.page_id != pid or source_of(pid) not in (None, gold.source):
                out["invalid"].append(pid)  # copied template: id or source does not match the file
                continue
            out["done"].append(pid)
        except (ValueError, AttributeError):  # bad JSON, schema errors, blank generics
            out["invalid"].append(pid)
    ids = set(page_ids)
    out["orphan"] = [p.stem for p in root.glob("*.json") if p.stem not in ids] if root.is_dir() else []
    return {k: sorted(v) for k, v in out.items()}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    ap.add_argument("--out", type=Path, default=Path("data/gold"))
    ap.add_argument("--status", action="store_true", help="report unlabelled/invalid/missing gold files; exit 1 unless all done")
    args = ap.parse_args(argv)
    pages = load_split("dev", args.splits, args.raw) + load_split("test", args.splits, args.raw)
    if args.status:
        sp = json.loads(args.splits.read_text())
        ids = sp["dev"] + sp["test"]  # from the splits file itself: a page whose image is gone still counts
        image = {p.page_id: p.image for p in pages}
        status = gold_status(ids, args.out)
        status["no_image"] = sorted(set(ids) - set(image))
        for bucket in ("unlabelled", "invalid", "missing", "orphan", "no_image"):
            for pid in status[bucket]:
                print(f"{bucket:10}  {args.out / (pid + '.json')}  {image.get(pid, '')}")
        print(", ".join(f"{k} {len(v)}" for k, v in status.items()))
        if len(status["done"]) != len(ids) or status["orphan"] or status["no_image"]:
            raise SystemExit(1)
        return
    print(f"wrote {write_gold_templates(pages, args.out)} templates ({len(pages)} pages)")


if __name__ == "__main__":
    main()
