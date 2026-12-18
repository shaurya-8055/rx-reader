import argparse
import json
import os
from pathlib import Path
from typing import Callable

from rxreader.data.sources import Page, load_split
from rxreader.extract import Extraction


def pages_for(extractor: str, pages: list[Page]) -> list[Page]:
    """Own pages never leave this machine, so they are never sent to Gemini."""
    if extractor == "gemini":
        return [p for p in pages if p.source != "own"]
    return pages


def _redact(msg: str) -> str:
    for var in ("GEMINI_API_KEY", "HF_TOKEN"):
        secret = os.environ.get(var)
        if secret:
            msg = msg.replace(secret, "[REDACTED]")
    return msg


def run(pages: list[Page], extract: Callable[[Path], Extraction], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()  # errored or unparseable (truncated) records are retried
    if out.exists():
        text = out.read_text()
        if text and not text.endswith("\n"):
            with out.open("a") as f:
                f.write("\n")  # keep a killed run's partial last line from gluing to the next record
        for line in text.splitlines():
            try:
                rec = json.loads(line)
            except ValueError:
                continue
            if "error" not in rec:
                done.add(rec["page_id"])
    todo = [p for p in pages if p.page_id not in done]
    errors = 0
    with out.open("a") as f:
        for i, page in enumerate(todo, 1):
            try:
                ex = extract(page.image)
                rec = {
                    "page_id": page.page_id,
                    "prescription": ex.prescription.model_dump(),
                    "line_conf": ex.line_conf,
                    "latency_s": ex.latency_s,
                    "cost_usd": ex.cost_usd,
                }
            except Exception as e:  # a failed page must not stop the run
                errors += 1
                rec = {
                    "page_id": page.page_id,
                    "prescription": {"lines": []},
                    "line_conf": None,
                    "latency_s": 0.0,
                    "cost_usd": 0.0,
                    "error": _redact(f"{type(e).__name__}: {e}"),
                }
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} done, {errors} errors")
    print(f"skipped {len(pages) - len(todo)} already done")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--extractor", choices=["gemini", "local", "llamacpp"], required=True)
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--adapter", type=Path)
    ap.add_argument("--device", default="cuda", help="local extractor only; use cpu for own pages")
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = ap.parse_args(argv)
    if args.extractor == "gemini":
        from rxreader.extract.gemini import DEFAULT_MODEL, PRICES
        from rxreader.extract.gemini import extract_gemini as extract

        model = os.environ.get("RX_GEMINI_MODEL", DEFAULT_MODEL)
        if model not in PRICES:  # fail fast: don't write N error records for a config problem
            raise SystemExit(f"no price set in PRICES for model {model!r}; no records written")
    elif args.extractor == "local":
        from rxreader.extract.local import LocalExtractor

        extract = LocalExtractor(adapter=args.adapter, device=args.device)
    else:
        from rxreader.extract.llamacpp import extract_llamacpp as extract
    pages = load_split(args.split, splits=args.splits, raw=args.raw)
    keep = pages_for(args.extractor, pages)
    if len(keep) < len(pages):
        print(f"skipped {len(pages) - len(keep)} own pages (never sent to Gemini)")
    run(keep, extract, args.out)


if __name__ == "__main__":
    main()
