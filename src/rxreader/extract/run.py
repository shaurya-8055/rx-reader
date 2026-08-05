import argparse
import json
import os
from pathlib import Path
from typing import Callable

from rxreader.data.sources import Page, load_split
from rxreader.extract import Extraction


def _redact(msg: str) -> str:
    for var in ("GEMINI_API_KEY", "HF_TOKEN"):
        secret = os.environ.get(var)
        if secret:
            msg = msg.replace(secret, "[REDACTED]")
    return msg


def run(pages: list[Page], extract: Callable[[Path], Extraction], out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    done: set[str] = set()
    if out.exists():
        done = {json.loads(line)["page_id"] for line in out.read_text().splitlines() if line.strip()}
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
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--raw", type=Path, default=Path("data/raw"))
    args = ap.parse_args(argv)
    if args.extractor == "gemini":
        from rxreader.extract.gemini import extract_gemini as extract
    elif args.extractor == "local":
        from rxreader.extract.local import LocalExtractor

        extract = LocalExtractor(args.adapter)
    else:
        from rxreader.extract.llamacpp import extract_llamacpp as extract
    run(load_split(args.split, splits=args.splits, raw=args.raw), extract, args.out)


if __name__ == "__main__":
    main()
