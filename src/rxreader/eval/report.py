import argparse
import json
import math
from pathlib import Path

from rxreader.data.gold import load_gold
from rxreader.data.sources import source_of
from rxreader.eval.metrics import PageScore, bootstrap_ci, f1, score_page, unsafe_pass
from rxreader.records import last_records
from rxreader.schema import Prescription, PrescriptionResult

FIELD_NAMES = ("strength", "dose_pattern", "duration_days")
HEADER = ["file", "N pages", "F1 [95% CI]", "precision", "recall", "strength / dose / duration acc",
          "unsafe-pass (rate over auto lines)", "review rate", "cost/page (USD)", "latency p50 / p95 (s)", "missing / errors"]
DASH = "–"


def _pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    return vals[max(0, math.ceil(q * len(vals)) - 1)]


def _row(path: Path, ids: list[str], gold_root: Path) -> tuple[list[str], dict[str, int]]:
    recs = {k: v for k, v in last_records(path).items() if k in set(ids)}
    scores: list[PageScore] = []
    unsafe = review = n_lines = n_auto = 0
    has_result = any("result" in r for r in recs.values())
    ok: list[dict] = []
    for pid in ids:
        gold = load_gold(pid, gold_root).lines
        rec = recs.get(pid)
        if rec is None or "error" in rec:
            scores.append(score_page(pid, [], gold))
            continue
        ok.append(rec)
        scores.append(score_page(pid, Prescription.model_validate(rec["prescription"]).lines, gold))
        if "result" in rec:
            lines = PrescriptionResult.model_validate(rec["result"]).lines
            unsafe += unsafe_pass(lines, gold)
            review += sum(r.status == "review" for r in lines)
            n_lines += len(lines)
            n_auto += sum(r.status == "auto" for r in lines)
    errors = sum("error" in r for r in recs.values())
    p, r, f = f1(scores)
    lo, hi = bootstrap_ci(scores, lambda s: f1(s)[2], n=1000, seed=0)
    acc = []
    for name in FIELD_NAMES:
        total = sum(s.field_total[name] for s in scores)
        acc.append(f"{sum(s.field_correct[name] for s in scores) / total:.3f}" if total else DASH)
    label = path.stem
    if has_result and all(r["line_conf"] is None for r in ok):
        label += " (match score only)"  # R10
    lat = [r["latency_s"] for r in ok]
    unscorable = {n: sum(s.field_unscorable[n] for s in scores) for n in FIELD_NAMES}
    unsafe_cell = DASH if not has_result else f"{unsafe} ({unsafe / n_auto:.3f})" if n_auto else f"{unsafe} ({DASH})"
    return [
        label, str(len(ids)), f"{f:.3f} [{lo:.3f}, {hi:.3f}]", f"{p:.3f}", f"{r:.3f}", " / ".join(acc),
        unsafe_cell,
        f"{review / n_lines:.3f}" if has_result and n_lines else DASH,
        f"{sum(r['cost_usd'] for r in ok) / len(ok):.4f}" if ok else DASH,
        f"{_pct(lat, 0.5):.2f} / {_pct(lat, 0.95):.2f}" if lat else DASH,
        f"{len(ids) - len(recs)} / {errors}",
    ], unscorable


def build_report(split: str, preds: list[Path], splits: Path, gold: Path,
                 exclude_sources: frozenset[str] = frozenset()) -> str:
    # the source comes from the page id (set by the loaders), not the hand-edited gold file;
    # excluded pages are never loaded, so they need no gold file
    ids = [i for i in json.loads(splits.read_text())[split] if source_of(i) not in exclude_sources]
    done = [_row(p, ids, gold) for p in preds]
    rows = [HEADER, ["---"] * len(HEADER)] + [r for r, _ in done]
    table = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    unscorable = "\n".join(
        f"- {p.stem}: " + ", ".join(f"{n} {u[n]}" for n in FIELD_NAMES) for p, (_, u) in zip(preds, done))
    excluded = f", excluding sources: {', '.join(sorted(exclude_sources))}" if exclude_sources else ""
    return (f"{table}\n\nN = {len(ids)} pages, split {split}{excluded}; "
            "95% CIs from 1,000 page-level bootstrap resamples (seed 0). "
            "Unsafe-pass is a count with its rate over auto lines in brackets.\n\n"
            f"Unscorable gold fields (gold value does not normalize, skipped in field accuracy):\n{unscorable}\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--pred", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--gold", type=Path, default=Path("data/gold"))
    ap.add_argument("--exclude-source", action="append", default=[], choices=["hmr65", "mirage", "own"],
                    help="leave this source's pages out (e.g. own: Gemini never sees them)")
    args = ap.parse_args(argv)
    text = build_report(args.split, args.pred, args.splits, args.gold, frozenset(args.exclude_source))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
