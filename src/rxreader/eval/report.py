import argparse
import json
import math
from pathlib import Path

from rxreader.data.gold import load_gold
from rxreader.eval.metrics import PageScore, bootstrap_ci, f1, score_page, unsafe_pass
from rxreader.schema import Prescription, PrescriptionResult

FIELD_NAMES = ("strength", "dose_pattern", "duration_days")
HEADER = ["file", "N pages", "F1 [95% CI]", "precision", "recall", "strength / dose / duration acc",
          "unsafe-pass", "review rate", "cost/page (USD)", "latency p50 / p95 (s)", "missing / errors"]
DASH = "–"


def _last_records(path: Path, ids: set[str]) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    for line in path.read_text().splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["page_id"] in ids:
                recs[rec["page_id"]] = rec  # last record per page wins (R20)
    return recs


def _pct(vals: list[float], q: float) -> float:
    vals = sorted(vals)
    return vals[max(0, math.ceil(q * len(vals)) - 1)]


def _row(path: Path, ids: list[str], gold_root: Path) -> list[str]:
    recs = _last_records(path, set(ids))
    scores: list[PageScore] = []
    unsafe = review = n_lines = 0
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
    return [
        label, str(len(ids)), f"{f:.3f} [{lo:.3f}, {hi:.3f}]", f"{p:.3f}", f"{r:.3f}", " / ".join(acc),
        str(unsafe) if has_result else DASH,
        f"{review / n_lines:.3f}" if has_result and n_lines else DASH,
        f"{sum(r['cost_usd'] for r in ok) / len(ok):.4f}" if ok else DASH,
        f"{_pct(lat, 0.5):.2f} / {_pct(lat, 0.95):.2f}" if lat else DASH,
        f"{len(ids) - len(recs)} / {errors}",
    ]


def build_report(split: str, preds: list[Path], splits: Path, gold: Path) -> str:
    ids = json.loads(splits.read_text())[split]
    rows = [HEADER, ["---"] * len(HEADER)] + [_row(p, ids, gold) for p in preds]
    table = "\n".join("| " + " | ".join(r) + " |" for r in rows)
    return (f"{table}\n\nN = {len(ids)} pages, split {split}; "
            "95% CIs from 1,000 page-level bootstrap resamples (seed 0).\n")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--pred", type=Path, action="append", required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--gold", type=Path, default=Path("data/gold"))
    args = ap.parse_args(argv)
    text = build_report(args.split, args.pred, args.splits, args.gold)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text)
    print(text)


if __name__ == "__main__":
    main()
