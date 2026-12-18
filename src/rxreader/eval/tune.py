import argparse
import json
from pathlib import Path

from rxreader.data.gold import load_gold
from rxreader.eval.metrics import is_correct
from rxreader.pipeline import needs_review
from rxreader.records import last_records
from rxreader.schema import LineResult, PrescriptionResult


def choose_tau(points: list[tuple[float, bool]]) -> float:
    """Smallest tau with no incorrect line at confidence >= tau."""
    wrong = [c for c, ok in points if not ok]
    return max(wrong) + 1e-6 if wrong else 0.0


def tune(pred: Path, splits: Path, gold_root: Path) -> tuple[float, float, int, int]:
    """Returns (tau, dev review rate, dev lines, matched lines). Raises if pred is not dev-only."""
    sp = json.loads(splits.read_text())
    recs = last_records(pred)
    missing = [pid for pid in sp["dev"] if pid not in recs]
    if missing:
        raise SystemExit(f"refusing: {len(missing)} dev page(s) have no record in {pred}; run the full dev split")
    bad = sorted(pid for pid in recs if pid in set(sp["test"]) or pid not in set(sp["dev"]))
    if bad:
        raise SystemExit(f"refusing: tau is tuned on dev only; not in dev (or in test): {bad[:5]}")
    points: list[tuple[float, bool]] = []
    lines: list[LineResult] = []
    for pid, rec in recs.items():
        if "result" not in rec:
            continue  # error record: zero lines
        gold = load_gold(pid, gold_root).lines
        page = PrescriptionResult.model_validate(rec["result"]).lines
        lines += page
        points += [(r.confidence, is_correct(r, gold)) for r in page if r.product is not None]
    tau = choose_tau(points)
    review = sum(needs_review(r, tau) for r in lines) / len(lines) if lines else 0.0
    return tau, review, len(lines), len(points)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--splits", type=Path, default=Path("data/splits.json"))
    ap.add_argument("--gold", type=Path, default=Path("data/gold"))
    args = ap.parse_args(argv)
    tau, review, n, matched = tune(args.pred, args.splits, args.gold)
    if matched == 0:
        raise SystemExit("refusing: no matched lines in the predictions, so there is nothing to tune on")
    if tau == 0.0:
        print("warning: tau=0.0 means every matched line at any confidence will be auto (no wrong line seen on dev)")
    print(f"tau={tau!r} dev_review_rate={review:.3f} dev_lines={n} matched_lines={matched}")


if __name__ == "__main__":
    main()
