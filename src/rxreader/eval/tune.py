import argparse
import json
import sys
from pathlib import Path

from rxreader.data.gold import load_gold
from rxreader.eval.metrics import gold_salts, is_correct
from rxreader.schema import LineResult, PrescriptionResult

PIPELINE_TAU_FLAGS = {"LOW_CONFIDENCE", "NO_MATCH"}  # depended on the pipeline's old tau (R22)


def choose_tau(points: list[tuple[float, bool]]) -> float:
    """Smallest tau with no incorrect line at confidence >= tau."""
    wrong = [c for c, ok in points if not ok]
    return max(wrong) + 1e-6 if wrong else 0.0


def needs_review(line: LineResult, tau: float) -> bool:
    return (line.product is None or line.confidence < tau
            or any(f.severity == "high" and f.code not in PIPELINE_TAU_FLAGS for f in line.flags))


def _last_records(path: Path) -> dict[str, dict]:
    recs: dict[str, dict] = {}
    for text in path.read_text().splitlines():
        try:
            rec = json.loads(text)
            recs[rec["page_id"]] = rec  # last record per page wins (R20)
        except (json.JSONDecodeError, KeyError, TypeError):
            continue  # unparseable lines are skipped, as on resume
    return recs


def tune(pred: Path, splits: Path, gold_root: Path) -> tuple[float, float, int, int]:
    """Returns (tau, dev review rate, dev lines, matched lines). Raises if pred is not dev-only."""
    sp = json.loads(splits.read_text())
    recs = _last_records(pred)
    bad = sorted(pid for pid in recs if pid in set(sp["test"]) or pid not in set(sp["dev"]))
    if bad:
        raise SystemExit(f"refusing: tau is tuned on dev only; not in dev (or in test): {bad[:5]}")
    points: list[tuple[float, bool]] = []
    lines: list[LineResult] = []
    for pid, rec in recs.items():
        if "result" not in rec:
            continue  # error record: zero lines
        salts = gold_salts(load_gold(pid, gold_root).lines)
        page = PrescriptionResult.model_validate(rec["result"]).lines
        lines += page
        points += [(r.confidence, is_correct(r, salts)) for r in page if r.product is not None]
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
    print(f"tau={tau:.6f} dev_review_rate={review:.3f} dev_lines={n} matched_lines={matched}")


if __name__ == "__main__":
    main()
