import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from rxreader.catalog import Catalog, load_catalog
from rxreader.extract import Extraction
from rxreader.matcher import match_line
from rxreader.records import last_records
from rxreader.rules import apply_rules, load_interactions, load_no_substitute
from rxreader.schema import Flag, LineResult, Prescription, PrescriptionResult


def NO_AGENT(*_):
    """Resolver for runs without the agent (the demo): lines the matcher cannot settle go to review."""
    return None, 0.0


TAU_FLAGS = {"LOW_CONFIDENCE", "NO_MATCH"}  # the flags that depend on the match result and tau


def needs_review(line: LineResult, tau: float) -> bool:
    """The one status rule: review unless matched, confident at tau, and free of other high flags."""
    return (line.product is None or line.confidence < tau
            or any(f.severity == "high" and f.code not in TAU_FLAGS for f in line.flags))


def apply_tau(line: LineResult, tau: float) -> LineResult:
    """Re-derive LOW_CONFIDENCE and status at tau; NO_MATCH and rule flags are kept."""
    out = line.model_copy(deep=True)
    out.flags = [f for f in out.flags if f.code != "LOW_CONFIDENCE"]
    if out.product is not None and out.confidence < tau:
        out.flags.append(Flag(code="LOW_CONFIDENCE", severity="high", detail=f"Confidence {out.confidence:.2f} < {tau}"))
    out.status = "review" if needs_review(out, tau) else "auto"
    return out


def run_pipeline(
    ex: Extraction, catalog: Catalog, interactions, no_substitute, tau: float, resolver=None,
    agent_errors: list[str] | None = None,
) -> PrescriptionResult:
    """agent_errors, if given, collects the exception type name of every failed resolver call."""
    if resolver is None:
        from rxreader.resolver import (
            resolve as resolver,  # lazy: pulls in the Gemini SDK
        )
    conf = ex.line_conf
    results = []
    for i, line in enumerate(ex.prescription.lines):
        outcome = match_line(line, catalog)
        product, score = outcome.product, outcome.score
        if outcome.needs_agent:
            try:
                product, score = resolver(line, outcome, catalog)
            except Exception as e:  # an API failure sends the line to the pharmacist, and is counted
                product, score = None, outcome.score
                if agent_errors is not None:
                    agent_errors.append(type(e).__name__)
        # missing confidences (length mismatch) count as 0.0; no confidences at all means match score only
        line_conf = 1.0 if conf is None else (conf[i] if i < len(conf) else 0.0)
        confidence = min(line_conf, score / 100) if product else 0.0
        flags = [] if product else [Flag(code="NO_MATCH", severity="high", detail="No catalog product matched")]
        results.append(LineResult(
            extracted=line, product=product, match_score=score, confidence=confidence,
            status="review", flags=flags,
        ))
    ruled = apply_rules(results, catalog, interactions, no_substitute)
    return PrescriptionResult(lines=[apply_tau(l, tau) for l in ruled])


def _summary(lines: list[LineResult], pages: int) -> str:
    auto = sum(l.status == "auto" for l in lines)
    return f"pages={pages} lines={len(lines)} auto={auto} review={len(lines) - auto}"


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    mode = ap.add_mutually_exclusive_group(required=True)
    mode.add_argument("--tau", type=float, help="match, run the agent and rules, and apply tau")
    mode.add_argument("--retau", type=float, help="only re-apply the status rule at this tau to an existing --pred pipeline file (no extraction, no agent)")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
    ap.add_argument("--rules", type=Path, default=Path("data/rules"))
    ap.add_argument("--allow-agent-errors", action="store_true")
    ap.add_argument("--no-agent", action="store_true", help="with --tau: never call the agent, as in the demo")
    a = ap.parse_args(argv)
    if a.no_agent and a.retau is not None:
        ap.error("--no-agent only applies with --tau")
    recs = last_records(a.pred)  # the last record per page wins (errored pages are retried by the extractor)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    all_lines: list[LineResult] = []
    agent_errors: list[str] = []
    if a.retau is None:
        catalog = Catalog(load_catalog(a.catalog))
        interactions = load_interactions(a.rules / "interactions.csv")
        no_sub = load_no_substitute(a.rules / "no_substitute.csv")
    with a.out.open("w") as f:
        for rec in recs.values():
            if a.retau is not None:
                if "result" in rec:
                    lines = [apply_tau(l, a.retau) for l in PrescriptionResult.model_validate(rec["result"]).lines]
                    rec = {**rec, "result": PrescriptionResult(lines=lines).model_dump()}
                    all_lines += lines
            else:
                if "error" in rec:
                    res = PrescriptionResult(lines=[])
                else:
                    ex = Extraction(Prescription.model_validate(rec["prescription"]), rec.get("line_conf"), 0.0, 0.0)
                    res = run_pipeline(ex, catalog, interactions, no_sub, a.tau,
                                       resolver=NO_AGENT if a.no_agent else None, agent_errors=agent_errors)
                all_lines += res.lines
                rec = {**rec, "result": res.model_dump()}
            f.write(json.dumps(rec) + "\n")
    print(_summary(all_lines, len(recs)))
    if agent_errors:
        kinds = ", ".join(f"{k} x{n}" for k, n in Counter(agent_errors).items())
        print(f"agent errors: {len(agent_errors)} ({kinds}); those lines went to review", file=sys.stderr)
        if not a.allow_agent_errors:
            raise SystemExit(1)


if __name__ == "__main__":
    main()
