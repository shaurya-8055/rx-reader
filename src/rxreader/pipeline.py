import argparse
import json
from pathlib import Path

from rxreader.catalog import Catalog, load_catalog
from rxreader.extract import Extraction
from rxreader.matcher import match_line
from rxreader.resolver import resolve
from rxreader.rules import apply_rules, load_interactions, load_no_substitute
from rxreader.schema import Flag, LineResult, Prescription, PrescriptionResult


def run_pipeline(
    ex: Extraction, catalog: Catalog, interactions, no_substitute, tau: float, resolver=resolve
) -> PrescriptionResult:
    conf = ex.line_conf
    results = []
    for i, line in enumerate(ex.prescription.lines):
        outcome = match_line(line, catalog)
        product, score = outcome.product, outcome.score
        if outcome.needs_agent:
            try:
                product, score = resolver(line, outcome, catalog)
            except Exception:  # an API failure sends the line to the pharmacist
                product, score = None, outcome.score
        # missing confidences (length mismatch) count as 0.0; no confidences at all means match score only
        line_conf = 1.0 if conf is None else (conf[i] if i < len(conf) else 0.0)
        confidence = min(line_conf, score / 100) if product else 0.0
        flags = []
        if product is None:
            flags.append(Flag(code="NO_MATCH", severity="high", detail="No catalog product matched"))
        elif confidence < tau:
            flags.append(Flag(code="LOW_CONFIDENCE", severity="high", detail=f"Confidence {confidence:.2f} < {tau}"))
        results.append(LineResult(
            extracted=line, product=product, match_score=score, confidence=confidence,
            status="review" if flags else "auto", flags=flags,
        ))
    return PrescriptionResult(lines=apply_rules(results, catalog, interactions, no_substitute))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", type=Path, required=True)
    ap.add_argument("--tau", type=float, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--catalog", type=Path, default=Path("data/catalog.csv"))
    ap.add_argument("--rules", type=Path, default=Path("data/rules"))
    a = ap.parse_args()
    catalog = Catalog(load_catalog(a.catalog))
    interactions = load_interactions(a.rules / "interactions.csv")
    no_sub = load_no_substitute(a.rules / "no_substitute.csv")
    last: dict[str, dict] = {}  # the last record per page wins (errored pages are retried by the extractor)
    for text in a.pred.read_text().splitlines():
        try:
            rec = json.loads(text)
        except ValueError:
            continue
        last[rec["page_id"]] = rec
    a.out.parent.mkdir(parents=True, exist_ok=True)
    n_lines = n_auto = 0
    with a.out.open("w") as f:
        for rec in last.values():
            if "error" in rec:
                res = PrescriptionResult(lines=[])
            else:
                ex = Extraction(Prescription.model_validate(rec["prescription"]), rec.get("line_conf"), 0.0, 0.0)
                res = run_pipeline(ex, catalog, interactions, no_sub, a.tau)
            n_lines += len(res.lines)
            n_auto += sum(l.status == "auto" for l in res.lines)
            f.write(json.dumps({**rec, "result": res.model_dump()}) + "\n")
    print(f"pages={len(last)} lines={n_lines} auto={n_auto} review={n_lines - n_auto}")


if __name__ == "__main__":
    main()
