import json
import os
import subprocess
import sys
from pathlib import Path

from rxreader.catalog import Catalog, load_catalog
from rxreader.extract import Extraction
from rxreader.pipeline import run_pipeline
from rxreader.schema import Prescription, RxLine

FIXTURE = Path(__file__).parent / "fixtures" / "catalog.csv"


def _cat():
    return Catalog(load_catalog(FIXTURE))


def _ex(lines, conf):
    return Extraction(Prescription(lines=lines), conf, 0.0, 0.0)


def test_pipeline_empty_prescription():
    res = run_pipeline(_ex([], None), _cat(), [], set(), 0.5)
    assert res.lines == []


def test_low_confidence_goes_to_review():
    ex = _ex([RxLine(drug="Dolo", strength="650")], [0.3])
    (l,) = run_pipeline(ex, _cat(), [], set(), 0.5).lines
    assert l.status == "review" and l.product.id == "p01"
    assert [f.code for f in l.flags] == ["LOW_CONFIDENCE"] and l.flags[0].severity == "high"


def test_confident_line_is_auto_and_garbage_is_no_match():
    ex = _ex([RxLine(drug="Dolo", strength="650"), RxLine(drug="xqzv")], None)
    a, b = run_pipeline(ex, _cat(), [], set(), 0.5).lines
    assert a.status == "auto"
    assert b.status == "review" and b.flags[0].code == "NO_MATCH"


def test_rules_override_auto():
    ex = _ex([RxLine(drug="Morphine Sulphate", strength="10mg")], [1.0])
    (l,) = run_pipeline(ex, _cat(), [], set(), 0.5).lines
    assert l.product.id == "p10" and l.confidence >= 0.88
    assert l.status == "review" and "SCHEDULE_X" in [f.code for f in l.flags]


def test_missing_confidences_force_review():
    ex = _ex([RxLine(drug="Dolo", strength="650")], [])
    (l,) = run_pipeline(ex, _cat(), [], set(), 0.5).lines
    assert l.status == "review"


def test_resolver_used_and_its_exception_goes_to_review():
    cat = _cat()
    ex = _ex([RxLine(drug="Paracetamol", strength="500mg")], None)
    (l,) = run_pipeline(ex, cat, [], set(), 0.5, resolver=lambda ln, o, c: (cat.products[1], 90.0)).lines
    assert l.product.id == "p02" and l.status == "auto" and l.match_score == 90.0

    def boom(*a):
        raise RuntimeError("api down")

    errors: list[str] = []
    (l,) = run_pipeline(ex, cat, [], set(), 0.5, resolver=boom, agent_errors=errors).lines
    assert l.product is None and l.status == "review" and l.flags[0].code == "NO_MATCH"
    assert errors == ["RuntimeError"]


def test_agent_pick_without_strength_is_not_auto():
    cat = _cat()
    ex = _ex([RxLine(drug="Dolo")], None)  # the catalog has Dolo 500 and Dolo 650
    (l,) = run_pipeline(ex, cat, [], set(), 0.5, resolver=lambda ln, o, c: (cat.products[1], 90.0)).lines
    assert l.status == "review" and "STRENGTH_MISMATCH" in [f.code for f in l.flags]


def test_agent_pick_of_other_strength_is_not_auto():
    cat = _cat()
    ex = _ex([RxLine(drug="Paracetamol", strength="650mg")], None)
    (l,) = run_pipeline(ex, cat, [], set(), 0.5, resolver=lambda ln, o, c: (cat.products[1], 90.0)).lines
    assert l.status == "review" and "STRENGTH_MISMATCH" in [f.code for f in l.flags]


def test_retau_reapplies_status_without_extraction(tmp_path):
    from rxreader import pipeline

    ex = _ex([RxLine(drug="Dolo", strength="650"), RxLine(drug="xqzv")], [0.7, 0.9])
    res = run_pipeline(ex, _cat(), [], set(), 0.5)
    pred = tmp_path / "p.jsonl"
    pred.write_text(json.dumps({"page_id": "a", "result": res.model_dump()}) + "\nnot json\n")
    out = tmp_path / "o.jsonl"
    pipeline.main(["--retau", "0.8", "--pred", str(pred), "--out", str(out)])
    low, nomatch = json.loads(out.read_text())["result"]["lines"]
    assert low["status"] == "review" and [f["code"] for f in low["flags"]] == ["LOW_CONFIDENCE"]
    assert [f["code"] for f in nomatch["flags"]] == ["NO_MATCH"]
    pipeline.main(["--retau", "0.1", "--pred", str(out), "--out", str(out)])
    low, nomatch = json.loads(out.read_text())["result"]["lines"]
    assert low["status"] == "auto" and low["flags"] == [] and nomatch["status"] == "review"


def test_cli_agent_errors_exit_nonzero_unless_allowed(tmp_path):
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "interactions.csv").write_text("salt_a,salt_b,severity,source_url\n")
    (rules / "no_substitute.csv").write_text("salt,source_url\n")
    pred = tmp_path / "pred.jsonl"
    # "Dolo" alone is ambiguous, so the agent is called; with no key its call fails
    pred.write_text(json.dumps({"page_id": "a", "prescription": {"lines": [{"drug": "Dolo"}]}, "line_conf": None}) + "\n")
    cmd = [sys.executable, "-m", "rxreader.pipeline", "--pred", str(pred), "--tau", "0.5",
           "--out", str(tmp_path / "o.jsonl"), "--catalog", str(FIXTURE), "--rules", str(rules)]
    env = {k: v for k, v in os.environ.items() if k != "GEMINI_API_KEY"}
    r = subprocess.run(cmd, capture_output=True, text=True, env=env)
    assert r.returncode != 0 and "agent errors: 1" in r.stderr
    r = subprocess.run(cmd + ["--allow-agent-errors"], capture_output=True, text=True, env=env)
    assert r.returncode == 0 and "agent errors: 1" in r.stderr


def test_cli_end_to_end(tmp_path):
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "interactions.csv").write_text("salt_a,salt_b,severity,source_url\n")
    (rules / "no_substitute.csv").write_text("salt,source_url\n")
    recs = [
        {"page_id": "a", "error": "boom"},
        {"page_id": "a", "prescription": {"lines": [{"drug": "Dolo", "strength": "650"}]}, "line_conf": [0.9]},
        {"page_id": "b", "prescription": {"lines": []}, "line_conf": None},
        {"page_id": "c", "error": "boom"},
    ]
    pred = tmp_path / "pred.jsonl"
    pred.write_text("\n".join(json.dumps(r) for r in recs) + "\n")
    out = tmp_path / "out.jsonl"
    r = subprocess.run(
        [sys.executable, "-m", "rxreader.pipeline", "--pred", str(pred), "--tau", "0.5", "--out", str(out),
         "--catalog", str(FIXTURE), "--rules", str(rules)],
        capture_output=True, text=True, check=True,
    )
    assert "pages=3 lines=1 auto=1" in r.stdout
    rows = {j["page_id"]: j for j in map(json.loads, out.read_text().splitlines())}
    assert rows["a"]["line_conf"] == [0.9] and rows["a"]["result"]["lines"][0]["status"] == "auto"
    assert rows["b"]["result"]["lines"] == [] and rows["c"]["result"]["lines"] == []


def test_no_agent_flag_sends_unsettled_lines_to_review(tmp_path, monkeypatch):
    from rxreader import pipeline, resolver

    def boom(*a):
        raise AssertionError("the agent must not be called with --no-agent")

    monkeypatch.setattr(resolver, "resolve", boom)
    rules = tmp_path / "rules"
    rules.mkdir()
    (rules / "interactions.csv").write_text("salt_a,salt_b,severity,source_url\n")
    (rules / "no_substitute.csv").write_text("salt,source_url\n")
    pred = tmp_path / "pred.jsonl"
    # "Dolo" alone is ambiguous: without --no-agent this line would go to the agent
    pred.write_text(json.dumps({"page_id": "a", "prescription": {"lines": [{"drug": "Dolo"}]}, "line_conf": [0.99]}) + "\n")
    out = tmp_path / "o.jsonl"
    pipeline.main(["--pred", str(pred), "--tau", "0.5", "--no-agent", "--out", str(out),
                   "--catalog", str(FIXTURE), "--rules", str(rules)])
    line = json.loads(out.read_text())["result"]["lines"][0]
    assert line["status"] == "review" and line["product"] is None
