import json
from pathlib import Path

from rxreader.eval.report import build_report, main


def _gold(root: Path, pid: str, drugs: list[str], source: str = "own") -> None:
    root.mkdir(exist_ok=True)
    lines = [{"drug": d, "generic": d.lower(), "strength": "500mg", "dose_pattern": "1-0-1", "duration_days": 5} for d in drugs]
    (root / f"{pid}.json").write_text(json.dumps({"page_id": pid, "source": source, "lines": lines, "labelled": True}))


def _rec(pid: str, drugs: list[str], **extra) -> dict:
    lines = [{"drug": d, "strength": "500mg", "dose_pattern": "1-0-1", "duration_days": 5} for d in drugs]
    return {"page_id": pid, "prescription": {"lines": lines}, "line_conf": None, "latency_s": 1.0, "cost_usd": 0.01, **extra}


def _write(path: Path, recs: list[dict]) -> Path:
    path.write_text("".join(json.dumps(r) + "\n" for r in recs))
    return path


def _setup(tmp_path: Path):
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["p1", "p2", "p3"], "test": []}))
    gold = tmp_path / "gold"
    for pid in ("p1", "p2", "p3"):
        _gold(gold, pid, ["Paracetamol", "Amoxicillin"])
    return tmp_path / "splits.json", gold


def _run(tmp_path, splits, gold, preds):
    out = tmp_path / "reports" / "r.md"
    main(["--split", "dev", *[a for p in preds for a in ("--pred", str(p))],
          "--out", str(out), "--splits", str(splits), "--gold", str(gold)])
    return out.read_text()


def test_report_two_files(tmp_path, capsys):
    splits, gold = _setup(tmp_path)
    a = _write(tmp_path / "a.jsonl", [_rec(p, ["Paracetamol", "Amoxicillin"]) for p in ("p1", "p2", "p3")])
    b = _write(tmp_path / "b.jsonl", [_rec(p, ["Paracetamol"]) for p in ("p1", "p2", "p3")])
    text = _run(tmp_path, splits, gold, [a, b])
    assert "| a |" in text and "| b |" in text
    assert "1.000 [1.000, 1.000]" in text  # perfect file
    assert "N = 3 pages, split dev; 95% CIs from 1,000 page-level bootstrap resamples (seed 0)." in text
    assert "[" in capsys.readouterr().out  # table also printed


def test_missing_page_counted(tmp_path):
    splits, gold = _setup(tmp_path)
    a = _write(tmp_path / "a.jsonl", [_rec("p1", ["Paracetamol", "Amoxicillin"]), _rec("zzz", ["X"])])
    text = _run(tmp_path, splits, gold, [a])
    assert "| 2 / 0 |" in text  # p2, p3 missing; zzz ignored
    assert "| 0.333 |" in text  # recall 2/6


def test_last_record_wins_and_errors_counted(tmp_path):
    splits, gold = _setup(tmp_path)
    recs = [_rec("p1", [], error="boom"), _rec("p1", ["Paracetamol", "Amoxicillin"]),
            _rec("p2", ["Paracetamol", "Amoxicillin"]), _rec("p2", [], error="boom"),
            _rec("p3", ["Paracetamol", "Amoxicillin"])]
    text = _run(tmp_path, splits, gold, [_write(tmp_path / "a.jsonl", recs)])
    assert "| 0 / 1 |" in text  # p1's error superseded by retry; p2's last record is an error
    assert "| 0.667 |" in text  # recall 4/6


def _result_line(drug, status, composition):
    product = {"id": "1", "name": drug, "composition": composition, "brand": None, "dosage_form": None,
               "strength": "500mg", "selling_price_paise": 100, "drug_schedule": "NA",
               "prescription_required": False, "stock": 1}
    return {"extracted": {"drug": drug}, "product": product, "match_score": 90.0,
            "confidence": 0.9, "status": status, "flags": [], "substitute": None}


def test_pipeline_row(tmp_path):
    splits, gold = _setup(tmp_path)
    result = {"lines": [_result_line("Paracetamol", "auto", "paracetamol"),
                        _result_line("Amoxicillin", "auto", "wrongsalt"),
                        _result_line("Paracetamol", "review", "paracetamol")]}
    recs = [_rec("p1", ["Paracetamol", "Amoxicillin"], result=result, line_conf=0.9)]
    pipe = _write(tmp_path / "pipe.jsonl", recs + [_rec(p, [], result={"lines": []}) for p in ("p2", "p3")])
    plain = _write(tmp_path / "plain.jsonl", [_rec("p1", ["Paracetamol"])])
    text = _run(tmp_path, splits, gold, [pipe, plain])
    pipe_row = next(l for l in text.splitlines() if l.startswith("| pipe"))
    plain_row = next(l for l in text.splitlines() if l.startswith("| plain"))
    assert "(match score only)" not in pipe_row  # line_conf present on a page
    cells = [c.strip() for c in pipe_row.strip("|").split("|")]
    assert cells[-5] == "1 (0.500)" and cells[-4] == "0.333"  # unsafe-pass (1 of 2 auto lines), review rate (1 of 3)
    assert "–" in plain_row


def test_match_score_only_marked(tmp_path):
    splits, gold = _setup(tmp_path)
    pipe = _write(tmp_path / "pipe.jsonl", [_rec(p, [], result={"lines": []}) for p in ("p1", "p2", "p3")])
    assert "pipe (match score only)" in _run(tmp_path, splits, gold, [pipe])


def test_truncated_line_is_skipped_and_unscorable_footer(tmp_path):
    splits, gold = _setup(tmp_path)
    rec = _rec("p1", ["Paracetamol", "Amoxicillin"])
    rec["prescription"]["lines"][0]["dose_pattern"] = "1-0-1"
    path = tmp_path / "a.jsonl"
    path.write_text(json.dumps(rec) + "\n" + '{"page_id": "p2", "presc')
    text = _run(tmp_path, splits, gold, [path])
    assert "| 2 / 0 |" in text  # p2 truncated, so missing with p3
    assert "- a: strength 0, dose_pattern 0, duration_days 0" in text


def test_report_excludes_source(tmp_path):
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["own_1", "mirage_x"], "test": []}))
    gold = tmp_path / "gold"
    _gold(gold, "own_1", ["Paracetamol"])
    _gold(gold, "mirage_x", ["Paracetamol"], source="mirage")
    pred = _write(tmp_path / "gemini.jsonl", [_rec("mirage_x", ["Paracetamol"])])  # own page never sent
    out = tmp_path / "r.md"
    main(["--split", "dev", "--pred", str(pred), "--out", str(out), "--splits", str(tmp_path / "splits.json"),
          "--gold", str(gold), "--exclude-source", "own"])
    text = out.read_text()
    assert "N = 1 pages" in text and "excluding sources: own" in text
    assert "1.000 [1.000, 1.000]" in text and "| 0 / 0 |" in text


def test_exclusion_uses_page_id_and_skips_unlabelled_excluded_pages(tmp_path):
    (tmp_path / "splits.json").write_text(json.dumps({"dev": ["own_1", "own_2", "mirage_x"], "test": []}))
    gold = tmp_path / "gold"
    _gold(gold, "own_1", ["Paracetamol"], source="mirage")  # mislabelled source must not leak the own page in
    _gold(gold, "mirage_x", ["Paracetamol"], source="mirage")  # own_2 has no gold file yet
    pred = _write(tmp_path / "gemini.jsonl", [_rec("mirage_x", ["Paracetamol"])])
    text = build_report("dev", [pred], tmp_path / "splits.json", gold, exclude_sources=frozenset({"own"}))
    assert "N = 1 pages" in text and "1.000 [1.000, 1.000]" in text
