import json

import pytest

from rxreader.eval.tune import choose_tau, main


def test_tau_above_worst_error():
    pts = [(0.9, True), (0.7, False), (0.8, True), (0.5, False)]
    tau = choose_tau(pts)
    assert tau == pytest.approx(0.7 + 1e-6)
    assert all(c < tau for c, ok in pts if not ok)


def test_tau_zero_when_all_correct():
    assert choose_tau([(0.9, True), (0.1, True)]) == 0.0
    assert choose_tau([]) == 0.0


def test_tau_with_all_wrong():
    pts = [(0.4, False), (0.95, False)]
    tau = choose_tau(pts)
    assert tau > max(c for c, _ in pts)


def _line(conf, comp):
    prod = None if comp is None else dict(id="1", name="n", composition=comp, brand=None, dosage_form=None,
                                          strength=None, selling_price_paise=1, drug_schedule="NA",
                                          prescription_required=False, stock=1)
    return dict(extracted=dict(drug="x"), product=prod, match_score=1.0, confidence=conf, status="auto", flags=[])


def _setup(tmp_path, pred_pages, dev=("d1",), test=("t1",)):
    (tmp_path / "gold").mkdir()
    for pid in (*dev, *test):
        (tmp_path / "gold" / f"{pid}.json").write_text(json.dumps(
            dict(page_id=pid, source="own", labelled=True, lines=[dict(drug="Dolo", generic="paracetamol")])))
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps(dict(dev=list(dev), test=list(test))))
    pred = tmp_path / "pred.jsonl"
    pred.write_text("\n".join(json.dumps(dict(page_id=p, result=dict(lines=ls))) for p, ls in pred_pages)
                    + "\nnot json\n")
    return ["--pred", str(pred), "--splits", str(splits), "--gold", str(tmp_path / "gold")]


def test_cli_prints_tau_and_review_rate(tmp_path, capsys):
    args = _setup(tmp_path, [("d1", [_line(0.9, "Paracetamol"), _line(0.6, "pantoprazole"), _line(0.3, None)])])
    main(args)
    out = capsys.readouterr().out
    assert f"tau={0.6 + 1e-6!r}" in out and "dev_lines=3" in out and "matched_lines=2" in out
    # at tau: 0.9 passes; 0.6 < tau review; no product review -> 2/3
    assert "dev_review_rate=0.667" in out


def test_cli_refuses_test_split_page(tmp_path):
    args = _setup(tmp_path, [("d1", []), ("t1", [_line(0.9, "paracetamol")])])
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code not in (0, None)


def test_cli_refuses_page_absent_from_dev(tmp_path):
    args = _setup(tmp_path, [("zz", [])])
    with pytest.raises(SystemExit) as e:
        main(args)
    assert e.value.code not in (0, None)


def test_cli_refuses_dev_page_without_record(tmp_path):
    args = _setup(tmp_path, [("d1", [_line(0.9, "paracetamol")])], dev=("d1", "d2"))
    with pytest.raises(SystemExit) as e:
        main(args)
    assert "1 dev page" in str(e.value)


def test_cli_refuses_when_nothing_matched(tmp_path):
    args = _setup(tmp_path, [("d1", [_line(0.3, None)])])
    with pytest.raises(SystemExit) as e:
        main(args)
    assert "no matched lines" in str(e.value)


def test_cli_warns_when_tau_is_zero(tmp_path, capsys):
    args = _setup(tmp_path, [("d1", [_line(0.9, "paracetamol")])])
    main(args)
    out = capsys.readouterr().out
    assert "warning: tau=0.0" in out and "tau=0.0 " in out
