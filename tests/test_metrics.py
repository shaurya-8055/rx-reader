from rxreader.eval.metrics import bootstrap_ci, f1, score_page, unsafe_pass
from rxreader.schema import GoldLine, LineResult, Product, RxLine

G = [GoldLine(drug="Dolo 650", generic="paracetamol", dose_pattern="1-0-1", duration_days=5),
     GoldLine(drug="Pan 40", generic="pantoprazole", dose_pattern="OD")]


def test_perfect_page():
    s = score_page("p", [RxLine(drug="DOLO 650", dose_pattern="BD", duration_days=5), RxLine(drug="Pan-40", dose_pattern="1-0-0")], G)
    assert (s.tp, s.fp, s.fn) == (2, 0, 0)
    assert s.field_correct["dose_pattern"] == 2
    assert s.field_total == {"strength": 0, "dose_pattern": 2, "duration_days": 1}


def test_duplicate_prediction_is_not_two_hits():
    s = score_page("p", [RxLine(drug="Dolo 650"), RxLine(drug="Dolo 650")], G)
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)


def test_empty_prediction():
    s = score_page("p", [], G); assert (s.tp, s.fp, s.fn) == (0, 0, 2)


def test_f1_and_ci():
    pages = [score_page(str(i), [RxLine(drug="Dolo 650")], G) for i in range(20)]
    p, r, f = f1(pages); assert (p, r) == (1.0, 0.5)
    lo, hi = bootstrap_ci(pages, lambda ps: f1(ps)[2]); assert lo <= f <= hi
    assert f1([]) == (0.0, 0.0, 0.0)


def _result(status, composition="pantoprazole", product=True, strength=None):
    prod = Product(id="1", name="Pan 40", composition=composition, brand=None, dosage_form=None, strength=strength,
                   selling_price_paise=100, drug_schedule="NA", prescription_required=False, stock=1)
    return LineResult(extracted=RxLine(drug="x"), product=prod if product else None, match_score=1.0,
                      confidence=1.0, status=status, flags=[])


def test_unsafe_pass():
    gold = [G[0]]
    assert unsafe_pass([_result("auto")], gold) == 1
    assert unsafe_pass([_result("review")], gold) == 0
    assert unsafe_pass([_result("auto", "Paracetamol")], gold) == 0
    assert unsafe_pass([_result("auto", product=False)], gold) == 1


def test_is_correct_is_strength_aware():
    gold = [GoldLine(drug="Metformin", generic="metformin", strength="1000mg")]
    assert unsafe_pass([_result("auto", "Metformin", strength="500mg")], gold) == 1
    assert unsafe_pass([_result("auto", "Metformin", strength="1000 mg")], gold) == 0
    assert unsafe_pass([_result("auto", "Metformin", strength="500mg")], [GoldLine(drug="M", generic="metformin")]) == 0


def test_unscorable_gold_field_is_skipped_not_credited():
    gold = [GoldLine(drug="Pan 40", generic="pantoprazole", dose_pattern="as directed")]
    s = score_page("p", [RxLine(drug="Pan 40")], gold)
    assert s.field_total["dose_pattern"] == 0 and s.field_correct["dose_pattern"] == 0
    assert s.field_unscorable == {"strength": 0, "dose_pattern": 1, "duration_days": 0}


def test_name_with_strength_matches_split_gold():
    gold = [GoldLine(drug="Dolo", generic="paracetamol", strength="650")]
    s = score_page("p", [RxLine(drug="Dolo 650")], gold)
    assert (s.tp, s.fp, s.fn) == (1, 0, 0)
