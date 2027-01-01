from pathlib import Path

import pytest

from rxreader.catalog import Catalog
from rxreader.rules import (
    Interaction,
    apply_rules,
    load_interactions,
    load_no_substitute,
)
from rxreader.schema import LineResult, Product, RxLine

RULES = Path(__file__).parent.parent / "data" / "rules"


def _prod(pid, comp, price=1000, schedule="NA", strength="10mg"):
    return Product(id=pid, name=pid, composition=comp, brand=None, dosage_form="tablet", strength=strength,
                   selling_price_paise=price, drug_schedule=schedule, prescription_required=False, stock=5)


def _line(product):
    return LineResult(extracted=RxLine(drug="x"), product=product, match_score=90, confidence=0.9,
                      status="auto", flags=[])


def _codes(line):
    return [f.code for f in line.flags]


def test_duplicate_salt_flags_both():
    a, b = _line(_prod("a", "SaltA + SaltB")), _line(_prod("b", "salta"))
    out = apply_rules([a, b], Catalog([]), [], set())
    assert all(_codes(l) == ["DUPLICATE_SALT"] and l.flags[0].severity == "high" for l in out)
    assert all(l.status == "review" for l in out)


def test_interaction_either_order_with_severity_and_source():
    rule = Interaction("salta", "saltb", "info", "http://example.test/x")
    for first, second in (("salta", "saltb"), ("saltb", "salta")):
        out = apply_rules([_line(_prod("a", first)), _line(_prod("b", second))], Catalog([]), [rule], set())
        for l in out:
            assert _codes(l) == ["INTERACTION"]
            assert l.flags[0].severity == "info" and l.flags[0].source_url == "http://example.test/x"
            assert l.status == "auto"  # info does not force review


def test_high_interaction_forces_review():
    rule = Interaction("salta", "saltb", "high", "http://example.test/x")
    out = apply_rules([_line(_prod("a", "salta")), _line(_prod("b", "saltb"))], Catalog([]), [rule], set())
    assert all(l.status == "review" for l in out)


@pytest.mark.parametrize("sched,code", [("H1", "SCHEDULE_H1"), ("X", "SCHEDULE_X")])
def test_schedule_flags(sched, code):
    out = apply_rules([_line(_prod("a", "salta", schedule=sched))], Catalog([]), [], set())
    assert _codes(out[0]) == [code] and out[0].flags[0].severity == "high" and out[0].status == "review"


def test_substitute_set_unless_no_substitute_salt():
    pricey, cheap = _prod("pricey", "salta", 2000), _prod("cheap", "salta", 500)
    cat = Catalog([pricey, cheap])
    assert apply_rules([_line(pricey)], cat, [], set())[0].substitute.id == "cheap"
    assert apply_rules([_line(pricey)], cat, [], {"salta"})[0].substitute is None


def test_unmatched_and_saltless_lines_untouched():
    unmatched, saltless = _line(None), _line(_prod("n", None))
    other = _line(_prod("o", "salta"))
    out = apply_rules([unmatched, saltless, other], Catalog([]), [], set())
    assert out[0] == unmatched and out[1] == saltless and out[2] == other


def test_input_not_mutated():
    a, b = _line(_prod("a", "salta")), _line(_prod("b", "salta"))
    apply_rules([a, b], Catalog([]), [], set())
    assert a.flags == [] and a.status == "auto"


def test_missing_source_rejected(tmp_path):
    (tmp_path / "i.csv").write_text("salt_a,salt_b,severity,source_url\nSaltA,SaltB,high,\n")
    (tmp_path / "n.csv").write_text("salt,source_url\nsalta,\n")
    with pytest.raises(ValueError):
        load_interactions(tmp_path / "i.csv")
    with pytest.raises(ValueError):
        load_no_substitute(tmp_path / "n.csv")


def test_bad_severity_rejected(tmp_path):
    (tmp_path / "i.csv").write_text("salt_a,salt_b,severity,source_url\na,b,low,http://x\n")
    with pytest.raises(ValueError):
        load_interactions(tmp_path / "i.csv")


def test_loaders_normalise_and_header_only_is_empty(tmp_path):
    (tmp_path / "i.csv").write_text("salt_a,salt_b,severity,source_url\n SaltA ,SALTB,info,http://x\n")
    (tmp_path / "n.csv").write_text("salt,source_url\n SaltA ,http://x\n")
    assert load_interactions(tmp_path / "i.csv") == [Interaction("salta", "saltb", "info", "http://x")]
    assert load_no_substitute(tmp_path / "n.csv") == {"salta"}
    (tmp_path / "hi.csv").write_text("salt_a,salt_b,severity,source_url\n")
    (tmp_path / "hn.csv").write_text("salt,source_url\n")
    assert load_interactions(tmp_path / "hi.csv") == []
    assert load_no_substitute(tmp_path / "hn.csv") == set()


def _mm(drug, strength, product):
    l = _line(product)
    l.extracted = RxLine(drug=drug, strength=strength)
    return l


def _named(pid, name, strength, comp="salta"):
    return _prod(pid, comp, strength=strength).model_copy(update={"name": name})


def test_strength_mismatch_when_both_strengths_differ():
    p = _named("m", "Metformin SR", "500mg", "metformin")
    out = apply_rules([_mm("Metformin SR", "1000mg", p)], Catalog([p]), [], set())[0]
    assert _codes(out) == ["STRENGTH_MISMATCH"] and out.flags[0].severity == "high" and out.status == "review"


def test_strength_ok_bare_number_and_spacing():
    p = _named("d", "Dolo 650", "650 mg")
    for written in ("650", "650mg", "650 MG"):
        assert apply_rules([_mm("Dolo", written, p)], Catalog([p]), [], set())[0].flags == []
    assert _codes(apply_rules([_mm("Dolo", "65", p)], Catalog([p]), [], set())[0]) == ["STRENGTH_MISMATCH"]


def test_no_strength_written_with_several_catalog_strengths():
    a, b = _named("a", "Dolo 650", "650mg"), _named("b", "Dolo 500", "500mg")
    out = apply_rules([_mm("Dolo", None, a)], Catalog([a, b]), [], set())[0]
    assert _codes(out) == ["STRENGTH_MISMATCH"] and out.status == "review"
    # a single strength in the catalog: nothing to confuse it with
    assert apply_rules([_mm("Dolo", None, a)], Catalog([a]), [], set())[0].flags == []


def test_release_modifier_must_agree():
    plain, sr = _named("p", "Metformin 500", "500mg", "metformin"), _named("s", "Metformin SR 500", "500mg", "metformin")
    cat = Catalog([plain, sr])
    assert _codes(apply_rules([_mm("Metformin", "500mg", sr)], cat, [], set())[0]) == ["STRENGTH_MISMATCH"]
    assert _codes(apply_rules([_mm("Metformin SR", "500mg", plain)], cat, [], set())[0]) == ["STRENGTH_MISMATCH"]
    assert apply_rules([_mm("Tab Metformin sr", "500mg", sr)], cat, [], set())[0].flags == []


def test_loaders_require_exactly_one_salt(tmp_path):
    (tmp_path / "n.csv").write_text("salt,source_url\nsalta + saltb,http://x\n")
    with pytest.raises(ValueError, match="saltb"):
        load_no_substitute(tmp_path / "n.csv")
    (tmp_path / "i.csv").write_text("salt_a,salt_b,severity,source_url\nSalt A 5 mg (x),,info,http://x\n")
    with pytest.raises(ValueError, match="exactly one salt"):
        load_interactions(tmp_path / "i.csv")
    (tmp_path / "ok.csv").write_text("salt_a,salt_b,severity,source_url\nSalta 5 mg,SALTB (x),info,http://x\n")
    assert load_interactions(tmp_path / "ok.csv") == [Interaction("salta", "saltb", "info", "http://x")]


def test_strength_written_in_drug_name_is_compared():
    az5, az2 = _named("a5", "Azithral 500", "500mg"), _named("a2", "Azithral 250", "250mg")
    cz = _named("c", "Cetzine", "10mg")
    cat = Catalog([az5, az2, cz])
    assert _codes(apply_rules([_mm("Azithral 250", None, az5)], cat, [], set())[0]) == ["STRENGTH_MISMATCH"]
    assert _codes(apply_rules([_mm("Cetzine 5", None, cz)], cat, [], set())[0]) == ["STRENGTH_MISMATCH"]
    out = apply_rules([_mm("Azithral 500", None, az5)], cat, [], set())[0]
    assert out.flags == []  # correct product; the catalog's other strengths do not matter
    assert _codes(apply_rules([_mm("Azithral", None, az5)], cat, [], set())[0]) == ["STRENGTH_MISMATCH"]  # rule (b)


def test_unit_suffixed_and_decimal_strengths_in_name():
    cz, dolo = _named("c", "Cetzine", "10mg"), _named("d", "Dolo 650", "650 mg")
    cat = Catalog([cz, dolo])
    assert _codes(apply_rules([_mm("Cetzine 5mg", None, cz)], cat, [], set())[0]) == ["STRENGTH_MISMATCH"]
    for written in ("Dolo 650mg", "Dolo 650 mg", "Tab. Dolo 650"):
        assert apply_rules([_mm(written, None, dolo)], cat, [], set())[0].flags == []
    five, two_five = _named("f", "X", "5mg"), _named("t", "X", "2.5mg")
    assert _codes(apply_rules([_mm("X 2.5", None, five)], Catalog([five]), [], set())[0]) == ["STRENGTH_MISMATCH"]
    assert apply_rules([_mm("X 2.5", None, two_five)], Catalog([two_five]), [], set())[0].flags == []
    # "d3" is part of the name, not a written strength: single-strength catalog stays clean
    vit = _named("v", "Vitamin D3", "60000iu")
    assert apply_rules([_mm("Vitamin D3", None, vit)], Catalog([vit]), [], set())[0].flags == []


def test_written_strength_tokens_do_not_backtrack():
    from rxreader.rules import _WRITTEN_STRENGTH as rx

    for name in ("pan 40d", "x 60k", "uprise d3 60k"):
        assert rx.findall(name) == []
    assert [m[1] + (m[2] or "") for m in rx.finditer("dolo 650.")] == ["650"]
    assert [m[1] + (m[2] or "") for m in rx.finditer("x 2.5mg")] == ["2.5mg"]


def test_shipped_rules_load_and_every_row_is_sourced():
    inter = load_interactions(RULES / "interactions.csv")
    no_sub = load_no_substitute(RULES / "no_substitute.csv")
    assert inter and no_sub
    assert all(r.source_url.startswith("https://") for r in inter)
    assert {"clopidogrel", "omeprazole"} <= {s for r in inter for s in (r.salt_a, r.salt_b)}
