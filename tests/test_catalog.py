from pathlib import Path

from rxreader.catalog import Catalog, load_catalog

FIXTURE = Path(__file__).parent / "fixtures" / "catalog.csv"


def _cat() -> Catalog:
    return Catalog(load_catalog(FIXTURE))


def _by_name(cat: Catalog, name: str):
    return next(p for p in cat.products if p.name == name)


def test_load_fixture():
    products = load_catalog(FIXTURE)
    assert len(products) == 15
    assert all(isinstance(p.selling_price_paise, int) for p in products)
    by = {p.id: p for p in products}
    assert by["p01"].selling_price_paise == 3200
    assert by["p01"].prescription_required is False
    assert by["p15"].prescription_required is True
    assert by["p11"].composition is None and by["p11"].strength is None and by["p11"].brand is None
    assert by["p09"].drug_schedule == "H1" and by["p10"].drug_schedule == "X"


def test_search_handles_misreading():
    assert _cat().search("dolo 65")[0][0].name == "Dolo 650"


def test_search_with_empty_composition_rows_does_not_raise():
    assert len(_cat().search("ointment", k=3)) == 3


def test_substitute_is_cheaper_same_salt():
    cat = _cat()
    sub = cat.cheaper_substitute(_by_name(cat, "Dolo 650"))
    assert sub is not None and sub.name == "Paracip 650"


def test_no_substitute_without_composition():
    cat = _cat()
    assert cat.cheaper_substitute(_by_name(cat, "Ointment Soothe")) is None


def test_out_of_stock_never_substitute():
    cat = _cat()
    # Pyrigesic 650 is cheapest (1900) but stock 0
    sub = cat.cheaper_substitute(_by_name(cat, "Dolo 650"))
    assert sub is not None and sub.stock > 0 and sub.name != "Pyrigesic 650"
