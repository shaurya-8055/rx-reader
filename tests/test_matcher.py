from pathlib import Path

from rxreader.catalog import Catalog, load_catalog
from rxreader.matcher import match_line
from rxreader.schema import RxLine

FIXTURE = Path(__file__).parent / "fixtures" / "catalog.csv"


def _cat() -> Catalog:
    return Catalog(load_catalog(FIXTURE))


def test_clear_match_accepted():
    out = match_line(RxLine(drug="Dolo", strength="650"), _cat())
    assert out.product is not None and out.product.id == "p01"
    assert out.score >= 88 and not out.needs_agent
    assert len(out.candidates) == 5


def test_two_close_brands_need_agent():
    out = match_line(RxLine(drug="Dolo"), _cat())
    assert out.product is None and out.needs_agent
    assert {p.id for p, _ in out.candidates[:2]} == {"p01", "p02"}


def test_garbage_no_match():
    out = match_line(RxLine(drug="xqzv"), _cat())
    assert out.product is None and out.needs_agent is False
    assert len(out.candidates) == 5
