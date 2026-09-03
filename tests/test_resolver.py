from pathlib import Path
from types import SimpleNamespace

from rxreader.catalog import Catalog, load_catalog
from rxreader.matcher import match_line
from rxreader.resolver import resolve
from rxreader.schema import RxLine

FIXTURE = Path(__file__).parent / "fixtures" / "catalog.csv"


def _call(name, **args):
    return SimpleNamespace(function_calls=[SimpleNamespace(name=name, args=args)])


class FakeClient:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), 0
        self.models = self

    def generate_content(self, **kw):
        self.calls += 1
        return self.replies.pop(0)


def _setup():
    cat = Catalog(load_catalog(FIXTURE))
    line = RxLine(drug="Dolo")
    return line, match_line(line, cat), cat


def test_resolver_picks_from_search():
    line, out, cat = _setup()
    client = FakeClient([_call("search_catalog", query="paracetamol 650"), _call("pick", product_id="p02")])
    p, score = resolve(line, out, cat, client=client)
    best = max(s for q, s in cat.search("paracetamol 650") + out.candidates if q.id == "p02")
    assert p.id == "p02" and score == best
    assert client.calls == 2


def test_resolver_rejects_unknown_id():
    line, out, cat = _setup()
    assert resolve(line, out, cat, client=FakeClient([_call("pick", product_id="p15")])) == (None, 0.0)


def test_resolver_pick_none_and_no_call():
    line, out, cat = _setup()
    assert resolve(line, out, cat, client=FakeClient([_call("pick", product_id=None)])) == (None, 0.0)
    assert resolve(line, out, cat, client=FakeClient([SimpleNamespace(function_calls=None)])) == (None, 0.0)


def test_resolver_call_budget():
    line, out, cat = _setup()
    client = FakeClient([_call("search_catalog", query="dolo")] * 3 + [_call("pick", product_id="p01")])
    assert resolve(line, out, cat, client=client, max_calls=3) == (None, 0.0)
    assert client.calls == 3
