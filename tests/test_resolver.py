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
    assert p.id == "p02" and score == cat.score("Dolo", p)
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


def test_pick_scored_against_written_line_not_model_query():
    from rxreader.extract import Extraction
    from rxreader.pipeline import run_pipeline
    from rxreader.schema import Prescription

    line, out, cat = _setup()
    client = FakeClient([_call("search_catalog", query="Pan 40"), _call("pick", product_id="p07")])
    p, score = resolve(line, out, cat, client=client)
    assert p.id == "p07" and score == cat.score("Dolo", p) and score < 60
    ex = Extraction(Prescription(lines=[line]), None, 0.0, 0.0)
    (l,) = run_pipeline(ex, cat, [], set(), 0.8, resolver=lambda ln, o, c: resolve(ln, o, c, client=FakeClient(
        [_call("search_catalog", query="Pan 40"), _call("pick", product_id="p07")]))).lines
    assert l.status == "review"


def test_model_turn_kept_intact():
    line, out, cat = _setup()
    turn = SimpleNamespace(role="model", parts=["sig-part"])
    first = SimpleNamespace(function_calls=_call("search_catalog", query="x").function_calls,
                            candidates=[SimpleNamespace(content=turn)])
    seen = []

    class C(FakeClient):
        def generate_content(self, **kw):
            seen.append(list(kw["contents"]))
            return super().generate_content(**kw)

    resolve(line, out, cat, client=C([first, _call("pick", product_id=None)]))
    assert seen[1][1] is turn


def test_agent_prompt_carries_only_medicine_fields():
    cat = Catalog(load_catalog(FIXTURE))
    line = RxLine(drug="Dolo", strength="650", dose_pattern="1-0-1", instructions="for Ramesh, after food")
    seen = []

    class Capture(FakeClient):
        def generate_content(self, **kw):
            seen.append(str(kw["contents"]))
            return super().generate_content(**kw)

    resolve(line, match_line(line, cat), cat, client=Capture([_call("pick", product_id="p02")]))
    assert "Dolo" in seen[0] and "1-0-1" in seen[0]
    assert "Ramesh" not in seen[0] and "after food" not in seen[0]
