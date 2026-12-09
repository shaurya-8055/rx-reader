import json
from types import SimpleNamespace

from PIL import Image

from rxreader.extract import Extraction
from rxreader.extract import gemini
from rxreader.extract.run import main, pages_for, run
from rxreader.data.sources import Page
from rxreader.schema import Prescription, RxLine


def _pages(tmp_path, n=3):
    out = []
    for i in range(n):
        p = tmp_path / f"p{i}.jpg"
        Image.new("RGB", (8, 8), (i * 40, 0, 0)).save(p)
        out.append(Page(f"own_p{i}", "own", p, []))
    return out


def test_run_resumes_and_records_errors(tmp_path):
    pages = _pages(tmp_path)
    out = tmp_path / "preds" / "x.jsonl"
    calls = []

    def fake(image):
        calls.append(image.name)
        if image.name == "p1.jpg":
            raise RuntimeError("boom")
        return Extraction(Prescription(lines=[RxLine(drug="A")]), None, 0.5, 0.01)

    run(pages[:2], fake, out)
    run(pages, fake, out)
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert [r["page_id"] for r in recs] == ["own_p0", "own_p1", "own_p1", "own_p2"]
    assert calls == ["p0.jpg", "p1.jpg", "p1.jpg", "p2.jpg"]  # p0 skipped, errored p1 retried
    assert recs[1]["error"] == "RuntimeError: boom"
    assert recs[1]["prescription"] == {"lines": []} and recs[1]["cost_usd"] == 0
    assert recs[0]["prescription"]["lines"][0]["drug"] == "A" and "error" not in recs[0]


def test_unpriced_model_raises_before_api_call(tmp_path):
    img = _pages(tmp_path, 1)[0].image
    try:
        gemini.extract_gemini(img, model="nope", client=object())
    except ValueError as e:
        assert "nope" in str(e)
    else:
        raise AssertionError("expected ValueError")


def test_key_never_logged(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("GEMINI_API_KEY", "sk-test-123")
    monkeypatch.setenv("RX_GEMINI_MODEL", "m")
    monkeypatch.setitem(gemini.PRICES, "m", (1.0, 2.0))
    raw = tmp_path / "raw" / "mirage"  # a public source: own pages are never sent to Gemini
    raw.mkdir(parents=True)
    pages = _pages(raw, 2)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": ["mirage_" + p.image.stem for p in pages], "test": []}))

    class FakeModels:
        def generate_content(self, model, contents, config):
            self.calls += 1
            if self.calls == 2:
                raise RuntimeError("auth failed for key sk-test-123")
            return SimpleNamespace(
                text='{"lines":[{"drug":"A"}]}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1000, candidates_token_count=100, thoughts_token_count=None
                ),
            )

        calls = 0

    client = SimpleNamespace(models=FakeModels())
    monkeypatch.setattr(gemini.genai, "Client", lambda: client)
    out = tmp_path / "o.jsonl"
    main(["--extractor", "gemini", "--split", "dev", "--out", str(out),
          "--splits", str(splits), "--raw", str(tmp_path / "raw")])
    cap = capsys.readouterr()
    text = cap.out + cap.err + out.read_text()
    assert "sk-test-123" not in text
    recs = [json.loads(line) for line in out.read_text().splitlines()]
    assert recs[0]["cost_usd"] == (1000 * 1.0 + 100 * 2.0) / 1e6
    assert "[REDACTED]" in recs[1]["error"]


def test_errored_page_retried_and_truncated_line_tolerated(tmp_path):
    pages = _pages(tmp_path, 2)
    out = tmp_path / "o.jsonl"
    ok = Extraction(Prescription(lines=[]), None, 0.1, 0.0)

    def flaky(image):
        raise RuntimeError("x")

    run(pages, flaky, out)
    with out.open("a") as f:
        f.write('{"page_id": "own_p1", "presc')  # killed mid-write
    calls = []
    run(pages, lambda im: calls.append(im.name) or ok, out)
    assert calls == ["p0.jpg", "p1.jpg"]
    good = [json.loads(l) for l in out.read_text().splitlines() if l.endswith("}")]
    assert [r["page_id"] for r in good if "error" not in r] == ["own_p0", "own_p1"]
    run(pages, flaky, out)  # everything done now: no new calls, no new lines
    assert len(out.read_text().splitlines()) == 5


def test_unpriced_model_main_writes_no_records(tmp_path, monkeypatch):
    monkeypatch.setenv("RX_GEMINI_MODEL", "unpriced")
    out = tmp_path / "o.jsonl"
    try:
        main(["--extractor", "gemini", "--split", "dev", "--out", str(out)])
    except SystemExit as e:
        assert "unpriced" in str(e.code)
    else:
        raise AssertionError("expected SystemExit")
    assert not out.exists()


def test_gemini_run_skips_own_pages(tmp_path):
    pages = [Page("own_1", "own", tmp_path / "a.jpg", []), Page("mirage_x", "mirage", tmp_path / "b.jpg", [])]
    assert [p.page_id for p in pages_for("gemini", pages)] == ["mirage_x"]
    assert pages_for("local", pages) == pages
    assert pages_for("llamacpp", pages) == pages


def test_gemini_main_never_sends_own_pages(tmp_path, monkeypatch, capsys):
    monkeypatch.setitem(gemini.PRICES, gemini.DEFAULT_MODEL, (1.0, 1.0))
    monkeypatch.delenv("RX_GEMINI_MODEL", raising=False)
    raw = tmp_path / "raw"
    for src in ("own", "mirage"):
        (raw / src).mkdir(parents=True)
        Image.new("RGB", (8, 8)).save(raw / src / "a.jpg")
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": ["own_a", "mirage_a"], "test": []}))
    sent = []

    def fake(image, model=None, client=None):
        sent.append(image)
        return Extraction(Prescription(lines=[]), None, 0.0, 0.0)

    monkeypatch.setattr(gemini, "extract_gemini", fake)
    main(["--extractor", "gemini", "--split", "dev", "--out", str(tmp_path / "o.jsonl"),
          "--splits", str(splits), "--raw", str(raw)])
    assert sent == [raw / "mirage" / "a.jpg"]
    assert "skipped 1 own pages" in capsys.readouterr().out
