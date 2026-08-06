import json
from types import SimpleNamespace

from PIL import Image

from rxreader.extract import Extraction
from rxreader.extract import gemini
from rxreader.extract.run import main, run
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
    assert [r["page_id"] for r in recs] == ["own_p0", "own_p1", "own_p2"]
    assert calls == ["p0.jpg", "p1.jpg", "p2.jpg"]  # nothing redone on resume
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
    raw_own = tmp_path / "raw" / "own"
    raw_own.mkdir(parents=True)
    pages = _pages(raw_own, 2)
    splits = tmp_path / "splits.json"
    splits.write_text(json.dumps({"dev": [p.page_id for p in pages], "test": []}))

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
