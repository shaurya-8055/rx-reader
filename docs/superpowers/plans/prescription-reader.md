# Prescription Reader Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Read handwritten Indian prescriptions into structured, catalog-matched, safety-checked medicine lines with a fine-tuned 2B vision model, and prove it against Gemini on held-out real pages.

**Architecture:** One Python package `rxreader`. Extractors (Gemini baseline, local fine-tuned VLM, llama.cpp server) turn an image into a `Prescription`. A pipeline matches each line to the catalog (rapidfuzz, Gemini tool-calling agent for ambiguous cases), applies deterministic rules and routes lines to `auto` or `review`. Training runs on Kaggle; everything else runs locally on CPU; extractors write predictions to JSONL and evaluation reads only those files.

**Tech Stack:** Python 3.12, uv, pydantic 2, rapidfuzz, Pillow, albumentations, imagehash, google-genai, transformers, peft, trl, bitsandbytes, gradio, pytest. llama.cpp for GGUF serving.

**Spec:** `docs/superpowers/specs/prescription-reader-design.md`

## Global Constraints

- Python 3.12 (`uv python pin 3.12`); package in `src/rxreader`; tests in `tests/`; run tests with `uv run pytest`.
- The schema has no patient or doctor fields.
- Never commit real prescription images, gold labels or predictions: `.gitignore` covers `data/raw/`, `data/gold/`, `data/catalog.csv`, `data/splits.json`, `data/synth/`, `preds/`, `models/`. Only aggregate reports in `reports/` are committed.
- Catalog export uses only `id, name, composition, brand, dosageForm, strength, sellingPrice, drugSchedule, prescriptionRequired, stock` of `Product` rows with `status = 'ACTIVE'` and `deletedAt IS NULL`. Never `purchasePrice` or `gstPct`.
- Secrets come from the environment (`GEMINI_API_KEY`, `HF_TOKEN`) and are never printed, logged or written to files.
- Gemini model id from `RX_GEMINI_MODEL`, default `gemini-2.5-flash`.
- `data/rules/*.csv` are committed with header rows only; medical rows are added by the owner, each with a `source_url`. The implementer never writes medical facts.
- Dose thresholds and τ are tuned on the dev split only; the test split is evaluated once per final model.
- Own/family prescriptions are used only with consent that covers sending the image to Google Gemini; they are never uploaded to Kaggle or the Hub.
- Every headline number in a report states N pages and a 95% bootstrap CI (1,000 page-level resamples, seed 0).
- Commits: plain messages, author `SHAURYA SHAKYA <148558467+shaurya-8055@users.noreply.github.com>`, no Co-Authored-By trailer.

## Review Focus

1. Model output that is not valid JSON, is truncated, or is wrapped in ```json fences → parsed leniently; if unparseable, the page has zero lines and the run continues (Task 9 test).
2. A photo with no medicines (blank page, receipt) → zero lines, nothing `auto` (Task 12 test).
3. The same medicine written twice, in gold or prediction → one-to-one matching, never two true positives for one gold line (Task 2 test).
4. Catalog rows with empty `composition` or `strength` (both nullable in Prisma) → load and match without errors, never offered as a substitute, skipped by the duplicate-salt rule (Tasks 3 and 4 tests).
5. Leakage: the same real page in two sources, or a dev/test page reaching training → dedupe across sources, disjoint splits asserted, synthetic builder never reads `data/raw/` pages (Tasks 6 and 8 tests).

## Owner tasks (Shaurya, outside code)

| When | Task |
|---|---|
| Before Task 3 | Export the catalog with `scripts/export_catalog.sql` to `data/catalog.csv` |
| Before Task 6 | Accept the HMR-65 gate on Hugging Face and `huggingface-cli login`; download the two Mendeley datasets into `data/raw/bd/` and `data/raw/rxhandbd/`; get MIRAGE's 100 released records into `data/raw/mirage/`; put consented own/family photos in `data/raw/own/` |
| After Task 6 | Write gold labels for dev + test pages (~170 pages, about 8–9 hours) |
| Before Task 12 | Add sourced rows to `data/rules/interactions.csv` and `data/rules/no_substitute.csv` |
| Before Task 11 | Kaggle account with phone verification (for GPUs); add `HF_TOKEN` as a Kaggle secret |
| Before Task 14 | Create the Hugging Face Space; decide whether the demo uses the real catalog (public fields only) or the fixture catalog |

---

### Task 1: Project scaffold, schema and normalizers

**Files:**
- Create: `pyproject.toml`, `.gitignore`, `src/rxreader/__init__.py`, `src/rxreader/schema.py`, `src/rxreader/normalize.py`
- Test: `tests/test_normalize.py`, `tests/test_schema.py`

**Interfaces:**
- Produces (`schema.py`, pydantic models):
  - `RxLine(drug: str, strength: str | None = None, form: Literal["tablet","capsule","syrup","injection","drops","ointment","other"] | None = None, dose_pattern: str | None = None, duration_days: int | None = None, instructions: str | None = None)`
  - `Prescription(lines: list[RxLine])`
  - `GoldLine(RxLine)` adds `generic: str` (labeller's salt composition, e.g. `"paracetamol"`)
  - `GoldPage(page_id: str, source: Literal["hmr65","mirage","own"], lines: list[GoldLine])`
  - `Product(id: str, name: str, composition: str | None, brand: str | None, dosage_form: str | None, strength: str | None, selling_price_paise: int, drug_schedule: Literal["NA","H","H1","X","OTHER"], prescription_required: bool, stock: int)`
  - `Flag(code: Literal["DUPLICATE_SALT","INTERACTION","SCHEDULE_H1","SCHEDULE_X","NO_MATCH","LOW_CONFIDENCE"], severity: Literal["info","high"], detail: str, source_url: str | None = None)`
  - `LineResult(extracted: RxLine, product: Product | None, match_score: float, confidence: float, status: Literal["auto","review"], flags: list[Flag], substitute: Product | None = None)`
  - `PrescriptionResult(lines: list[LineResult])`
- Produces (`normalize.py`):
  - `normalize_dose(text: str | None) -> str | None`
  - `normalize_duration(text: str | None) -> int | None`
  - `normalize_strength(text: str | None) -> str | None`
  - `normalize_salts(composition: str | None) -> frozenset[str]`
  - `normalize_drug(text: str) -> str`: lowercase, strips form prefixes (`tab`, `tab.`, `cap`, `syp`, `syr`, `inj`) and punctuation

- [ ] **Step 1: Scaffold.** `uv init --package rxreader`, `uv python pin 3.12`, add dependencies `pydantic rapidfuzz pillow albumentations imagehash google-genai gradio` and dev `pytest`. Write `.gitignore` per Global Constraints, then `git init`.

- [ ] **Step 2: Write the failing tests**

```python
# tests/test_normalize.py
import pytest
from rxreader.normalize import *

@pytest.mark.parametrize("raw,want", [
    ("1-0-1", "1-0-1"), ("1 - 0 - 1", "1-0-1"), ("1–0–1", "1-0-1"),
    ("OD", "1-0-0"), ("BD", "1-0-1"), ("bd", "1-0-1"), ("TDS", "1-1-1"),
    ("QID", "1-1-1-1"), ("HS", "0-0-1"), ("SOS", "SOS"), ("", None), (None, None),
])
def test_dose(raw, want): assert normalize_dose(raw) == want

@pytest.mark.parametrize("raw,want", [
    ("x 5d", 5), ("5 days", 5), ("for 1 week", 7), ("2 wks", 14), ("1 month", 30),
    ("5/7", 5), ("2/52", 14), ("1/12", 30), ("12/11/26", None), ("", None),
])
def test_duration(raw, want): assert normalize_duration(raw) == want

@pytest.mark.parametrize("raw,want", [
    ("650 mg", "650mg"), ("0.5MG", "0.5mg"), ("500 mcg", "500mcg"),
    ("250 mg / 5 ml", "250mg/5ml"), (None, None),
])
def test_strength(raw, want): assert normalize_strength(raw) == want

def test_salts():
    assert normalize_salts("Paracetamol (650mg) + Caffeine (50mg)") == {"paracetamol", "caffeine"}
    assert normalize_salts("Amlodipine, Telmisartan") == {"amlodipine", "telmisartan"}
    assert normalize_salts(None) == frozenset() and normalize_salts("") == frozenset()

def test_drug(): assert normalize_drug("Tab. DOLO-650") == "dolo 650"
```

```python
# tests/test_schema.py
from rxreader.schema import Prescription
def test_schema_has_no_personal_fields():
    s = str(Prescription.model_json_schema()).lower()
    for word in ("patient", "doctor", "name\"", "age", "phone", "address"):
        assert word not in s
```

- [ ] **Step 3: Run** `uv run pytest -q` → FAIL (module not found).
- [ ] **Step 4: Implement** the models and the five functions. Duration: `a/7` = a days, `a/52` = 7a, `a/12` = 30a; any text with two `/` is a date → `None`.
- [ ] **Step 5: Run** `uv run pytest -q` → all pass.
- [ ] **Step 6: Commit** `git commit -am "Scaffold package, schema and normalizers"`

---

### Task 2: Metrics

**Files:**
- Create: `src/rxreader/eval/__init__.py`, `src/rxreader/eval/metrics.py`
- Test: `tests/test_metrics.py`

**Interfaces:**
- Consumes: `RxLine`, `GoldLine`, `LineResult`, `normalize_*` (Task 1)
- Produces:
  - `PageScore(page_id: str, tp: int, fp: int, fn: int, field_correct: dict[str,int], field_total: dict[str,int])` dataclass; fields are `strength`, `dose_pattern`, `duration_days`
  - `score_page(page_id: str, pred: list[RxLine], gold: list[GoldLine], min_ratio: float = 85) -> PageScore`: one-to-one greedy match by `rapidfuzz.fuzz.ratio(normalize_drug(p.drug), normalize_drug(g.drug))`, highest pair first; field compared after normalizing both sides
  - `f1(pages: list[PageScore]) -> tuple[float, float, float]` (precision, recall, F1, micro over lines)
  - `bootstrap_ci(pages: list[PageScore], stat: Callable[[list[PageScore]], float], n: int = 1000, seed: int = 0) -> tuple[float, float]` (2.5th and 97.5th percentiles)
  - `unsafe_pass(results: list[LineResult], gold: list[GoldLine]) -> int`: count of `status == "auto"` lines whose `normalize_salts(product.composition)` equals no gold line's `normalize_salts(generic)`

- [ ] **Step 1: Write the failing tests**

```python
from rxreader.eval.metrics import *
from rxreader.schema import RxLine, GoldLine

G = [GoldLine(drug="Dolo 650", generic="paracetamol", dose_pattern="1-0-1", duration_days=5),
     GoldLine(drug="Pan 40", generic="pantoprazole", dose_pattern="OD")]

def test_perfect_page():
    s = score_page("p", [RxLine(drug="DOLO 650", dose_pattern="BD", duration_days=5), RxLine(drug="Pan-40", dose_pattern="1-0-0")], G)
    assert (s.tp, s.fp, s.fn) == (2, 0, 0)
    assert s.field_correct["dose_pattern"] == 2

def test_duplicate_prediction_is_not_two_hits():
    s = score_page("p", [RxLine(drug="Dolo 650"), RxLine(drug="Dolo 650")], G)
    assert (s.tp, s.fp, s.fn) == (1, 1, 1)

def test_empty_prediction():
    s = score_page("p", [], G); assert (s.tp, s.fp, s.fn) == (0, 0, 2)

def test_f1_and_ci():
    pages = [score_page(str(i), [RxLine(drug="Dolo 650")], G) for i in range(20)]
    p, r, f = f1(pages); assert (p, r) == (1.0, 0.5)
    lo, hi = bootstrap_ci(pages, lambda ps: f1(ps)[2]); assert lo <= f <= hi
```

Plus `test_unsafe_pass`: one `auto` line matched to a pantoprazole product against gold `[paracetamol]` → 1; the same line with `status="review"` → 0.

- [ ] **Step 2: Run** `uv run pytest tests/test_metrics.py -q` → FAIL.
- [ ] **Step 3: Implement.**
- [ ] **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"Line-level metrics, bootstrap CI and unsafe-pass count"`

---

### Task 3: Catalog

**Files:**
- Create: `src/rxreader/catalog.py`, `scripts/export_catalog.sql`, `tests/fixtures/catalog.csv` (about 15 invented rows: two paracetamol 650 brands at different prices, one row with empty composition, one `X` and one `H1` schedule, one `stock = 0`)
- Test: `tests/test_catalog.py`

**Interfaces:**
- Consumes: `Product`, `normalize_drug`, `normalize_salts`, `normalize_strength` (Task 1)
- Produces:
  - `load_catalog(path: Path) -> list[Product]` reading the export's camelCase headers; `sellingPrice` is already in paise
  - `class Catalog(products: list[Product])` with
    - `search(query: str, k: int = 5) -> list[tuple[Product, float]]`: score = max of `fuzz.WRatio` against `normalize_drug(name)`, `normalize_drug(brand)` and `composition`, sorted descending
    - `cheaper_substitute(p: Product) -> Product | None`: cheapest row with equal non-empty `normalize_salts(composition)`, equal `normalize_strength(strength)`, equal `dosage_form`, `stock > 0` and a lower price; `None` if `p` has no composition or strength

- [ ] **Step 1:** Write `export_catalog.sql`: a `\copy (SELECT …) TO 'data/catalog.csv' CSV HEADER` with exactly the Global Constraints columns and filters.
- [ ] **Step 2: Write the failing tests:** `test_load_fixture` (row count, price is int); `test_search_handles_misreading` (`search("dolo 65")[0][0].name` is the Dolo 650 row); `test_substitute_is_cheaper_same_salt`; `test_no_substitute_without_composition` (the empty-composition row → `None`, and loading it does not raise); `test_out_of_stock_never_substitute`.
- [ ] **Step 3: Run** → FAIL. **Step 4: Implement.** **Step 5: Run** → PASS.
- [ ] **Step 6: Commit** `"Catalog loader, fuzzy search, same-salt substitutes"`

---

### Task 4: Safety rules

**Files:**
- Create: `src/rxreader/rules.py`, `data/rules/interactions.csv` (header `salt_a,salt_b,severity,source_url`), `data/rules/no_substitute.csv` (header `salt,source_url`)
- Test: `tests/test_rules.py` (rule rows written as test fixtures with placeholder salts `salta`, `saltb`; the tests do not depend on real medical facts)

**Interfaces:**
- Consumes: `LineResult`, `Flag`, `Catalog`, `normalize_salts`
- Produces:
  - `Interaction(salt_a: str, salt_b: str, severity: Literal["info","high"], source_url: str)` dataclass
  - `load_interactions(path: Path) -> list[Interaction]`; `load_no_substitute(path: Path) -> set[str]`; both reject a row with an empty `source_url` (`ValueError`)
  - `apply_rules(lines: list[LineResult], catalog: Catalog, interactions: list[Interaction], no_substitute: set[str]) -> list[LineResult]` (returns new objects):
    - two matched lines sharing any salt → `DUPLICATE_SALT` (high) on both
    - a listed pair across two lines (either order) → `INTERACTION` with the row's severity and `source_url` on both
    - `drug_schedule` `H1` / `X` → `SCHEDULE_H1` / `SCHEDULE_X` (high)
    - `substitute = catalog.cheaper_substitute(product)` unless any salt is in `no_substitute`
    - any high flag → `status = "review"`
    - lines with `product is None` or empty composition are skipped by the salt rules

- [ ] **Step 1: Write the failing tests**: one per rule above; `test_missing_source_rejected`; `test_no_substitute_list_blocks_substitute`; `test_unmatched_line_untouched`.
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"Deterministic safety rules"`

---

### Task 5: Matcher

**Files:**
- Create: `src/rxreader/matcher.py`
- Test: `tests/test_matcher.py`

**Interfaces:**
- Consumes: `Catalog.search`, `RxLine`, `Product`
- Produces:
  - `MatchOutcome(product: Product | None, score: float, candidates: list[tuple[Product, float]], needs_agent: bool)` dataclass
  - `match_line(line: RxLine, catalog: Catalog, tau_match: float = 88.0, margin: float = 5.0) -> MatchOutcome`: query is `drug` plus the strength when present. Accept the top result when its score ≥ `tau_match` and it leads the second by ≥ `margin`; otherwise `product=None, needs_agent=True`. If no candidate scores ≥ 50, return `needs_agent=False, product=None`.

- [ ] **Step 1: Write the failing tests:**
  - `test_clear_match_accepted`
  - `test_two_close_brands_need_agent`: the two Dolo fixture rows with strengths 650 and 500, and the line has no strength
  - `test_garbage_no_match`: `RxLine(drug="xqzv")` gives `product is None` and `needs_agent is False`
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"Catalog matcher with accept/escalate decision"`

---

### Task 6: Real data sources, dedupe, splits, gold templates

**Files:**
- Create: `src/rxreader/data/__init__.py`, `src/rxreader/data/sources.py`, `src/rxreader/data/gold.py`
- Test: `tests/test_sources.py` (uses small images generated in `tmp_path`)

**Interfaces:**
- Consumes: `GoldPage`, `GoldLine`
- Produces:
  - `Page(page_id: str, source: str, image: Path, known_drugs: list[str])` dataclass, where `known_drugs` holds the medicine names that the source dataset itself labels
  - `load_hmr65(root: Path) -> list[Page]`, `load_mirage(root: Path) -> list[Page]`, `load_own(root: Path) -> list[Page]` (own pages have `known_drugs=[]`)
  - `Crop(image: Path, text: str, generic: str | None, split: Literal["train","test"])`; `load_bd_crops(root) -> list[Crop]` (whole set marked `train`); `load_rxhandbd(root) -> list[Crop]` (keeps its own split)
  - `dedupe_pages(pages: list[Page], max_hamming: int = 6) -> list[Page]`: `imagehash.phash`. Keeps the first page by source priority `own > hmr65 > mirage`.
  - `split_pages(pages: list[Page], dev_frac: float = 0.3, seed: int = 13) -> dict[str, list[str]]`: page ids, stratified by source. CLI `python -m rxreader.data.sources --out data/splits.json`.
  - `load_split(name: Literal["dev","test"]) -> list[Page]`
  - `write_gold_templates(pages: list[Page], out: Path) -> int`: writes `data/gold/<page_id>.json` as a `GoldPage`, with one line per `known_drugs` entry: `drug` filled in, `generic=""`, every other field `None`. Never overwrites an existing file. CLI `python -m rxreader.data.gold`.
  - `load_gold(page_id: str) -> GoldPage`: raises if any line has an empty `generic`.

- [ ] **Step 1: Inspect each raw dataset's layout** (owner has downloaded them). Write the loader for each, matching its actual file format.
- [ ] **Step 2: Write the failing tests:**
  - `test_dedupe_drops_near_duplicate`: the same image re-saved as JPEG at quality 70 is detected
  - `test_splits_disjoint_and_stable`: same seed gives the same ids; dev ∩ test = ∅; together they cover every page
  - `test_template_prefills_only_names`
  - `test_template_never_overwrites`
  - `test_unlabelled_gold_rejected`
- [ ] **Step 3: Run** → FAIL. **Step 4: Implement.** **Step 5: Run** → PASS.
- [ ] **Step 6:** Run the split CLI on the real data. Print the page counts per source and split. Then hand off to the owner for labelling.
- [ ] **Step 7: Commit** `"Real-page loaders, dedupe, splits and gold templates"`

---

### Task 7: Synthetic page renderer

**Files:**
- Create: `src/rxreader/synth/__init__.py`, `src/rxreader/synth/vocab.py`, `src/rxreader/synth/render.py`, `src/rxreader/synth/augment.py`, `assets/fonts/` (OFL handwriting fonts from Google Fonts, including Kalam; each font's `OFL.txt` sits next to it), `assets/LICENSES.md`
- Test: `tests/test_synth.py`

**Interfaces:**
- Consumes: `Catalog`, `Product`, `Crop`, `RxLine`, the `normalize_*` functions
- Produces:
  - `vocab.py` constants:
    - `DOSE_WRITTEN: list[str]` (for example `"1-0-1"`, `"BD"`, `"OD"`, `"TDS"`, `"HS"`, `"SOS"`)
    - `DURATION_WRITTEN: list[str]` (for example `"x 5d"`, `"5/7"`, `"2/52"`, `"1/12"`, `"for 1 week"`)
    - `FORM_PREFIX: dict[str, str]`
    - `INSTRUCTIONS: list[str]`
  - `SynthLine(text: str, label: RxLine, crop: Crop | None)`
  - `sample_lines(catalog: Catalog, crops: list[Crop], rng: random.Random, n: int, crop_frac: float = 0.3) -> list[SynthLine]`:
    - Every label is computed from the written text with the Task 1 normalizers, so a label always agrees with what is drawn.
    - A crop line uses the crop's `text` as its `drug`.
  - `render_page(lines: list[SynthLine], rng: random.Random, fonts: list[Path]) -> Image.Image`:
    - Draws a clinic header with an invented name, an invented patient name and a date, so the model learns to ignore them.
    - Then draws "Rx" and the lines, with jitter in slant, size and spacing.
    - A crop line pastes the crop image in place of the drug text.
  - `phone_photo(img: Image.Image, rng: random.Random) -> Image.Image`: albumentations perspective, ±4° rotation, blur, noise, brightness and contrast, and JPEG quality 40–90. Seeded from `rng`.

- [ ] **Step 1: Write the failing tests:**
  - `test_labels_round_trip`: for 200 sampled lines, every `label.dose_pattern`, `duration_days` and `strength` equals the normalizer applied to the written part
  - `test_deterministic`: same seed gives byte-identical PNG output
  - `test_only_train_crops_used`: `sample_lines` given crops with `split="test"` never selects them
  - `test_render_size`: the output is RGB and its longer side is ≤ 1280 px
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** Render 12 sample pages to `/tmp` and look at them. Check that they read as handwritten prescriptions.
- [ ] **Step 6: Commit** `"Synthetic prescription renderer"`

---

### Task 8: Training dataset builder

**Files:**
- Create: `src/rxreader/synth/build.py`, `src/rxreader/train/__init__.py`, `src/rxreader/train/format.py`
- Test: `tests/test_build.py`

**Interfaces:**
- Consumes: Task 7 functions, `load_bd_crops`, `load_rxhandbd`, `Prescription`
- Creates `src/rxreader/extract/__init__.py` and `src/rxreader/extract/prompt.py` with `SYSTEM_PROMPT: str` (medicine lines only, in the `Prescription` JSON schema, never patient or doctor details); Task 9 adds parsing to that module
- Produces:
  - CLI `python -m rxreader.synth.build --catalog data/catalog.csv --pages 4000 --val-pages 300 --seed 7 --out data/synth`. It writes:
    - `data/synth/{train,val}/pages/*.jpg`
    - `data/synth/{train,val}/pages.jsonl`, with `{"image": str, "target": Prescription-json}` per line
    - `data/synth/train/words.jsonl`, with `{"image": str, "target": str}` per line, from every train crop
    - `data/synth/val/words.jsonl`, from RxHandBD's test split
  - `to_chat(image: str, target: str, task: Literal["page","word"]) -> dict`: Qwen-VL chat messages (system prompt, user image plus instruction, assistant target). Page targets are compact JSON.
  - `build(...)` never reads paths under `data/raw/` other than the crop folders `bd/` and `rxhandbd/`

- [ ] **Step 1: Write the failing tests:**
  - `test_build_small`: `--pages 5 --val-pages 2` with the fixture catalog and fake crops gives the expected counts, and every `target` parses as `Prescription`
  - `test_no_real_pages_read`: monkeypatch `Path.open` and `Image.open` so they record paths, then assert that none of them is under `data/raw/hmr65`, `mirage` or `own`
  - `test_chat_format`: roles are in the order system, user, assistant, and the user content includes the image
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** Build the full set. Zip `data/synth` and upload it as a **private** Kaggle dataset `rx-reader-synth`.
- [ ] **Step 6: Commit** `"Training set builder and chat formatting"`

---

### Task 9: Prompt, output parsing, Gemini baseline extractor

**Files:**
- Modify: `src/rxreader/extract/prompt.py` (from Task 8)
- Create: `src/rxreader/extract/gemini.py`, `src/rxreader/extract/run.py`
- Test: `tests/test_prompt.py`, `tests/test_extract_run.py`

**Interfaces:**
- Produces:
  - `parse_output(text: str) -> Prescription`:
    - removes code fences
    - takes the outermost `{…}`
    - drops invalid lines individually
    - returns `Prescription(lines=[])` when nothing parses
  - `Extraction(prescription: Prescription, line_conf: list[float] | None, latency_s: float, cost_usd: float)` dataclass
  - `extract_gemini(image: Path, model: str | None = None) -> Extraction`:
    - google-genai, with `response_mime_type="application/json"` and `response_schema=Prescription`
    - cost is computed from `usage_metadata` at prices set in `PRICES: dict[str, tuple[float, float]]`, per 1M input/output tokens
    - the owner fills in `PRICES` from the Gemini pricing page on the day of the final run
  - CLI `python -m rxreader.extract.run --extractor {gemini,local,llamacpp} --split {dev,test} --out preds/<name>.jsonl [--adapter PATH]`:
    - one JSON line per page: `{"page_id", "prescription", "line_conf", "latency_s", "cost_usd"}`
    - resumable: skips page ids already in the output file
    - a failed page is written with empty lines and `"error": str` and does not stop the run

- [ ] **Step 1: Write the failing tests:**
  - `test_parse_fenced`
  - `test_parse_truncated_returns_empty`
  - `test_parse_drops_bad_line_keeps_good`
  - `test_run_resumes_and_records_errors`: uses a fake extractor through monkeypatch, with one page raising an exception
  - `test_key_never_logged`: set `GEMINI_API_KEY=sk-test-123`, run the CLI with a fake client and assert that the string appears in neither the captured stdout/stderr nor the output file
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** Run Gemini on the **dev** split only, with `--out preds/gemini_dev.jsonl`.
- [ ] **Step 6: Commit** `"Prompt, lenient parsing, Gemini baseline and prediction runner"`

---

### Task 10: Evaluation report

**Files:**
- Create: `src/rxreader/eval/report.py`
- Test: `tests/test_report.py`

**Interfaces:**
- Consumes: `score_page`, `f1`, `bootstrap_ci`, `unsafe_pass`, `load_split`, `load_gold`; prediction JSONL (Task 9) and pipeline JSONL (Task 12)
- Produces:
  - CLI `python -m rxreader.eval.report --split dev --pred preds/a.jsonl [--pred preds/b.jsonl …] --out reports/<name>.md`
  - The output is one Markdown table, with one row per prediction file.
  - Columns:
    - N pages
    - F1 [95% CI]
    - precision
    - recall
    - strength / dose / duration accuracy
    - unsafe-pass and review rate (filled in only for pipeline files)
    - cost per page (USD)
    - latency p50 / p95 (s)
  - A page missing from a prediction file counts as all false negatives, and the table says how many were missing.
  - Lines that carry `"result"` (pipeline files, Task 12) fill the unsafe-pass and review-rate columns; the test fixture includes one such file.

- [ ] **Step 1: Write the failing tests:**
  - `test_report_two_files`: uses fixture gold and prediction files written in `tmp_path`, and checks that each row exists and the CI brackets are formatted
  - `test_missing_page_counted`
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** `report --split dev --pred preds/gemini_dev.jsonl --out reports/dev_gemini.md`. Read it.
- [ ] **Step 6: Commit** `"Evaluation report with bootstrap CIs"`

---

### Task 11: Local extractor and fine-tuning on Kaggle

**Files:**
- Create: `src/rxreader/extract/local.py`, `src/rxreader/train/sft.py`, `notebooks/train_kaggle.ipynb` (thin: install the repo, run `python -m rxreader.train.sft`, push), `notebooks/infer_kaggle.ipynb`
- Test: `tests/test_local_conf.py`

**Interfaces:**
- Consumes: `to_chat`, `SYSTEM_PROMPT`, `parse_output`, `Extraction`
- Produces:
  - `BASE_MODEL: str`:
    - Check the licence of `Qwen/Qwen3-VL-2B-Instruct` on its model card first. If it is Apache-2.0, use it.
    - Otherwise use `Qwen/Qwen2-VL-2B-Instruct`.
    - Write the choice and the licence into `MODEL_CARD.md`.
  - `drug_confidence(tokens: list[str], logprobs: list[float], prescription_json: str) -> list[float]`:
    - for each line, `exp(mean logprob)` over the tokens inside that line's `"drug"` value, in order
    - returns `[0.0] * n_lines` when the token spans can't be aligned
  - `class LocalExtractor(base: str = BASE_MODEL, adapter: str | None = None, device: str = "cuda")`:
    - `.extract(image: Path) -> Extraction` (greedy decoding, `max_new_tokens=512`, `cost_usd=0`)
  - `sft.py` CLI:
    - `--data /kaggle/input/rx-reader-synth --out /kaggle/working/adapter --epochs 2 --lr 2e-4 --rank 16 --fp16`
    - 4-bit QLoRA with peft and TRL `SFTTrainer`
    - the training mix is every train page plus every train word
    - evaluates val loss each epoch and logs val-page F1 on 100 val pages at the end
    - `--push shaurya-8055/rx-reader-2b` pushes the adapter (reads `HF_TOKEN`)

- [ ] **Step 1: Write the failing tests for `drug_confidence`:**
  - hand-built token list for `{"lines":[{"drug":"Dolo 650"},{"drug":"Pan"}]}` with known logprobs → expected two values
  - misaligned tokens → zeros
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement** `drug_confidence`. **Step 4: Run** → PASS.
- [ ] **Step 5: Smoke test on Kaggle (T4):** `sft.py --max-steps 20`. Expect the loss to fall, the adapter to save, and `LocalExtractor` with that adapter to return parseable JSON on 3 val pages.
- [ ] **Step 6: Full training run.** Expect val loss to fall for both epochs and val-page F1 to beat the base model on the same 100 val pages. If it doesn't, stop and report.
- [ ] **Step 7:** In `infer_kaggle.ipynb`, run `extract.run --extractor local` on dev twice: base model (`preds/base_dev.jsonl`) and fine-tuned (`preds/ft_dev.jsonl`). Upload only the HMR-65 and MIRAGE pages to Kaggle. Run own pages locally on CPU instead.
- [ ] **Step 8: Commit** `"Local extractor with drug confidence; QLoRA training on Kaggle"`

---

### Task 12: Agent resolver and pipeline

**Files:**
- Create: `src/rxreader/resolver.py`, `src/rxreader/pipeline.py`
- Test: `tests/test_resolver.py`, `tests/test_pipeline.py`

**Interfaces:**
- Consumes: `match_line`, `MatchOutcome`, `Catalog`, `apply_rules`, `Interaction`, `Extraction`, Gemini client
- Produces:
  - `resolve(line: RxLine, outcome: MatchOutcome, catalog: Catalog, client=None, max_calls: int = 3) -> tuple[Product | None, float]`:
    - Gemini function calling with two tools: `search_catalog(query: str) -> list[{id, name, composition, strength, form}]` and `pick(product_id: str | None)`.
    - It returns the picked product and that product's fuzzy score.
    - It returns `(None, 0.0)` in three cases: `pick(None)`, an id that is not among the search results, or running out of calls.
  - `run_pipeline(ex: Extraction, catalog: Catalog, interactions, no_substitute, tau: float, resolver=resolve) -> PrescriptionResult`:
    - For each line: `match_line`, then `resolver` when `needs_agent`.
    - `confidence = min(line_conf[i] if line_conf else 1.0, score / 100)`.
    - Status is `auto` if `product` exists and `confidence ≥ tau`. Otherwise it is `review`, with a `NO_MATCH` or `LOW_CONFIDENCE` flag.
    - Then `apply_rules`.
    - For Gemini extractions (`line_conf is None`), lines are scored on match score only, and the report marks those rows as such.
  - CLI `python -m rxreader.pipeline --pred preds/ft_dev.jsonl --tau T --out preds/ft_dev_pipeline.jsonl`: each output line is the input prediction line plus `"result": PrescriptionResult-json`

- [ ] **Step 1: Write the failing tests** (a fake client whose replies are a fixed script of function calls):
  - `test_resolver_picks_from_search`
  - `test_resolver_rejects_unknown_id`
  - `test_resolver_call_budget`
  - `test_pipeline_empty_prescription`: zero lines, zero `auto`
  - `test_low_confidence_goes_to_review`
  - `test_rules_override_auto` (an `X`-schedule product with confidence 1.0 still ends up as `review`)
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5: Commit** `"Tool-calling resolver and end-to-end pipeline"`

---

### Task 13: Threshold tuning and the final test run

**Files:**
- Create: `src/rxreader/eval/tune.py`, `reports/RESULTS.md`
- Test: `tests/test_tune.py`

**Interfaces:**
- Consumes: pipeline JSONL, `load_gold`, `normalize_salts`
- Produces:
  - `choose_tau(points: list[tuple[float, bool]]) -> float`: `points` holds `(confidence, is_correct)` for every matched line. The result is the smallest τ with no incorrect line at confidence ≥ τ: the maximum incorrect confidence plus `1e-6`, or `0.0` if there are no incorrect lines.
  - CLI `python -m rxreader.eval.tune --pred preds/ft_dev_pipeline.jsonl` prints τ, the dev review rate and the number of dev lines.

- [ ] **Step 1: Write the failing tests:**
  - `test_tau_above_worst_error`
  - `test_tau_zero_when_all_correct`
  - `test_tau_with_all_wrong`: τ is above every confidence, so the review rate is 100%
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** Tune τ on dev. Write τ into `reports/RESULTS.md`, along with the commit hash of the model and code.
- [ ] **Step 6: Single test run.** Run each of the following on the test split with that τ:
  - base model
  - Gemini
  - fine-tuned model
  - fine-tuned model plus pipeline

  Then `report --split test` into `reports/RESULTS.md`. Don't change anything after seeing test numbers. If a bug forces a re-run, record it in RESULTS.md.
- [ ] **Step 7: Commit** `"Tune tau on dev; final test-split results"`

---

### Task 14: Serving and demo

**Files:**
- Create: `scripts/export_gguf.sh`, `src/rxreader/extract/llamacpp.py`, `app/app.py`, `app/requirements.txt`, `app/Dockerfile`, `app/README.md` (Space metadata)
- Test: `tests/test_llamacpp.py`, `tests/test_app.py`

**Interfaces:**
- Consumes: `parse_output`, `drug_confidence`, `run_pipeline`, `Catalog`
- Produces:
  - `export_gguf.sh ADAPTER OUT`:
    - merges the adapter
    - converts with llama.cpp's `convert_hf_to_gguf.py`, producing a Q4_K_M model plus the mmproj file
    - first checks that this llama.cpp version supports the chosen base architecture; if it doesn't, exits non-zero with a message
  - `extract_llamacpp(image: Path, url: str = "http://127.0.0.1:8080") -> Extraction`:
    - calls the OpenAI-compatible `/v1/chat/completions` with the image as a data URL and `logprobs: true`
    - confidence comes through `drug_confidence`
  - `app/app.py`:
    - Gradio: upload an image and see a table with medicine, matched product, dose, duration, status, flags and a cheaper substitute (₹)
    - shows a banner: "Demo only. Not medical advice. Every order is checked by a pharmacist."
    - keeps no uploaded images: the temp file is deleted after the request
  - Dockerfile: starts `llama-server` with the GGUF, then the Gradio app on port 7860

- [ ] **Step 1: Write the failing tests:**
  - `test_llamacpp_request_shape`: fake HTTP server; asserts there's an image data URL and `logprobs`
  - `test_app_handler_deletes_upload`: calls the handler function directly with a fake extractor and checks that the temp file is gone afterwards
- [ ] **Step 2: Run** → FAIL. **Step 3: Implement.** **Step 4: Run** → PASS.
- [ ] **Step 5:** Run `export_gguf.sh`, then run the app locally with `docker run`. Upload 3 synthetic val pages and confirm the table renders. Measure CPU latency over 20 val pages and add p50 and p95 to RESULTS.md as "CPU, 2 vCPU".
- [ ] **Step 6:** Push to the Space and upload the GGUF to `shaurya-8055/rx-reader-2b`. Open the Space URL and run one synthetic page end to end.
- [ ] **Step 7: Commit** `"GGUF export, llama.cpp extractor and Gradio demo"`

---

### Task 15: Public README and model card

**Files:**
- Create: `README.md`, `MODEL_CARD.md` (also pushed as the Hub model card)

**Contents (decided):**
- The README opens with the demo GIF and the Space link, followed by the RESULTS table copied in.
- A section on data and leakage controls: sources, licences, synthetic generation, dedupe, the dev/test protocol, and the statement that no real images are redistributed.
- Architecture diagram (Mermaid): extractor → matcher → agent → rules → auto/review.
- Limitations:
  - the test set is small (state N)
  - Bangladeshi handwriting is used for training
  - no Devanagari
  - not medical advice
- Credits and licences for each dataset (ODbL attribution) and each font (OFL).
- The model card covers: base model and licence, training data, hyperparameters, results with CIs, and intended and out-of-scope uses.

- [ ] **Step 1:** Write both files, taking every number from RESULTS.md and none from memory.
- [ ] **Step 2: Verify:** `grep` the README for each number in RESULTS.md and check that they match exactly. Run `uv run pytest -q`; everything must pass.
- [ ] **Step 3: Commit, create the public GitHub repo `shaurya-8055/rx-reader`, and push** (as shaurya-8055).
