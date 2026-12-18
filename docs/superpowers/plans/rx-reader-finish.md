# rx-reader: Finish to Published Results — Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking. Steps marked **[OWNER]** are run by Shaurya; the executor marks them "blocked on owner" in the ledger and moves to the next [CLAUDE] step whose inputs exist.

**Goal:** Take rx-reader from "code built, 143 tests pass" to a frozen test-set result in `reports/RESULTS.md` and README, then (each step only after the owner says yes) a public Space, Hub model and GitHub repo.

**Architecture:** The pipeline is built (plan `docs/superpowers/plans/prescription-reader.md`, README "How to run" steps 1–15). This plan adds the four real dataset loaders, three small code changes the real runs need (a status check for gold files, an "own pages stay local" guard with a matching report filter, and a no-agent pipeline mode for tuning the demo's τ), CPU-only torch for local runs, a Kaggle GGUF export notebook and a pre-publish check. The rest is runbook: exact commands plus a check for each owner step.

**Tech Stack:** Python 3.12 via uv, pytest, existing `rxreader` package, Kaggle CLI (`uvx kaggle`), Hugging Face CLI (`uvx --from huggingface_hub hf`), Kaggle T4 notebooks, llama.cpp, Gradio Space (Docker).

**Spec:** `docs/superpowers/specs/prescription-reader-design.md`

## Decisions to confirm (defaults apply until the owner says otherwise)

- **D1. Own pages and Gemini.** The spec allows consented own pages to go to Gemini; the owner now says own prescriptions never leave the machine. **Default: the strict reading.** No own-page image is ever sent to Gemini (Task 3 guard) or Kaggle. The headline comparison table is therefore computed on public pages only (HMR-65 + MIRAGE), where every model has predictions; a second table reports the local models on all pages including own. The agent (pipeline step) sends only the text of a medicine line (drug, strength, dose; no image, no patient details) to Gemini, and that is allowed under this default.
- **D2. Demo catalog.** `data/catalog.csv` is never published, so the Space ships the 15-row invented fixture catalog (ruling R15). **Default: keep it**, and the Space README says the demo catalog is a small invented one. Alternative: the owner approves a public subset.
- **D3. GitHub history.** The first scaffold commit (7268d31) has the owner's personal gmail in `pyproject.toml` (fixed in 903efe9, still in history). **Default: publish a single squashed commit** on an orphan branch (Task 25), so the history goes public without it.

## Global Constraints

- Commits: `git -c user.name="SHAURYA SHAKYA" -c user.email="148558467+shaurya-8055@users.noreply.github.com" commit ...`, plain-English messages, no Co-Authored-By or AI footer. Work on branch `build`; never commit to `main`.
- Never push, publish, upload or create a remote without asking the owner first. That covers Kaggle datasets, HF repos (also private ones), the Space and GitHub. Every such step is [OWNER] or gated on an explicit "yes".
- Real prescription images and any labels made from them (`data/raw/`, `data/gold/`, `preds/`, `data/splits.json`) are never committed or published. `data/catalog.csv` is never committed.
- No result numbers in any file until the test run has produced them. Dev numbers live only in `reports/dev.md`.
- Never print or log `GEMINI_API_KEY`, `HF_TOKEN` or Kaggle credentials.
- Gold labels are written by hand from the image. Only medicine names that the source dataset itself supplies (HMR-65 annotations) may be pre-filled; no model pre-fill (spec, Data).
- Medical facts (interaction pairs, no-substitute salts) are added only from a cited source the owner approved (Task 9).
- Split dev 30% / test 70% by page, seed 13, deduplicated by perceptual hash (built). Splits are generated once, after every page source is in place, and never regenerated after labelling starts.
- τ is tuned on dev only. The test split is run exactly once per final model, after τ is frozen in a commit.
- Every headline number states N and its 95% CI (1,000 page-level bootstrap resamples, seed 0, built into `eval.report`). If the fine-tuned model does not beat the baselines, the README says so.
- Synthetic build: `--pages 4000 --val-pages 300 --seed 7`. Measure 50 pages first; stop if the full set would leave under 3 GB free.
- Base model `Qwen/Qwen3-VL-2B-Instruct`; adapter repo `shaurya-8055/rx-reader-2b`; GitHub repo `shaurya-8055/rx-reader`.

## Review Focus

1. **An own-page image reaches Gemini or Kaggle.** Expected: never. Pinned by Task 3's `test_gemini_run_skips_own_pages` and Task 15's staging check.
2. **A model missing pages gets scored as if it read them as empty.** Gemini skips own pages, and the report counts a missing page as zero lines. Expected: the headline table excludes own pages for every model. Pinned by Task 3's `test_report_excludes_source`.
3. **Stray files in a download folder.** `hf download` leaves `.cache/`, `.gitattributes` and upper-case `.JPG` files in `data/raw/mirage`. Expected: images only, at top level, either case. Pinned by Task 1's `test_load_mirage_reads_images_only`.
4. **Gold files that look done but are not:** `"labelled": true` with a blank generic, broken JSON, or a gold file for a page that is not in the splits. Expected: listed as invalid or orphan, with exit code 1. Pinned by Task 2's tests.
5. **A forbidden file or secret is about to go public:** a tracked image, gold or prediction file, an API key, or a personal email in history. Expected: the pre-publish check fails and names it. Pinned by Task 7's tests.

---

## Phase 0 — [CLAUDE], no owner inputs needed (start now)

### Task 1: MIRAGE loader

The 100 MIRAGE images are in `data/raw/mirage/` (97 `.jpg`, 3 `.JPG`). The Hugging Face repo `tavishm/100-handwritten-medical-records` has 101 files: the images plus `.gitattributes`. **There is no labels file**, so `known_drugs` is empty and every MIRAGE gold line is written by hand. `hf download` also leaves a `.cache/` folder.

**Files:**
- Modify: `src/rxreader/data/sources.py` (`load_mirage`)
- Test: `tests/test_sources.py`

**Interfaces:**
- Produces: `load_mirage(root: Path) -> list[Page]`, with `page_id = "mirage_" + stem`, `source = "mirage"` and `known_drugs = []`, sorted by file name.

- [ ] **Step 1: Write the failing test.** In `tmp_path/"mirage"`, write two tiny JPEGs (`a1.jpg`, `B2.JPG`) with PIL, plus `.gitattributes` and `.cache/huggingface/x.jpg`.

```python
def test_load_mirage_reads_images_only(tmp_path):
    ...  # layout above
    pages = load_mirage(tmp_path / "mirage")
    assert [p.page_id for p in pages] == ["mirage_B2", "mirage_a1"]
    assert all(p.source == "mirage" and p.known_drugs == [] for p in pages)
```
- [ ] **Step 2:** `uv run pytest tests/test_sources.py::test_load_mirage_reads_images_only -v` → FAIL (NotImplementedError).
- [ ] **Step 3:** Implement it. Use top-level files only, and the existing `IMAGE_EXTS` with `suffix.lower()`, like `load_own`.
- [ ] **Step 4:** Run the test → PASS. Then run against the real folder: `uv run python -c "from pathlib import Path; from rxreader.data.sources import load_mirage; print(len(load_mirage(Path('data/raw/mirage'))))"` → `100`.
- [ ] **Step 5:** Commit: `Load the MIRAGE pages`.

### Task 2: Gold status check and labelling workflow

**Files:**
- Modify: `src/rxreader/data/gold.py`, `docs/labelling.md`
- Test: `tests/test_gold.py` (create it; the gold tests currently sit in `tests/test_sources.py`, so the implementer moves them only if that is cleaner, otherwise adds new ones here)

**Interfaces:**
- Consumes: `load_gold(page_id, root) -> GoldPage` (raises `ValueError` when the file is not labelled or a generic is blank), `load_split`.
- Produces: `gold_status(page_ids: list[str], root: Path) -> dict[str, list[str]]`, with the keys `"done"`, `"unlabelled"`, `"invalid"`, `"missing"` and `"orphan"`. Values are page ids, each sorted. CLI: `python -m rxreader.data.gold --status`.

- [ ] **Step 1: Write the failing tests.** Lay out gold files in `tmp_path`:
  - `p1`: labelled, valid.
  - `p2`: `"labelled": false`.
  - `p3`: labelled, but one line has `generic: ""`.
  - `p4`: not valid JSON.
  - `p5`: no file.
  - `x9.json`: a file whose id is not in the list.

```python
def test_gold_status_buckets(tmp_path):
    s = gold_status(["p1", "p2", "p3", "p4", "p5"], tmp_path)
    assert s == {"done": ["p1"], "unlabelled": ["p2"], "invalid": ["p3", "p4"],
                 "missing": ["p5"], "orphan": ["x9"]}

def test_status_cli_exit_code(tmp_path, ...):  # exit 1 unless every split page is done and there are no orphans
```
- [ ] **Step 2:** Run → FAIL (ImportError).
- [ ] **Step 3:** Implement `gold_status`. "unlabelled" means the file exists with `labelled` not `true`. "invalid" means anything else that makes `load_gold` raise, including JSON and pydantic errors. Add `--status` to `main()`. It prints one line per non-done page (`<bucket>  data/gold/<id>.json  <image path>`, with the image path from `load_split`), then the counts, and exits 1 unless every page is done and there are no orphans.
- [ ] **Step 4:** Add a "Workflow" section to `docs/labelling.md`:
  1. Run `uv run python -m rxreader.data.gold --status` to get the next page.
  2. Open the image with `xdg-open <image>` and the JSON in an editor.
  3. Find the generic spelling with `grep -i "<brand>" data/catalog.csv`. This is a lookup, not a pre-fill.
  4. Fill in the lines and set `"labelled": true`.
  5. Re-run `--status` until it exits 0.
  Also note that HMR-65 templates come with the dataset's own medicine names already filled in, and every other field is blank.
- [ ] **Step 5:** Run the tests → PASS. Commit: `Report which gold files are still unlabelled or invalid`.

### Task 3: Own pages never go to Gemini; report can exclude a source

**Files:**
- Modify: `src/rxreader/extract/run.py`, `src/rxreader/eval/report.py`, README "How to run" steps 8 and 13
- Test: `tests/test_extract_run.py`, `tests/test_report.py`

**Interfaces:**
- Produces:
  - `pages_for(extractor: str, pages: list[Page]) -> list[Page]` in `run.py`. For `"gemini"` it drops pages with `source == "own"`; other extractors get the list unchanged. `main()` prints `skipped N own pages (never sent to Gemini)` when N > 0.
  - `build_report(split, preds, splits, gold, exclude_sources: frozenset[str] = frozenset()) -> str`. The page source comes from `load_gold(pid).source`.
  - CLI `--exclude-source SOURCE`, repeatable. The footer states the excluded sources, and N counts only the pages that remain.

- [ ] **Step 1: Write the failing tests.**

```python
def test_gemini_run_skips_own_pages():
    pages = [Page("own_1", "own", Path("a.jpg"), []), Page("mirage_x", "mirage", Path("b.jpg"), [])]
    assert [p.page_id for p in pages_for("gemini", pages)] == ["mirage_x"]
    assert pages_for("local", pages) == pages

def test_report_excludes_source(tmp_path):
    # gold for own_1 and mirage_x; pred file has only mirage_x
    text = build_report("dev", [pred], splits, gold, exclude_sources=frozenset({"own"}))
    assert "N = 1 pages" in text and "excluding sources: own" in text
```
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. `main()` calls `pages_for(args.extractor, load_split(...))`.
- [ ] **Step 4:** Update README steps 8 and 13. Gemini never sees own pages, and the headline dev and test reports use `--exclude-source own`. Add one line to step 9: own pages run locally with the local extractor only.
- [ ] **Step 5:** Run the tests → PASS. Commit: `Keep own pages away from Gemini and report on public pages`.

### Task 4: No-agent pipeline mode (for the demo's τ)

The demo has no agent: lines the matcher cannot settle go to review. To tune `RX_TAU` on dev the same way, the pipeline needs that mode.

**Files:**
- Modify: `src/rxreader/pipeline.py`, `app/app.py`
- Test: `tests/test_pipeline.py`

**Interfaces:**
- Produces: `NO_AGENT` in `pipeline.py`, a resolver that always returns `(None, 0.0)`. `app.py` imports it in place of its lambda. CLI flag `--no-agent` (with `--tau` only) passes `resolver=NO_AGENT` to `run_pipeline`.

- [ ] **Step 1:** Failing test `test_no_agent_flag_sends_unsettled_lines_to_review`. Use a pred file whose line needs the agent, and monkeypatch the Gemini resolver to raise if called. Expect `main([... "--no-agent"])` to write status `review` and exit 0.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement. Keep `tests/test_app.py` green.
- [ ] **Step 4:** Run `uv run pytest tests/test_pipeline.py tests/test_app.py -q` → PASS. Commit: `Add a no-agent pipeline mode matching the demo`.

### Task 5: CPU-only torch for local runs

There is about 6 GB of free disk, and the CUDA torch wheel alone is several GB. Own pages run locally on CPU.

**Files:**
- Modify: `pyproject.toml`, `uv.lock`

- [ ] **Step 1:** Add an explicit uv index, `pytorch-cpu` = `https://download.pytorch.org/whl/cpu` with `explicit = true`, and point `[tool.uv.sources]` for `torch` (and `torchvision`, if the Qwen3-VL processor needs it) at it. pip on Kaggle ignores `tool.uv`, so the notebooks are unaffected.
- [ ] **Step 2:** `uv sync --extra train`, then `uv run python -c "import torch; assert torch.version.cuda is None; print(torch.__version__)"` → prints a `+cpu` version.
- [ ] **Step 3:** `uv run python -c "from transformers import AutoProcessor; AutoProcessor.from_pretrained('Qwen/Qwen3-VL-2B-Instruct')"` succeeds. This downloads the processor files only, not the weights. If it asks for torchvision, add it to the same index and repeat Step 2.
- [ ] **Step 4:** Record `du -sh .venv` in the ledger. Run `uv run pytest -q` → all pass. Commit: `Use CPU-only torch for local runs`.

### Task 6: Kaggle notebook for the GGUF export

The merge to fp16 and the GGUF conversion need about 10 GB of disk, which this machine doesn't have, so the export runs on Kaggle.

**Files:**
- Create: `notebooks/export_kaggle.ipynb`

- [ ] **Step 1:** Write the notebook's cells in this order:
  1. A markdown cell: attach `rx-reader-src` and `rx-reader-adapter`; CPU is enough, a T4 is faster.
  2. `!ls /kaggle/input`, to check the mount paths.
  3. `!pip install -q "/kaggle/input/rx-reader-src[train]"`.
  4. `!git clone --depth 1 https://github.com/ggml-org/llama.cpp /kaggle/working/llama.cpp && pip install -q -r /kaggle/working/llama.cpp/requirements/requirements-convert_hf_to_gguf.txt`.
  5. `!cmake -S /kaggle/working/llama.cpp -B /kaggle/working/llama.cpp/build -DGGML_CUDA=OFF && cmake --build /kaggle/working/llama.cpp/build --target llama-quantize -j`.
  6. `!LLAMA_CPP_DIR=/kaggle/working/llama.cpp bash /kaggle/input/rx-reader-src/scripts/export_gguf.sh /kaggle/input/rx-reader-adapter /kaggle/working/gguf`.
  7. `!ls -la /kaggle/working/gguf && rm -rf /kaggle/working/gguf/merged`, so the output holds only the GGUF files.
  
  Check that `export_gguf.sh` finds `llama-quantize` under `build/bin`. If it looks in another place, make the script look in both, in this same task.
- [ ] **Step 2:** `uv run python -c "import json; json.load(open('notebooks/export_kaggle.ipynb'))"` → no error. Commit: `Add a Kaggle notebook for the GGUF export`.

### Task 7: Pre-publish check

**Files:**
- Create: `scripts/prepublish_check.sh`
- Test: `tests/test_prepublish.py`

**Interfaces:**
- Produces: `scripts/prepublish_check.sh [REV]` (default `HEAD`). It exits 1 and names each problem found in the tree at REV and in every commit reachable from it:
  1. A tracked path under `data/raw/`, `data/gold/`, `data/synth/`, `preds/` or `models/`, or the files `data/catalog.csv` or `data/splits.json`.
  2. A tracked image file (`.jpg`, `.jpeg`, `.png`, `.webp`, any case).
  3. Text matching `AIza[0-9A-Za-z_-]{35}` or `hf_[A-Za-z0-9]{30,}`.
  4. An email address, in any file or commit metadata, that is not under `users.noreply.github.com`, except the font-licence contacts in `assets/`.
  
  With no problems it prints `prepublish: ok` and exits 0.

- [ ] **Step 1:** Write the failing tests. Each builds a throwaway git repo in `tmp_path` (with `git -c user.email=x@users.noreply.github.com`):
  - a clean repo → exit 0;
  - a repo with `data/gold/a.json` committed and then deleted → exit 1, output names it (it is still in history);
  - a repo with `hf_` followed by 34 letters in a file → exit 1;
  - a repo with an invented gmail.com address in a file → exit 1.
- [ ] **Step 2:** Run → FAIL.
- [ ] **Step 3:** Implement it in bash with `git log --all --name-only`, `git grep` over `git rev-list REV` and `git log --format='%ae %ce'`. Never print a full matched secret: print the file and commit only.
- [ ] **Step 4:** Run the tests → PASS. Run `bash scripts/prepublish_check.sh` on this repo and record the result in the ledger. It is expected to FAIL on the gmail in history (D3); that is the point.
- [ ] **Step 5:** Commit: `Add a pre-publish check for private files, secrets and emails`.

### Task 8: Gemini prices

**Files:**
- Modify: `src/rxreader/extract/gemini.py`, `src/rxreader/extract/run.py`, `src/rxreader/resolver.py`, README (the model line)
- Test: `tests/test_extract_run.py` or a new `tests/test_gemini.py`

**Interfaces:**
- Produces: `DEFAULT_MODEL` in `gemini.py`, used by `extract_gemini`, `run.main` and the resolver in place of the three `"gemini-2.5-flash"` literals. `PRICES[DEFAULT_MODEL] = (usd_per_1M_input, usd_per_1M_output)`. Cost is computed as `/ 1e6` (built), and thinking tokens bill as output (built).

- [ ] **Step 1:** Fetch `https://ai.google.dev/gemini-api/docs/pricing`. Choose the current stable (GA, not preview) Flash model. Keep `gemini-2.5-flash` if it is still offered and has no announced shutdown before 2027-03-01; otherwise use its stable successor. Use the paid-tier text/image input price and the output price, for prompts ≤ 200k tokens.
- [ ] **Step 2:** Failing test: `assert DEFAULT_MODEL in PRICES and all(p > 0 for p in PRICES[DEFAULT_MODEL])` → FAIL.
- [ ] **Step 3:** Fill in the entry with a comment of the form `# source: https://ai.google.dev/gemini-api/docs/pricing, read <date>, paid tier, <=200k prompt`. If the model changed, update the README line naming the default model.
- [ ] **Step 4:** Run `uv run pytest -q` → all pass. Commit: `Set the Gemini price from Google's pricing page`.

### Task 9: Rules proposal for owner review

**Files:**
- Create: `docs/rules-review.md` (committed after the owner reviews it; it contains only cited public facts)

- [ ] **Step 1:** Draft a two-section table.
  - `interactions`: `salt_a | salt_b | severity (high/moderate) | source_url | quoted sentence from that source`.
  - `no_substitute`: `salt | source_url | quoted sentence`.
  
  Only use sources that are public and fetchable, such as the National Formulary of India, CDSCO, US FDA labels or Drugs@FDA, the FDA narrow-therapeutic-index guidance, or EMA SmPCs. Fetch every URL and paste the exact sentence that supports the row. A row without a fetched quote is not proposed. Aim for about 10 interaction pairs and 5–8 no-substitute salts that commonly appear in Indian outpatient prescriptions. A short list that is right beats a long one.
- [ ] **Step 2:** Write salt names in plain generic form (lower case, no strengths). Task 13 reconciles their spelling with the catalog once it exists.
- [ ] **Step 3: [OWNER]** Review `docs/rules-review.md` and mark each row `approve` or `drop`. Check: every row has a decision.
- [ ] **Step 4:** After Task 13: append only the approved rows to `data/rules/interactions.csv` and `data/rules/no_substitute.csv`, spelled as in the catalog composition. Run `uv run python -c "from pathlib import Path; from rxreader.rules import load_interactions, load_no_substitute; print(len(load_interactions(Path('data/rules/interactions.csv'))), len(load_no_substitute(Path('data/rules/no_substitute.csv'))))"`. It should print the approved counts; the loaders reject any cell that does not normalise to exactly one salt. Commit: `Add owner-approved interaction and no-substitute rules with sources`.

---

## Phase A — [OWNER] inputs (start now, in parallel with Phase 0)

### Task 10 [OWNER]: Catalog export

- [ ] Run from the repo root (the `\copy` path is relative): `psql "$DATABASE_URL" -f scripts/export_catalog.sql`.
- [ ] **Check:**
```bash
uv run python -c "
import csv; from pathlib import Path; from rxreader.catalog import load_catalog
h = next(csv.reader(open('data/catalog.csv')))
assert h == ['id','name','composition','brand','dosageForm','strength','sellingPrice','drugSchedule','prescriptionRequired','stock'], h
assert not {'purchasePrice','gstPct'} & set(h)
print(len(load_catalog(Path('data/catalog.csv'))), 'products')"
```
  It should print a product count with no assertion error. If the `\copy` fails on a column name, the Prisma schema uses other names: send Claude the error and fix `scripts/export_catalog.sql`, never the check.

### Task 11 [OWNER]: Downloads

- [ ] **HMR-65:** request access at https://huggingface.co/datasets/Zaynoid/hmr-65-handwritten-prescriptions, then run:
```bash
! uvx --from huggingface_hub hf auth login     # read-only token
uvx --from huggingface_hub hf download Zaynoid/hmr-65-handwritten-prescriptions --repo-type dataset --local-dir data/raw/hmr65
```
  Check: `find data/raw/hmr65 -not -path '*/.cache/*' -type f | wc -l` is greater than 65. Read the dataset card's licence and tell Claude what it says.
- [ ] **BD crops (Kaggle):** put the API token in `~/.kaggle/kaggle.json` (Kaggle → Settings → API), then run:
```bash
uvx kaggle datasets download danialafridiisb/doctor-handwritten-prescription-bd-dataset -p data/raw/bd --unzip
```
  Check: `find data/raw/bd -iname '*.png' -o -iname '*.jpg' | wc -l` is about 4,680, and `find data/raw/bd -name '*.csv'` lists the label files.
- [ ] **RxHandBD:** it isn't on Kaggle as far as we know. The original is on Zenodo and needs no login:
```bash
mkdir -p data/raw/rxhandbd && curl -L -o data/raw/rxhandbd/RxHandBD.zip "https://zenodo.org/records/18478741/files/RxHandBD.zip?download=1" && unzip -q data/raw/rxhandbd/RxHandBD.zip -d data/raw/rxhandbd
```
  Check: the image count is about 5,578.
- [ ] **Own pages:** copy only consented photos into `data/raw/own/` and give them neutral names (`001.jpg`, `002.jpg`, …), because the file name becomes the page id. This set must be final before Task 14. Check: `ls data/raw/own | wc -l`.
- [ ] **Kaggle CLI check:** `uvx kaggle datasets list --mine` runs without an auth error.

---

## Phase B — [CLAUDE], as each owner input lands

### Task 12: BD, RxHandBD and HMR-65 loaders

Do one sub-task per dataset as soon as its folder exists. Each sub-task is its own test-and-commit cycle.

**Files:**
- Modify: `src/rxreader/data/sources.py`
- Test: `tests/test_sources.py`

**Interfaces:**
- Produces:
  - `load_bd_crops(root) -> list[Crop]`: `text` is the medicine (brand) name and `generic` is the dataset's generic name. The dataset's training and validation parts become `split="train"` and its testing part becomes `split="test"`.
  - `load_rxhandbd(root) -> list[Crop]`: `text` is the word label, `generic` is `None` unless the dataset gives one, and the dataset's own split is kept as train/test.
  - `load_hmr65(root) -> list[Page]`: `page_id = "hmr65_" + stem` and `known_drugs` is the medicine names from its annotation file, in page order.
  
  Every loader ignores `.cache/`, `.gitattributes` and anything that isn't an image or label file. Image paths are absolute, or relative to the cwd as the other loaders do.

For each dataset:
- [ ] **Step 1: Inspect.** Run `find data/raw/<ds> -maxdepth 3 -not -path '*/.cache/*' | head -40`, and `head -3` on every label file. Write the observed layout (folder names, label file names, column names, split folders) into the ledger. The BD layout expected from the original Mendeley release is `Training|Validation|Testing/<part>_words/*.png` plus `<part>_labels.csv` with the columns `IMAGE, MEDICINE_NAME, GENERIC_NAME`. Trust what is on disk over this note.
- [ ] **Step 2: Failing test.** In `tmp_path`, build a copy of that layout with 2–3 tiny PIL images and a label file using the same column names and folder names. Never copy real images into `tests/`. Assert the ids or texts, the generics, the split values and that stray files are ignored, e.g. `test_load_bd_crops_reads_layout`, `test_load_rxhandbd_keeps_its_split` and `test_load_hmr65_known_drugs`.
- [ ] **Step 3:** Run → FAIL. Implement. Run → PASS.
- [ ] **Step 4: Real-data check.** Load the real folder and print counts per split: BD ≈ 4,680 crops, RxHandBD ≈ 5,578 crops, HMR-65 = 65 pages. If a count is off by more than 2%, stop and find out why before committing.
- [ ] **Step 5:** Commit, one per dataset: `Load the BD word crops`, `Load the RxHandBD word crops`, `Load the HMR-65 pages`.

### Task 13: Catalog sanity on real data (after Task 10)

- [ ] Run `uv run python -c` with `load_catalog` and `normalize_salts`. Print:
  - 15 random `composition` values with their normalised salt sets;
  - the count of products with an empty composition;
  - the count with no strength;
  - the 10 most common dosage forms.
  Write the findings into the ledger.
- [ ] If the composition format splits wrongly, fix `normalize_salts` test-first with a case copied from the real format. Example: a separator other than `+` or `,`, or strengths written in a form the regex misses. Commit: `Handle <format> in catalog compositions`.
- [ ] Reconcile the salt spellings in `docs/rules-review.md` with the catalog: each proposed salt must equal a salt that `normalize_salts` yields from some catalog composition. List any that match nothing. Then do Task 9, Step 4.

### Task 14: Splits and gold templates (after HMR-65, MIRAGE and own pages are all in place)

- [ ] `uv run python -m rxreader.data.sources`. Check the printed counts. MIRAGE should drop by about the HMR-65 overlap: HMR-65 was filtered from the same 100 records, and dedupe keeps the HMR-65 copy because it carries annotations. Expect about 100 unique public pages plus own pages, about 30% of them in dev.
- [ ] Record `sha256sum data/splits.json` in the ledger. From here on, `data/splits.json` is never regenerated. If a source changes, stop and ask the owner.
- [ ] `uv run python -m rxreader.data.gold`, then `uv run python -m rxreader.data.gold --status`. Every page should be listed as unlabelled, and the exit code is 1.

### Task 15: Synthetic set and Kaggle staging (after Tasks 10 and 12 BD/RxHandBD)

- [ ] **Measure:**
```bash
S=/tmp/claude-1000/s/848885796489/scratchpad/synth50
uv run python -m rxreader.synth.build --pages 50 --val-pages 0 --seed 7 --out $S
du -sb $S/train/words; du -sb --exclude=words $S/train; df -B1 --output=avail . | tail -1
```
  Estimate the full set as `words + pages50 / 50 × 4300`. If `avail − estimate < 3 GB`, **stop**, write the numbers in the ledger and mark the task blocked on owner. Otherwise delete `$S`.
- [ ] **Build:** `uv run python -m rxreader.synth.build --pages 4000 --val-pages 300 --seed 7`. Check: `ls data/synth/train/*.jsonl data/synth/val/*.jsonl`, `wc -l` on them, and `df -h .`.
- [ ] **Stage** the three Kaggle datasets, each with a `dataset-metadata.json` of the form `{"title": ..., "id": "<kaggle-user>/<slug>", "licenses": [{"name": "other"}]}`:
  - `rx-reader-synth`: write the metadata file into `data/synth/` itself, so nothing is copied.
  - `rx-reader-src`: `mkdir -p stage/rx-reader-src && git archive HEAD | tar -x -C stage/rx-reader-src`, an extracted tree so `pip install /kaggle/input/rx-reader-src[train]` works.
  - `rx-reader-dev`: `stage/rx-reader-dev/raw/{hmr65,mirage}` copied without `.cache/`, plus `stage/rx-reader-dev/splits.json` with every `own_` id removed.
  
  Add `stage/` to `.gitignore` and commit that one line: `Ignore the Kaggle staging folder`.
- [ ] **Check:** `find stage data/synth -path '*own*'` prints nothing; `grep -c own_ stage/rx-reader-dev/splits.json` prints `0`.

---

## Phase C — labelling and training (owner-heavy)

### Task 16 [OWNER]: Label the gold pages

- [ ] Follow the workflow in `docs/labelling.md` (Task 2) until `uv run python -m rxreader.data.gold --status` exits 0 (all pages done, no orphans). Expect about 100 public pages plus your own.

### Task 17 [OWNER]: Kaggle uploads, all private

- [ ] Run:
```bash
uvx kaggle datasets create -p data/synth --dir-mode zip
uvx kaggle datasets create -p stage/rx-reader-src --dir-mode zip
uvx kaggle datasets create -p stage/rx-reader-dev --dir-mode zip
```
  `create` makes a dataset private unless `--public` is passed; don't pass it.
- [ ] **Check:** `uvx kaggle datasets list --mine` shows all three, and each page on kaggle.com shows "Private". Once `rx-reader-synth` is confirmed uploaded, `rm -rf data/synth` frees its disk space; the set can be rebuilt from seed 7.

### Task 18 [OWNER]: Train on a Kaggle T4

- [ ] Open `notebooks/train_kaggle.ipynb` with `rx-reader-src` and `rx-reader-synth` attached, a T4 GPU, and the `HF_TOKEN` secret added. If `!ls /kaggle/input` shows other paths, fix them in the cells.
- [ ] Run the smoke cell (`--max-steps 20`). Check: it finishes, and the loss is printed and finite.
- [ ] Run the full training cell. Check: the printed validation F1 of the FINE-TUNED model is higher than BASE. If it isn't, stop and send Claude the log before going further.
- [ ] Push the adapter: run the push cell, which creates the repo **private**. That is an upload, so it happens only with your explicit "yes". Then save `/kaggle/working/adapter` as the private Kaggle dataset `rx-reader-adapter` ("Save version" → output → "New dataset").
- [ ] **Check:** `uvx --from huggingface_hub hf download shaurya-8055/rx-reader-2b --local-dir models/adapter` downloads `adapter_config.json` and `adapter_model.safetensors`.

### Task 19 [OWNER]: Dev inference on Kaggle

- [ ] Open `notebooks/infer_kaggle.ipynb` with `rx-reader-src`, `rx-reader-dev` and `rx-reader-adapter` attached. Run **only the dev cells**. Download `base_dev.jsonl` and `ft_dev.jsonl` from the output into `preds/`.
- [ ] **Check:** `wc -l preds/base_dev.jsonl preds/ft_dev.jsonl` equals the number of public dev pages, and `grep -c '"error"'` is 0 on both.

### Task 20 [CLAUDE]: Own dev pages on CPU (after Tasks 5, 18 and 19)

- [ ] `df -h .` must show at least 8 GB free: the base weights are about 4.5 GB in the HF cache. If it doesn't, mark the task blocked on owner with the number.
- [ ] Run:
```bash
uv run python -m rxreader.extract.run --extractor local --device cpu --split dev --out preds/base_dev.jsonl
uv run python -m rxreader.extract.run --extractor local --device cpu --split dev --adapter models/adapter --out preds/ft_dev.jsonl
```
  Resume skips the pages already present, so only own pages run.
- [ ] **Check:** each file now has one record per dev page. Record in the ledger that own pages ran on CPU in fp32 and public pages on a T4 in fp16; the README Limitations gets this line in Task 23.

### Task 21 [OWNER]: Gemini dev baseline and dev pipeline (needs `GEMINI_API_KEY`)

- [ ] Run:
```bash
export GEMINI_API_KEY=...        # never echo it
uv run python -m rxreader.extract.run --extractor gemini --split dev --out preds/gemini_dev.jsonl
uv run python -m rxreader.pipeline --pred preds/ft_dev.jsonl --tau 0.5 --out preds/pipeline_dev.jsonl
```
- [ ] **Check:**
  - The Gemini run prints `skipped N own pages`, and `wc -l preds/gemini_dev.jsonl` equals the number of public dev pages.
  - The pipeline exits 0; if it prints agent errors, fix the cause and re-run.
  - `grep -c '"error"' preds/gemini_dev.jsonl` is 0.

### Task 22 [CLAUDE]: Tune τ, dev report, freeze (after Tasks 16, 20 and 21)

- [ ] `uv run python -m rxreader.eval.tune --pred preds/pipeline_dev.jsonl` → τ. If it warns that τ is 0.0, stop and ask the owner.
- [ ] `uv run python -m rxreader.pipeline --retau TAU --pred preds/pipeline_dev.jsonl --out preds/pipeline_dev_tau.jsonl`
- [ ] Write two reports into `reports/dev.md`:
  - **Headline:** `uv run python -m rxreader.eval.report --split dev --exclude-source own --pred preds/gemini_dev.jsonl --pred preds/base_dev.jsonl --pred preds/ft_dev.jsonl --pred preds/pipeline_dev_tau.jsonl --out reports/dev_public.md`
  - **All pages (local models only):** the same command without `--exclude-source` and without Gemini, `--out reports/dev_all.md`.
  - Concatenate the two under headings into `reports/dev.md` and delete the parts.
- [ ] **Freeze:** commit `reports/dev.md` with a first line of `tau = <TAU>, frozen <date>, splits sha256 <hash>`, message `Freeze tau at <TAU> on dev`. Before this commit exists, no command with `--split test` runs.

---

## Phase D — the one test run

### Task 23: Test set, exactly once per final model

The final models are Gemini, base, fine-tuned (raw) and fine-tuned + pipeline at the frozen τ.

- [ ] **[OWNER]** On Kaggle, run the infer notebook's **test cells** and download `base_test.jsonl` and `ft_test.jsonl` into `preds/`.
- [ ] **[CLAUDE]** Own test pages on CPU: the Task 20 commands with `--split test` into `preds/base_test.jsonl` and `preds/ft_test.jsonl`.
- [ ] **[OWNER]** Run:
```bash
uv run python -m rxreader.extract.run --extractor gemini --split test --out preds/gemini_test.jsonl
uv run python -m rxreader.pipeline --pred preds/ft_test.jsonl --tau TAU --out preds/pipeline_test.jsonl
```
  Check: there are no error records. If a run dies midway, re-run the same command: resume finishes the missing pages without redoing any, so this still counts as one run.
- [ ] **[CLAUDE]** Write `reports/RESULTS.md` the same way as `dev.md`:
  - a headline table on public pages (`--exclude-source own`, all four files);
  - a table on all pages (base, ft, pipeline);
  - a header with τ, the date and the splits hash.
- [ ] **[CLAUDE]** Update README "Results" and `MODEL_CARD.md` "Results":
  - Copy the headline table and give N and the 95% CI for every number.
  - Describe the comparison plainly. Say "higher" only when the CIs don't overlap; otherwise say "no clear difference (overlapping 95% CIs)". If the fine-tuned model is not better than base or Gemini, say that in the first sentence of the section.
  - Add to Limitations that own pages ran on CPU in fp32.
- [ ] Commit: `Test-set results`.

---

## Phase E — publish (every step only after the owner's explicit "yes")

### Task 24: GGUF, demo τ and latency

- [ ] **[OWNER]** Run `notebooks/export_kaggle.ipynb`, download `rx-reader-2b-q4_k_m.gguf` and the mmproj file into `models/gguf/` (names as the script prints them). **Upload, needs a "yes":** `uvx --from huggingface_hub hf upload shaurya-8055/rx-reader-2b models/gguf/ .`
- [ ] **[CLAUDE]** Tune τ for the demo on dev:
  1. Start a llama.cpp server with the downloaded GGUF and mmproj on port 8080, using a prebuilt `llama-server` release binary in `models/` (gitignored).
  2. Run `extract.run --extractor llamacpp --split dev --out preds/llamacpp_dev.jsonl`.
  3. Run `pipeline --no-agent --tau 0.5 ... --out preds/llamacpp_pipeline_dev.jsonl`.
  4. Run `eval.tune` on that file.
  
  This gives `RX_TAU`. Put it in the Space README's configuration as a value, labelled "tuned on dev, llama.cpp Q4_K_M".
- [ ] **[CLAUDE]** Run `bash scripts/prepublish_check.sh` and record the output. Check that `app/README.md` and the README describe the fixture catalog (D2) and the licences: RxHandBD's licence differs between Mendeley (CC BY 4.0) and Zenodo (MIT), so name the copy used; give the BD licence (ODbL); give the HMR-65 and MIRAGE licences as found in Task 11. Write "licence not stated" wherever none was found. Commit: `Licence and demo notes for publication`.

### Task 25 [OWNER]: Space, Hub model, GitHub (one "yes" per line)

- [ ] **Space:**
```bash
uvx --from huggingface_hub hf repos create shaurya-8055/rx-reader-demo --repo-type space --space-sdk docker
```
  Stage the Space as `app/README.md` describes, set the Space variable `RX_TAU=<value from Task 24>`, and push `space/`.
  Check: the Space shows "Running", and one upload of a **synthetic** val page returns lines.
- [ ] **[CLAUDE] after the Space is live:** measure latency with 20 synthetic val pages (never real ones) through `gradio_client` (`uvx --with gradio_client python ...`). Report p50 and p95 in `reports/RESULTS.md` under "Demo latency (Space CPU)", with GPU latency from the Kaggle run alongside. Commit: `Demo latency on the Space`.
- [ ] **Hub model:** upload `MODEL_CARD.md` as the repo's `README.md`, then make `shaurya-8055/rx-reader-2b` public (repo settings).
  Check: the model page renders the card, and the files list shows the adapter and the GGUF.
- [ ] **GitHub (D3 default, squashed):**
```bash
bash scripts/prepublish_check.sh build     # expected: fails only on the old gmail in history
git checkout --orphan public build && git -c user.name="SHAURYA SHAKYA" -c user.email="148558467+shaurya-8055@users.noreply.github.com" commit -m "rx-reader: handwritten prescription reader"
bash scripts/prepublish_check.sh public    # must print "prepublish: ok"
gh repo create shaurya-8055/rx-reader --public --source . --remote origin
git push origin public:main
git checkout build
```
  Check: `gh repo view shaurya-8055/rx-reader --web` shows README with results, and no `data/raw`, `data/gold` or `preds` folders.
- [ ] Fill in README "Demo" (Space link, GIF recorded from the Space with a synthetic page) on `build`, re-run the check, and update `public` the same way. Asks first.

---

## Order at a glance

| When | [CLAUDE] | [OWNER] |
|---|---|---|
| Now | Tasks 1–8, 9 (draft) | Tasks 10, 11, 9 (review) |
| As inputs land | 12 (per dataset), 13, 9 step 4, 14, 15 | — |
| After 14, 15 | — | 16 (label), 17 (upload), 18 (train), 19 (infer dev) |
| After 18, 19 | 20 | 21 (Gemini + pipeline dev) |
| After 16, 20, 21 | 22 (tune, freeze) | — |
| After the freeze | 23 (own test, reports, README) | 23 (Kaggle test, Gemini test, pipeline test) |
| After results | 24 (demo τ, check) | 24 (GGUF), 25 (publish, each with a "yes") |
