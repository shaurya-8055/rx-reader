# rxreader: handwritten Indian prescriptions to catalog-matched, safety-checked medicine lines

A fine-tuned 2B vision-language model (Qwen3-VL-2B-Instruct, QLoRA) reads a photo of a handwritten Indian prescription and returns each medicine line as strict JSON: drug, strength, form, dose pattern, duration, instructions. Each line is matched to a product in a pharmacy catalog, checked by deterministic safety rules, and marked `auto` or `review`. Anything uncertain goes to a pharmacist; nothing is ordered automatically. The schema has no patient or doctor fields.

The project is built around a real e-pharmacy catalog (Army Medicine Supplier). The claim it is designed to support: a 2B vision model fine-tuned on public and synthetic data, compared with Gemini Flash and with the same model before fine-tuning on real Indian pages it never saw in training, at zero marginal cost, with no wrong-drug line passed without pharmacist review. The numbers behind that claim are not available yet (see Results).

Author: Shaurya Shakya. Demo only, not medical advice.

## Demo

- Demo GIF: pending.
- Hugging Face Space: pending.

## Results

Pending. No evaluation has been run on the final model, so this README contains no results. After the final test run, the table from `reports/RESULTS.md` will be copied here.

Protocol:

- Real pages are split into disjoint dev and test sets, stratified by source.
- The confidence threshold tau (and any dose thresholds) is tuned on dev only, for zero unsafe passes (a line marked `auto` whose matched drug is wrong). `python -m rxreader.eval.tune` refuses to run on any page that is in the test split.
- The test split is evaluated once per final model.
- Every headline number states N pages and a 95% bootstrap CI (1,000 page-level resamples, seed 0).
- Compared systems: the fine-tuned model, the same base model before fine-tuning, and Gemini Flash, on the same pages and the same JSON schema.
- Metrics: medicine-line precision, recall and F1 (matched by normalised generic), field accuracy on matched lines (strength, dose pattern, duration days), unsafe-pass rate, review rate, cost per page, latency p50 and p95.

## Data and leakage controls

Sources:

- Training, handwriting: word crops from Doctor's Handwritten Prescription BD and RxHandBD (train splits only; RxHandBD's own test crops are used as the validation words).
- Training, page layout: synthetic prescriptions.
- Dev and test: HMR-65 and MIRAGE's released records (both Indian), plus the owner's own or family prescriptions when consent allows.

Controls:

- Synthetic pages are generated from the catalog, with four OFL handwriting fonts and phone-photo augmentation. About 30% of lines have the drug name pasted from a BD or RxHandBD train crop. Generation is deterministic given a seed. The builder never reads real pages in `data/raw/`; it only reads word crops.
- Pages from all sources are deduplicated by perceptual hash (hamming distance 6 or less), with priority own > hmr65 > mirage.
- Dev and test splits are stratified by source, disjoint (asserted in code) and fixed by seed.
- Gold labels for dev and test are written by the owner from the image. Only medicine names already supplied by the source dataset are pre-filled; every other field starts blank. A gold file counts only once the owner sets `"labelled": true`, and every line needs a generic (salt) label. No model pre-fills gold.
- No real images, labels or predictions are redistributed: `data/raw/`, `data/gold/`, `data/catalog.csv`, `data/splits.json`, `data/synth/`, `preds/` and `models/` are gitignored. Only aggregate reports are committed.
- Own or family photos are used only with consent that covers sending the image to Google Gemini. This is enforced by the owner placing only consented photos in `data/raw/own`; the code does not check consent. They are never uploaded to Kaggle or the Hub (the Kaggle inference notebook runs them locally on CPU instead).
- The catalog export uses only public fields (`id, name, composition, brand, dosageForm, strength, sellingPrice, drugSchedule, prescriptionRequired, stock`) of active products. Purchase price and tax rate are never exported.

## Architecture

```mermaid
flowchart LR
    img[Photo] --> ext[Extractor: fine-tuned VLM or Gemini]
    ext -->|JSON lines + confidence| mat[Matcher: fuzzy catalog search]
    mat -->|ambiguous| ag[Agent: Gemini with search_catalog and pick]
    mat -->|clear match| rul[Rules]
    ag --> rul
    rul --> out{Status}
    out -->|confident, no high flag| auto[auto]
    out -->|otherwise| rev[review]
```

The extractor turns the image into JSON lines; the local model also gives a confidence per line (from token log-probabilities of the drug value). The matcher scores each line against the catalog with rapidfuzz and accepts a top score of at least 88 with a margin of at least 5 over the runner-up. Otherwise a Gemini agent with two tools (`search_catalog`, `pick`, at most 3 tool calls) proposes a product, but only from products it has been shown. The LLM proposes, rules decide: the picked product's score is computed against the written line, not against the agent's own query, and line confidence is the minimum of extraction confidence and match score. A line is `auto` only if it has a product, confidence is at least tau, and no high-severity flag was raised; no match, low confidence, duplicate salt, Schedule H1/X and high-severity interactions all send it to review. Any agent API error also sends the line to review.

## Safety rules

Deterministic rules, in `src/rxreader/rules.py`: duplicate salt across lines, listed interactions, Schedule H1 and X flags, and a cheaper same-salt substitute (except salts on a no-substitution list). The two rule files, `data/rules/interactions.csv` and `data/rules/no_substitute.csv`, are curated by the owner, each row with a `source_url` (loading fails without one). This repo ships header rows only, so no interaction or no-substitution rule is active until the owner adds sourced rows.

## How to run

Everything uses `uv`.

```bash
uv sync
uv run pytest -q
```

In pipeline order (owner-only steps need data, keys or GPUs that are not in this repo):

1. Export the catalog with `scripts/export_catalog.sql` to `data/catalog.csv` (owner only; real database).
2. Put the datasets in `data/raw/` and write the dataset loaders against their layouts in `src/rxreader/data/sources.py` (owner only; the BD, RxHandBD, HMR-65 and MIRAGE loaders are stubs until then).
3. Split: `uv run python -m rxreader.data.sources` writes `data/splits.json`.
4. Gold templates: `uv run python -m rxreader.data.gold`, then label them by hand (owner only).
5. Synthetic data: `uv run python -m rxreader.synth.build --pages 4000 --val-pages 300`.
6. Train on a Kaggle T4: `notebooks/train_kaggle.ipynb` (runs `python -m rxreader.train.sft`; owner only).
7. Extract predictions: `uv run python -m rxreader.extract.run --extractor {gemini,local,llamacpp} --split dev --out preds/x.jsonl` (needs `GEMINI_API_KEY` for Gemini; `notebooks/infer_kaggle.ipynb` for base vs fine-tuned).
8. Tune tau on dev: `uv run python -m rxreader.eval.tune --pred preds/pipeline_dev.jsonl`.
9. Apply matcher, agent and rules: `uv run python -m rxreader.pipeline --pred preds/x.jsonl --tau <tau> --out preds/pipeline_dev.jsonl`.
10. Report: `uv run python -m rxreader.eval.report --split dev --pred ... --out reports/...`.
11. Export for serving: `LLAMA_CPP_DIR=... scripts/export_gguf.sh ADAPTER OUT` (GGUF Q4_K_M and mmproj; owner only), then stage the Space as described in `app/README.md`.

Secrets (`GEMINI_API_KEY`, `HF_TOKEN`) come from the environment only. The Gemini model is set by `RX_GEMINI_MODEL` (default `gemini-2.5-flash`).

The demo (`app/`) runs the model through llama.cpp on CPU. It takes tau from `RX_TAU`; if unset, every line goes to review. It does not use the agent, and uploaded images are deleted after each request.

## Limitations

- The test set is small. N will be stated in `reports/RESULTS.md` once it exists, and every number carries a bootstrap CI.
- Training handwriting crops are Bangladeshi (brand names and writing style); the Indian layout comes from synthetic pages.
- No Devanagari support.
- Not medical advice. Output must be checked by a pharmacist.
- The agent's Gemini calls are not included in the cost per page.
- The training, local-inference and serving code paths have not been run end to end; they are verified only once the Kaggle and Space runs happen. Local tests cover the data, matching, rules, pipeline and evaluation code, plus the lenient JSON parser.
- Real-data loaders are stubs until the owner writes them against the downloaded datasets.

## Credits and licences

- Base model: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), Apache-2.0.
- Doctor's Handwritten Prescription BD ([Mendeley Data](https://data.mendeley.com/datasets/zjjtptvn6f)): ODbL. Attribution: contains information from the Doctor's Handwritten Prescription BD dataset, made available under the Open Database Licence (ODbL).
- RxHandBD ([Mendeley Data](https://data.mendeley.com/datasets/dsb5r6vskg)): CC BY 4.0 (confirmed on the dataset page).
- HMR-65: licence to be confirmed before publication.
- MIRAGE (released records, arXiv 2410.09729): licence to be confirmed before publication.
- Fonts (SIL Open Font License 1.1; see `assets/LICENSES.md` and each `OFL.txt`): Kalam, Caveat, Patrick Hand, Indie Flower.
- Real images, labels and predictions from these datasets are not redistributed here.
