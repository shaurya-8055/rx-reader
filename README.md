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
- The confidence threshold tau is tuned on dev only, for zero unsafe passes (a line marked `auto` whose matched drug or strength is wrong). `python -m rxreader.eval.tune` refuses to run on any page that is in the test split.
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
- Gold labels for dev and test are written by the owner from the image, following [docs/labelling.md](docs/labelling.md). Only medicine names already supplied by the source dataset are pre-filled; every other field starts blank. A gold file counts only once the owner sets `"labelled": true`, and every line needs a generic (salt) label. No model pre-fills gold.
- No real images, labels or predictions are redistributed: `data/raw/`, `data/gold/`, `data/catalog.csv`, `data/splits.json`, `data/synth/`, `preds/` and `models/` are gitignored. Only aggregate reports are committed.
- Own or family photos are used only with consent; the owner places only consented photos in `data/raw/own` (the code does not check consent). They never leave the local machine: the Gemini run skips them (enforced in code), and they are never uploaded to Kaggle or the Hub; they run only through the local model on CPU. The headline table therefore compares all models on the public pages, and a second table reports the local models on all pages.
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

The extractor turns the image into JSON lines; the local model also gives a confidence per line (from token log-probabilities of the drug value). The matcher scores each line against the catalog with rapidfuzz and accepts a top score of at least 88 with a margin of at least 5 over the runner-up. Otherwise a Gemini agent (temperature 0) with two tools (`search_catalog`, `pick`, at most 3 tool calls) proposes a product, but only from products it has been shown. The LLM proposes, rules decide: the picked product's score is computed against the written line, not against the agent's own query, and line confidence is the minimum of extraction confidence and match score. A line is `auto` only if it has a product, confidence is at least tau, and no high-severity flag was raised; no match, low confidence, duplicate salt, Schedule H1/X and high-severity interactions all send it to review. Any agent API error also sends the line to review.

## Safety rules

Deterministic rules, in `src/rxreader/rules.py`: strength or release-form mismatch between the written line and the matched product (also when no strength is written and the catalog holds several strengths of that product), duplicate salt across lines, listed interactions, Schedule H1 and X flags, and a cheaper same-salt substitute (except salts on a no-substitution list). The two rule files, `data/rules/interactions.csv` and `data/rules/no_substitute.csv`, are curated by the owner, each row with a `source_url` (loading fails without one). This repo ships header rows only, so no interaction or no-substitution rule is active until the owner adds sourced rows.

## How to run

Everything uses `uv`.

```bash
uv sync
uv run pytest -q
```

In pipeline order. Steps marked (owner) need data, keys or GPUs that are not in this repo. Predictions are JSONL files under `preds/`; every command that writes one can be re-run and resumes from it.

1. (owner) Export the catalog with `scripts/export_catalog.sql` to `data/catalog.csv` (real database).
2. (owner) Put the datasets in `data/raw/` and write the dataset loaders against their layouts in `src/rxreader/data/sources.py` (the BD, RxHandBD, HMR-65 and MIRAGE loaders are stubs until then).
3. Split: `uv run python -m rxreader.data.sources` writes `data/splits.json`.
4. Gold templates: `uv run python -m rxreader.data.gold`, then (owner) label them by hand following [docs/labelling.md](docs/labelling.md).
5. Synthetic data: `uv run python -m rxreader.synth.build --pages 4000 --val-pages 300`.
6. (owner) Private Kaggle datasets: `rx-reader-synth` (the `data/synth` folder), `rx-reader-src` (`git archive --format=zip -o rx-reader-src.zip HEAD`, then upload the zip), and a dataset with only the HMR-65 and MIRAGE pages plus a copy of `splits.json` with every `own_` id removed (own ids are photo file names). Own pages are never uploaded.
7. (owner) Train on a Kaggle T4: `notebooks/train_kaggle.ipynb` (runs `python -m rxreader.train.sft`), then attach the adapter as dataset `rx-reader-adapter`.
8. (owner) Gemini dev run: fill `PRICES` in `src/rxreader/extract/gemini.py` for the model first (the run refuses to start without a price), then `GEMINI_API_KEY=... uv run python -m rxreader.extract.run --extractor gemini --split dev --out preds/gemini_dev.jsonl`. Own pages are never sent to Gemini: the run skips them and says how many.
9. (owner) Base and fine-tuned dev runs: `notebooks/infer_kaggle.ipynb` writes `preds/base_dev.jsonl` and `preds/ft_dev.jsonl`. Download them to `preds/`. For your own pages, which never leave your machine: the Kaggle files already contain every non-own dev page, so run `uv run python -m rxreader.extract.run --extractor local --device cpu --split dev [--adapter ADAPTER] --out preds/ft_dev.jsonl` on the downloaded file. Pages already in it are skipped (resume), so only the own pages are added. Do the same for the base file without `--adapter`. Own pages are only ever run locally.
10. Pipeline on dev with any tau, to get matched products and agent picks (the agent needs `GEMINI_API_KEY`): `uv run python -m rxreader.pipeline --pred preds/ft_dev.jsonl --tau 0.5 --out preds/pipeline_dev.jsonl`. If any agent call failed it prints the count and exception types to stderr and exits non-zero; fix the cause and re-run, or pass `--allow-agent-errors` to accept those lines as review.
11. Tune tau on dev: `uv run python -m rxreader.eval.tune --pred preds/pipeline_dev.jsonl`. It refuses if a dev page has no record, if the file has no matched lines, or if it contains test pages, and warns when tau is 0.0.
12. Apply the tuned tau without calling extraction or the agent again: `uv run python -m rxreader.pipeline --retau TAU --pred preds/pipeline_dev.jsonl --out preds/pipeline_dev_tau.jsonl`.
13. Report on dev. The headline comparison leaves own pages out, because Gemini never sees them (otherwise its missing pages would count as empty): `uv run python -m rxreader.eval.report --split dev --exclude-source own --pred preds/gemini_dev.jsonl --pred preds/base_dev.jsonl --pred preds/pipeline_dev_tau.jsonl --out reports/dev.md`. Run it again without `--exclude-source` and without the Gemini file for the local models on all pages.
14. Freeze tau (commit `reports/dev.md` with tau in its first line before any test command). Test runs, once per final model: the same extractor commands with `--split test` (Gemini skips own pages; own pages run locally), then `uv run python -m rxreader.pipeline --pred preds/ft_test.jsonl --tau TAU --out preds/pipeline_test.jsonl`. Then two tables into `reports/RESULTS.md`: the headline on public pages, `uv run python -m rxreader.eval.report --split test --exclude-source own --pred preds/gemini_test.jsonl --pred preds/base_test.jsonl --pred preds/ft_test.jsonl --pred preds/pipeline_test.jsonl --out reports/test_public.md`, and the local models on all pages, the same command without `--exclude-source own` and without the Gemini file, `--out reports/test_all.md`. Gemini cost per page uses the price stored in `PRICES` (see its source comment for the price it uses).
15. (owner) Export for serving: `LLAMA_CPP_DIR=... scripts/export_gguf.sh ADAPTER OUT` (GGUF Q4_K_M and mmproj), then stage the Space as described in `app/README.md`.

Secrets (`GEMINI_API_KEY`, `HF_TOKEN`) come from the environment only. The Gemini model is set by `RX_GEMINI_MODEL` (default `gemini-3.8-flash`; `gemini-2.5-flash` is shut down).

The demo (`app/`) runs the model through llama.cpp on CPU, with images downsized to the same maximum side as the transformers extractor. It takes tau from `RX_TAU`; if unset, every line goes to review. It has no agent: lines the matcher cannot settle go to review. Confidence from llama.cpp differs from the transformers run, so `RX_TAU` must be tuned on dev with predictions from `--extractor llamacpp` (steps 8 to 12 with that extractor); the tau from the transformers run does not carry over. Uploaded images are deleted after each request.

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
