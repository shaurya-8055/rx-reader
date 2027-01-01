# Running the full pipeline

Everything uses `uv`.

```bash
uv sync
uv run pytest -q
```

In pipeline order. Steps marked (owner) need data, keys or GPUs that are not in this repo. Predictions are JSONL files under `preds/`; every command that writes one can be re-run and resumes from it.

1. (owner) Export the catalog with `scripts/export_catalog.sql` to `data/catalog.csv` (real database).
2. (owner) Put the datasets in `data/raw/` and write the dataset loaders against their layouts in `src/rxreader/data/sources.py` (the BD, RxHandBD and MIRAGE loaders are written; the HMR-65 loader is a stub until its layout is seen).
3. Split: `uv run python -m rxreader.data.sources` writes `data/splits.json`.
4. Gold templates: `uv run python -m rxreader.data.gold`, then (owner) label them by hand following [docs/labelling.md](labelling.md).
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
