<div align="center">

# 💊 RxReader

**Handwritten Indian prescriptions → catalog-matched, safety-checked medicine lines**

A fine-tuned 2B vision-language model reads the photo. Rules, not the model, decide what is safe.<br>
Anything uncertain goes to a pharmacist. Nothing is ordered automatically.

[![CI](https://github.com/shaurya-8055/rx-reader/actions/workflows/ci.yml/badge.svg)](https://github.com/shaurya-8055/rx-reader/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-3776AB?logo=python&logoColor=white)
[![Base model](https://img.shields.io/badge/base-Qwen3--VL--2B--Instruct-8A2BE2)](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct)
![Fine-tuning](https://img.shields.io/badge/fine--tuning-QLoRA-orange)

[How it works](#-how-it-works) · [Safety](#%EF%B8%8F-safety-by-design) · [Evaluation](#-evaluation) · [Quick start](#-quick-start) · [Model card](MODEL_CARD.md)

</div>

> [!WARNING]
> **Demo only. Not medical advice.** Every output must be checked by a pharmacist.

---

## ✨ What it does

| | |
|---|---|
| 📷 **Reads** | A phone photo of a handwritten prescription, with a fine-tuned **Qwen3-VL-2B** (QLoRA) that runs on a free GPU or on CPU. |
| 🧾 **Structures** | Each medicine line becomes strict JSON: drug, strength, form, dose pattern, duration, instructions. No patient or doctor fields exist in the schema. |
| 🔎 **Matches** | Every line is matched to a product in a real e-pharmacy catalog ([Army Medicine Supplier](https://armymedicinesupplier.in)). |
| 🛡️ **Checks** | Deterministic safety rules flag strength or form mismatches, duplicate salts, interactions and Schedule H1/X drugs. |
| ✅ **Decides** | A line is marked `auto` only when it is confident **and** clean. Everything else is marked `review` for a pharmacist. |

**The question it is built to answer:** can a 2B model fine-tuned on public and synthetic data match Gemini Flash on real Indian pages it never saw in training, at zero marginal cost, without passing a single wrong-drug line?

Output format (illustrative values):

```json
{"lines": [
  {"drug": "Paracetamol", "strength": "500 mg", "form": "tablet",
   "dose_pattern": "1-0-1", "duration_days": 5, "instructions": "after food"}
]}
```

## 🧠 How it works

```mermaid
flowchart LR
    img[📷 Photo] --> ext[Extractor<br/>fine-tuned VLM or Gemini]
    ext -->|JSON lines + confidence| mat[Matcher<br/>fuzzy catalog search]
    mat -->|ambiguous| ag[Agent<br/>Gemini: search_catalog, pick]
    mat -->|clear match| rul[Safety rules]
    ag --> rul
    rul --> out{Status}
    out -->|confident, no high flag| auto[✅ auto]
    out -->|otherwise| rev[🧑‍⚕️ review]
```

1. **Extract.** The model turns the image into JSON lines. The local model also gives a confidence per line, from the token log-probabilities of the drug name.
2. **Match.** `rapidfuzz` scores each line against the catalog. A match is accepted when the top score is at least **88** and beats the runner-up by at least **5**.
3. **Resolve.** If the match is ambiguous, a Gemini agent (temperature 0, at most 3 tool calls) proposes a product, but only from products it was shown.
4. **Decide.** The picked product is re-scored against the *written* line, not the agent's own query. Line confidence is the lower of extraction confidence and match score.

## 🛡️ Safety by design

- **The LLM proposes, rules decide.** No model output reaches `auto` without passing deterministic checks in [`rules.py`](src/rxreader/rules.py).
- **Uncertainty goes to a human.** No match, low confidence, a duplicate salt, a Schedule H1/X drug, a high-severity interaction, or any agent API error: each one sends the line to `review`.
- **Strength and release-form checks.** The written line is compared with the matched product. A missing strength is flagged when the catalog holds several strengths of that product.
- **Cheaper same-salt substitutes** are suggested, except for salts on a no-substitution list.
- **Every rule needs a source.** Rows in `data/rules/*.csv` need a `source_url`, or loading fails. The repo ships 16 interaction pairs and 5 no-substitute salts, each sourced from a US FDA label or FDA page and approved by the owner; [docs/rules-review.md](docs/rules-review.md) quotes the supporting sentence for every row. They are US sources, not Indian ones, and FDA treats narrow-therapeutic-index generics as substitutable: the no-substitute list is a cautious app policy, not an FDA rule.

## 📊 Evaluation

> **Results: pending.** No evaluation has been run on the final model, so no numbers are shown here. The table from `reports/RESULTS.md` will appear here after the final test run.

The protocol is fixed **before** any results exist:

| | |
|---|---|
| **Splits** | Real pages are split into disjoint dev and test sets, stratified by source. Disjointness is asserted in code. |
| **Threshold** | The confidence threshold τ is tuned on **dev only**, for **zero unsafe passes**. The tuner refuses to run on any test page. |
| **Test** | Evaluated **once** per final model. |
| **Uncertainty** | Every headline number states N pages and a **95% bootstrap CI** (1,000 page-level resamples, seed 0). |
| **Baselines** | The same base model before fine-tuning, and **Gemini Flash**, on the same pages and the same JSON schema. |
| **Metrics** | Line precision, recall and F1 (matched by generic), field accuracy, **unsafe-pass rate**, review rate, cost per page, latency p50/p95. |

An **unsafe pass** is a line marked `auto` whose matched drug or strength is wrong. The goal is zero.

<details>
<summary><b>🔒 Data, privacy and leakage controls</b></summary>

**Sources**

- Training handwriting: word crops from Doctor's Handwritten Prescription BD (Training and Validation parts) and RxHandBD (train split only; RxHandBD's own test crops are used as the validation words).
- Training page layout: synthetic prescriptions.
- Dev and test: HMR-65 and MIRAGE's released records (both Indian), plus the owner's own or family prescriptions when consent allows.

**Controls**

- Synthetic pages are generated from the catalog, with four OFL handwriting fonts and phone-photo augmentation. About 30% of lines have the drug name pasted from a BD or RxHandBD train crop. Generation is deterministic given a seed. The builder never reads real pages in `data/raw/`; it only reads word crops.
- Pages from all sources are deduplicated by perceptual hash (hamming distance 6 or less), with priority own > hmr65 > mirage.
- Gold labels for dev and test are written by hand from the image, following [docs/labelling.md](docs/labelling.md). Only medicine names already supplied by the source dataset are pre-filled. No model pre-fills gold.
- No real images, labels or predictions are redistributed: `data/raw/`, `data/gold/`, `data/catalog.csv`, `data/splits.json`, `data/synth/`, `preds/` and `models/` are gitignored. Only aggregate reports are committed.
- Own or family photos are used only with consent and never leave the local machine. The Gemini run skips them (enforced in code), and they are never uploaded to Kaggle or the Hub. The headline table therefore compares all models on the public pages, and a second table reports the local models on all pages.
- The catalog export uses only public fields of active products. Purchase price and tax rate are never exported.

</details>

## 🚀 Quick start

```bash
git clone https://github.com/shaurya-8055/rx-reader
cd rx-reader
uv sync
uv run pytest -q
```

The full pipeline (data, synthetic pages, training on a Kaggle T4, Gemini and local runs, threshold tuning, reports and GGUF export) is in **[docs/running.md](docs/running.md)**. The CPU demo (llama.cpp, Hugging Face Space) is in [`app/`](app/README.md).

Secrets (`GEMINI_API_KEY`, `HF_TOKEN`) come from the environment only.

## 🗂️ Project layout

| Path | What's inside |
|---|---|
| [`src/rxreader/extract/`](src/rxreader/extract) | Extractors: fine-tuned local model, llama.cpp, Gemini; the prompt and run loop |
| [`src/rxreader/synth/`](src/rxreader/synth) | Synthetic prescription renderer and phone-photo augmentation |
| [`src/rxreader/train/`](src/rxreader/train) | QLoRA fine-tuning (`sft.py`) and training data formatting |
| [`src/rxreader/eval/`](src/rxreader/eval) | Metrics, bootstrap CIs, threshold tuning and reports |
| [`src/rxreader/data/`](src/rxreader/data) | Dataset loaders, splits and gold-label templates |
| `src/rxreader/{matcher,resolver,rules,pipeline}.py` | Catalog matching, the agent, safety rules and the end-to-end pipeline |
| [`notebooks/`](notebooks) | Kaggle notebooks for training and inference |
| [`app/`](app) | CPU demo for a Hugging Face Space |
| [`tests/`](tests) | 22 test files, run by CI on every pull request |

## ⚠️ Limitations

- The test set is small. N will be stated with the results, and every number carries a bootstrap CI.
- Training handwriting crops are Bangladeshi (brand names and writing style); the Indian layout comes from synthetic pages.
- No Devanagari support.
- The agent's Gemini calls are not included in the cost per page.
- The training, local-inference and serving code paths have not been run end to end yet. Local tests cover the data, matching, rules, pipeline and evaluation code, plus the lenient JSON parser.
- Real-data loaders are stubs until they are written against the downloaded datasets.

## 🙏 Credits and licences

- Base model: [Qwen/Qwen3-VL-2B-Instruct](https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct), Apache-2.0.
- Doctor's Handwritten Prescription BD ([Mendeley Data](https://data.mendeley.com/datasets/zjjtptvn6f), version 2): CC BY 4.0 (as stated on the dataset page). Its Training and Validation crops are used for training; its Testing crops are not used.
- RxHandBD: the copy used is [Zenodo record 18478741](https://zenodo.org/records/18478741) (MIT); the same dataset is on [Mendeley Data](https://data.mendeley.com/datasets/dsb5r6vskg) under CC BY 4.0. Its train split is used for training and its test split as validation words.
- HMR-65 and MIRAGE (released records, arXiv 2410.09729): licences to be confirmed before publication.
- Fonts: Kalam, Caveat, Patrick Hand, Indie Flower (SIL Open Font License 1.1; see [`assets/LICENSES.md`](assets/LICENSES.md)).
- Real images, labels and predictions from these datasets are not redistributed here.

Code: [MIT](LICENSE) · Built by [Shaurya Shakya](https://github.com/shaurya-8055)
