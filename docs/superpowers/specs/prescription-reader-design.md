# Prescription Reader — Design

Owner: Shaurya Shakya · Status: approved by owner in conversation (project A, data plan below)

## Intent

A solo AI-engineer portfolio project that gets recruiters for AI roles to shortlist Shaurya. It must show the parts his current work lacks: fine-tuning a model himself, a rigorous evaluation against a large model, an agent that uses tools, and serving a model. It is built around his live e-pharmacy, Army Medicine Supplier (ECHS beneficiaries), so the story is a real product problem, not a toy.

A customer photographs a handwritten Indian prescription. The system returns each medicine line as structured data (drug, strength, form, dose pattern, duration, instructions), matched to a product in the Army Medicine catalog, with safety flags. Anything uncertain goes to a pharmacist; nothing is ordered automatically.

The resume line the project exists to earn:
"Fine-tuned a 2B vision model that reads handwritten Indian prescriptions at X% medicine-line F1 vs Gemini's Y% on N real pages it never saw in training, at zero marginal cost; zero wrong-drug lines passed without pharmacist review."

## Goals

- Fine-tune a small open vision-language model (QLoRA, free Kaggle T4 GPUs) to output prescription lines as strict JSON.
- Train only on public and synthetic data; test on real Indian prescription pages held out from all training and tuning.
- Compare against Gemini Flash and against the same small model before fine-tuning, on the same pages and the same JSON schema, with 95% bootstrap confidence intervals.
- Match each line to the catalog; an LLM agent with a catalog-search tool resolves ambiguous matches.
- Deterministic safety rules: duplicate salt, listed interactions, Schedule H1/X, cheaper same-salt generic (except a no-substitution list).
- A public demo (Gradio on Hugging Face Spaces), a public repo with an evaluation table, and the fine-tuned model on the Hugging Face Hub.

## Non-goals

- Integration into the live Army Medicine Supplier site (a later, separate plan: shadow mode for the pharmacist).
- Embedding-based catalog search: fuzzy string matching first; add embeddings only if fuzzy top-5 recall on dev is below 95%.
- Dose-limit checks, allergy checks, Devanagari prescriptions.
- Training any model larger than ~4B parameters.

## Anti-goals (failure even if it works)

- Any line reaching "accepted" status when the matched drug is wrong (unsafe pass). The metric must exist and be 0 on dev at the chosen threshold.
- Gold labels biased toward a model under test (e.g. pre-filled by Gemini).
- Real prescription images, or labels derived from them, committed to git or published.
- Medical facts (interaction pairs, no-substitution salts) invented by the builder.
- Overstated results: every headline number states N and its 95% CI.

## Data

| Use | Source | Notes |
|---|---|---|
| Train: reading handwriting | Doctor's Handwritten Prescription BD (4,680 word crops, 78 brands → 15 generics, ODbL); RxHandBD (5,578 word crops, own train/test split) | Bangladeshi brands; train splits only |
| Train: page layout | Synthetic Indian prescriptions rendered from the Army Medicine catalog, OFL handwriting fonts, ~30% of lines pasted from BD crops, phone-photo augmentation | Generator is deterministic given a seed |
| Dev + Test | HMR-65 (65 Indian pages, gated, Hugging Face), MIRAGE's released 100 records, Shaurya's own/family prescriptions with consent | Deduplicated by perceptual hash; split dev 30% / test 70% by page, fixed seed |

Gold labels for dev/test are written by Shaurya from the image. Only medicine names already supplied by the source dataset may be pre-filled; all other fields start blank.

Own/family prescriptions are used only with consent that explicitly covers sending the image to Google Gemini for evaluation; otherwise they are excluded. They never leave local disk except for that Gemini call. Kaggle receives only the public datasets.

## Approaches considered

1. **Fine-tuned small VLM end-to-end (chosen).** Image → JSON in one model; fine-tuning is the centrepiece recruiters look for; runs free on CPU after quantization.
2. OCR (TrOCR/PaddleOCR) + text LLM. Two models, line segmentation is the hard part on handwritten pages, and the fine-tuning story is weaker.
3. Gemini only, with prompt engineering. Cheapest to build, but shows no fine-tuning and no serving; it stays as the baseline instead.

## Decisions

- Language: Python 3.12, `uv`, src layout, pytest.
- Base model: `Qwen/Qwen3-VL-2B-Instruct` if its licence is Apache-2.0 when checked; fallback `Qwen/Qwen2-VL-2B-Instruct` (Apache-2.0). Training in fp16 (T4 has no bf16).
- Schema has no patient or doctor fields.
- Catalog: CSV export of `Product` rows with `status = 'ACTIVE'`, public fields only (`id, name, composition, brand, dosageForm, strength, sellingPrice, drugSchedule, prescriptionRequired, stock`). Never `purchasePrice` or `gstPct`. The real export is gitignored; tests use a small fixture catalog.
- Matching: rapidfuzz over brand name and composition. Accept when top score ≥ τ_match and the margin over the second candidate ≥ 5 points; otherwise the agent resolves.
- Agent: Gemini Flash with two tools (`search_catalog`, `pick`), at most 3 tool calls per line; result "none" routes to review. "The LLM proposes, rules decide."
- Line confidence = min(extraction confidence, match score / 100). Extraction confidence for the local model = exp(mean token log-prob of the `drug` value). Threshold τ is tuned on dev for unsafe pass = 0, then reported on test.
- Rules data: `data/rules/interactions.csv` and `data/rules/no_substitute.csv`, curated by Shaurya, each row with a `source_url`.
- Serving: GGUF Q4 via llama.cpp on the free Hugging Face Spaces CPU; latency is measured and reported honestly (GPU latency from Kaggle reported separately).
- Metrics: medicine-line precision/recall/F1 (match by normalized generic), field accuracy on matched lines (strength, dose pattern, duration days), unsafe-pass rate, review rate, cost per page, latency p50/p95; 95% CI from 1,000 page-level bootstrap resamples.

## Left to the builder

Prompt wording, augmentation magnitudes, LoRA rank and learning rate (start r=16, lr 2e-4, 2 epochs), font list within OFL fonts, Gradio layout.
