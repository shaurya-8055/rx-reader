# Model card

## Base model

- Model: `Qwen/Qwen3-VL-2B-Instruct`
- Licence: Apache-2.0 (per the Hugging Face model card)
- Link: https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct

## Model

`rx-reader-2b`: a LoRA adapter for the base model above, fine-tuned to read a photo of a handwritten Indian prescription and output medicine lines as JSON. Author: Shaurya Shakya.

## Training data

- Synthetic prescription pages rendered from a pharmacy catalog with four OFL handwriting fonts and phone-photo augmentation; about 30% of lines have the drug name pasted from a real handwriting crop. Each page is paired with its exact JSON.
- Word crops (image to text) from Doctor's Handwritten Prescription BD and the RxHandBD train split.
- No real Indian prescription pages are used for training. Validation uses synthetic validation pages and RxHandBD test-split word crops. Dev and test pages (HMR-65, MIRAGE, owner-supplied pages) are held out from training and tuning.

## Method

As set in `src/rxreader/train/sft.py` and `notebooks/train_kaggle.ipynb`:

- QLoRA: base loaded in 4-bit NF4 with double quantisation, fp16 compute; gradient checkpointing.
- LoRA rank 16, alpha 32, dropout 0.05, on the q/k/v/o/gate/up/down projections of the language model.
- Learning rate 2e-4, 2 epochs, fp16, per-device batch size 1 with gradient accumulation 8 (effective batch 8).
- Loss only on the assistant reply (prompt tokens masked).
- Training mixes page examples (image to JSON) and word examples (image to text).
- Run on a free Kaggle T4. The script also prints validation-page F1 for the base and fine-tuned model on 100 synthetic validation pages as a go/no-go check.

## Output format

Compact JSON `{"lines":[{"drug","strength","form","dose_pattern","duration_days","instructions"}]}` listing medicine lines only (form is one of tablet, capsule, syrup, injection, drops, ointment, other). No patient or doctor fields. Output that cannot be parsed is treated as zero lines. A confidence per line is derived from the token log-probabilities of the drug value.

## Results

Pending. No evaluation of the final model has been run, so none is reported here. The table will come from `reports/RESULTS.md` after the final test run: dev/test split, confidence threshold tuned on dev only for zero unsafe passes, test evaluated once, each headline number with N pages and a 95% bootstrap CI (1,000 page-level resamples, seed 0), against Gemini Flash and the base model on the same pages.

## Intended use

A pharmacist-assist demo: suggest structured medicine lines and catalog matches from a prescription photo. Every line the system is not confident about is sent to review, and a pharmacist checks the output.

## Out-of-scope uses

- Unsupervised dispensing or automatic ordering.
- Devanagari or other non-Latin prescriptions.
- Any clinical decision, including dose, allergy or interaction judgement. Not medical advice.

## Limitations

- Evaluation set is small; N is stated with the results once they exist.
- Handwriting training crops are Bangladeshi; Indian page layout comes from synthetic data only.
- Safety rules depend on owner-curated rule files; none are active until rows with sources are added.
- The training and serving code have not yet been run end to end.

## Licences and credits

Adapter built on Qwen3-VL-2B-Instruct (Apache-2.0). Doctor's Handwritten Prescription BD (Mendeley Data): CC BY 4.0. RxHandBD (Zenodo copy): MIT; also published on Mendeley Data under CC BY 4.0. Fonts: SIL OFL 1.1.
