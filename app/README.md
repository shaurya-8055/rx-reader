---
title: Rx Reader demo
emoji: 💊
colorFrom: blue
colorTo: green
sdk: docker
app_port: 7860
pinned: false
---

# Rx Reader demo

Upload a photo of a handwritten Indian prescription and see the medicine lines, the matched
catalog product, dose, duration, status, flags and a cheaper substitute (₹).

**Demo only. Not medical advice. Every order is checked by a pharmacist.** Uploaded images are
deleted after each request.

## Configuration

- `RX_TAU`: auto-accept confidence threshold. Tune it on the dev split with predictions from
  `--extractor llamacpp` (the tau from the transformers run does not carry over). Unset means no line is
  ever `auto`; every line goes to review. The demo has no agent: lines the matcher cannot settle go to review.
- `RX_CATALOG`: path to a catalog CSV. Default is the fixture catalog shipped in the image.

## Staging the Space (owner step)

Stage a copy laid out so the Dockerfile paths resolve at the Space repo root:

```
mkdir -p space/data space/tests/fixtures space/app
cp -r src space/ && cp -r data/rules space/data/ && cp tests/fixtures/catalog.csv space/tests/fixtures/
cp app/app.py app/start.sh app/requirements.txt space/app/
cp app/Dockerfile space/Dockerfile && cp app/README.md space/README.md
```

Then push `space/` to the Space git repo. Upload the Q4_K_M GGUF and mmproj from
`scripts/export_gguf.sh` to `shaurya-8055/rx-reader-2b` first.
