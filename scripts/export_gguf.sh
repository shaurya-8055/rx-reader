#!/usr/bin/env bash
# Usage: LLAMA_CPP_DIR=/path/to/llama.cpp scripts/export_gguf.sh ADAPTER OUT
# Merges the LoRA adapter into the base (fp16), converts to GGUF + mmproj, quantizes to Q4_K_M.
# The merge needs the `train` extra: uv sync --extra train
set -euo pipefail

ARCH="Qwen3VLForConditionalGeneration"  # architecture string of Qwen/Qwen3-VL-2B-Instruct
BASE="Qwen/Qwen3-VL-2B-Instruct"
[ $# -eq 2 ] || { echo "usage: $0 ADAPTER OUT" >&2; exit 2; }
ADAPTER=$1
OUT=$2
: "${LLAMA_CPP_DIR:?set LLAMA_CPP_DIR to a llama.cpp checkout}"

# arch check first: newer llama.cpp keeps converters in conversion/, older ones in the one script
if ! grep -rqs "$ARCH" "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$LLAMA_CPP_DIR/conversion"; then
  echo "this llama.cpp does not support $ARCH; update $LLAMA_CPP_DIR" >&2
  exit 1
fi

mkdir -p "$OUT"
python - "$BASE" "$ADAPTER" "$OUT/merged" <<'PY'
import sys
import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText, AutoProcessor

base, adapter, out = sys.argv[1:]
model = AutoModelForImageTextToText.from_pretrained(base, torch_dtype=torch.float16)
model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
model.save_pretrained(out)
AutoProcessor.from_pretrained(base).save_pretrained(out)
PY

python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$OUT/merged" --outtype f16 --outfile "$OUT/rx-reader-f16.gguf"
python "$LLAMA_CPP_DIR/convert_hf_to_gguf.py" "$OUT/merged" --outtype f16 --mmproj --outfile "$OUT/mmproj-rx-reader-f16.gguf"
"$LLAMA_CPP_DIR/build/bin/llama-quantize" "$OUT/rx-reader-f16.gguf" "$OUT/rx-reader-Q4_K_M.gguf" Q4_K_M
echo "wrote $OUT/rx-reader-Q4_K_M.gguf and $OUT/mmproj-rx-reader-f16.gguf"
