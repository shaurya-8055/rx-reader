import math
import re
import time
from pathlib import Path

from rxreader.extract import Extraction
from rxreader.extract.prompt import PAGE_INSTRUCTION, SYSTEM_PROMPT, parse_output

# Apache-2.0 (Hugging Face model card); see MODEL_CARD.md
BASE_MODEL = "Qwen/Qwen3-VL-2B-Instruct"

MAX_SIDE = 1024
_DRUG_KEY = re.compile(r'"drug"\s*:\s*"')


def _drug_spans(text: str, n: int) -> list[tuple[int, int]] | None:
    """Character spans of the inner text of the first n "drug" string values, in order."""
    spans, pos = [], 0
    for _ in range(n):
        m = _DRUG_KEY.search(text, pos)
        if not m:
            return None
        i = m.end()
        while i < len(text) and text[i] != '"':
            i += 2 if text[i] == "\\" else 1
        if i >= len(text) or i == m.end():  # unterminated or empty value
            return None
        spans.append((m.end(), i))
        pos = i + 1
    return spans


def drug_confidence(tokens: list[str], logprobs: list[float], prescription_json: str) -> list[float]:
    """Per line: exp(mean logprob) of the tokens inside its "drug" value; zeros if they can't be aligned."""
    n = len(parse_output(prescription_json).lines)
    if "".join(tokens) != prescription_json or len(tokens) != len(logprobs):
        return [0.0] * n
    spans = _drug_spans(prescription_json, n)
    if spans is None:
        return [0.0] * n
    ends, total = [], 0
    for t in tokens:
        total += len(t)
        ends.append(total)
    out = []
    for s, e in spans:
        lps = [lp for end, t, lp in zip(ends, tokens, logprobs) if end - len(t) < e and end > s]
        out.append(math.exp(sum(lps) / len(lps)) if lps else 0.0)
    return out


def load_image(path: Path | str):
    from PIL import Image

    with Image.open(path) as im:
        im = im.convert("RGB")
    im.thumbnail((MAX_SIDE, MAX_SIDE))  # same size in training and inference; keeps T4 memory in check
    return im


def generate(model, processor, image: Path) -> tuple[list[str], list[float], float]:
    """Greedy page extraction: (per-token text pieces, per-token logprobs, seconds)."""
    import torch

    messages = [
        {"role": "system", "content": [{"type": "text", "text": SYSTEM_PROMPT}]},
        {"role": "user", "content": [{"type": "image"}, {"type": "text", "text": PAGE_INSTRUCTION}]},
    ]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    inputs = processor(text=[prompt], images=[load_image(image)], return_tensors="pt").to(model.device)
    t0 = time.perf_counter()
    with torch.no_grad():
        out = model.generate(
            **inputs, do_sample=False, max_new_tokens=512, output_scores=True, return_dict_in_generate=True
        )
        lp = model.compute_transition_scores(out.sequences, out.scores, normalize_logits=True)[0]
    latency = time.perf_counter() - t0
    ids = out.sequences[0, inputs["input_ids"].shape[1] :].tolist()
    tok = processor.tokenizer
    while ids and ids[-1] in tok.all_special_ids:  # drop trailing eos/pad so the pieces join to the text
        ids.pop()
    return [tok.decode([i]) for i in ids], lp[: len(ids)].tolist(), latency


class LocalExtractor:
    """Qwen3-VL (optionally with a LoRA adapter). Needs the `train` extra; unverified until the Kaggle smoke test."""

    def __init__(self, base: str = BASE_MODEL, adapter: str | Path | None = None, device: str = "cuda"):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        dtype = torch.float16 if device == "cuda" else torch.float32
        self.processor = AutoProcessor.from_pretrained(base)
        self.model = AutoModelForImageTextToText.from_pretrained(base, dtype=dtype).to(device)
        if adapter is not None:
            from peft import PeftModel

            self.model = PeftModel.from_pretrained(self.model, str(adapter))
        self.model.eval()

    def __call__(self, image: Path) -> Extraction:
        return self.extract(image)

    def extract(self, image: Path) -> Extraction:
        pieces, logprobs, latency = generate(self.model, self.processor, image)
        text = "".join(pieces)
        return Extraction(
            prescription=parse_output(text),
            line_conf=drug_confidence(pieces, logprobs, text),
            latency_s=latency,
            cost_usd=0.0,
        )
