import mimetypes
import os
import time
from pathlib import Path

from google import genai
from google.genai import types

from rxreader.extract import Extraction
from rxreader.extract.prompt import PAGE_INSTRUCTION, SYSTEM_PROMPT, parse_output
from rxreader.schema import Prescription

DEFAULT_MODEL = "gemini-3.8-flash"  # gemini-2.5-flash is shut down

# USD per 1M (input, output) tokens; thinking tokens are billed as output.
# source: https://aistudio.google.com/docs/pricing (redirected from ai.google.dev/gemini-api/docs/pricing),
# paid tier, Standard, no prompt-size tiers.
# This is the current list price; it was $0.75 / $3.75 before.
PRICES: dict[str, tuple[float, float]] = {DEFAULT_MODEL: (1.50, 7.50)}


def extract_gemini(image: Path, model: str | None = None, client=None) -> Extraction:
    model = model or os.environ.get("RX_GEMINI_MODEL", DEFAULT_MODEL)
    if model not in PRICES:
        raise ValueError(f"no price set in PRICES for model {model!r}")
    price_in, price_out = PRICES[model]
    client = client or genai.Client()  # reads GEMINI_API_KEY from the environment itself
    mime = mimetypes.guess_type(image.name)[0] or "image/jpeg"
    t0 = time.perf_counter()
    resp = client.models.generate_content(
        model=model,
        contents=[types.Part.from_bytes(data=image.read_bytes(), mime_type=mime), PAGE_INSTRUCTION],
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_PROMPT,
            response_mime_type="application/json",
            response_schema=Prescription,
        ),
    )
    latency = time.perf_counter() - t0
    u = resp.usage_metadata
    n_in = (u and u.prompt_token_count) or 0
    n_out = ((u and u.candidates_token_count) or 0) + ((u and u.thoughts_token_count) or 0)
    cost = (n_in * price_in + n_out * price_out) / 1e6
    return Extraction(parse_output(resp.text or ""), None, latency, cost)
