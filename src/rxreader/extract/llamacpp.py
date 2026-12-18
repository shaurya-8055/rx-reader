import base64
import io
import json
import time
import urllib.request
from pathlib import Path

from rxreader.extract import Extraction
from rxreader.extract.local import (  # load_image: same MAX_SIDE thumbnail as local
    drug_confidence,
    load_image,
)
from rxreader.extract.prompt import PAGE_INSTRUCTION, SYSTEM_PROMPT, parse_output


def extract_llamacpp(image: Path, url: str = "http://127.0.0.1:8080") -> Extraction:
    buf = io.BytesIO()
    load_image(image).save(buf, "JPEG", quality=90)
    data_url = f"data:image/jpeg;base64,{base64.b64encode(buf.getvalue()).decode()}"
    body = {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": data_url}},
                {"type": "text", "text": PAGE_INSTRUCTION},
            ]},
        ],
        "temperature": 0,
        "max_tokens": 512,
        "logprobs": True,
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"}
    )
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=300) as resp:
        choice = json.load(resp)["choices"][0]
    latency = time.perf_counter() - t0
    text = choice["message"]["content"] or ""
    toks = (choice.get("logprobs") or {}).get("content") or []
    conf = drug_confidence([t["token"] for t in toks], [t["logprob"] for t in toks], text)
    return Extraction(parse_output(text), conf, latency, 0.0)
