import json

from pydantic import ValidationError

from rxreader.schema import Prescription, RxLine

SYSTEM_PROMPT = (
    "You read handwritten Indian prescriptions. "
    "For a full prescription page, reply with compact JSON in the Prescription schema "
    '{"lines":[{"drug":str,"strength":str|null,"form":str|null,"dose_pattern":str|null,'
    '"duration_days":int|null,"instructions":str|null}]} listing medicine lines only. '
    "For a single cropped word, reply with the text only. "
    "Never output patient or doctor details."
)
PAGE_INSTRUCTION = "Extract the medicine lines from this prescription."
WORD_INSTRUCTION = "Transcribe the handwritten word."


def parse_output(text: str) -> Prescription:
    """Lenient parse of model output; unparseable -> no lines, invalid lines dropped."""
    start, end = text.find("{"), text.rfind("}")  # also skips ``` fences
    if start < 0 or end < start:
        return Prescription(lines=[])
    try:
        data = json.loads(text[start : end + 1])
    except ValueError:
        return Prescription(lines=[])
    items = data.get("lines") if isinstance(data, dict) else None
    if not isinstance(items, list):
        return Prescription(lines=[])
    lines = []
    for item in items:
        try:
            lines.append(RxLine.model_validate(item))
        except ValidationError:
            pass
    return Prescription(lines=lines)
