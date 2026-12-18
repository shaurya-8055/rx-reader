import os

from google import genai
from google.genai import types

from rxreader.catalog import Catalog
from rxreader.extract.gemini import DEFAULT_MODEL
from rxreader.matcher import MatchOutcome
from rxreader.schema import Product, RxLine

_TOOLS = types.Tool(
    function_declarations=[
        types.FunctionDeclaration(
            name="search_catalog",
            description="Search the pharmacy catalog by drug name; returns the top 5 products.",
            parameters_json_schema={
                "type": "object", "properties": {"query": {"type": "string"}}, "required": ["query"],
            },
        ),
        types.FunctionDeclaration(
            name="pick",
            description="Final answer: the id of the catalog product the prescription line means, "
            "or null if none of the products shown is a confident match.",
            parameters_json_schema={
                "type": "object", "properties": {"product_id": {"type": ["string", "null"]}},
                "required": ["product_id"],
            },
        ),
    ]
)
_SYSTEM = (
    "You match one line of a handwritten Indian prescription to a pharmacy catalog product. "
    "Use search_catalog to look for the drug (try spelling variants), then call pick with the "
    "product id, or null if unsure. Only pick a product that search results have shown you."
)


def _view(p: Product) -> dict:
    return {"id": p.id, "name": p.name, "composition": p.composition, "strength": p.strength, "form": p.dosage_form}


# Only medicine fields go to Gemini: free-text instructions can carry patient details.
_SENT_FIELDS = {"drug", "strength", "form", "dose_pattern", "duration_days"}


def resolve(
    line: RxLine, outcome: MatchOutcome, catalog: Catalog, client=None, max_calls: int = 3
) -> tuple[Product | None, float]:
    """Proposes a product; the caller's rules still decide. Only ids that were shown can be picked."""
    client = client or genai.Client()  # reads GEMINI_API_KEY from the environment itself
    model = os.environ.get("RX_GEMINI_MODEL", DEFAULT_MODEL)
    shown = {p.id: p for p, _ in outcome.candidates}  # only these ids may be picked
    first = (
        f"Prescription line: {line.model_dump_json(include=_SENT_FIELDS, exclude_none=True)}\n"
        f"Catalog candidates already found: {[_view(p) for p, _ in outcome.candidates]}"
    )
    contents = [types.Content(role="user", parts=[types.Part(text=first)])]
    config = types.GenerateContentConfig(
        system_instruction=_SYSTEM,
        temperature=0,
        tools=[_TOOLS],
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
    )
    calls = 0
    while calls < max_calls:
        resp = client.models.generate_content(model=model, contents=contents, config=config)
        fcs = resp.function_calls or []
        if not fcs:
            return None, 0.0
        replies = []
        for fc in fcs:
            calls += 1
            if calls > max_calls:
                return None, 0.0
            args = fc.args or {}
            if fc.name == "pick":
                pid = args.get("product_id")
                if pid not in shown:
                    return None, 0.0
                # scored against the written line, not the model's own query
                query = f"{line.drug} {line.strength}" if line.strength else line.drug
                return shown[pid], catalog.score(query, shown[pid])
            results = catalog.search(str(args.get("query", "")))
            shown.update({p.id: p for p, _ in results})
            out = {"result": [_view(p) for p, _ in results]}
            replies.append(types.Part.from_function_response(name=fc.name, response=out))
        cands = getattr(resp, "candidates", None)  # keep the model's own turn (thought signatures)
        model_turn = cands[0].content if cands else types.Content(
            role="model", parts=[types.Part(function_call=fc) for fc in fcs])
        contents.append(model_turn)
        contents.append(types.Content(role="user", parts=replies))
    return None, 0.0
