from dataclasses import dataclass

from rxreader.catalog import Catalog
from rxreader.schema import Product, RxLine

_FLOOR = 50.0  # below this no candidate is plausible, so an agent cannot help


@dataclass
class MatchOutcome:
    product: Product | None
    score: float
    candidates: list[tuple[Product, float]]
    needs_agent: bool


def match_line(line: RxLine, catalog: Catalog, tau_match: float = 88.0, margin: float = 5.0) -> MatchOutcome:
    query = f"{line.drug} {line.strength}" if line.strength else line.drug
    cands = catalog.search(query)
    top = cands[0][1] if cands else 0.0
    if top < _FLOOR:
        return MatchOutcome(None, top, cands, False)
    second = cands[1][1] if len(cands) > 1 else 0.0
    if top >= tau_match and top - second >= margin:
        return MatchOutcome(cands[0][0], top, cands, False)
    return MatchOutcome(None, top, cands, True)
