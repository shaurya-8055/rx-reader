import random
from collections.abc import Callable
from dataclasses import dataclass

from rapidfuzz import fuzz

from rxreader.normalize import normalize_dose, normalize_drug, normalize_salts, normalize_strength
from rxreader.schema import GoldLine, LineResult, RxLine

FIELDS = ("strength", "dose_pattern", "duration_days")
_NORM = {"strength": normalize_strength, "dose_pattern": normalize_dose, "duration_days": lambda v: v}


@dataclass
class PageScore:
    page_id: str
    tp: int
    fp: int
    fn: int
    field_correct: dict[str, int]
    field_total: dict[str, int]


def score_page(page_id: str, pred: list[RxLine], gold: list[GoldLine], min_ratio: float = 85) -> PageScore:
    pairs = sorted(
        ((fuzz.ratio(normalize_drug(p.drug), normalize_drug(g.drug)), i, j)
         for i, p in enumerate(pred) for j, g in enumerate(gold)),
        key=lambda t: -t[0],
    )
    used_p: set[int] = set()
    used_g: set[int] = set()
    correct = dict.fromkeys(FIELDS, 0)
    total = dict.fromkeys(FIELDS, 0)
    for ratio, i, j in pairs:
        if ratio < min_ratio:
            break
        if i in used_p or j in used_g:
            continue
        used_p.add(i)
        used_g.add(j)
        for f in FIELDS:
            gv = getattr(gold[j], f)
            if gv is None:
                continue
            total[f] += 1
            correct[f] += _NORM[f](getattr(pred[i], f)) == _NORM[f](gv)
    tp = len(used_p)
    return PageScore(page_id, tp, len(pred) - tp, len(gold) - tp, correct, total)


def f1(pages: list[PageScore]) -> tuple[float, float, float]:
    tp, fp, fn = (sum(getattr(s, k) for s in pages) for k in ("tp", "fp", "fn"))
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    return p, r, 2 * p * r / (p + r) if p + r else 0.0


def bootstrap_ci(
    pages: list[PageScore], stat: Callable[[list[PageScore]], float], n: int = 1000, seed: int = 0
) -> tuple[float, float]:
    rng = random.Random(seed)
    vals = sorted(stat(rng.choices(pages, k=len(pages))) for _ in range(n))
    return vals[int(0.025 * (n - 1))], vals[int(0.975 * (n - 1) + 0.5)]


def gold_salts(gold: list[GoldLine]) -> set[str]:
    return {normalize_salts(g.generic) for g in gold}


def is_correct(r: LineResult, salts: set[str]) -> bool:
    """A line is correct iff its product's salts equal some gold line's salts on the page."""
    return r.product is not None and normalize_salts(r.product.composition) in salts


def unsafe_pass(results: list[LineResult], gold: list[GoldLine]) -> int:
    salts = gold_salts(gold)
    return sum(r.status == "auto" and not is_correct(r, salts) for r in results)
