import csv
import re
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal

from rxreader.catalog import Catalog
from rxreader.normalize import (
    normalize_drug,
    normalize_salts,
    normalize_strength,
    strength_matches,
)
from rxreader.schema import Flag, LineResult, Product, RxLine

_RELEASE = {"sr", "er", "xr", "cr", "mr", "la", "cd"}  # string convention in drug names, not a medical list


@dataclass(frozen=True)
class Interaction:
    salt_a: str
    salt_b: str
    severity: Literal["info", "high"]
    source_url: str


def _salt(cell: str, path: Path, row: dict) -> str:
    salts = normalize_salts(cell)
    if len(salts) != 1:
        raise ValueError(f"{path}: row {row} must name exactly one salt, got {cell!r}")
    return next(iter(salts))


def _rows(path: Path) -> list[dict[str, str]]:
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        if not (r["source_url"] or "").strip():
            raise ValueError(f"{path}: row {r} has no source_url")
    return rows


def load_interactions(path: Path) -> list[Interaction]:
    out = []
    for r in _rows(path):
        sev = r["severity"].strip().lower()
        if sev not in ("info", "high"):
            raise ValueError(f"{path}: bad severity {sev!r}")
        out.append(Interaction(_salt(r["salt_a"], path, r), _salt(r["salt_b"], path, r), sev, r["source_url"].strip()))
    return out


def load_no_substitute(path: Path) -> set[str]:
    return {_salt(r["salt"], path, r) for r in _rows(path)}


# a number (with its unit when stuck or spaced to it) in the drug name; digits glued to letters ("d3") do not count
_WRITTEN_STRENGTH = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)\s*(mg|mcg|g|ml|iu|%)?(?![a-z\d]|\.\d)")


def _release(text: str) -> set[str]:
    return _RELEASE & set(normalize_drug(text).split())


def _strength_problem(line: RxLine, p: Product, catalog: Catalog) -> str | None:
    if _release(p.name) != _release(line.drug):
        return f"release form differs: written {line.drug!r}, product {p.name!r}"
    if line.strength:
        if p.strength and not strength_matches(line.strength, p.strength):
            return f"strength differs: written {line.strength!r}, product {p.strength!r}"
        return None
    if tokens := [m[1] + (m[2] or "") for m in _WRITTEN_STRENGTH.finditer(line.drug.lower())]:
        if p.strength and not any(strength_matches(t, p.strength) for t in tokens):
            return f"strength in name differs: written {' '.join(tokens)!r}, product {p.strength!r}"
        return None
    salts = normalize_salts(p.composition)
    if salts and len({normalize_strength(c.strength) for c in catalog.products
                      if normalize_salts(c.composition) == salts and c.dosage_form == p.dosage_form} - {None}) >= 2:
        return "no strength written and the catalog has several strengths of this product"
    return None


def apply_rules(
    lines: list[LineResult], catalog: Catalog, interactions: list[Interaction], no_substitute: set[str]
) -> list[LineResult]:
    out = [l.model_copy(deep=True) for l in lines]
    salts = [normalize_salts(l.product.composition) if l.product else frozenset() for l in out]

    for l, ls in zip(out, salts):
        if l.product is None:
            continue
        if l.product.drug_schedule in ("H1", "X"):
            l.flags.append(Flag(code=f"SCHEDULE_{l.product.drug_schedule}", severity="high",
                                detail=f"Schedule {l.product.drug_schedule} drug"))
        if problem := _strength_problem(l.extracted, l.product, catalog):
            l.flags.append(Flag(code="STRENGTH_MISMATCH", severity="high", detail=problem))
        if not (ls & no_substitute):
            l.substitute = catalog.cheaper_substitute(l.product)

    for i, j in combinations(range(len(out)), 2):
        if shared := salts[i] & salts[j]:
            for k in (i, j):
                out[k].flags.append(Flag(code="DUPLICATE_SALT", severity="high",
                                         detail=f"Same salt on two lines: {', '.join(sorted(shared))}"))
        for r in interactions:
            if (r.salt_a in salts[i] and r.salt_b in salts[j]) or (r.salt_b in salts[i] and r.salt_a in salts[j]):
                for k in (i, j):
                    out[k].flags.append(Flag(code="INTERACTION", severity=r.severity, source_url=r.source_url,
                                             detail=f"{r.salt_a} + {r.salt_b}"))

    for l in out:
        if any(f.severity == "high" for f in l.flags):
            l.status = "review"
    return out
