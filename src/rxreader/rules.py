import csv
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Literal

from rxreader.catalog import Catalog
from rxreader.normalize import normalize_salts
from rxreader.schema import Flag, LineResult


@dataclass(frozen=True)
class Interaction:
    salt_a: str
    salt_b: str
    severity: Literal["info", "high"]
    source_url: str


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
        out.append(Interaction(r["salt_a"].strip().lower(), r["salt_b"].strip().lower(), sev, r["source_url"].strip()))
    return out


def load_no_substitute(path: Path) -> set[str]:
    return {r["salt"].strip().lower() for r in _rows(path)}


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
