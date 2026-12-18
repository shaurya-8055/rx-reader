import csv
from pathlib import Path

from rapidfuzz import fuzz, utils

from rxreader.normalize import normalize_drug, normalize_salts, normalize_strength
from rxreader.schema import Product

_SCHEDULES = {"NA", "H", "H1", "X"}
_TRUE = {"true", "t", "1"}


def _schedule(raw: str) -> str:
    s = raw.strip().upper() or "NA"
    return s if s in _SCHEDULES else "OTHER"


def load_catalog(path: Path) -> list[Product]:
    with open(path, newline="", encoding="utf-8") as f:
        return [
            Product(
                id=r["id"],
                name=r["name"],
                composition=r["composition"] or None,
                brand=r["brand"] or None,
                dosage_form=r["dosageForm"] or None,
                strength=r["strength"] or None,
                selling_price_paise=int(r["sellingPrice"]),
                drug_schedule=_schedule(r["drugSchedule"]),
                prescription_required=r["prescriptionRequired"].strip().lower() in _TRUE,
                stock=int(r["stock"]),
            )
            for r in csv.DictReader(f)
        ]


class Catalog:
    def __init__(self, products: list[Product]):
        self.products = products

    @staticmethod
    def score(query: str, p: Product) -> float:
        q = normalize_drug(query)
        scores = [fuzz.WRatio(q, normalize_drug(p.name))]
        if p.brand:
            scores.append(fuzz.WRatio(q, normalize_drug(p.brand)))
        if p.composition:
            scores.append(fuzz.WRatio(q, p.composition, processor=utils.default_process))
        return max(scores)

    def search(self, query: str, k: int = 5) -> list[tuple[Product, float]]:
        scored = [(p, self.score(query, p)) for p in self.products]
        return sorted(scored, key=lambda t: t[1], reverse=True)[:k]

    def cheaper_substitute(self, p: Product) -> Product | None:
        salts, strength = normalize_salts(p.composition), normalize_strength(p.strength)
        if not salts or not strength:
            return None
        better = [
            c
            for c in self.products
            if normalize_salts(c.composition) == salts
            and normalize_strength(c.strength) == strength
            and c.dosage_form == p.dosage_form
            and c.stock > 0
            and c.selling_price_paise < p.selling_price_paise
        ]
        return min(better, key=lambda c: c.selling_price_paise, default=None)
