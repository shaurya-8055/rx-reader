from typing import Literal

from pydantic import BaseModel


class RxLine(BaseModel):
    drug: str
    strength: str | None = None
    form: Literal["tablet", "capsule", "syrup", "injection", "drops", "ointment", "other"] | None = None
    dose_pattern: str | None = None
    duration_days: int | None = None
    instructions: str | None = None


class Prescription(BaseModel):
    lines: list[RxLine]


class GoldLine(RxLine):
    generic: str  # labeller's salt composition, e.g. "paracetamol"


class GoldPage(BaseModel):
    page_id: str
    source: Literal["hmr65", "mirage", "own"]
    lines: list[GoldLine]


class Product(BaseModel):
    id: str
    name: str
    composition: str | None
    brand: str | None
    dosage_form: str | None
    strength: str | None
    selling_price_paise: int
    drug_schedule: Literal["NA", "H", "H1", "X", "OTHER"]
    prescription_required: bool
    stock: int


class Flag(BaseModel):
    code: Literal["DUPLICATE_SALT", "INTERACTION", "SCHEDULE_H1", "SCHEDULE_X", "NO_MATCH", "LOW_CONFIDENCE",
                  "STRENGTH_MISMATCH"]
    severity: Literal["info", "high"]
    detail: str
    source_url: str | None = None


class LineResult(BaseModel):
    extracted: RxLine
    product: Product | None
    match_score: float
    confidence: float
    status: Literal["auto", "review"]
    flags: list[Flag]
    substitute: Product | None = None


class PrescriptionResult(BaseModel):
    lines: list[LineResult]
