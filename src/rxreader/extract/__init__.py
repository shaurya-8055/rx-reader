from dataclasses import dataclass

from rxreader.schema import Prescription


@dataclass
class Extraction:
    prescription: Prescription
    line_conf: list[float] | None
    latency_s: float
    cost_usd: float
