import re

_DOSE_WORDS = {"OD": "1-0-0", "BD": "1-0-1", "TDS": "1-1-1", "QID": "1-1-1-1", "HS": "0-0-1", "SOS": "SOS"}
_UNIT = r"(?:mg|mcg|g|ml|iu|%)"
_NUM = r"\d+(?:\.\d+)?"
# "650mg", "50 mg", "250mg/5ml", "5 % w/v": strengths written without parentheses
_STRENGTH_TOKEN = re.compile(rf"(?<![\w.]){_NUM}\s*{_UNIT}(?![a-z])(?:\s*/\s*(?:{_NUM}\s*)?{_UNIT}(?![a-z]))?(?:\s*w/[vw])?|\bw/[vw]\b")
_UNIT_DAYS = {"d": 1, "w": 7, "m": 30}  # keyed by first letter of the unit word


def normalize_dose(text: str | None) -> str | None:
    if not text:
        return None
    t = re.sub(r"\s*[-–—]\s*", "-", text.strip().upper())
    if t in _DOSE_WORDS:
        return _DOSE_WORDS[t]
    return t if re.fullmatch(r"\d+(-\d+)+", t) else None


def normalize_duration(text: str | None) -> int | None:
    if not text or text.count("/") >= 2:  # two slashes is a date
        return None
    if m := re.search(r"(\d+)\s*/\s*(7|52|12)\b", text):
        return int(m[1]) * {"7": 1, "52": 7, "12": 30}[m[2]]
    if m := re.search(r"(\d+)\s*(days?|d|weeks?|wks?|w|months?|mo|m)\b", text.lower()):
        return int(m[1]) * _UNIT_DAYS[m[2][0]]
    return None


def normalize_strength(text: str | None) -> str | None:
    return re.sub(r"\s+", "", text).lower() or None if text else None


def strength_matches(written: str | None, product: str | None) -> bool:
    """Equal after normalisation; a bare number ("650") also matches the product's number with any unit."""
    w, p = normalize_strength(written), normalize_strength(product)
    if w == p:
        return True
    return bool(w and p and re.fullmatch(r"[\d.]+", w) and re.match(rf"{re.escape(w)}(?![\d.])", p))


def normalize_salts(composition: str | None) -> frozenset[str]:
    if not composition:
        return frozenset()
    parts = _STRENGTH_TOKEN.sub(" ", re.sub(r"\([^)]*\)", "", composition).lower())
    return frozenset(" ".join(p.split()) for p in re.split(r"[+,]", parts) if p.strip())


def normalize_drug(text: str) -> str:
    t = re.sub(r"^(tab|cap|syp|syr|inj)\b\.?", "", text.strip().lower())
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())
