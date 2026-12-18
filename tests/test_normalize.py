import pytest

from rxreader.normalize import (
    normalize_dose,
    normalize_drug,
    normalize_duration,
    normalize_salts,
    normalize_strength,
    strength_matches,
)


@pytest.mark.parametrize("raw,want", [
    ("1-0-1", "1-0-1"), ("1 - 0 - 1", "1-0-1"), ("1–0–1", "1-0-1"),
    ("OD", "1-0-0"), ("BD", "1-0-1"), ("bd", "1-0-1"), ("TDS", "1-1-1"),
    ("QID", "1-1-1-1"), ("HS", "0-0-1"), ("SOS", "SOS"), ("", None), (None, None),
])
def test_dose(raw, want): assert normalize_dose(raw) == want

@pytest.mark.parametrize("raw,want", [
    ("x 5d", 5), ("5 days", 5), ("for 1 week", 7), ("2 wks", 14), ("1 month", 30),
    ("5/7", 5), ("2/52", 14), ("1/12", 30), ("12/11/26", None), ("", None),
])
def test_duration(raw, want): assert normalize_duration(raw) == want

@pytest.mark.parametrize("raw,want", [
    ("650 mg", "650mg"), ("0.5MG", "0.5mg"), ("500 mcg", "500mcg"),
    ("250 mg / 5 ml", "250mg/5ml"), (None, None),
])
def test_strength(raw, want): assert normalize_strength(raw) == want

def test_salts():
    assert normalize_salts("Paracetamol (650mg) + Caffeine (50mg)") == {"paracetamol", "caffeine"}
    assert normalize_salts("Amlodipine, Telmisartan") == {"amlodipine", "telmisartan"}
    assert normalize_salts("Paracetamol 650mg + Caffeine 50 mg") == {"paracetamol", "caffeine"}
    assert normalize_salts("Diphenhydramine 12.5mg/5ml") == {"diphenhydramine"}
    assert normalize_salts("Povidone Iodine 5% w/v") == {"povidone iodine"}
    assert normalize_salts(None) == frozenset() and normalize_salts("") == frozenset()

def test_drug(): assert normalize_drug("Tab. DOLO-650") == "dolo 650"

def test_strength_matches():
    assert strength_matches("650", "650 mg") and strength_matches("650mg", "650mg")
    assert not strength_matches("65", "650mg") and not strength_matches("1000mg", "500mg")
    assert not strength_matches("650", None)
