import pytest
from rxreader.normalize import *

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
    assert normalize_salts(None) == frozenset() and normalize_salts("") == frozenset()

def test_drug(): assert normalize_drug("Tab. DOLO-650") == "dolo 650"
