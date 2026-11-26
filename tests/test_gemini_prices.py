from rxreader.extract.gemini import DEFAULT_MODEL, PRICES


def test_default_model_has_a_price():
    assert DEFAULT_MODEL in PRICES and all(p > 0 for p in PRICES[DEFAULT_MODEL])
