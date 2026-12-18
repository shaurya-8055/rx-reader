import math

from rxreader.extract.local import drug_confidence

JSON = '{"lines":[{"drug":"Dolo 650"},{"drug":"Pan"}]}'
TOKENS = ['{"', 'lines', '":[{"', 'drug', '":"', 'Dolo', ' 650', '"},{"', 'drug', '":"', 'Pan', '"}]}']
LOGPROBS = [-0.5, -0.5, -0.5, -0.5, -0.5, -0.1, -0.3, -0.9, -0.5, -0.5, -0.2, -0.7]


def test_drug_confidence_per_line():
    got = drug_confidence(TOKENS, LOGPROBS, JSON)
    assert got == [math.exp(-0.2), math.exp(-0.2)]


def test_misaligned_tokens_give_zeros():
    assert drug_confidence(TOKENS[:-1], LOGPROBS[:-1], JSON) == [0.0, 0.0]


def test_whitespace_and_escaped_quotes():
    toks = ['{"lines": [{"drug" :  "', 'Dolo', ' \\"650\\"', '", "strength": "1"}, {"drug": "', 'Pan', '"}]}']
    text = "".join(toks)
    assert drug_confidence(toks, [-9.0, -0.2, -0.4, -9.0, -0.5, -9.0], text) == [math.exp(-0.3), math.exp(-0.5)]


def test_missing_drug_span_gives_zeros():
    text = '{"lines":[{"drug":""}]}'
    assert drug_confidence([text], [-0.1], text) == [0.0]


def test_dropped_line_does_not_shift_confidences():
    toks = ['{"lines":[{"drug":"', 'Bad', '","form":"tabs"},{"drug":"', 'Aa', '"},{"drug":"', 'Bb', '"}]}']
    text = "".join(toks)
    assert drug_confidence(toks, [-9.0, -0.1, -9.0, -0.2, -9.0, -0.4, -9.0], text) == [math.exp(-0.2), math.exp(-0.4)]
