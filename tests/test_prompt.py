from rxreader.extract.prompt import parse_output


def test_parse_fenced():
    p = parse_output('```json\n{"lines":[{"drug":"Dolo","strength":"650mg"}]}\n```')
    assert [l.drug for l in p.lines] == ["Dolo"]


def test_parse_truncated_returns_empty():
    assert parse_output('{"lines":[{"drug":"Dol').lines == []
    assert parse_output("").lines == []
    assert parse_output("[1,2]").lines == []
    assert parse_output('{"other":1}').lines == []


def test_parse_drops_bad_line_keeps_good():
    p = parse_output('{"lines":[{"drug":"A"},{"strength":"5mg"},{"drug":"B","form":"bogus"},"x",{"drug":"C"}]}')
    assert [l.drug for l in p.lines] == ["A", "C"]
