from rxreader.schema import Prescription


def test_schema_has_no_personal_fields():
    s = str(Prescription.model_json_schema()).lower()
    for word in ("patient", "doctor", "name\"", "age", "phone", "address"):
        assert word not in s
