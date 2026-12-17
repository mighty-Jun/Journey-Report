import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CONTRACTS = ROOT / "contracts"


@pytest.fixture(scope="session")
def report_schema():
    return json.loads((CONTRACTS / "report.schema.json").read_text(encoding="utf-8"))


@pytest.fixture(scope="session")
def validate_report(report_schema):
    import jsonschema
    v = jsonschema.Draft202012Validator(report_schema, format_checker=jsonschema.FormatChecker())

    def _check(rep):
        errs = sorted(v.iter_errors(rep), key=lambda e: list(e.path))
        assert not errs, "\n".join(f"{list(e.path)}: {e.message}" for e in errs[:10])
    return _check


@pytest.fixture
def trip_upload():
    return json.loads((CONTRACTS / "trip_upload.example.json").read_text(encoding="utf-8"))
