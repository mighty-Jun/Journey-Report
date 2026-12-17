"""계약 시험 (분담계획서 4.6). 엔진을 바꿀 때 출력이 이 시험을 통과해야 한다."""
import copy
import json
from datetime import datetime

import jsonschema
import pytest

from engine.fake import FakeEngine
from server.schemas import TripUpload
from tests.conftest import CONTRACTS


def test_example_report_matches_schema(validate_report):
    validate_report(json.loads((CONTRACTS / "report.example.json").read_text(encoding="utf-8")))


def test_fake_engine_output_matches_schema(validate_report, trip_upload):
    eng = FakeEngine()
    ids = eng.match(trip_upload["points"])
    s, e = (datetime.fromisoformat(trip_upload[k]) for k in ("started_at", "ended_at"))
    rep = eng.report(ids, started_at=s, ended_at=e)
    validate_report(rep)
    assert rep["engine_version"] == "fake"
    assert rep["summary"]["duration_min"] == 32


def test_empty_sections_allowed(validate_report):
    rep = FakeEngine().report([1], context={"fake_empty": True})
    assert rep["sections"] == []
    validate_report(rep)


def test_schema_rejects_lat_lon_swapped(report_schema):
    rep = json.loads((CONTRACTS / "report.example.json").read_text(encoding="utf-8"))
    bad = copy.deepcopy(rep)
    bad["sections"][0]["center"] = [37.28, 127.01]   # 위도·경도 순서가 뒤바뀌면 위도 127은 범위 밖
    with pytest.raises(jsonschema.ValidationError):
        jsonschema.validate(bad, report_schema)


def test_unknown_fields_are_allowed(validate_report):
    """필드 추가는 하위 호환(4.6)."""
    rep = FakeEngine().report([1])
    rep["new_field"] = {"x": 1}
    rep["sections"][0]["sentences"].append({"kind": "brand_new_kind", "text": "새 문장"})
    validate_report(rep)


def test_trip_upload_example_parses(trip_upload):
    up = TripUpload.model_validate(trip_upload)
    assert len(up.points) == 5
    assert up.points[2].hdg is None


def test_engine_constants_match_risk_core():
    """engine/v0/constants.py 사본이 scripts/ml/risk_core.py와 같은지(risk_core를 실행하지 않고 원문만 읽는다)."""
    import ast
    from engine.v0 import constants

    src = (CONTRACTS.parent / "scripts/ml/risk_core.py").read_text(encoding="utf-8")
    vals = {}
    for node in ast.parse(src).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            if node.targets[0].id in ("TYPES", "CTX", "ROAD_CLASS"):
                vals[node.targets[0].id] = ast.literal_eval(node.value)
    assert vals["TYPES"] == constants.TYPES
    assert vals["CTX"] == constants.CTX
    assert vals["ROAD_CLASS"] == constants.ROAD_CLASS
