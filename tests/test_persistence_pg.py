"""PostgreSQL에서 "주행 업로드 → 서버 종료 → 새 엔진으로 재시작 → 재분석" 흐름 (분담계획서 8절 3·4항).

서버가 STORAGE=postgres 설정으로 저장소를 **직접** 만들고 닫는 경로(main.lifespan)를 그대로 쓴다.
B의 server/storage_pg.py와 시험 전용 DB(TEST_DATABASE_URL)가 있을 때만 돈다. 시험마다 테이블을 지운다.
    $env:TEST_DATABASE_URL = "postgresql://journey:비밀번호@localhost:5432/journey_test"
"""
import importlib.util
import os
from pathlib import Path

import pytest

PG_URL = os.environ.get("TEST_DATABASE_URL", "").strip()
pytestmark = [pytest.mark.skipif(not PG_URL, reason="TEST_DATABASE_URL이 없어 건너뜀"),
              pytest.mark.skipif(importlib.util.find_spec("server.storage_pg") is None,
                                 reason="server/storage_pg.py(B) 없음")]

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def settings():
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("fastapi")
    with psycopg.connect(PG_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS reports, trips, users CASCADE")
    from server.config import Settings
    return Settings(storage="postgres", database_url=PG_URL)


def _demo():
    spec = importlib.util.spec_from_file_location("demo_reanalyze", ROOT / "run" / "demo_reanalyze.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_restart_keeps_trip_and_reanalyze_with_new_engine(settings, trip_upload, validate_report, capsys):
    from fastapi.testclient import TestClient

    from engine.fake import FakeEngine
    from server.main import create_app
    from tests.test_demo_reanalyze import FakeEngineV1, client_call

    H = {"X-Dev-User": "demo-user"}
    with TestClient(create_app(settings, engine=FakeEngine())) as c:      # 1) 이전 엔진 서버
        assert c.get("/v1/health").json()["storage"] == "postgres"
        tid = c.post("/v1/trips", json=trip_upload, headers=H).json()["trip_id"]
    # 서버 종료: lifespan이 연결 풀을 닫았다

    with TestClient(create_app(settings, engine=FakeEngineV1())) as c:    # 2) 새 엔진으로 재시작
        lst = c.get("/v1/trips", headers=H).json()["trips"]
        assert [t["trip_id"] for t in lst] == [tid] and lst[0]["engine_version"] == "fake"   # 기록이 남아 있음
        assert _demo().main(["--trip-id", tid], call=client_call(c)) == 0                  # 3) 재분석 시연
        out = capsys.readouterr().out
        assert "fake  →  fake-v1" in out and "저장소가 memory" not in out
        one = c.get(f"/v1/trips/{tid}", headers=H).json()
        assert [r["engine_version"] for r in one["reports"]] == ["fake", "fake-v1"]
        validate_report(one["report"])
        assert one["report"]["engine_version"] == "fake-v1"

    with TestClient(create_app(settings, engine=FakeEngineV1())) as c:    # 한 번 더 재시작해도 그대로
        assert c.get("/v1/trips", headers=H).json()["trips"][0]["engine_version"] == "fake-v1"
        assert c.delete("/v1/me", headers=H).status_code == 204
        assert c.get("/v1/trips", headers=H).json()["trips"] == []


def test_engine_v0_trip_survives_restart(settings, tmp_path_factory, validate_report):
    """엔진 v0(가짜 데이터)로 올린 주행의 LINK_ID 열이 DB를 거쳐도 그대로라, 재시작 뒤 재분석이 같은 결과를 낸다."""
    for mod in ("shapely", "pyogrio", "pyproj", "sklearn", "geopandas"):
        pytest.importorskip(mod)
    from fastapi.testclient import TestClient

    from engine.interface import load_engine
    from server.main import create_app
    from tests.tools.simulate_trip import simulate_points
    from tests.tools.synthetic_data import build, l_route

    d = tmp_path_factory.mktemp("syn")
    info = build(d)
    eng = load_engine("v0", d)
    trip = simulate_points(eng, l_route(info))

    with TestClient(create_app(settings, engine=eng)) as c:
        r = c.post("/v1/trips", json=trip)
        assert r.status_code == 200, r.text
        tid, first = r.json()["trip_id"], r.json()["report"]
    with TestClient(create_app(settings, engine=load_engine("v0", d))) as c:   # 재시작(엔진 다시 로드)
        r = c.post(f"/v1/trips/{tid}/reanalyze")
        assert r.status_code == 200, r.text
        again = r.json()["report"]
        validate_report(again)
    for k in ("generated_at",):
        first.pop(k), again.pop(k)
    assert again == first   # 링크열이 그대로 저장·복원되어 같은 리포트
