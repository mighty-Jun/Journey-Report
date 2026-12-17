"""저장소 시험 (B). 같은 시험을 MemoryStorage와 PostgresStorage에 똑같이 돌려, 두 구현이 같은 결과를 내는지 본다.

PostgreSQL 쪽은 TEST_DATABASE_URL이 있을 때만 돈다. **시험 전용 DB**를 쓸 것 — 시험마다 테이블을 지우고 새로 만든다.
    $env:TEST_DATABASE_URL = "postgresql://journey:비밀번호@localhost:5432/journey_test"
    pytest tests\\test_storage_pg.py -v
"""
from __future__ import annotations

import os
from datetime import datetime, timedelta, timezone

import pytest

from server.storage import MemoryStorage

KST = timezone(timedelta(hours=9))
PG_URL = os.environ.get("TEST_DATABASE_URL", "").strip()
LINKS = [5_000_000_001, 5_000_000_002, 9_999_999_999]   # 10자리 LINK_ID (int4 범위를 넘는 값 포함)


def _report(n_sections: int, version: str = "fake") -> dict:
    return {"schema_version": 1, "engine_version": version, "summary": {"distance_km": 1.2},
            "sections": [{"id": f"s{i}"} for i in range(n_sections)], "notices": []}


def _pg_storage():
    psycopg = pytest.importorskip("psycopg")
    pytest.importorskip("psycopg_pool")
    with psycopg.connect(PG_URL, autocommit=True) as conn:
        conn.execute("DROP TABLE IF EXISTS reports, trips, users CASCADE")
    from server.storage_pg import PostgresStorage
    return PostgresStorage(PG_URL)


@pytest.fixture(params=["memory", "postgres"])
def st(request):
    if request.param == "memory":
        yield MemoryStorage()
        return
    if not PG_URL:
        pytest.skip("TEST_DATABASE_URL이 없어 PostgreSQL 시험은 건너뜀")
    s = _pg_storage()
    yield s
    s.close()


def _trip(st, user, start_hour=8, links=LINKS):
    start = datetime(2026, 11, 20, start_hour, 0, tzinfo=KST)
    return st.save_trip(user, started_at=start, ended_at=start + timedelta(minutes=30), distance_m=1234.5,
                        link_ids=links, network_version="2026-09-14")


# ---------------------------------------------------------------- 사용자
def test_user_is_created_once(st):
    a = st.get_or_create_user("firebase-uid-1")
    assert isinstance(a, str)
    assert st.get_or_create_user("firebase-uid-1") == a
    assert st.get_or_create_user("firebase-uid-2") != a


def test_consent(st):
    u = st.get_or_create_user("u1")
    assert st.get_consent(u) == (None, None)
    at = st.set_consent(u, "2026-11-v1")
    assert at.utcoffset() == timedelta(hours=9)
    version, got_at = st.get_consent(u)
    assert version == "2026-11-v1" and got_at == at


# ---------------------------------------------------------------- 주행·리포트
def test_save_and_get_trip(st):
    u = st.get_or_create_user("u1")
    tid = _trip(st, u)
    assert isinstance(tid, str)
    st.save_report(tid, engine_version="fake", schema_version=1, body=_report(2))

    t = st.get_trip(u, tid)
    assert t["trip_id"] == tid
    assert t["link_ids"] == LINKS                       # 큰 LINK_ID가 그대로 돌아온다
    assert t["distance_m"] == 1234.5
    assert t["network_version"] == "2026-09-14"
    assert t["started_at"] == datetime(2026, 11, 20, 8, 0, tzinfo=KST)
    assert t["report"] == _report(2)
    assert [r["engine_version"] for r in t["reports"]] == ["fake"]


def test_latest_report_wins(st):
    u = st.get_or_create_user("u1")
    tid = _trip(st, u)
    st.save_report(tid, engine_version="v0", schema_version=1, body=_report(1, "v0"))
    st.save_report(tid, engine_version="v1", schema_version=1, body=_report(3, "v1"))   # 재분석

    t = st.get_trip(u, tid)
    assert t["report"]["engine_version"] == "v1"
    assert [r["engine_version"] for r in t["reports"]] == ["v0", "v1"]

    (row,) = st.list_trips(u)
    assert row["n_sections"] == 3 and row["engine_version"] == "v1"


def test_list_trips_newest_first_and_empty_report(st):
    u = st.get_or_create_user("u1")
    old = _trip(st, u, start_hour=7)
    new = _trip(st, u, start_hour=9)
    st.save_report(old, engine_version="fake", schema_version=1, body=_report(2))
    rows = st.list_trips(u)
    assert [r["trip_id"] for r in rows] == [new, old]
    assert rows[0]["n_sections"] == 0 and rows[0]["engine_version"] is None   # 리포트가 아직 없는 주행
    assert set(rows[0]) == {"trip_id", "started_at", "ended_at", "distance_m", "n_sections", "engine_version", "created_at"}


def test_empty_sections_and_link_ids(st):
    u = st.get_or_create_user("u1")
    tid = _trip(st, u, links=[])
    st.save_report(tid, engine_version="fake", schema_version=1, body=_report(0))
    assert st.get_trip(u, tid)["link_ids"] == []
    assert st.list_trips(u)[0]["n_sections"] == 0


def test_other_user_cannot_see_or_delete(st):
    u1, u2 = st.get_or_create_user("u1"), st.get_or_create_user("u2")
    tid = _trip(st, u1)
    assert st.get_trip(u2, tid) is None
    assert st.list_trips(u2) == []
    assert st.delete_trip(u2, tid) is False
    assert st.get_trip(u1, tid) is not None


def test_delete_trip(st):
    u = st.get_or_create_user("u1")
    tid = _trip(st, u)
    st.save_report(tid, engine_version="fake", schema_version=1, body=_report(1))
    assert st.delete_trip(u, tid) is True
    assert st.get_trip(u, tid) is None and st.list_trips(u) == []
    assert st.delete_trip(u, tid) is False


def test_delete_user_removes_everything(st):
    u = st.get_or_create_user("u1")
    tid = _trip(st, u)
    st.save_report(tid, engine_version="fake", schema_version=1, body=_report(1))
    st.delete_user(u)
    assert st.get_trip(u, tid) is None and st.list_trips(u) == []
    assert st.get_or_create_user("u1") != u              # 다시 로그인하면 새 사용자


@pytest.mark.parametrize("bad", ["abc", "", "-1", "0", "99999999999999999999999", "1; DROP TABLE users"])
def test_bad_ids_are_not_found(st, bad):
    u = st.get_or_create_user("u1")
    if st.kind == "memory":
        pytest.skip("MemoryStorage는 uuid 문자열 id라 해당 없음")
    assert st.get_trip(u, bad) is None
    assert st.delete_trip(u, bad) is False
    assert st.list_trips(bad) == []
    assert st.get_consent(bad) == (None, None)


# ---------------------------------------------------------------- 좌표를 저장하지 않음 (7.3)
def test_no_coordinate_columns():
    from pathlib import Path
    sql = (Path(__file__).resolve().parents[1] / "server" / "schema.sql").read_text(encoding="utf-8").lower()
    for word in ("lat ", "lon ", "latitude", "longitude", "points", "geometry"):
        assert word not in sql, word


# ---------------------------------------------------------------- API 전체 흐름 (PostgreSQL)
@pytest.mark.skipif(not PG_URL, reason="TEST_DATABASE_URL이 없어 건너뜀")
def test_api_flow_on_postgres(trip_upload):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from engine.fake import FakeEngine
    from server.config import Settings
    from server.main import create_app

    storage = _pg_storage()
    try:
        with TestClient(create_app(Settings(), engine=FakeEngine(), storage=storage)) as c:
            assert c.get("/v1/health").json()["storage"] == "postgres"
            tid = c.post("/v1/trips", json=trip_upload).json()["trip_id"]
            assert c.get("/v1/trips").json()["trips"][0]["trip_id"] == tid
            assert "link_ids" not in c.get(f"/v1/trips/{tid}").json()
            assert c.post(f"/v1/trips/{tid}/reanalyze").status_code == 200
            assert len(c.get(f"/v1/trips/{tid}").json()["reports"]) == 2
            assert c.post("/v1/me/consent", json={"version": "2026-11-v1"}).status_code == 200
            assert c.get(f"/v1/trips/{tid}", headers={"X-Dev-User": "other"}).status_code == 404
            assert c.get("/v1/trips/not-a-number").status_code == 404
            assert c.delete(f"/v1/trips/{tid}").status_code == 204
            assert c.delete("/v1/me").status_code == 204
            assert c.get("/v1/trips").json()["trips"] == []
    finally:
        storage.close()
