"""API 종단 시험 (FastAPI TestClient). fastapi·httpx가 설치된 환경에서 돈다."""
import io
import json

import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from engine.fake import FakeEngine  # noqa: E402
from server.config import Settings  # noqa: E402
from server.main import create_app  # noqa: E402
from server.storage import MemoryStorage  # noqa: E402


@pytest.fixture
def client():
    app = create_app(Settings(), engine=FakeEngine(), storage=MemoryStorage())
    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/v1/health")
    assert r.status_code == 200 and r.json()["engine_version"] == "fake"


def test_trip_flow(client, trip_upload, validate_report):
    r = client.post("/v1/trips", json=trip_upload)
    assert r.status_code == 200, r.text
    body = r.json()
    validate_report(body["report"])
    tid = body["trip_id"]
    assert body["started_at"].startswith(trip_upload["started_at"][:16])   # 저장된 주행 시작 시각을 돌려준다(12/6)

    lst = client.get("/v1/trips").json()["trips"]
    assert lst[0]["trip_id"] == tid and lst[0]["n_sections"] == 2

    one = client.get(f"/v1/trips/{tid}").json()
    assert "link_ids" not in one and one["report"]["engine_version"] == "fake"

    assert client.post(f"/v1/trips/{tid}/reanalyze").status_code == 200
    assert len(client.get(f"/v1/trips/{tid}").json()["reports"]) == 2

    assert client.get("/v1/trips", headers={"X-Dev-User": "other"}).json()["trips"] == []
    assert client.delete(f"/v1/trips/{tid}").status_code == 204
    r = client.get(f"/v1/trips/{tid}")
    assert r.status_code == 404 and r.json()["error"]["code"] == "not_found"


def test_validation_error_hides_input(client, trip_upload):
    bad = json.loads(json.dumps(trip_upload))
    bad["points"][0]["lat"] = 137.27512
    r = client.post("/v1/trips", json=bad)
    assert r.status_code == 422
    assert r.json()["error"]["code"] == "invalid_request" and "137.27512" not in r.text


def test_too_short(client, trip_upload):
    trip_upload["points"] = trip_upload["points"][:1]
    r = client.post("/v1/trips", json=trip_upload)
    assert r.status_code == 422 and r.json()["error"]["code"] == "too_short"


def test_gpx_upload(client):
    from tests.test_parts import GPX
    r = client.post("/v1/trips/gpx", files={"file": ("a.gpx", io.BytesIO(GPX), "application/gpx+xml")})
    assert r.status_code == 200, r.text
    # 응답의 started_at = GPX의 가장 이른 시각(앱이 리포트 제목으로 쓴다, 12/6)
    from datetime import datetime, timezone
    assert datetime.fromisoformat(r.json()["started_at"]) == datetime(2026, 11, 20, 23, 10, 1, tzinfo=timezone.utc)
    r = client.post("/v1/trips/gpx", files={"file": ("a.gpx", io.BytesIO(b"nope"), "application/gpx+xml")})
    assert r.status_code == 400 and r.json()["error"]["code"] == "invalid_gpx"


def test_consent_and_delete_me(client, trip_upload):
    r = client.post("/v1/me/consent", json={"version": "2026-11-v1"})
    assert r.status_code == 200 and r.json()["consent_version"] == "2026-11-v1"
    client.post("/v1/trips", json=trip_upload)
    assert client.delete("/v1/me").status_code == 204
    assert client.get("/v1/trips").json()["trips"] == []


def test_preview_unavailable(client):
    r = client.post("/v1/preview", json={"origin": {"lat": 37.5, "lon": 127.0}, "dest": {"lat": 37.51, "lon": 127.02}})
    assert r.status_code == 503 and r.json()["error"]["code"] == "preview_unavailable"


def test_map_page_and_example(client):
    r = client.get("/v1/map")
    assert r.status_code == 200 and "renderReport" in r.text
    assert client.get("/v1/map/example.json").json()["schema_version"] == 1


def test_firebase_mode_requires_token():
    """firebase-admin 없이: dev로 띄운 뒤 인증 모드와 검증기만 바꿔 끼운다."""
    from server.errors import ApiError

    def verifier(tok):
        if tok != "good":
            raise ApiError("unauthorized")
        return "uid-1"

    app = create_app(Settings(), engine=FakeEngine(), storage=MemoryStorage())
    with TestClient(app) as c:
        app.state.settings.auth_mode = "firebase"
        app.state.verifier = verifier
        assert c.get("/v1/trips").status_code == 401
        assert c.get("/v1/trips", headers={"Authorization": "Bearer bad"}).status_code == 401
        assert c.get("/v1/trips", headers={"Authorization": "Bearer good"}).status_code == 200
        assert c.get("/v1/health").status_code == 200


def test_unexpected_error_does_not_leak(trip_upload, caplog):
    class Broken(FakeEngine):
        def match(self, points):
            raise RuntimeError(f"bad point {points[0]['lat']}")   # 메시지에 좌표가 섞인 예외

    app = create_app(Settings(), engine=Broken(), storage=MemoryStorage())
    with TestClient(app) as c:
        r = c.post("/v1/trips", json=trip_upload)
    assert r.status_code == 500 and r.json()["error"]["code"] == "internal_error"
    assert "RuntimeError" in caplog.text and str(trip_upload["points"][0]["lat"]) not in caplog.text
