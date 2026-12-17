"""처리 흐름 시험 (FastAPI 없이). 가짜 엔진 + 메모리 저장소."""
import logging
from datetime import datetime, timedelta, timezone

import pytest

from engine.fake import FakeEngine
from server.errors import ApiError
from server.service import TripService, clean_points
from server.storage import MemoryStorage
from server.tmap import DailyQuota, TmapClient

KST = timezone(timedelta(hours=9))


def _dt(s):
    return datetime.fromisoformat(s)


@pytest.fixture
def svc():
    return TripService(FakeEngine(), MemoryStorage())


def _upload(svc, trip, uid="u1"):
    user = svc.storage.get_or_create_user(uid)
    res = svc.analyze_trip(user, points=trip["points"], started_at=_dt(trip["started_at"]), ended_at=_dt(trip["ended_at"]))
    return user, res


def _distinct(trip):
    """리포트 예시와 겹치지 않는 고유한 좌표로 바꾼 업로드(저장·로그 검사용)."""
    pts = [{**p, "lat": 36.1234567 + i * 1e-5, "lon": 128.7654321 + i * 1e-5} for i, p in enumerate(trip["points"])]
    return {**trip, "points": pts}


def test_upload_stores_links_and_report_only(svc, trip_upload, validate_report):
    trip_upload = _distinct(trip_upload)
    user, res = _upload(svc, trip_upload)
    validate_report(res["report"])
    trip = svc.storage.get_trip(user, res["trip_id"])
    assert trip["link_ids"] and all(isinstance(x, int) for x in trip["link_ids"])
    assert trip["distance_m"] == pytest.approx(12400)
    # 저장소 어디에도 원본 좌표가 없다
    stored = repr(svc.storage.__dict__)
    for p in trip_upload["points"]:
        assert str(p["lat"]) not in stored and str(p["lon"]) not in stored


def test_logs_have_no_coordinates(svc, trip_upload, caplog):
    trip_upload = _distinct(trip_upload)
    caplog.set_level(logging.DEBUG)
    _upload(svc, trip_upload)
    with pytest.raises(ApiError):
        svc.analyze_trip("x", points=trip_upload["points"][:1], started_at=None, ended_at=None)
    text = caplog.text
    assert "n_points=5" in text
    for p in trip_upload["points"]:
        assert str(p["lat"]) not in text and str(p["lon"]) not in text


def test_too_short(svc, trip_upload):
    with pytest.raises(ApiError) as e:
        _upload(svc, {**trip_upload, "points": trip_upload["points"][:1]})
    assert e.value.code == "too_short" and e.value.status == 422


def test_ended_before_started(svc, trip_upload):
    with pytest.raises(ApiError) as e:
        _upload(svc, {**trip_upload, "ended_at": "2026-11-20T07:00:00+09:00"})
    assert e.value.code == "invalid_request"


def test_clean_points_sorts_and_dedups():
    pts = [{"t": 3, "lat": 0, "lon": 0}, {"t": 1, "lat": 0, "lon": 0}, {"t": 1, "lat": 1, "lon": 1}]
    assert [p["t"] for p in clean_points(pts)] == [1, 3]


def test_list_get_delete_and_user_isolation(svc, trip_upload):
    u1, r1 = _upload(svc, trip_upload, "alice")
    u2, _ = _upload(svc, trip_upload, "bob")
    lst = svc.storage.list_trips(u1)
    assert [t["trip_id"] for t in lst] == [r1["trip_id"]]
    assert lst[0]["n_sections"] == 2
    assert svc.storage.get_trip(u2, r1["trip_id"]) is None          # 남의 주행은 못 본다
    assert svc.storage.delete_trip(u2, r1["trip_id"]) is False
    assert svc.storage.delete_trip(u1, r1["trip_id"]) is True
    assert svc.storage.list_trips(u1) == []


def test_reanalyze_adds_report_version(svc, trip_upload):
    user, res = _upload(svc, trip_upload)
    out = svc.reanalyze(user, res["trip_id"])
    assert out["trip_id"] == res["trip_id"]
    assert len(svc.storage.get_trip(user, res["trip_id"])["reports"]) == 2
    with pytest.raises(ApiError) as e:
        svc.reanalyze(user, "nope")
    assert e.value.code == "not_found"


def test_delete_user_cascades(svc, trip_upload):
    user, res = _upload(svc, trip_upload)
    svc.storage.delete_user(user)
    assert svc.storage.get_trip(user, res["trip_id"]) is None


def test_consent_required(trip_upload):
    svc = TripService(FakeEngine(), MemoryStorage(), require_consent=True)
    with pytest.raises(ApiError) as e:
        _upload(svc, trip_upload)
    assert e.value.code == "consent_required"
    user = svc.storage.get_or_create_user("u1")
    svc.storage.set_consent(user, "2026-11-v1")
    _upload(svc, trip_upload)


# ---------------------------------------------------------------- 미리보기
TMAP_RESP = {"type": "FeatureCollection", "features": [
    {"type": "Feature", "geometry": {"type": "Point", "coordinates": [127.0, 37.5]},
     "properties": {"totalDistance": 2500, "totalTime": 420}},
    {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[127.0, 37.5], [127.01, 37.5]]}, "properties": {}},
    {"type": "Feature", "geometry": {"type": "LineString", "coordinates": [[127.01, 37.5], [127.02, 37.51]]}, "properties": {}},
]}


def _tmap(limit=5, calls=None):
    def post(url, headers, body, timeout):
        if calls is not None:
            calls.append((headers["appKey"], body))
        return TMAP_RESP
    return TmapClient("KEY", DailyQuota(limit), "https://example.invalid/routes", post=post)


def test_preview_not_stored_and_tmap_outside_report(validate_report):
    storage = MemoryStorage()
    calls = []
    svc = TripService(FakeEngine(), storage, tmap=_tmap(calls=calls))
    out = svc.preview((37.5, 127.0), (37.51, 127.02))
    validate_report(out["report"])
    assert out["tmap"] == {"eta_min": 7, "distance_km": 2.5}
    assert "tmap" not in out["report"] and out["report"]["summary"]["duration_min"] is None
    assert storage._trips == {}                                   # 저장하지 않음
    assert calls[0][1]["startX"] == "127.0" and calls[0][1]["startY"] == "37.5"   # X=경도, Y=위도


def test_preview_quota():
    svc = TripService(FakeEngine(), MemoryStorage(), tmap=_tmap(limit=2))
    svc.preview((37.5, 127.0), (37.51, 127.02))
    svc.preview((37.5, 127.0), (37.51, 127.02))
    with pytest.raises(ApiError) as e:
        svc.preview((37.5, 127.0), (37.51, 127.02))
    assert e.value.code == "quota_exceeded" and e.value.status == 429


def test_preview_unavailable_without_key():
    with pytest.raises(ApiError) as e:
        TripService(FakeEngine(), MemoryStorage()).preview((37.5, 127.0), (37.51, 127.02))
    assert e.value.code == "preview_unavailable"
