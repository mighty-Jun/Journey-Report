"""날씨 조회(server/weather.py)와 엔진 context 전달(server/service.py) 시험. 기상청을 실제로 부르지 않는다."""
import logging
from datetime import datetime, timedelta, timezone

import pytest

from engine.fake import FakeEngine
from server.service import TripService
from server.storage import MemoryStorage
from server.weather import KmaAsosWeather, load_stations, make_weather, nearest_station, parse_asos_item

KST = timezone(timedelta(hours=9))
STATIONS = [(108, 37.57142, 126.9658), (127, 36.97045, 127.9525), (159, 35.10468, 129.03203)]   # 서울·충주·부산
NOW = datetime(2026, 12, 2, 21, 0, tzinfo=KST)
SECRET = "SERVICE-KEY-DO-NOT-LOG"


def _item(tm, **kw):
    base = {"tm": tm, "stnId": "127", "ta": "3.5", "rn": "", "ws": "2.1", "hm": "88", "ts": "1.0", "dsnw": "", "vs": "80"}
    base.update(kw)
    return base


def _resp(*items, code="00"):
    if code != "00":
        return {"response": {"header": {"resultCode": code, "resultMsg": "x"}}}
    return {"response": {"header": {"resultCode": "00"}, "body": {"items": {"item": list(items)}}}}


class FakeGet:
    def __init__(self, resp=None, exc=None):
        self.resp, self.exc, self.calls = resp, exc, []

    def __call__(self, url, params, timeout):
        self.calls.append(params)
        if self.exc:
            raise self.exc
        return self.resp


def _weather(get):
    return KmaAsosWeather(SECRET, STATIONS, get=get, clock=lambda: NOW)


# ---------------------------------------------------------------- 지점·값 변환
def test_nearest_station():
    assert nearest_station(STATIONS, 36.97, 127.87) == 127     # 교통대 충주캠퍼스
    assert nearest_station(STATIONS, 37.31, 126.95) == 108     # 의왕
    assert nearest_station(STATIONS, 35.2, 129.0) == 159


def test_load_stations(tmp_path):
    f = tmp_path / "stn.csv"
    f.write_text("﻿stn_id,stn_ko,stn_en,lon,lat\n108,서울,Seoul,126.9658,37.57142\n", encoding="utf-8")
    assert load_stations(f) == [(108, 37.57142, 126.9658)]


def test_parse_item_units_and_blanks():
    w = parse_asos_item(_item("2026-07-10 22:00", rn="2.5", vs="80", dsnw=""), datetime(2026, 7, 10, 22, tzinfo=KST))
    assert w == {"temp_c": 3.5, "ground_temp_c": 1.0, "humidity": 88.0, "wind_ms": 2.1, "visibility_m": 800.0,
                 "rain_mm": 2.5}   # 시정 10m 단위 → m, 빈 적설은 넣지 않음


@pytest.mark.parametrize("month,hour,expect", [
    (7, 22, 0.0),      # 여름: 빈 강수량 = 비 없음
    (12, 21, 0.0),     # 겨울 3시간 간격 시각(21시): 빈 값 = 비 없음
    (12, 22, None),    # 겨울 그 사이 시각: 알 수 없음 → 넘기지 않음
    (3, 1, None), (4, 1, 0.0), (11, 5, None), (10, 5, 0.0),
])
def test_blank_rain_by_season(month, hour, expect):
    when = datetime(2026, month, 10, hour, tzinfo=KST)
    w = parse_asos_item(_item(when.strftime("%Y-%m-%d %H:00"), rn=""), when)
    assert w.get("rain_mm") == expect


def test_parsed_names_match_engine_context():
    from engine.v1.context import WEATHER_RANGE
    when = datetime(2026, 7, 10, 22, tzinfo=KST)
    w = parse_asos_item(_item("2026-07-10 22:00", rn="1", dsnw="0.3"), when)
    assert set(w) == set(WEATHER_RANGE)
    assert all(WEATHER_RANGE[k][0] <= v <= WEATHER_RANGE[k][1] for k, v in w.items())


# ---------------------------------------------------------------- 조회
def test_lookup_floors_to_hour_and_picks_station():
    get = FakeGet(_resp(_item("2026-12-01 21:00", rn="1.2")))
    w = _weather(get).lookup(36.97, 127.87, datetime(2026, 12, 1, 21, 47, tzinfo=KST))
    assert w["rain_mm"] == 1.2 and w["temp_c"] == 3.5
    p = get.calls[0]
    assert (p["stnIds"], p["startDt"], p["startHh"], p["endDt"], p["endHh"]) == ("127", "20261201", "21", "20261201", "21")
    assert "lat" not in p and "lon" not in p and not any("36.97" in str(v) or "127.87" in str(v) for v in p.values())


def test_lookup_converts_other_timezones_to_kst():
    get = FakeGet(_resp(_item("2026-12-01 21:00")))
    _weather(get).lookup(36.97, 127.87, datetime(2026, 12, 1, 12, 30, tzinfo=timezone.utc))
    assert get.calls[0]["startHh"] == "21"


def test_today_is_not_requested():
    get = FakeGet(_resp(_item("2026-12-02 09:00")))
    assert _weather(get).lookup(36.97, 127.87, datetime(2026, 12, 2, 9, 10, tzinfo=KST)) is None
    assert get.calls == []   # 전날 자료까지만 제공 → 부르지 않는다


@pytest.mark.parametrize("get", [
    FakeGet(exc=TimeoutError("timed out https://x?serviceKey=" + SECRET)),
    FakeGet(_resp(code="03")), FakeGet(_resp(code="99")),
    FakeGet({"unexpected": True}), FakeGet(_resp(_item("2026-12-01 20:00"))),
])
def test_failures_return_none_and_do_not_log_secrets(get, caplog):
    with caplog.at_level(logging.INFO):
        assert _weather(get).lookup(36.9697612, 127.8713377, datetime(2026, 12, 1, 21, 5, tzinfo=KST)) is None
    assert SECRET not in caplog.text and "36.9697612" not in caplog.text and "127.8713377" not in caplog.text


def test_success_is_cached_failure_is_not():
    get = FakeGet(_resp(_item("2026-12-01 21:00")))
    w = _weather(get)
    when = datetime(2026, 12, 1, 21, 5, tzinfo=KST)
    a = w.lookup(36.97, 127.87, when)
    a["temp_c"] = 99   # 돌려받은 값을 고쳐도 캐시는 그대로
    assert w.lookup(36.971, 127.871, when + timedelta(minutes=20))["temp_c"] == 3.5
    assert len(get.calls) == 1
    bad = FakeGet(exc=TimeoutError())
    w2 = _weather(bad)
    w2.lookup(36.97, 127.87, when), w2.lookup(36.97, 127.87, when)
    assert len(bad.calls) == 2


def test_make_weather(tmp_path):
    assert make_weather("off", service_key=None, stations_file=None) is None
    with pytest.raises(ValueError):
        make_weather("kma_asos", service_key=None, stations_file=None)
    with pytest.raises(ValueError):
        make_weather("kma_asos", service_key="k", stations_file=tmp_path / "none.csv")
    f = tmp_path / "stn.csv"
    f.write_text("stn_id,stn_ko,stn_en,lon,lat\n108,서울,Seoul,126.9658,37.57142\n", encoding="utf-8")
    assert make_weather("kma_asos", service_key="k", stations_file=f).kind == "kma_asos"


# ---------------------------------------------------------------- 서비스: 엔진 context 전달
class RecordingEngine(FakeEngine):
    """받은 context를 기록하고, 엔진 v1처럼 리포트 conditions.weather에 받은 날씨를 적는다."""

    def __init__(self):
        super().__init__()
        self.contexts = []

    def report(self, link_ids, *, started_at=None, ended_at=None, context=None):
        self.contexts.append(context)
        rep = super().report(link_ids, started_at=started_at, ended_at=ended_at, context=context)
        rep["conditions"] = {"weather": dict((context or {}).get("weather") or {})}
        return rep


class StubWeather:
    kind = "stub"

    def __init__(self, result=None, exc=None):
        self.result, self.exc, self.calls = result, exc, []

    def lookup(self, lat, lon, when):
        self.calls.append((lat, lon, when))
        if self.exc:
            raise self.exc
        return self.result


def _upload(svc, trip, **kw):
    user = svc.storage.get_or_create_user("u1")
    start, end = datetime.fromisoformat(trip["started_at"]), datetime.fromisoformat(trip["ended_at"])
    res = svc.analyze_trip(user, points=trip["points"], started_at=kw.get("started_at", start),
                           ended_at=kw.get("ended_at", end))
    return user, res


def test_upload_passes_weather_for_mid_time_and_mid_point(trip_upload):
    eng, wx = RecordingEngine(), StubWeather({"rain_mm": 2.0, "temp_c": 4.0})
    svc = TripService(eng, MemoryStorage(), weather=wx)
    _upload(svc, trip_upload)
    assert eng.contexts == [{"weather": {"rain_mm": 2.0, "temp_c": 4.0}}]
    lat, lon, when = wx.calls[0]
    pts = sorted(trip_upload["points"], key=lambda p: p["t"])
    assert (lat, lon) == (pts[len(pts) // 2]["lat"], pts[len(pts) // 2]["lon"])
    start, end = datetime.fromisoformat(trip_upload["started_at"]), datetime.fromisoformat(trip_upload["ended_at"])
    assert when == start + (end - start) / 2


def test_upload_without_weather_source_or_result_passes_no_context(trip_upload):
    eng = RecordingEngine()
    _upload(TripService(eng, MemoryStorage()), trip_upload)
    _upload(TripService(eng, MemoryStorage(), weather=StubWeather(None)), trip_upload)
    assert eng.contexts == [None, None]


def test_weather_failure_does_not_fail_upload(trip_upload, caplog):
    eng = RecordingEngine()
    svc = TripService(eng, MemoryStorage(), weather=StubWeather(exc=RuntimeError("lat=36.1234567")))
    with caplog.at_level(logging.INFO):
        _, res = _upload(svc, trip_upload)
    assert res["trip_id"] and eng.contexts == [None]
    assert "36.1234567" not in caplog.text


def test_no_start_time_skips_lookup(trip_upload):
    wx = StubWeather({"rain_mm": 0.0})
    _upload(TripService(RecordingEngine(), MemoryStorage(), weather=wx), trip_upload, started_at=None, ended_at=None)
    assert wx.calls == []


def test_reanalyze_reuses_weather_written_in_previous_report(trip_upload):
    eng, wx = RecordingEngine(), StubWeather({"rain_mm": 2.0})
    svc = TripService(eng, MemoryStorage(), weather=wx)
    user, res = _upload(svc, trip_upload)
    svc.reanalyze(user, res["trip_id"])
    assert eng.contexts[1] == {"weather": {"rain_mm": 2.0}}
    assert len(wx.calls) == 1   # 다시 조회하지 않음


def test_reanalyze_fetches_when_previous_report_had_no_weather(trip_upload):
    """당일 주행은 날씨를 못 받는다 → 다음 날 재분석하면 리포트 경로 가운데 지점으로 조회해 채운다."""
    eng, wx = RecordingEngine(), StubWeather(None)
    svc = TripService(eng, MemoryStorage(), weather=wx)
    user, res = _upload(svc, trip_upload)
    wx.result = {"rain_mm": 0.0, "temp_c": -1.0}
    out = svc.reanalyze(user, res["trip_id"])
    assert eng.contexts == [None, {"weather": {"rain_mm": 0.0, "temp_c": -1.0}}]
    lat, lon, _ = wx.calls[1]
    coords = res["report"]["route"]["coordinates"]
    assert [lon, lat] == list(coords[len(coords) // 2][:2])
    assert out["report"]["conditions"]["weather"] == {"rain_mm": 0.0, "temp_c": -1.0}


def test_health_reports_weather_mode(trip_upload):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from server.config import Settings
    from server.main import create_app
    with TestClient(create_app(Settings(), engine=FakeEngine(), storage=MemoryStorage())) as c:
        assert c.get("/v1/health").json()["weather"] == "off"
    with TestClient(create_app(Settings(), engine=FakeEngine(), storage=MemoryStorage(), weather=StubWeather())) as c:
        assert c.get("/v1/health").json()["weather"] == "stub"
