"""GPX·TMAP·오류 형식·인증·구간 규칙 단위 시험."""
from datetime import datetime, timedelta, timezone

import pytest

from engine.v0.rules import segments
from server.auth import resolve_user
from server.errors import ApiError, validation_message
from server.gpx import GpxError, parse_gpx
from server.storage import MemoryStorage
from server.tmap import DailyQuota, densify, parse_route, _dist_m

KST = timezone(timedelta(hours=9))

GPX = b"""<?xml version="1.0" encoding="UTF-8"?>
<gpx version="1.1" creator="test" xmlns="http://www.topografix.com/GPX/1/1">
 <trk><trkseg>
  <trkpt lat="37.2752" lon="127.0093"><ele>40</ele><time>2026-11-20T23:10:02Z</time></trkpt>
  <trkpt lat="37.2751" lon="127.0092"><time>2026-11-20T23:10:01Z</time><extensions><speed>11.5</speed></extensions></trkpt>
  <trkpt lat="37.2753" lon="127.0095"><time>2026-11-20T23:10:03Z</time></trkpt>
  <trkpt lat="999" lon="127.0"><time>2026-11-20T23:10:04Z</time></trkpt>
 </trkseg></trk>
</gpx>"""


def test_gpx_parse_sorts_and_reads_time_speed():
    pts, s, e = parse_gpx(GPX)
    assert len(pts) == 3                                    # 범위 밖 점 제외
    assert [p["t"] for p in pts] == sorted(p["t"] for p in pts)
    assert pts[0]["lat"] == 37.2751 and pts[0]["spd"] == 11.5
    assert s == datetime(2026, 11, 20, 23, 10, 1, tzinfo=timezone.utc) and (e - s).total_seconds() == 2


def test_gpx_without_time():
    data = b'<gpx><rte><rtept lat="37.1" lon="127.1"/><rtept lat="37.2" lon="127.2"/></rte></gpx>'
    pts, s, e = parse_gpx(data)
    assert [p["t"] for p in pts] == [0, 1000] and s is None and e is None


@pytest.mark.parametrize("data", [b"not xml", b"<kml></kml>", b"<gpx></gpx>",
                                  b'<?xml version="1.0"?><!DOCTYPE gpx [<!ENTITY x "y">]><gpx>&x;</gpx>'])
def test_gpx_rejects(data):
    with pytest.raises(GpxError):
        parse_gpx(data)


def test_quota_resets_next_day():
    now = [datetime(2026, 11, 22, 23, 59, tzinfo=KST)]
    q = DailyQuota(1, clock=lambda: now[0])
    q.acquire()
    with pytest.raises(ApiError):
        q.acquire()
    now[0] = datetime(2026, 11, 23, 0, 1, tzinfo=KST)
    assert q.acquire() == 0


def test_quota_survives_restart(tmp_path):
    f = tmp_path / "logs" / "tmap_quota.json"
    clock = lambda: datetime(2026, 12, 3, 10, 0, tzinfo=KST)   # noqa: E731
    q = DailyQuota(3, clock=clock, state_file=f)
    q.acquire()
    q.acquire()
    q2 = DailyQuota(3, clock=clock, state_file=f)   # 서버 재시작 흉내
    assert q2.status() == {"limit": 3, "used": 2}
    assert q2.acquire() == 0
    with pytest.raises(ApiError):
        q2.acquire()
    import json
    assert json.loads(f.read_text(encoding="utf-8")) == {"day": "2026-12-03", "count": 3}   # 날짜·건수만


def test_quota_file_from_yesterday_resets(tmp_path):
    f = tmp_path / "q.json"
    f.write_text('{"day": "2026-12-02", "count": 800}', encoding="utf-8")
    q = DailyQuota(800, clock=lambda: datetime(2026, 12, 3, 0, 5, tzinfo=KST), state_file=f)
    assert q.status()["used"] == 0 and q.acquire() == 799


@pytest.mark.parametrize("text", ["not json", '{"day": "x"}', '{"count": 3}'])
def test_quota_broken_file_blocks_today(tmp_path, text):
    """카운터 파일이 깨지면 무료 한도를 넘길 위험보다 그날 미리보기를 막는 쪽을 택한다."""
    f = tmp_path / "q.json"
    f.write_text(text, encoding="utf-8")
    now = [datetime(2026, 12, 3, 9, 0, tzinfo=KST)]
    q = DailyQuota(5, clock=lambda: now[0], state_file=f)
    with pytest.raises(ApiError):
        q.acquire()
    now[0] = datetime(2026, 12, 4, 9, 0, tzinfo=KST)   # 다음 날에는 다시 쓸 수 있다
    assert q.acquire() == 4


def test_settings_quota_file_env(monkeypatch):
    from server.config import Settings
    monkeypatch.delenv("TMAP_QUOTA_FILE", raising=False)
    assert Settings.from_env().tmap_quota_file.name == "tmap_quota.json"
    monkeypatch.setenv("TMAP_QUOTA_FILE", "")
    assert Settings.from_env().tmap_quota_file is None


def test_parse_route_and_densify():
    resp = {"features": [{"geometry": {"type": "LineString", "coordinates": [[127.0, 37.5], [127.01, 37.5]]},
                          "properties": {"totalTime": 60, "totalDistance": 880}}]}
    coords, t, d = parse_route(resp)
    assert t == 60 and d == 880
    pts = densify(coords, step_m=20)
    gaps = [_dist_m((a["lon"], a["lat"]), (b["lon"], b["lat"])) for a, b in zip(pts, pts[1:])]
    assert max(gaps) <= 20.5 and pts[-1]["lon"] == pytest.approx(127.01)
    with pytest.raises(ApiError):
        parse_route({"features": []})


def test_validation_message_has_no_input_values():
    errs = [{"type": "less_than_equal", "loc": ("body", "points", 3, "lat"), "msg": "x", "input": 137.27512,
             "ctx": {"le": 90}}]
    msg = validation_message(errs)
    assert "points.3.lat" in msg and "137.27512" not in msg


def test_auth_dev_and_firebase():
    st = MemoryStorage()
    u = resolve_user(auth_mode="dev", dev_user="dev", storage=st, verifier=None, authorization=None, dev_header=None)
    assert u.firebase_uid == "dev"
    u2 = resolve_user(auth_mode="dev", dev_user="dev", storage=st, verifier=None, authorization=None, dev_header="tester2")
    assert u2.firebase_uid == "tester2" and u2.id != u.id
    with pytest.raises(ApiError) as e:
        resolve_user(auth_mode="firebase", dev_user="dev", storage=st, verifier=lambda t: "x", authorization=None, dev_header=None)
    assert e.value.status == 401
    u3 = resolve_user(auth_mode="firebase", dev_user="dev", storage=st, verifier=lambda t: "uid-" + t,
                      authorization="Bearer abc", dev_header="ignored")
    assert u3.firebase_uid == "uid-abc"


def test_segments_rule():
    #        0     1      2      3     4     5
    flag = [True, False, True, False, False, True]
    lens = [100, 200, 100, 200, 200, 100]
    # 0→2: 사이 200m(≤300) 이어짐. 2→5: 사이 400m(>300) 끊김
    assert segments(flag, lens) == [(0, 2), (5, 5)]
    assert segments([False, False], [1, 1]) == []
