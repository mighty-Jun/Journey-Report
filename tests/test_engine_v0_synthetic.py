"""엔진 v0를 소형 가짜 데이터(tests/tools/synthetic_data.py)로 끝까지 돌리는 시험.

실데이터(1.6GB) 없이 엔진 v0 코드 경로(로드 → 맵매칭 → 리포트 → 서버 업로드·GPX·재분석)를 확인한다.
리포트 내용은 난수 모델이라 의미가 없고, 오류 없음·맵매칭 복원·계약 준수·위치정보 원칙만 본다.
엔진 패키지(engine/requirements-v0.txt)가 없으면 건너뛴다.
"""
import json
import logging
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone

import pytest

for mod in ("shapely", "pyogrio", "pyproj", "sklearn", "geopandas", "joblib"):
    pytest.importorskip(mod)

from engine.interface import EngineError, load_engine  # noqa: E402
from tests.tools.simulate_trip import shortest_route, simulate_points  # noqa: E402
from tests.tools.synthetic_data import build, l_route  # noqa: E402


@pytest.fixture(scope="module")
def data(tmp_path_factory):
    d = tmp_path_factory.mktemp("synthetic_engine_data")
    return d, build(d)


@pytest.fixture(scope="module")
def engine(data):
    return load_engine("v0", data[0])   # 서버와 같은 경로(load_engine)로 불러온다


@pytest.fixture(scope="module")
def trip(engine, data):
    truth = l_route(data[1])
    return truth, simulate_points(engine, truth)


def _recall(engine, truth, ids):
    true_ids = {int(x) for x in engine.link_id[truth]}
    return len(set(ids) & true_ids) / len(true_ids), len(set(ids) & true_ids) / max(len(ids), 1)


def test_match_recovers_route(engine, trip):
    truth, t = trip
    ids = engine.match(t["points"])
    assert all(isinstance(x, int) and 10**9 <= x < 10**10 for x in ids)   # LINK_ID(10자리), 행 번호 아님
    rec, prec = _recall(engine, truth, ids)
    assert rec >= 0.9 and prec >= 0.9, (rec, prec)


def test_match_with_noise_and_bad_accuracy(engine, trip):
    truth, _ = trip
    t = simulate_points(engine, truth, noise_m=15.0, seed=3)
    for i, p in enumerate(t["points"]):
        if i % 10 == 0:               # 10점 중 1점은 정확도 나쁨(엔진이 50m 초과를 버려야 함)
            p["acc"], p["lat"] = 300.0, p["lat"] + 0.01
    rec, _ = _recall(engine, truth, engine.match(t["points"]))
    assert rec >= 0.8, rec


def test_match_ignores_point_order(engine, trip):
    truth, t = trip
    shuffled = list(reversed(t["points"]))   # 엔진이 t로 다시 정렬해야 한다
    assert engine.match(shuffled) == engine.match(t["points"])


def test_report_contract(engine, trip, validate_report):
    _, t = trip
    ids = engine.match(t["points"])
    rep = engine.report(ids, started_at=datetime.fromisoformat(t["started_at"]),
                        ended_at=datetime.fromisoformat(t["ended_at"]))
    validate_report(rep)
    assert rep["engine_version"] == engine.version and rep["summary"]["n_links"] == len(ids)
    assert rep["summary"]["duration_min"] == round((len(t["points"]) - 1) / 60)
    assert len(rep["sections"]) >= 1          # 사고가 잦은 가로줄을 지나므로 주의 구간이 있어야 한다
    for s in rep["sections"]:
        lon, lat = s["center"]
        assert 126 < lon < 128 and 37 < lat < 38   # GeoJSON 순서 [경도, 위도]
        for x in s["sentences"]:
            assert "%" not in x["text"] or x["kind"] == "risk", x   # 확률 % 문장 금지(분담계획 5절 5항)
    lon, lat = rep["route"]["coordinates"][0]
    assert 126 < lon < 128 and 37 < lat < 38


def test_report_without_times(engine, trip, validate_report):
    _, t = trip
    rep = engine.report(engine.match(t["points"]))
    validate_report(rep)
    assert rep["summary"]["duration_min"] is None   # 시각을 모르면 비운다(앱은 숨김)


def test_report_is_stateless_under_concurrency(engine, trip):
    """여러 요청이 동시에 불러도 결과가 같아야 한다(엔진은 요청 중 내부 상태를 바꾸지 않는다)."""
    _, t = trip
    ids = engine.match(t["points"])

    def run(_):
        r = engine.report(ids)
        r.pop("generated_at")
        return json.dumps(r, ensure_ascii=False, sort_keys=True)

    with ThreadPoolExecutor(4) as ex:
        outs = list(ex.map(run, range(8)))
    assert len(set(outs)) == 1


def test_engine_errors(engine):
    with pytest.raises(EngineError) as e:
        engine.match([{"t": 0, "lat": 37.27, "lon": 127.01}, {"t": 1000, "lat": 37.27, "lon": 127.01}])
    assert e.value.code == "too_short"
    with pytest.raises(EngineError) as e:   # 도로망 밖
        engine.match([{"t": i * 1000, "lat": 35.0 + i * 0.001, "lon": 129.0} for i in range(30)])
    assert e.value.code == "match_failed"
    with pytest.raises(EngineError) as e:   # 도로망에 없는 LINK_ID
        engine.report([1234567890])
    assert e.value.code == "match_failed"
    with pytest.raises(EngineError) as e:
        engine.report([])
    assert e.value.code == "too_short"


def test_error_messages_have_no_coordinates(engine):
    """엔진 오류 메시지는 서버가 로그·응답에 쓸 수 있으므로 좌표가 들어가면 안 된다."""
    cases = [[{"t": 0, "lat": 37.271234, "lon": 127.011234}] * 2,
             [{"t": i * 1000, "lat": 35.123456 + i * 0.001, "lon": 129.123456} for i in range(30)]]
    for pts in cases:
        with pytest.raises(EngineError) as e:
            engine.match(pts)
        assert not re.search(r"\d{2,3}\.\d{3,}", e.value.message), e.value.message


def test_simulate_trip_shortest_route(engine, data):
    rows = shortest_route(engine, data[0], (37.262, 127.002), (37.278, 127.018))
    assert len(rows) >= 5
    t = simulate_points(engine, rows)
    rec, _ = _recall(engine, rows, engine.match(t["points"]))
    assert rec >= 0.9


def test_regression_tool_fake_vs_v0(engine, trip):
    """회귀 시험 도구가 엔진 v0에서도 돈다(가짜 → v0 교체를 흉내)."""
    from engine.fake import FakeEngine
    from tests.tools import engine_regression as er

    _, t = trip
    trips = [("sim01", {"points": t["points"], "started_at": datetime.fromisoformat(t["started_at"]),
                        "ended_at": datetime.fromisoformat(t["ended_at"])})]
    a, b = er.run_engine(FakeEngine(), trips), er.run_engine(engine, trips)
    assert b["trips"]["sim01"]["ok"], b
    rows, problems = er.diff(a, b, max_slowdown=1e9)   # 가짜 엔진은 0초라 배수 비교는 뺀다
    assert problems == [] and rows[0]["match_changed"]


# ---------------------------------------------------------------- 서버까지 (ENGINE=v0와 같은 처리)
def _gpx(points) -> bytes:
    pts = "".join(f'<trkpt lat="{p["lat"]}" lon="{p["lon"]}"><time>'
                  f'{datetime.fromtimestamp(p["t"] / 1000, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}</time></trkpt>'
                  for p in points)
    return (f'<?xml version="1.0" encoding="UTF-8"?><gpx version="1.1" creator="t" xmlns="http://www.topografix.com/GPX/1/1">'
            f"<trk><trkseg>{pts}</trkseg></trk></gpx>").encode()


def test_server_flow_with_engine_v0(engine, trip, validate_report, caplog):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient

    from server.config import Settings
    from server.main import create_app
    from server.storage import MemoryStorage

    _, t = trip
    storage = MemoryStorage()
    caplog.set_level(logging.DEBUG)
    with TestClient(create_app(Settings(), engine=engine, storage=storage)) as c:
        h = c.get("/v1/health").json()
        assert h["engine_version"] == "v0-2026.11" and h["network_version"] == "2026-09-14"

        r = c.post("/v1/trips", json=t)
        assert r.status_code == 200, r.text
        tid = r.json()["trip_id"]
        validate_report(r.json()["report"])

        r = c.post("/v1/trips/gpx", files={"file": ("trip.gpx", _gpx(t["points"]), "application/gpx+xml")})
        assert r.status_code == 200, r.text
        validate_report(r.json()["report"])

        lst = c.get("/v1/trips").json()["trips"]
        assert len(lst) == 2 and all(x["n_sections"] >= 1 for x in lst)
        assert lst[0]["distance_m"] > 1000

        r = c.post(f"/v1/trips/{tid}/reanalyze")
        assert r.status_code == 200, r.text
        assert len(c.get(f"/v1/trips/{tid}").json()["reports"]) == 2

        r = c.post("/v1/trips", json={**t, "points": t["points"][:3]})
        assert r.status_code == 422 and r.json()["error"]["code"] == "too_short"

    # 저장된 것: 링크열·리포트뿐(원본 점 없음) / 로그: 좌표로 보이는 값 없음(분담계획 7.3)
    stored = storage.get_trip("x", tid)
    assert stored is None   # 다른 사용자로는 보이지 않는다
    for rec in caplog.records:
        msg = rec.getMessage()
        assert not re.search(r"3[3-8]\.\d{4,}|12[4-9]\.\d{4,}", msg), msg
