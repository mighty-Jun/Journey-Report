"""엔진 v1 실데이터 시험. ENGINE_DATA_DIR이 있고 무거운 라이브러리가 설치된 PC(모델 담당 PC 등)에서만 돈다.

  ENGINE_DATA_DIR=<데이터 루트> pytest tests/test_engine_v1.py -s
"""
import os
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

DATA = os.environ.get("ENGINE_DATA_DIR")
pytestmark = pytest.mark.skipif(not DATA, reason="ENGINE_DATA_DIR 없음")
KST = timezone(timedelta(hours=9))
WEAK_TYPES = ("측면 충돌", "차량 간 기타")   # 기준 미달 유형(검증결과 19절) — v1에서는 문장이 나오면 안 된다


@pytest.fixture(scope="module")
def engine():
    from engine.v1.engine import EngineV1
    return EngineV1(Path(DATA))


@pytest.fixture(scope="module")
def sim(engine):
    from tests.tools.simulate_trip import shortest_route, simulate_points
    # 짧은 시험 경로: 수원역 부근 → 의왕캠퍼스 (v0 시험과 같은 경로)
    truth = shortest_route(engine, Path(DATA), (37.2660, 127.0000), (37.314533, 126.953987))
    return truth, simulate_points(engine, truth)


@pytest.fixture(scope="module")
def ids(engine, sim):
    return engine.match(sim[1]["points"])


def _texts(rep, kind=None):
    return [x["text"] for s in rep["sections"] for x in s["sentences"] if kind is None or x["kind"] == kind]


def test_match_recovers_route(engine, sim, ids):
    truth, _ = sim
    true_ids = {int(x) for x in engine.link_id[truth]}
    got = set(ids)
    L = dict(zip(engine.link_id[truth].tolist(), engine.length[truth].tolist()))
    len_rec = sum(L[i] for i in got & true_ids) / sum(L.values())
    print(f"\n링크 {len(ids)}개, 개수 재현율 {len(got & true_ids) / len(true_ids):.3f}, 길이 재현율 {len_rec:.3f}")
    assert all(isinstance(x, int) and x >= 10**9 for x in ids)
    assert len_rec > 0.95


def test_sigma_adapt_only_for_large_noise(engine, sim):
    """v1.4: 보통의 GPS(8m)는 다시 매칭하지 않아 v1.3과 같고, 큰 잡음(25m)은 σ를 추정해 다시 매칭하며 옆길이 줄어든다."""
    from tests.tools.simulate_trip import simulate_points
    truth = sim[0]
    r = engine.match_points(sim[1]["points"], detail=True)
    assert not r["rematched"] and r["sigma"] < 15.0
    assert (r["rows"] == r["rows_fixed"]).all()
    assert (engine.match_points(sim[1]["points"], adapt=False) == r["rows"]).all()

    big = engine.match_points(simulate_points(engine, truth, noise_m=25.0, seed=11)["points"], detail=True)
    print(f"\n25m 잡음: σ 추정 {big['sigma']:.1f}m")
    assert big["rematched"] and 18.0 < big["sigma"] < 35.0
    L, ts = engine.length, set(int(x) for x in truth)

    def precision(rows):
        got = set(int(x) for x in rows if x >= 0)
        return L[list(got & ts)].sum() / L[list(got)].sum()
    print(f"길이 정밀도 v1.3 {precision(big['rows_fixed']):.3f} → v1.4 {precision(big['rows']):.3f}")
    assert precision(big["rows"]) > precision(big["rows_fixed"])


def test_far_stray_points_do_not_change_the_match(engine, sim, ids):
    """먼 곳의 위치가 끝·처음·가운데에 섞여도 매칭 결과가 같다(12/2 실기 시험에서 경로가 충주까지 이어진 문제)."""
    pts = sim[1]["points"]
    far = {"lat": 36.9698, "lon": 127.8713, "acc": 6.0}   # 교통대 충주캠퍼스(시험 경로에서 약 85km)
    tail = pts + [{**far, "t": pts[-1]["t"] + 1000 * k} for k in (1, 2, 3)]
    head = [{**far, "t": pts[0]["t"] - 1000}] + pts
    mid = pts[:200] + [{**far, "t": pts[199]["t"] + 500}] + pts[200:]
    for name, variant in (("끝", tail), ("처음", head), ("가운데", mid)):
        assert engine.match(variant) == ids, name


def test_report_schema_and_sentence_rules(engine, sim, ids, validate_report):
    _, trip = sim
    t = time.time()
    rep = engine.report(ids, started_at=datetime.fromisoformat(trip["started_at"]),
                        ended_at=datetime.fromisoformat(trip["ended_at"]))
    print(f"\nreport {time.time() - t:.1f}s, 주의 구간 {len(rep['sections'])}곳: {rep['summary']['headline']}")
    validate_report(rep)
    assert rep["engine_version"].startswith("v1")
    assert rep["conditions"]["time_source"] == "trip"
    for x in _texts(rep):
        assert "%" not in x or "상위" in x, x
    for x in _texts(rep, "type"):
        assert not any(w in x for w in WEAK_TYPES), x
        assert "가장 높아요" not in x   # argmax 어법 폐기
    for x in _texts(rep, "condition"):
        assert "(10" not in x and " x " not in x, x   # 표 원문(도로 등급 코드, 조건 이름) 노출 금지
    assert len(set(_texts(rep, "condition"))) == len(_texts(rep, "condition"))   # 조건 문장 반복 없음(중립)


def test_context_rain_night_changes_report(engine, ids):
    night = datetime(2026, 12, 3, 22, 0, tzinfo=KST)
    base = engine.report(ids, started_at=night, ended_at=night + timedelta(minutes=30))
    rain = engine.report(ids, started_at=night, ended_at=night + timedelta(minutes=30),
                         context={"weather": {"rain_mm": 3.0}})
    assert [s["id"] for s in base["sections"]] == [s["id"] for s in rain["sections"]]   # 선정은 조건과 무관(M1)
    assert rain["conditions"]["active_conditions"] == ["rain_night"]
    now = [s for s in rain["sections"] if any(b["code"] == "condition_now" for b in s["badges"])]
    print(f"\n비 오는 밤: {rain['summary']['headline']}")
    if now:   # 경로의 도로 유형이 확정 조건에 있으면
        assert "이번 주행 조건" in rain["summary"]["headline"]
        assert any(x["text"].startswith("이번처럼") for x in now[0]["sentences"])
    assert len(set(_texts(rain, "condition"))) == len(_texts(rain, "condition"))   # 조건이 켜져도 같은 문장 반복 없음
    assert not any(b["code"] == "condition_now" for s in base["sections"] for b in s["badges"])


def test_severity_sentence_shows_validated_group_number_not_section_value(engine, ids):
    """사망 문장은 구간별 값("약 3.7배로 추정")이 아니라 검증 집단의 배수만 적는다(검증결과 26절)."""
    night = datetime(2026, 12, 3, 23, 0, tzinfo=KST)
    rep = engine.report(ids, started_at=night, ended_at=night + timedelta(minutes=30), context={"weather": {"rain_mm": 3.0}})
    sev = _texts(rep, "severity")
    print(f"\n사망 문장 {len(sev)}개: {sev[:1]}")
    assert len(set(sev)) <= 1   # 구간마다 다른 숫자가 아니다
    for x in sev:
        assert "추정돼요" not in x and "높은 구간이에요" in x
    assert not any("안개" in x for x in _texts(rep))


def test_pedestrian_channel_adds_sections_without_changing_m1_sections(engine, ids, validate_report):
    """보행자 구간은 M1 구간 뒤에 2곳까지 보태지고, M1이 고른 구간은 그대로다(검증결과 25·27절)."""
    if engine.ped_pct is None:
        pytest.skip("ped_channel.npz 없음")
    rep = engine.report(ids)
    validate_report(rep)
    ped = [s for s in rep["sections"] if s["id"].startswith("p")]
    m1 = [s for s in rep["sections"] if s["id"].startswith("s")]
    print(f"\n보행자 구간 {len(ped)}곳: {[(s['title'], s['sentences'][0]['text']) for s in ped]}")
    assert len(ped) <= 2 and rep["sections"] == m1 + ped
    assert [s["rank"] for s in rep["sections"]] == list(range(1, len(rep["sections"]) + 1))
    for s in ped:
        assert [b["code"] for b in s["badges"]] == ["pedestrian"]
        assert {x["kind"] for x in s["sentences"]} <= {"risk", "info", "reason"}
        assert "고속" not in s["road"].split(" · ")[0]
    if ped:
        assert "보행자 사고 위험" in rep["summary"]["headline"] and any("보행자 사고 주의 구간은" in x for x in rep["notices"])
    saved, engine.ped_pct = engine.ped_pct, None
    try:
        off = engine.report(ids)
    finally:
        engine.ped_pct = saved
    strip = lambda secs: [{k: v for k, v in s.items()} for s in secs]   # noqa: E731
    assert strip(off["sections"]) == strip(m1)


def test_reanalysis_without_times_uses_default(engine, ids):
    rep = engine.report(ids)
    assert rep["conditions"]["time_source"] == "default" and "평일 아침 8시" in rep["notices"][0]


def test_errors(engine):
    from engine.interface import EngineError
    with pytest.raises(EngineError) as e:
        engine.match([{"t": 0, "lat": 37.3, "lon": 127.0}, {"t": 1000, "lat": 37.3, "lon": 127.0}])
    assert e.value.code == "too_short"
    with pytest.raises(EngineError):
        engine.report([1])
