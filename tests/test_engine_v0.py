"""엔진 v0 실데이터 시험. ENGINE_DATA_DIR이 있고 무거운 라이브러리가 설치된 PC(모델 담당 PC 등)에서만 돈다.

  ENGINE_DATA_DIR=<데이터 루트> pytest tests/test_engine_v0.py -s
"""
import os
import time
from datetime import datetime
from pathlib import Path

import pytest

DATA = os.environ.get("ENGINE_DATA_DIR")
pytestmark = pytest.mark.skipif(not DATA, reason="ENGINE_DATA_DIR 없음")


@pytest.fixture(scope="module")
def engine():
    from engine.v0.engine import EngineV0
    return EngineV0(Path(DATA))


@pytest.fixture(scope="module")
def sim(engine):
    from tests.tools.simulate_trip import shortest_route, simulate_points
    # 짧은 시험 경로: 수원역 부근 → 의왕캠퍼스 (약 10km대)
    truth = shortest_route(engine, Path(DATA), (37.2660, 127.0000), (37.314533, 126.953987))
    return truth, simulate_points(engine, truth)


def test_match_recovers_route(engine, sim):
    truth, trip = sim
    t = time.time()
    ids = engine.match(trip["points"])
    print(f"\nmatch {time.time() - t:.1f}s, GPS {len(trip['points'])}점 → 링크 {len(ids)}개")
    true_ids = {int(x) for x in engine.link_id[truth]}
    got = set(ids)
    rec = len(got & true_ids) / len(true_ids)
    # 기준은 길이 가중 재현율이다(11/29 검토). 솎아내기 60m에서는 12~14m짜리 교차로 링크를 건너뛰어 개수 재현율이
    # 도심 짧은 경로에서 0.76까지 내려가지만, 놓친 링크가 짧아 길이로는 0.98이다. 개수 재현율은 참고로만 찍는다.
    L = dict(zip(engine.link_id[truth].tolist(), engine.length[truth].tolist()))
    len_rec = sum(L[i] for i in got & true_ids) / sum(L.values())
    print(f"개수 재현율 {rec:.3f}, 길이 재현율 {len_rec:.3f}")
    assert all(isinstance(x, int) and x >= 10**9 for x in ids)   # LINK_ID(10자리), 행 번호 아님
    assert len_rec > 0.95, f"길이 재현율 {len_rec:.3f}"


def test_report_matches_schema(engine, sim, validate_report):
    _, trip = sim
    ids = engine.match(trip["points"])
    t = time.time()
    rep = engine.report(ids, started_at=datetime.fromisoformat(trip["started_at"]),
                        ended_at=datetime.fromisoformat(trip["ended_at"]))
    print(f"\nreport {time.time() - t:.1f}s, 주의 구간 {len(rep['sections'])}곳: {rep['summary']['headline']}")
    validate_report(rep)
    for s in rep["sections"]:
        for x in s["sentences"]:
            assert "%" not in x["text"] or x["kind"] == "risk", x   # 확률 % 문장 금지(5절 5항)


def test_errors(engine):
    from engine.interface import EngineError
    with pytest.raises(EngineError) as e:
        engine.match([{"t": 0, "lat": 37.3, "lon": 127.0}, {"t": 1000, "lat": 37.3, "lon": 127.0}])
    assert e.value.code == "too_short"
    with pytest.raises(EngineError) as e:   # 도로망 밖(바다 한가운데)
        engine.match([{"t": i * 1000, "lat": 33.0 + i * 0.001, "lon": 124.0} for i in range(20)])
    assert e.value.code == "match_failed"
    with pytest.raises(EngineError):
        engine.report([1])
