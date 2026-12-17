"""엔진 v1 궤적 정리(engine/v1/track.py) 시험. 데이터 없이 돈다."""
import pytest

np = pytest.importorskip("numpy")   # 서버 패키지만 설치한 환경에서는 건너뛴다

from engine.v1.track import RETRACE_MIN_M, collapse_route, drop_jumps


def _drive(n, x0=0.0, speed=15.0, t0=0):
    """동쪽으로 초속 speed m로 달리는 1초 간격 점."""
    t = t0 + np.arange(n) * 1000
    return t, x0 + np.arange(n) * speed, np.zeros(n)


def _cat(*parts):
    return tuple(np.concatenate(c) for c in zip(*parts))


FAR = 84_000.0   # 84km 떨어진 곳


def test_clean_track_keeps_everything():
    t, x, y = _drive(300)
    assert drop_jumps(t, x, y).all()
    assert drop_jumps(t[:1], x[:1], y[:1]).all() and len(drop_jumps([], [], [])) == 0


def test_far_points_at_the_end_are_dropped():
    """12/2 실기 시험 상황: 기록 끝에 먼 곳의 위치가 몇 점 섞임."""
    a = _drive(260)
    tail = (a[0][-1] + np.arange(1, 4) * 1000, np.full(3, FAR), np.full(3, FAR))
    keep = drop_jumps(*_cat(a, tail))
    assert keep[:260].all() and not keep[260:].any()


def test_stale_first_point_is_dropped():
    """기록 시작 직후 오래된(먼) 위치가 먼저 들어온 경우: 첫 점만 버리고 나머지는 남긴다."""
    first = (np.array([0]), np.array([FAR]), np.array([0.0]))
    keep = drop_jumps(*_cat(first, _drive(200, t0=1000)))
    assert not keep[0] and keep[1:].all()


def test_outlier_in_the_middle_keeps_both_sides():
    a = _drive(100)
    spike = (np.array([100_000, 101_000]), np.array([FAR, FAR + 5]), np.array([0.0, 0.0]))
    b = _drive(80, x0=102 * 15.0, t0=102_000)
    keep = drop_jumps(*_cat(a, spike, b))
    assert keep[:100].all() and not keep[100:102].any() and keep[102:].all()


def test_long_gps_gap_is_not_a_jump():
    """터널 등으로 5분 끊겼다가 6km 앞에서 다시 잡힘(초속 20m): 갈 수 있는 거리이므로 둘 다 남긴다."""
    a = _drive(100)
    b = _drive(100, x0=a[1][-1] + 6000, t0=a[0][-1] + 300_000)
    assert drop_jumps(*_cat(a, b)).all()


def test_fast_but_possible_speed_and_noise_are_kept():
    t, x, y = _drive(200, speed=45.0)                      # 162km/h
    rng = np.random.default_rng(0)
    assert drop_jumps(t, x + rng.normal(0, 20, 200), y + rng.normal(0, 20, 200)).all()


def test_two_separate_places_keeps_the_longer_one():
    a = _drive(50)
    b = _drive(120, x0=FAR, t0=50_000)
    keep = drop_jumps(*_cat(a, b))
    assert not keep[:50].any() and keep[50:].all()


# ---------------------------------------------------------------- collapse_route (v1.3, 12/6)
L100 = [100.0] * 1000   # 모든 링크 100m


def _old_rule(seq):
    """v1.2 engine.match의 링크열 정리(전역 중복 제거)."""
    m = [x for i, x in enumerate(seq) if x >= 0 and (i == 0 or x != seq[i - 1])]
    return list(dict.fromkeys(m))


def test_consecutive_repeats_and_unmatched_points_are_merged():
    assert collapse_route([3, 3, -1, 3, 4, 4, -1, -1, 5], L100) == [3, 4, 5]
    assert collapse_route([-1, -1], L100) == [] and collapse_route([], L100) == []


def test_wobbles_are_removed_like_before():
    assert collapse_route([1, 2, 1, 3], L100) == [1, 2, 3]                 # B에서 A로 잠깐 튐: 진짜 링크 B는 남는다
    assert collapse_route([1, 9, 1, 2, 3], L100) == [1, 9, 2, 3]           # 옆길 9로 샜다가 돌아옴: v1.2와 같음
    assert collapse_route([1, 2, 1, 2, 1, 2, 3], L100) == [1, 2, 3]        # 여러 번 흔들림
    assert collapse_route([1, 2, 3, 4, 5, 2, 6], L100) == [1, 2, 3, 4, 5, 6]   # 되짚기가 아닌 재방문은 한 번만


def test_round_trip_on_the_same_links_is_kept():
    """같은 길로 돌아온 왕복(GPX 05번): 복귀 구간을 지우지 않는다. 돌아선 링크는 연속 중복이라 한 번 센다."""
    out = list(range(10, 60))                    # 5km
    got = collapse_route(out + out[::-1], L100)
    assert got == out + out[::-1][1:]
    assert sum(L100[x] for x in got) == 9900.0


def test_retrace_length_threshold():
    assert RETRACE_MIN_M == 2000.0
    short = list(range(10, 30))                  # 2km 가서 돌아옴: 되짚은 링크 19개 = 1900m → 한 번만 센다
    assert collapse_route(short + short[::-1], L100) == short
    longer = list(range(10, 31))                 # 되짚은 링크 20개 = 2000m → 남긴다
    assert collapse_route(longer + longer[::-1], L100) == longer + longer[::-1][1:]


def test_round_trip_with_noisy_return_is_kept():
    """복귀 중 갈 때 링크를 몇 개 건너뛰고(짧은 링크 놓침), 흔들림·처음 보는 링크가 끼어도 이어진 되짚기로 본다."""
    out = list(range(100, 160))
    back = out[::-1][1:]
    back = back[:10] + back[12:20] + [900, back[20], back[19]] + back[21:]   # 2개 건너뜀, 900 끼어듦, 한 번 흔들림
    got = collapse_route(out + back, L100)
    assert got[:len(out)] == out
    assert sum(1 for x in got[len(out):] if x in set(out)) >= len(out) - 4   # 복귀 구간의 재방문이 거의 다 남음


def test_early_wobble_does_not_swallow_the_return():
    """12/6 선택용 점검에서 찾은 버그: 갈 때 초반의 흔들림(재방문 1개)이 열린 사슬로 남아, 복귀 구간 재방문이 모두
    '되짚는 도중의 흔들림'으로 버려졌다(독립 15m 왕복 거리 비 0.72)."""
    out = list(range(10, 60))
    seq = out[:3] + [out[1]] + out[3:] + out[::-1]       # 초반에 한 번 흔들린 뒤 왕복
    assert collapse_route(seq, L100) == out + out[::-1][1:]


def test_same_as_v12_when_there_is_no_long_retrace():
    """흔들림만 있는 편도(뒤로 1~3칸 튀었다 돌아옴)에서는 v1.2와 결과가 똑같다."""
    rng = np.random.default_rng(0)
    for _ in range(300):
        path = list(range(1, 200))
        seq = []
        for k, x in enumerate(path):
            seq.append(x)
            if k > 3 and rng.random() < 0.3:
                back = int(rng.integers(1, 4))
                seq += [path[k - b] for b in range(1, back + 1)] + [x]
            if rng.random() < 0.05:
                seq.append(-1)
        assert collapse_route(seq, L100) == _old_rule(seq)
