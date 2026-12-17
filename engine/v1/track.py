"""엔진 v1: GPS 궤적 정리 (numpy만 사용, 데이터 없이 시험 가능).

drop_jumps — 차로는 불가능한 '순간 이동' 점을 버린다.
  배경(12/2 실기 시험): 기록 끝에 수십 km 떨어진 위치가 1점 섞이자 그 점도 가까운 도로에 매칭되어, 리포트 경로가
  그곳까지 직선으로 이어졌다. 실제 주행에서도 기록 시작 직후의 오래된 위치나 터널·고층 건물 사이의 튄 점이 같은
  결과를 낼 수 있다. 정확도(acc) 필터로는 걸러지지 않는다(튄 점도 정확도 값은 좋을 수 있다).
  방법: 연속한 두 점 사이가 (최고 속도 × 시간차 + 여유)보다 멀면 그 사이를 끊어 토막으로 나눈다. 가장 긴 토막을
  기준으로 삼고, 앞뒤 토막은 기준(또는 이미 받아들인 토막)에서 그 시간 안에 갈 수 있는 거리일 때만 받아들인다.
  → 앞뒤의 튄 점·짧은 묶음은 버려지고, 가운데 튄 점 양쪽의 정상 토막은 둘 다 남는다.
  GPS가 오래 끊겼다가 다시 잡힌 경우(터널 등)는 시간차가 크므로 끊기지 않는다.

collapse_route — 점마다 매칭된 링크 열을 리포트용 링크열로 줄인다(v1.3, 12/6).
  배경: v0~v1.2는 한 번 나온 링크를 경로 전체에서 다시 넣지 않았다(전역 중복 제거). 매칭이 교차로·옆길에서 흔들려
  같은 링크로 되돌아온 것을 지우려던 규칙인데, 같은 길로 돌아온 왕복의 복귀 구간도 통째로 지워 리포트·저장 거리가
  절반이 됐다(시험용 GPX 05번 7.8/15.7km, 11/29·12/3 기록).
  방법: 실제로 같은 길을 되짚어 돌아오면, 다시 나온 링크들이 갈 때의 순서를 '거꾸로 이어서' 따라간다(다시 나온
  링크의 직전 방문 위치가 차례로 앞쪽으로 줄어든다). 이렇게 거꾸로 이어진 재방문이 RETRACE_MIN_M(2km) 이상 계속되면
  실제로 돌아온 주행으로 보고 남긴다. 그 밖의 재방문(흔들림, 옆길로 샜다가 돌아옴, 짧은 되짚기)은 예전처럼 지운다.
  → 편도에서는 2km 넘게 거꾸로 이어지는 가짜 재방문이 없는 한 v1.2와 결과가 같다.
  12/6 첫 안(깊이 300m 이하 '되돌이'만 지우고 나머지 재방문은 남김)은 버렸다: 큰 잡음에서 되돌이 모양이 아닌 가짜
  재방문이 많아(25m 잡음 경로당 약 59개, 간격 중앙값 340m·최대 6.7km — 선택용 경로 100개) 편도 거리가 부풀고,
  B에서 A로 잠깐 튄 A→B→A→C에서 진짜 링크 B를 지웠다. 간격 기준(직전 방문 뒤 W m 안의 재방문만 지움)도 W를 어디에
  두든 큰 잡음의 부풂과 왕복 돌아선 지점 근처의 손실(약 W/2) 중 하나가 남아 쓰지 않았다.
  사슬을 잇는 허용치는 처음에 링크 개수(끼어든·건너뛴 링크 3개까지)로 정했다가, 선택용 경로(seed 777)에서 독립 15m
  잡음 왕복의 거리 비가 0.72에 그쳐 길이(각각 300m 이하)로 바꿨으나 그대로였다. 원인은 허용치가 아니라 버그였다: 갈 때
  초반의 흔들림 하나가 열린 사슬로 남아 복귀 구간 재방문을 모두 '되짚는 도중의 흔들림'으로 버렸다 → 흔들림으로 보는
  조건에 '사슬 끝에서 300m 안'을 더했다. 또 흔들림으로 두 번 나온 링크는 가장 최근 방문만 보면 역순이 깨진 것처럼 보여,
  사슬을 이을 때 그 링크의 이전 방문 중 '앞 재방문이 되짚은 위치보다 앞선 것'을 찾는다. 길이 허용치는 그대로 둔다.
  사슬 길이 기준은 1km로 시작했으나, 선택용 경로에서 편도(사슬이 모두 가짜)의 1km 이상 사슬이 25m 잡음에서 편도 길이의
  8.6%(2km 이상은 0.5%, 최장 2.9km)라 2km로 올렸다. 같은 경로의 독립 8m 왕복에서 복귀 구간 보존은 97.7% → 97.1%.
  한계: 2km 미만의 실제 되짚기(짧은 길을 갔다 바로 돌아옴)와 블록을 한 바퀴 돌아 같은 링크로 다시 들어온 것은 예전처럼
  한 번만 센다. 반대 방향 링크로 돌아온 왕복은 원래 다른 LINK_ID라 지워지지 않았다(그대로).
"""
from __future__ import annotations

from bisect import bisect_left

import numpy as np

MAX_SPEED_MS = 70.0    # 252km/h. 이보다 빠른 이동은 측위 오류로 본다
JUMP_SLACK_M = 100.0   # 측위 오차 여유(정확도 50m 이하 두 점의 오차 합)
RETRACE_MIN_M = 2000.0  # 거꾸로 이어진 재방문이 이 길이 이상이면 실제로 돌아온 것으로 본다(선택용 경로 사슬 길이 분포로 정함)
RETRACE_GAP_M = 300.0   # 되짚는 동안 사이에 끼어든 링크, 갈 때 지났지만 되짚으며 건너뛴 링크가 각각 이 길이 이하면 이어진 것으로 봄


def _merge_repeats(seq) -> list[int]:
    out: list[int] = []
    for x in seq:
        if not out or out[-1] != x:
            out.append(x)
    return out


def collapse_route(seq, lengths, min_m: float = RETRACE_MIN_M) -> list[int]:
    """점 순서의 매칭 결과(링크 행 번호, -1 = 매칭 없음) → 리포트용 링크 행 번호 열.

    lengths[r]: 링크 r의 길이(m). 이어진 되짚기가 없으면 v1.2(전역 중복 제거)와 같은 결과를 낸다.
    """
    s = _merge_repeats(int(x) for x in seq if int(x) >= 0)
    cum = [0.0]
    for x in s:
        cum.append(cum[-1] + float(lengths[x]))
    occ: dict[int, list[int]] = {}        # 링크 → 지금까지 나온 위치들(오름차순)
    keep = [False] * len(s)               # 처음 나온 링크는 남기고, 재방문은 이어진 되짚기에 속할 때만 남긴다
    chain: list[int] = []                 # 지금 잇고 있는 되짚기: 재방문 위치들
    chain_prev: list[int] = []            # 각 재방문이 되짚은 '갈 때' 위치

    def close(ch):
        if ch and sum(float(lengths[s[i]]) for i in ch) >= min_m:
            for i in ch:
                keep[i] = True

    for i, x in enumerate(s):
        earlier = occ.setdefault(x, [])
        if not earlier:
            keep[i] = True
            earlier.append(i)
            continue
        if chain:
            c, pc = chain[-1], chain_prev[-1]
            near = cum[i] - cum[c + 1] <= RETRACE_GAP_M
            if near and earlier[-1] >= chain[0]:   # 되짚는 도중의 흔들림(이번 되짚기 안에서 다시 나옴): 지우고 사슬은 잇는다
                earlier.append(i)
                continue
            k = bisect_left(earlier, pc) - 1      # 앞 재방문이 되짚은 위치보다 앞선 이전 방문 중 가장 가까운 것
            if near and k >= 0 and cum[pc] - cum[earlier[k] + 1] <= RETRACE_GAP_M:
                chain.append(i)
                chain_prev.append(earlier[k])
                earlier.append(i)
                continue
        close(chain)
        chain, chain_prev = [i], [earlier[-1]]
        earlier.append(i)
    close(chain)
    return _merge_repeats(x for x, k in zip(s, keep) if k)


def drop_jumps(t_ms, x, y, max_speed: float = MAX_SPEED_MS, slack_m: float = JUMP_SLACK_M) -> np.ndarray:
    """시간순 점(t_ms: 밀리초, x·y: m 좌표) → 남길 점의 bool 배열."""
    t = np.asarray(t_ms, dtype=float) / 1000.0
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n = len(t)
    keep = np.ones(n, dtype=bool)
    if n < 2:
        return keep

    def reachable(i: int, j: int) -> bool:   # i → j (i가 먼저)
        return float(np.hypot(x[j] - x[i], y[j] - y[i])) <= max_speed * max(t[j] - t[i], 0.0) + slack_m

    jump = np.hypot(np.diff(x), np.diff(y)) > max_speed * np.maximum(np.diff(t), 0.0) + slack_m
    if not jump.any():
        return keep
    starts = np.r_[0, np.where(jump)[0] + 1]
    ends = np.r_[starts[1:], n]          # 토막 r = [starts[r], ends[r])
    a = int(np.argmax(ends - starts))    # 가장 긴 토막(같으면 앞쪽)
    keep[:] = False
    keep[starts[a]:ends[a]] = True
    last = ends[a] - 1
    for r in range(a + 1, len(starts)):
        if reachable(last, starts[r]):
            keep[starts[r]:ends[r]] = True
            last = ends[r] - 1
    first = starts[a]
    for r in range(a - 1, -1, -1):
        if reachable(ends[r] - 1, first):
            keep[starts[r]:ends[r]] = True
            first = starts[r]
    return keep
