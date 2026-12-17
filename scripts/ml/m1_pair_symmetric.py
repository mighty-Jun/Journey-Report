"""상·하행 쌍 묶기 시험: 주의 구간 선정 점수를 방향별 링크 값 대신 '쌍을 묶은 값'으로 읽어도 선정 품질이 유지되는가.

배경 (검증결과 30절): 엔진은 방향을 구분하지 않고 맵매칭하는데, 위험 값은 방향별 링크마다 따로다. GPS 오차가 한쪽으로
쏠리면 같은 도로의 반대 방향 링크에 붙고(도로 단위 재현율은 0.985 이상), 상·하행 쌍의 두 링크는 M1 값이 달라서
리포트의 주의 구간이 달라진다(구간 재현 0.947 → 0.835 → 0.717). 쌍이 있는 링크의 점수를 두 방향을 묶은 값으로 읽으면
어느 방향에 매칭되든 같은 구간이 뽑힌다(정의상). 이 시험은 그렇게 바꿨을 때 치르는 값(선정 품질)을 잰다.

실행 전 고정 사항 (22·25절 방식. 결과를 본 뒤 바꾸지 않는다):
  - 경로: 22·25절과 같은 그래프·seed(11) → 같은 600개 × 2유형(일반도로, 고속포함). 경로당 상위 K=5, 100m 이상 링크.
  - 쌍 정의: 11/1 점검·30절과 같다(중심점 25m 이내, 진행 방향 차이 150° 이상, 길이 비 0.7~1.43, 서로 최근접).
  - 대상 2개(따로 판정): 전체 사고(점수 s = M1 예측), 보행자 사고(점수 s = M1 × π_보행자, 25절의 곱).
  - 점수(모두 km당 → 도로유형 내 백분위):
      현행(링크별)   s_i ÷ 길이_i
      쌍 합          (s_i + s_j) ÷ 두 링크 길이의 평균  = 도로 1km당(양방향) 값. 쌍이 없는 링크는 현행과 같다
      쌍 최댓값      max(s_i ÷ 길이_i, s_j ÷ 길이_j)
  - 지표 2개:
      도로 단위   고른 링크와 그 쌍의 해당 사고 합 ÷ 도로 길이(두 링크 길이의 평균) 합. 리포트가 방향을 구분하지 않으므로
                 "고른 도로 구간에서 사고가 얼마나 났나"를 본다
      링크 단위   고른 링크의 해당 사고 합 ÷ 길이 합. 22·25절이 쓴 지표(기존 결론과의 연속성)
  - 범위: 전체 구간. 전체 사고 대상은 사각 구간(22절 정의: 직전 2년 0건 링크)도 본다(22절의 핵심 결론이 사각 구간이라).
  - 채택 규칙(대상별). 쌍 묶기의 이득(방향에 무관한 선정)은 정의상 생기므로, 시험은 "명확한 손해가 없는가"를 본다:
      선택 단계(정답 2024)에서 후보(쌍 합, 쌍 최댓값)마다
        (a) 도로 단위 지표, 전체 구간: 후보 − 현행의 95% CI 상한 > 0 (두 경로 유형 모두)
        (b) 링크 단위 지표, 전체 구간(전체 사고 대상은 사각 구간도): 후보 − 현행의 95% CI 상한 > 0 (두 경로 유형 모두)
      (a)(b)를 모두 통과한 후보 중 도로 단위 km당 사고(전체 구간, 두 유형 평균)가 큰 것을 고른다.
      test(정답 2025) 1회: 고른 후보가 같은 조건 (a)(b)를 만족하면 "엔진 반영", 아니면 "선택 단계에서만 성립 — 보류".
      (a)는 통과하고 (b)만 떨어진 후보만 있으면 "보류(도로 단위로는 손해 없음, 링크 단위로는 손해) — 사용자 결정".
      (a)를 통과한 후보가 없으면 "현행 유지".
  - CI: 경로 부트스트랩 1,000회, 같은 재표본에서 차이 계산.

참고로만 보는 것(판정에 쓰지 않음):
  - 뒤바뀜 시나리오: 경로에서 쌍이 있는 링크를 전부 반대 방향 링크로 바꾼 뒤 현행 규칙으로 다시 고르면, 원래 고른
    도로 구간이 얼마나 유지되는가(쌍 묶기 점수는 정의상 100%에 가까워야 한다 — 수치로 확인).
  - 쌍 묶기 점수와 현행 점수가 고른 5개의 겹침.

입력: m1_history_horizon_pred.npz(sel_D0, test_D0), m1_product_channel_pi.npz(ped_2024, ped_2025).
실행: 약 5분. 로그 logs/m1_pair_symmetric_log.txt, 결정 manifest data/model_outputs/m1_pair_symmetric.json
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree

from risk_core import OUT, TYPES, Net, _counts, attach_link_index, load_accidents

t0 = time.time()
NROUTE, NBOOT, K = 600, 1000, 5
VARIANTS = ("일반도로", "고속포함")
STAGES = {"선택 2024": dict(T=2024, m1="sel_D0"), "test 2025": dict(T=2025, m1="test_D0")}
CUR, PSUM, PMAX, RAND = "현행(링크별)", "쌍 합", "쌍 최댓값", "무작위(기댓값)"
CANDS = (PSUM, PMAX)
PAIR_M = 25.0


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


log(f"스크립트 sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}  (실행 시각 {time.strftime('%Y-%m-%d %H:%M:%S')})")
acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
n = net.n
length, rank = net.L.LENGTH.values.astype(float), net.L.ROAD_RANK.values
PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
is_ped = np.isin(acc.ty.values, PED)
Y_ALL = {yr: _counts(acc, net, [yr]) for yr in range(2020, 2026)}
Y_PED = {yr: _counts(acc, net, [yr], is_ped) for yr in (2024, 2025)}
log(f"사고 {len(acc):,}건, 링크 {n:,}개")

# ---------------- 상·하행 쌍 (11/1 점검·30절과 같은 정의)
coords, index = shapely.get_coordinates(np.asarray(net.geometry.values, dtype=object), return_index=True)   # 빈 형상은 index에 없다
first = np.r_[0, np.flatnonzero(np.diff(index)) + 1]
last = np.r_[first[1:] - 1, len(index) - 1]
ang = np.full(n, np.nan)
ang[index[first]] = np.degrees(np.arctan2(coords[last, 1] - coords[first, 1], coords[last, 0] - coords[first, 0]))
net.geometry = None
xy = np.c_[net.cx, net.cy]
d, idx = cKDTree(xy).query(xy, k=6, distance_upper_bound=PAIR_M)
pair = np.full(n, -1, dtype=np.int64)
for k in range(1, 6):
    j = idx[:, k]
    ok = np.isfinite(d[:, k]) & (pair < 0)
    jj = np.where(ok, j, 0)
    diff = np.abs((ang - ang[jj] + 180.0) % 360.0 - 180.0)
    ratio = length / np.maximum(length[jj], 1e-9)
    ok &= (diff >= 150.0) & (ratio >= 0.7) & (ratio <= 1.43)
    pair[ok] = j[ok]
has = pair >= 0
has &= pair[np.where(has, pair, 0)] == np.arange(n)
pj = np.where(has, pair, np.arange(n))          # 쌍의 상대(없으면 자기 자신)
road_id = np.minimum(np.arange(n), pj)          # 도로 구간 번호(쌍이면 둘 중 작은 번호)
road_km = np.where(has, (length + length[pj]) / 2, length) / 1000
log(f"상·하행 쌍이 있는 링크 {has.mean() * 100:.1f}% (11/1 점검: 68.1%)")

valid = length >= 100
len_km = np.maximum(length / 1000, 0.1)
road_km_f = np.maximum(road_km, 0.1)
tie = np.random.default_rng(5).random(n) * 1e-6


def class_pct(v):
    out = np.zeros(n)
    out[valid] = pd.DataFrame({"r": rank[valid], "v": v[valid]}).groupby("r").v.rank(pct=True, method="first").values
    return out


def score_set(s):
    """점수 s(링크별 기대 건수) → 방식별 도로유형 내 백분위."""
    rate = s / len_km
    return {CUR: class_pct(rate), PSUM: class_pct(np.where(has, s + s[pj], s) / road_km_f),
            PMAX: class_pct(np.maximum(rate, rate[pj]))}


def road_y(y):
    return np.where(has, y + y[pj], y)


# ---------------- 경로: 22·25절과 같은 그래프·seed → 같은 경로
f_node, t_node, spd = net.L.F_NODE.values, net.L.T_NODE.values, net.L.MAX_SPD.values
nodes = np.unique(np.r_[f_node, t_node])
fi, ti = np.searchsorted(nodes, f_node), np.searchsorted(nodes, t_node)
w0 = length / (np.where(spd > 0, spd, 30) * 1000 / 3600)


def build_graph(variant):
    w = np.where(np.isin(rank, [101, 102]), w0 * 60, w0) if variant == "일반도로" else w0
    E = pd.DataFrame({"u": np.r_[fi, ti], "v": np.r_[ti, fi], "w": np.r_[w, w], "li": np.r_[np.arange(n), np.arange(n)]})
    E = E.sort_values("w").drop_duplicates(["u", "v"])
    G = csr_matrix((E.w.values, (E.u.values, E.v.values)), shape=(len(nodes), len(nodes)))
    return G, pd.Series(E.li.values, index=E.u.values.astype(np.int64) * len(nodes) + E.v.values)


def path_links(edge_link, src, dst, pred_):
    seq, cur = [dst], dst
    while cur != src:
        cur = pred_[cur]
        if cur < 0:
            return None
        seq.append(cur)
    seq = seq[::-1]
    return [int(edge_link[int(a) * len(nodes) + int(b)]) for a, b in zip(seq[:-1], seq[1:])]


def sample_routes(variant, rng, active):
    G, edge_link = build_graph(variant)
    routes, tries = [], 0
    while len(routes) < NROUTE and tries < NROUTE * 3:
        tries += 1
        s = int(rng.choice(active))
        dist, pr = dijkstra(G, directed=False, indices=int(fi[s]), return_predecessors=True, limit=40 * 60)
        ok = np.where((dist > 8 * 60) & (dist < 40 * 60))[0]
        if len(ok) == 0:
            continue
        ls = path_links(edge_link, int(fi[s]), int(rng.choice(ok)), pr)
        if ls is None or len(ls) < 5:
            continue
        ls = list(dict.fromkeys(ls))
        if length[ls].sum() / 1000 < 4:
            continue
        routes.append(np.array(ls))
    return routes


active = np.where(sum(Y_ALL[yr] for yr in range(2020, 2024)) > 0)[0]
rng_route = np.random.default_rng(11)
ROUTES = {}
for v in VARIANTS:
    ROUTES[v] = sample_routes(v, rng_route, active)
    ls_all = np.concatenate(ROUTES[v])
    log(f"경로 {v}: {len(ROUTES[v])}개, 평균 {np.mean([length[r].sum() for r in ROUTES[v]]) / 1000:.1f}km (22·25절: 27.6 / 32.7km), "
        f"경로 길이 중 쌍이 있는 링크 {length[ls_all][has[ls_all]].sum() / length[ls_all].sum() * 100:.0f}%")
P = dict(np.load(OUT / "m1_history_horizon_pred.npz"))
PI = dict(np.load(OUT / "m1_product_channel_pi.npz"))
ROWS = []


def evaluate(stage, target, scope, variant, scores, y, c2):
    """경로마다 방식별 상위 K개 → 링크 단위·도로 단위의 사고 합과 길이 합. 반환: {방식: {"la","lk","ra","rk"}}와 참고 수치."""
    yr_ = road_y(y)
    S = {m: {"la": [], "lk": [], "ra": [], "rk": []} for m in list(scores) + [RAND]}
    keep_flip = {m: [] for m in scores}
    same_as_cur = {m: [] for m in CANDS}
    for ls in ROUTES[variant]:
        el = ls[valid[ls]]
        if scope != "전체":
            el = el[c2[el] == 0]
        if len(el) < K:
            continue
        picks = {}
        for m, p in scores.items():
            sel = el[np.argsort(-p[el])[:K]]
            picks[m] = sel
            S[m]["la"].append(y[sel].sum())
            S[m]["lk"].append(length[sel].sum() / 1000)
            S[m]["ra"].append(yr_[sel].sum())
            S[m]["rk"].append(road_km[sel].sum())
        S[RAND]["la"].append(y[el].mean() * K)
        S[RAND]["lk"].append(length[el].mean() / 1000 * K)
        S[RAND]["ra"].append(yr_[el].mean() * K)
        S[RAND]["rk"].append(road_km[el].mean() * K)
        for m in CANDS:
            same_as_cur[m].append(len(set(road_id[picks[m]]) & set(road_id[picks[CUR]])) / K)
        # 뒤바뀜 시나리오: 쌍이 있는 링크를 전부 반대 방향 링크로 바꾼 경로에서 다시 고른다
        fl = pj[ls]
        fl = fl[valid[fl]]
        if scope != "전체":
            fl = fl[c2[fl] == 0]
        for m, p in scores.items():
            if len(fl) >= K:
                sel2 = fl[np.argsort(-p[fl])[:K]]
                keep_flip[m].append(len(set(road_id[picks[m]]) & set(road_id[sel2])) / K)
    A = {m: {k2: np.asarray(v2, float) for k2, v2 in dd.items()} for m, dd in S.items()}
    N = len(A[RAND]["la"])
    print(f"\n---- [{stage}] {target} / {variant} / {scope} / 상위 {K}개 (경로 {N}개) ----")
    print(f"  {'방식':14s}{'도로 단위 km당':>12s}{'링크 단위 km당':>12s}{'고른 링크 사고 합':>14s}{'현행과 같은 도로':>12s}{'뒤바뀜 뒤 유지':>12s}")
    for m, a in A.items():
        ra, la = a["ra"].sum() / a["rk"].sum(), a["la"].sum() / a["lk"].sum()
        same = f"{np.mean(same_as_cur[m]) * 100:11.1f}%" if m in same_as_cur else f"{'':>12s}"
        kf = f"{np.mean(keep_flip[m]) * 100:11.1f}%" if m in keep_flip else f"{'':>12s}"
        print(f"  {m:14s}{ra:12.3f}{la:12.3f}{a['la'].sum():14.0f}{same}{kf}")
        ROWS.append(dict(stage=stage, target=target, variant=variant, scope=scope, method=m, road_per_km=ra, link_per_km=la,
                         link_acc_sum=a["la"].sum(), n_routes=N,
                         same_road_as_current=float(np.mean(same_as_cur[m])) if m in same_as_cur else np.nan,
                         kept_after_flip=float(np.mean(keep_flip[m])) if m in keep_flip else np.nan))
    return A


def diff_ci(A, m_a, m_b, kind, seed):
    num, den = ("ra", "rk") if kind == "도로" else ("la", "lk")
    a, b = A[m_a], A[m_b]
    N = len(a[num])
    bi = np.random.default_rng(seed).integers(0, N, (NBOOT, N))
    dd = a[num][bi].sum(1) / a[den][bi].sum(1) - b[num][bi].sum(1) / b[den][bi].sum(1)
    lo, hi = np.percentile(dd, [2.5, 97.5])
    return float(a[num].sum() / a[den].sum() - b[num].sum() / b[den].sum()), float(lo), float(hi)


TARGETS = ("전체 사고", "보행자")


def run_stage(stage, seed0):
    cfg = STAGES[stage]
    T = cfg["T"]
    m1 = P[cfg["m1"]]
    c2 = Y_ALL[T - 1] + Y_ALL[T - 2]
    out = {}
    for ti_, target in enumerate(TARGETS):
        if target == "전체 사고":
            scores, y, scopes = score_set(m1), Y_ALL[T], ("전체", "사각(2년0건)")
        else:
            scores, y, scopes = score_set(m1 * PI[f"ped_{T}"]), Y_PED[T], ("전체",)
        res = {}
        for vi, variant in enumerate(VARIANTS):
            for si, scope in enumerate(scopes):
                A = evaluate(stage, target, scope, variant, scores, y, c2)
                for ci_, cand in enumerate(CANDS):
                    for ki, kind in enumerate(("도로", "링크")):
                        if scope != "전체" and kind == "도로":
                            continue   # 사각 구간은 링크 단위(22절 지표)만 규칙에 쓴다
                        res[(cand, variant, scope, kind)] = diff_ci(A, cand, CUR, kind, seed0 + ti_ * 1000 + vi * 100 + si * 10 + ci_ * 2 + ki)
        out[target] = res
    return out


def check(res, cand):
    """(a) 도로 단위 전체, (b) 링크 단위 전체(+사각): 후보 − 현행 CI 상한 > 0이 두 경로 유형 모두에서."""
    a_ok = all(res[(cand, v, "전체", "도로")][2] > 0 for v in VARIANTS)
    b_keys = [k for k in res if k[0] == cand and k[3] == "링크"]
    b_ok = all(res[k][2] > 0 for k in b_keys)
    return a_ok, b_ok


def show(res, cand, tag):
    for (c, v, scope, kind), (pt, lo, hi) in res.items():
        if c == cand:
            log(f"  {tag} [{cand} − 현행] {v} / {scope} / {kind} 단위: {pt:+.4f} [{lo:+.4f}, {hi:+.4f}]{'' if hi > 0 else '   <= 명확한 열세'}")


log("\n================ 선택 단계 (정답 2024) ================")
SEL = run_stage("선택 2024", 71000)
log("\n================ 채택 규칙 적용 (실행 전 고정) ================")
decision = {}
for target in TARGETS:
    res = SEL[target]
    status = {}
    for cand in CANDS:
        show(res, cand, f"[{target}]")
        status[cand] = check(res, cand)
        log(f"  >>> [{target}] {cand}: (a) 도로 단위 {'통과' if status[cand][0] else '불통과'}, (b) 링크 단위 {'통과' if status[cand][1] else '불통과'}")
    passed = [c for c in CANDS if all(status[c])]
    only_a = [c for c in CANDS if status[c][0] and not status[c][1]]
    chosen = None
    if passed:
        def road_mean(c):
            rows = [r for r in ROWS if r["stage"] == "선택 2024" and r["target"] == target and r["scope"] == "전체" and r["method"] == c]
            return float(np.mean([r["road_per_km"] for r in rows]))
        chosen = max(passed, key=road_mean)
    decision[target] = {"selection": {f"{c}|{v}|{s}|{k}": [round(x, 4) for x in val] for (c, v, s, k), val in res.items()},
                        "status": {c: {"a_road": bool(status[c][0]), "b_link": bool(status[c][1])} for c in CANDS},
                        "chosen": chosen, "only_road_pass": only_a}
    log(f"  >>> [{target}] 선택 단계 결과: " + (f"{chosen} 선택(test로)" if chosen else
                                             ("(a)만 통과한 후보 " + "·".join(only_a) if only_a else "(a)를 통과한 후보 없음")))

log("\n================ test (정답 2025) — 1회 ================")
TEST = run_stage("test 2025", 81000)
for target in TARGETS:
    res, dc = TEST[target], decision[target]
    dc["test"] = {f"{c}|{v}|{s}|{k}": [round(x, 4) for x in val] for (c, v, s, k), val in res.items()}
    for cand in CANDS:
        show(res, cand, f"[test][{target}]")
    if dc["chosen"]:
        a_ok, b_ok = check(res, dc["chosen"])
        dc["verdict"] = "엔진 반영" if (a_ok and b_ok) else "선택 단계에서만 성립 — 보류"
    elif dc["only_road_pass"]:
        dc["verdict"] = "보류(도로 단위로는 손해 없음, 링크 단위로는 손해) — 사용자 결정"
    else:
        dc["verdict"] = "현행 유지"
    log(f"  >>> [{target}] 판정: {dc['verdict']}" + (f" ({dc['chosen']})" if dc["chosen"] else ""))

pd.DataFrame(ROWS).to_csv(OUT / "m1_pair_symmetric.csv", index=False, encoding="utf-8-sig")
meta = {"experiment": "m1_pair_symmetric (상·하행 쌍 묶기: 주의 구간 선정 점수)", "date": time.strftime("%Y-%m-%d"),
        "fixed_before_run": {"routes": "22·25절과 같은 seed 11, 600개 × 2유형", "K": K, "pair": "중심점 25m 이내, 방향 차 150° 이상, 길이 비 0.7~1.43, 서로 최근접",
                             "scores": [CUR, PSUM, PMAX], "metrics": ["도로 단위 km당 사고", "링크 단위 km당 사고(22·25절 지표)"],
                             "rule": "(a) 도로 단위 전체 구간, (b) 링크 단위 전체(전체 사고 대상은 사각 포함): 후보 − 현행 CI 상한 > 0(두 경로 유형). "
                                     "둘 다 통과한 후보 중 도로 단위가 큰 것 → test에서 같은 조건이면 엔진 반영"},
        "pair_share": float(has.mean()), "nboot": NBOOT, "decision": decision,
        "notes": ["생성 경로(실제 GPS 아님)", "쌍 묶기의 이득(방향에 무관한 선정)은 정의상이고 이 시험은 치르는 값을 잰다",
                  "뒤바뀜 시나리오·현행과의 겹침은 참고 수치(판정에 쓰지 않음)"]}
(OUT / "m1_pair_symmetric.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"\n저장: {OUT / 'm1_pair_symmetric.csv'}, {OUT / 'm1_pair_symmetric.json'}")
