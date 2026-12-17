"""사후 진단: 경로당 주의 구간 선택에서 M1이 사고다발식보다 낮게 나온 이유가 '정규화 차이'인가 (m1_history_horizon.py 후속).

배경: 15·16절과 m1_history_horizon.py의 경로 검증은 M1을 km당 점수(예측 ÷ 길이)로, 사고다발식을 링크당 건수로 순위를 매겼고,
      지표는 '고른 링크에 사고가 1건 이상 났는가'(링크당 이진)였다. 이진 지표는 긴 링크에 유리하고, 링크당 건수도 긴 링크를 고른다.
      이력 4년(D2)을 써도 차이가 4~5%p 남아(2025 test) 이력 길이로는 설명되지 않았다.
방법: 같은 예측(m1_history_horizon_pred.npz)과 같은 경로(같은 seed로 재생성)에서 두 방식을 같은 정규화로 맞춰 비교한다.
      정규화: km당(점수 ÷ 길이, 지금 리포트 규칙) / 링크당(점수 그대로).
      지표: 사고 난 링크 비율(링크당 이진), 고른 링크의 링크당 사고, km당 사고(고른 링크 사고 합 ÷ 길이 합), 평균 길이.
      결과를 본 뒤 추가한 사후 분석이다. 판단은 선택 단계(정답 2024) 기준으로 하고 2025는 확인용으로만 본다.
실행: python -X utf8 scripts/ml/m1_route_normalization.py   (약 5분, m1_history_horizon.py 실행 후)
산출: data/model_outputs/m1_route_normalization.csv
"""
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from risk_core import OUT, Net, _counts, attach_link_index, load_accidents

t0 = time.time()
NROUTE, NBOOT, KS = 600, 500, (3, 5, 10)
VARIANTS = ("일반도로", "고속포함")
STAGES = {2024: ("sel", ("D0", "D1")), 2025: ("test", ("D0", "D1", "D2"))}
CNT = "사고다발식(4년 건수)"


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
net = Net(with_geometry=False)
acc = attach_link_index(acc[["year", "link_id"]], net)
n = net.n
length, rank = net.L.LENGTH.values.astype(float), net.L.ROAD_RANK.values
Y1 = {yr: _counts(acc, net, [yr]) for yr in range(2020, 2026)}
del acc
P = dict(np.load(OUT / "m1_history_horizon_pred.npz"))


def past(T, k):
    return sum(Y1[yr] for yr in range(T - k, T))


valid = length >= 100
len_km = np.maximum(length / 1000, 0.1)
tie = np.random.default_rng(5).random(n) * 1e-6


def class_pct(v):
    out = np.zeros(n)
    out[valid] = pd.DataFrame({"r": rank[valid], "v": v[valid]}).groupby("r").v.rank(pct=True, method="first").values
    return out


# ---------------- 경로: m1_history_horizon.py와 같은 그래프·seed·출발 링크 → 같은 경로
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


active = np.where(past(2024, 4) > 0)[0]
rng_route = np.random.default_rng(11)
ROUTES = {}
for v in VARIANTS:
    ROUTES[v] = sample_routes(v, rng_route, active)
    log(f"경로 {v}: {len(ROUTES[v])}개, 평균 {np.mean([length[r].sum() for r in ROUTES[v]]) / 1000:.1f}km (m1_history_horizon 로그와 같아야 함)")

# ---------------- 평가
ROWS = []
for T, (pre, designs) in STAGES.items():
    y, c2 = Y1[T], past(T, 2)
    pct = {}
    for norm, f in (("km당", lambda s: s / len_km), ("링크당", lambda s: s)):
        for d in designs:
            pct[(d, norm)] = class_pct(f(P[f"{pre}_{d}"]))
        pct[(CNT, norm)] = class_pct(f(past(T, 4)) + tie)  # 동점(대부분 0건)은 길이와 무관하게 무작위로
        for d in designs:
            pct[(f"결합({d})", norm)] = 0.5 * pct[(d, norm)] + 0.5 * pct[(CNT, norm)]
    stage = f"{'선택' if T == 2024 else 'test'} {T}"
    for variant in VARIANTS:
        for scope in ("전체 구간", "사각 구간(최근 2년 0건)"):
            for K in KS:
                S = {m: {"hit": [], "acc": [], "km": []} for m in list(pct) + [("무작위(기댓값)", "")]}
                for ls in ROUTES[variant]:
                    el = ls[valid[ls]]
                    if scope != "전체 구간":
                        el = el[c2[el] == 0]
                    if len(el) < K:
                        continue
                    for m, p in pct.items():
                        sel = el[np.argsort(-p[el])[:K]]
                        S[m]["hit"].append((y[sel] > 0).sum())
                        S[m]["acc"].append(y[sel].sum())
                        S[m]["km"].append(length[sel].sum() / 1000)
                    r = S[("무작위(기댓값)", "")]
                    r["hit"].append((y[el] > 0).mean() * K)
                    r["acc"].append(y[el].mean() * K)
                    r["km"].append(length[el].mean() / 1000 * K)
                A = {m: {k: np.asarray(v, float) for k, v in d.items()} for m, d in S.items()}
                N = len(A[("무작위(기댓값)", "")]["hit"])
                bi = np.random.default_rng(T * 100 + K).integers(0, N, (NBOOT, N))
                print(f"\n---- [{stage}] {variant} / {scope} / 경로당 상위 {K}개 (경로 {N}개) ----")
                print(f"  {'방식':30s}{'사고 난 링크 비율':>12s}{'링크당 사고':>10s}{'km당 사고':>10s}{'평균 길이(m)':>12s}")
                for m, a in A.items():
                    hit, apl, apk, mlen = a["hit"].sum() / (N * K) * 100, a["acc"].sum() / (N * K), a["acc"].sum() / a["km"].sum(), a["km"].sum() / (N * K) * 1000
                    print(f"  {(m[0] + (' / ' + m[1] if m[1] else '')):30s}{hit:12.1f}{apl:10.3f}{apk:10.3f}{mlen:12.0f}")
                    ROWS.append(dict(stage=stage, variant=variant, scope=scope, K=K, method=m[0], norm=m[1], hit=hit, acc_per_link=apl, acc_per_km=apk, mean_len_m=mlen))
                for norm in ("km당", "링크당"):
                    for m in [d for d in designs] + [f"결합({d})" for d in designs]:
                        a, b = A[(m, norm)], A[(CNT, norm)]
                        dh = (a["hit"] - b["hit"]) / K * 100
                        lo_h, hi_h = np.percentile(dh[bi].mean(1), [2.5, 97.5])
                        bk = a["acc"][bi].sum(1) / a["km"][bi].sum(1) - b["acc"][bi].sum(1) / b["km"][bi].sum(1)
                        dk = a["acc"].sum() / a["km"].sum() - b["acc"].sum() / b["km"].sum()
                        lo_k, hi_k = np.percentile(bk, [2.5, 97.5])
                        print(f"    [{norm}] {m} − {CNT}: 사고 난 링크 비율 {dh.mean():+.1f}%p [{lo_h:+.1f}, {hi_h:+.1f}], km당 사고 {dk:+.3f} [{lo_k:+.3f}, {hi_k:+.3f}]")
                        ROWS.append(dict(stage=stage, variant=variant, scope=scope, K=K, method=f"{m} − {CNT}", norm=norm, hit=dh.mean(), hit_lo=lo_h, hit_hi=hi_h,
                                         acc_per_km=dk, km_lo=lo_k, km_hi=hi_k))
    log(f"{stage} 완료")

pd.DataFrame(ROWS).to_csv(OUT / "m1_route_normalization.csv", index=False, encoding="utf-8-sig")
log("완료")
