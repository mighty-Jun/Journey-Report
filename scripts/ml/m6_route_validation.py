"""v8: 운전자용 경로 리포트 관점의 M6 경로 검증 (시간 분할).

모델: 학습 전이 2020~21 이력 -> 2022~23 사고 (M1 포아송 GBM). 점수 부여: 2022~23 이력 특징. 정답: 2024~25 사고.
경로: 표준노드링크 위 임의 출발지-도착지의 최단 시간 경로(실제 운전 궤적이 아님). 두 유형
  일반도로 우선(고속도로 통행 강하게 회피, 일상 운전 경로에 가까움) / 고속 포함(최단 시간)
검증 질문
  Q1 경로 점수(km당 예측 위험)가 이후 사고율(km당 실제 사고)을 설명하는가?  (거리대별 경로 순위)
  Q2 리포트의 '주의 구간' 선택이 같은 경로의 다른 구간보다 실제로 사고가 더 났는가?  (경로당 상위 K개 링크; 사고다발식·무작위 대비)
  Q3 사각 구간(최근 2년 0건) 안에서도 모델이 고른 구간이 더 사고가 났는가?  (운전자 리포트의 차별점)
CI: 경로 단위 복원추출 부트스트랩(같은 지역 경로는 링크를 공유하므로 CI는 다소 좁게 나올 수 있음).
실행: python -X utf8 scripts/ml/m6_route_validation.py
"""
import gc
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor

from risk_core import OUT, Net, attach_link_index, link_history_features, load_accidents

t0 = time.time()
RNG = np.random.default_rng(11)
NROUTE = 600
KFLAG = 5
NBOOT = 500


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
n = net.n
base = np.load(OUT / "link_base.npz")
assert (base["link_id"] == net.L.LINK_ID.values).all()
length, rank, spd = base["length"].astype(float), base["rank"], base["spd"]
f_node, t_node = base["f_node"], base["t_node"]


def yv(years):
    return np.bincount(acc.li.values[acc.year.isin(years).values], minlength=n).astype(np.float64)


F_a = link_history_features(acc, net, [2020, 2021])
y_a, y_eval = yv([2022, 2023]), yv([2024, 2025])
m = HistGradientBoostingRegressor(loss="poisson", max_iter=700, learning_rate=0.06, max_depth=8, min_samples_leaf=200,
                                  l2_regularization=1.0, early_stopping=False, random_state=0).fit(F_a, y_a)
del F_a
gc.collect()
F_b = link_history_features(acc, net, [2022, 2023])
pred = m.predict(F_b).astype(np.float64)
past2 = F_b["link_all"].values.astype(np.float64)
past4 = past2 + yv([2020, 2021])
dens = F_b["d300_all"].values.astype(np.float64)
del F_b, m
gc.collect()
log(f"링크 점수 완료: 예측 합 {pred.sum():,.0f} / 실제(2024~25) {y_eval.sum():,.0f}")

# 링크 단위 '구간 위험 백분위'(도로등급 내, 길이 100m 이상 링크 대상): 리포트의 km당 위험 기준
len_km = np.maximum(length / 1000, 0.1)
valid = length >= 100
rate_km = pred / len_km
pct = np.zeros(n)
dfp = pd.DataFrame({"r": rank[valid], "v": rate_km[valid]})
pct[valid] = dfp.groupby("r").v.rank(pct=True, method="first").values
cnt_pct = np.zeros(n)  # 사고다발식: 과거 4년 건수 (도로등급 내 백분위, 동점은 무작위)
tie = RNG.random(n) * 1e-6
dfc = pd.DataFrame({"r": rank[valid], "v": past4[valid] + tie[valid]})
cnt_pct[valid] = dfc.groupby("r").v.rank(pct=True, method="first").values

# ---------------- 도로망 그래프 (route_report.py와 같은 방식)
nodes = np.unique(np.r_[f_node, t_node])
fi, ti = np.searchsorted(nodes, f_node), np.searchsorted(nodes, t_node)
speed = np.where(spd > 0, spd, 30)
w0 = length / (speed * 1000 / 3600)


def build_graph(variant):
    w = np.where(np.isin(rank, [101, 102]), w0 * 60, w0) if variant == "일반도로" else w0
    E = pd.DataFrame({"u": np.r_[fi, ti], "v": np.r_[ti, fi], "w": np.r_[w, w], "li": np.r_[np.arange(n), np.arange(n)]})
    E = E.sort_values("w").drop_duplicates(["u", "v"])
    G = csr_matrix((E.w.values, (E.u.values, E.v.values)), shape=(len(nodes), len(nodes)))
    return G, pd.Series(E.li.values, index=E.u.values.astype(np.int64) * len(nodes) + E.v.values)


def path_links(G, edge_link, src, dst, pred_):
    seq, cur = [dst], dst
    while cur != src:
        cur = pred_[cur]
        if cur < 0:
            return None
        seq.append(cur)
    seq = seq[::-1]
    return [int(edge_link[int(a) * len(nodes) + int(b)]) for a, b in zip(seq[:-1], seq[1:])]


active = np.where(past4 > 0)[0]  # 평가 이전에 사고 기록이 있는 링크(사람이 다니는 도로)에서 출발; 정답 연도는 쓰지 않는다


def sample_routes(variant):
    G, edge_link = build_graph(variant)
    routes = []
    tries = 0
    while len(routes) < NROUTE and tries < NROUTE * 3:
        tries += 1
        s = int(RNG.choice(active))
        dist, pr = dijkstra(G, directed=False, indices=int(fi[s]), return_predecessors=True, limit=40 * 60)
        ok = np.where((dist > 8 * 60) & (dist < 40 * 60))[0]
        if len(ok) == 0:
            continue
        ls = path_links(G, edge_link, int(fi[s]), int(RNG.choice(ok)), pr)
        if ls is None or len(ls) < 5:
            continue
        ls = list(dict.fromkeys(ls))
        km = length[ls].sum() / 1000
        if km < 4:
            continue
        routes.append(np.array(ls))
        if len(routes) % 100 == 0:
            log(f"  {variant}: 경로 {len(routes)}개")
    return routes


def route_stats(routes):
    rows = []
    for ls in routes:
        km = length[ls].sum() / 1000
        rows.append({"km": km, "pred": pred[ls].sum(), "act": y_eval[ls].sum(), "p2": past2[ls].sum(), "p4": past4[ls].sum(),
                     "hw": length[ls][np.isin(rank[ls], [101, 102])].sum() / 1000 / km})
    return pd.DataFrame(rows)


def boot_ci(f, arrs, B=NBOOT):
    N = len(next(iter(arrs.values())))
    vals = []
    for _ in range(B):
        ix = RNG.integers(0, N, N)
        vals.append(f({k: v[ix] for k, v in arrs.items()}))
    return np.percentile(vals, [2.5, 97.5])


def q1(variant, routes):
    R = route_stats(routes)
    print(f"\n======== [{variant}] Q1 경로 점수 vs 이후 사고율 (경로 {len(R)}개, 평균 {R.km.mean():.1f}km, 고속 비율 평균 {R.hw.mean() * 100:.0f}%) ========")
    print(f"경로 합계: 예측 {R.pred.sum():,.1f} / 실제 {R.act.sum():,.0f} (비 {R.act.sum() / R.pred.sum():.3f})")
    R["act_rate"] = R.act / R.km
    out = {}
    for name, col in (("M1 예측", "pred"), ("과거 2년 건수", "p2"), ("과거 4년 건수", "p4")):
        sc = R[col] / R.km
        rho = spearmanr(sc, R.act_rate).statistic
        lo, hi = boot_ci(lambda d: spearmanr(d["s"], d["a"]).statistic, {"s": sc.values, "a": R.act_rate.values}, 200)
        # 거리대별 5분위: 상위 20% 경로의 실제 사고율 / 하위 20%
        R["band"] = pd.cut(R.km, [0, 10, 20, 100], labels=["4~10km", "10~20km", "20km+"])
        r_top = []
        for b, g in R.assign(sc=sc).groupby("band", observed=True):
            if len(g) >= 10:
                q = g.sc.rank(pct=True, method="first")
                r_top.append((b, g.act[q > 0.8].sum() / g.km[q > 0.8].sum(), g.act[q <= 0.2].sum() / g.km[q <= 0.2].sum(), len(g)))
        out[name] = (rho, lo, hi, r_top)
        print(f"  {name:12s} Spearman(점수/km, 실제 사고율/km) = {rho:.3f}  95% CI [{lo:.3f}, {hi:.3f}]")
        for b, t, bt, nn in r_top:
            print(f"      {b:8s}(n={nn:3d}): 점수 상위 20% 경로 {t:.3f} 건/km vs 하위 20% 경로 {bt:.3f} 건/km → 비 {t / max(bt, 1e-9):.2f}")
    return R


def q23(variant, routes):
    stats = {m: {"hit": [], "flag": [], "acc": []} for m in ("M1 모델", "사고다발식(과거 4년 건수)", "무작위(기댓값)")}
    bl = {m: {"hit": [], "flag": [], "acc": []} for m in ("M1 모델", "과거 4년 건수(2년 0건 안에서)", "주변 300m 밀도(핫스팟식)", "무작위(기댓값)")}
    blind_share, n_blind_routes = [], 0
    for ls in routes:
        el = ls[valid[ls]]
        if len(el) < KFLAG:
            continue
        hit_all = (y_eval[el] > 0).astype(float)
        k = KFLAG
        top = el[np.argsort(-pct[el])[:k]]
        topc = el[np.argsort(-cnt_pct[el])[:k]]
        for nm, sel in (("M1 모델", top), ("사고다발식(과거 4년 건수)", topc)):
            stats[nm]["hit"].append((y_eval[sel] > 0).sum())
            stats[nm]["flag"].append(k)
            stats[nm]["acc"].append(y_eval[sel].sum())
        stats["무작위(기댓값)"]["hit"].append(hit_all.mean() * k)
        stats["무작위(기댓값)"]["flag"].append(k)
        stats["무작위(기댓값)"]["acc"].append(y_eval[el].mean() * k)
        blind_share.append((past2[top] == 0).mean())
        # 사각 구간(최근 2년 0건) 안에서 선택
        zb = el[past2[el] == 0]
        if len(zb) >= KFLAG:
            n_blind_routes += 1
            tb = zb[np.argsort(-pct[zb])[:KFLAG]]
            bl["M1 모델"]["hit"].append((y_eval[tb] > 0).sum())
            bl["M1 모델"]["flag"].append(KFLAG)
            bl["M1 모델"]["acc"].append(y_eval[tb].sum())
            for nm, v in (("과거 4년 건수(2년 0건 안에서)", past4[zb] + tie[zb]), ("주변 300m 밀도(핫스팟식)", dens[zb] + tie[zb])):
                tb2 = zb[np.argsort(-v)[:KFLAG]]
                bl[nm]["hit"].append((y_eval[tb2] > 0).sum())
                bl[nm]["flag"].append(KFLAG)
                bl[nm]["acc"].append(y_eval[tb2].sum())
            bl["무작위(기댓값)"]["hit"].append((y_eval[zb] > 0).mean() * KFLAG)
            bl["무작위(기댓값)"]["flag"].append(KFLAG)
            bl["무작위(기댓값)"]["acc"].append(y_eval[zb].mean() * KFLAG)
    print(f"\n======== [{variant}] Q2 경로당 주의 구간 상위 {KFLAG}개 링크: 이후 2년 사고 발생 비율 (경로 {len(stats['M1 모델']['hit'])}개) ========")
    print(f"{'방식':28s}{'사고난 링크 비율':>16s}{'95% CI':>20s}{'링크당 사고(건)':>16s}")
    res = {}
    for nm, d in stats.items():
        h, f, a = np.array(d["hit"], float), np.array(d["flag"], float), np.array(d["acc"], float)
        fn = lambda x: x["h"].sum() / x["f"].sum() * 100
        lo, hi = boot_ci(fn, {"h": h, "f": f})
        print(f"{nm:28s}{fn({'h': h, 'f': f}):15.1f}%{f'[{lo:.1f}, {hi:.1f}]':>20s}{a.sum() / f.sum():16.3f}")
        res[nm] = (h, f)
    hM, fM = res["M1 모델"]
    for ref in ("사고다발식(과거 4년 건수)", "무작위(기댓값)"):
        hr, fr = res[ref]
        d = lambda x: (x["a"].sum() / x["b"].sum() - x["c"].sum() / x["d"].sum()) * 100
        pt = d({"a": hM, "b": fM, "c": hr, "d": fr})
        lo, hi = boot_ci(d, {"a": hM, "b": fM, "c": hr, "d": fr})
        print(f"  M1 − {ref}: {pt:+.1f}%p [{lo:+.1f}, {hi:+.1f}]")
    print(f"  M1이 고른 주의 구간 중 사고다발식으로는 안 보이는 구간(최근 2년 0건) 비율: {np.mean(blind_share) * 100:.1f}% (경로 평균)")
    print(f"\n======== [{variant}] Q3 사각 구간(최근 2년 0건)만 대상, 경로당 상위 {KFLAG}개 링크 (해당 경로 {n_blind_routes}개) ========")
    out3 = {}
    for nm, d in bl.items():
        h, f, a = np.array(d["hit"], float), np.array(d["flag"], float), np.array(d["acc"], float)
        fn = lambda x: x["h"].sum() / x["f"].sum() * 100
        lo, hi = boot_ci(fn, {"h": h, "f": f})
        print(f"{nm:28s}{fn({'h': h, 'f': f}):15.1f}%{f'[{lo:.1f}, {hi:.1f}]':>20s}{a.sum() / f.sum():16.3f}")
        out3[nm] = (h, f)
    hM, fM = out3["M1 모델"]
    for ref in ("과거 4년 건수(2년 0건 안에서)", "주변 300m 밀도(핫스팟식)", "무작위(기댓값)"):
        hr, fr = out3[ref]
        d = lambda x: (x["a"].sum() / x["b"].sum() - x["c"].sum() / x["d"].sum()) * 100
        lo, hi = boot_ci(d, {"a": hM, "b": fM, "c": hr, "d": fr})
        print(f"  M1 − {ref}: {d({'a': hM, 'b': fM, 'c': hr, 'd': fr}):+.1f}%p [{lo:+.1f}, {hi:+.1f}]")


def q_pairs(variant, npair=300):
    """같은 출발-도착지의 두 경로(최단 시간 / 첫 경로 링크에 벌점을 준 대안)를 비교: 이후 사고율이 더 높은 쪽을 점수가 맞히는가."""
    G, edge_link = build_graph(variant)
    G.sort_indices()
    pairs, tries = [], 0
    while len(pairs) < npair and tries < npair * 6:
        tries += 1
        s_ = int(RNG.choice(active))
        dist, pr = dijkstra(G, directed=False, indices=int(fi[s_]), return_predecessors=True, limit=40 * 60)
        ok = np.where((dist > 8 * 60) & (dist < 40 * 60))[0]
        if len(ok) == 0:
            continue
        dst = int(RNG.choice(ok))
        l1 = path_links(G, edge_link, int(fi[s_]), dst, pr)
        if l1 is None or len(l1) < 8:
            continue
        G2 = G.copy()
        l1u = list(dict.fromkeys(l1))
        for li_ in l1u:
            a_, b_ = int(fi[li_]), int(ti[li_])
            for u, v in ((a_, b_), (b_, a_)):
                lo_, hi_ = G2.indptr[u], G2.indptr[u + 1]
                j = lo_ + np.searchsorted(G2.indices[lo_:hi_], v)
                if j < hi_ and G2.indices[j] == v:
                    G2.data[j] *= 3
        d2, pr2 = dijkstra(G2, directed=False, indices=int(fi[s_]), return_predecessors=True, limit=80 * 60)
        l2 = path_links(G2, edge_link, int(fi[s_]), dst, pr2)
        if l2 is None:
            continue
        l2u = list(dict.fromkeys(l2))
        a, b = np.array(l1u), np.array(l2u)
        shared = length[np.intersect1d(a, b)].sum()
        ka, kb = length[a].sum() / 1000, length[b].sum() / 1000
        if shared / min(ka, kb) / 1000 > 0.7 or max(ka, kb) / min(ka, kb) > 1.5:
            continue
        pairs.append((a, b, ka, kb))
    sc = {k: [] for k in ("M1 예측", "과거 2년 건수", "과거 4년 건수")}
    act, ratio = [], []
    for a, b, ka, kb in pairs:
        sc["M1 예측"].append(pred[a].sum() / ka - pred[b].sum() / kb)
        sc["과거 2년 건수"].append(past2[a].sum() / ka - past2[b].sum() / kb)
        sc["과거 4년 건수"].append(past4[a].sum() / ka - past4[b].sum() / kb)
        act.append(y_eval[a].sum() / ka - y_eval[b].sum() / kb)
        ratio.append(max(ka, kb) / min(ka, kb))
    act = np.array(act)
    print(f"\n======== [{variant}] Q1b 같은 출발-도착지 대안 경로 쌍 {len(pairs)}쌍 (겹침 70% 이하, 거리비 1.5 이하; 쌍 내 사고율 차이로 방향 판정) ========")
    big = np.abs(act) >= np.quantile(np.abs(act), 0.5)
    for k, v in sc.items():
        v = np.array(v)
        conc = lambda x: ((np.sign(x["v"]) == np.sign(x["a"])) & (x["a"] != 0)).sum() / max((x["a"] != 0).sum(), 1) * 100
        lo, hi = boot_ci(conc, {"v": v, "a": act})
        cb = conc({"v": v[big], "a": act[big]})
        print(f"  {k:12s} 위험이 더 높은 경로를 맞힌 비율 {conc({'v': v, 'a': act}):.1f}% [{lo:.1f}, {hi:.1f}]  (사고율 차이가 큰 상위 절반 쌍에서 {cb:.1f}%)")


for variant in ("일반도로", "고속포함"):
    log(f"== {variant} 경로 생성")
    routes = sample_routes(variant)
    q1(variant, routes)
    q23(variant, routes)
    q_pairs(variant)
    log(f"{variant} 완료")
log("완료")
