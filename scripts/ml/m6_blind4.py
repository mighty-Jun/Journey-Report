"""v8: 과거 4년 무이력 링크에서의 M1 가치 확인 (사고다발식은 전부 동점이라 순위를 못 매기는 구간). m6_route_validation.py 후속.

(모델·경로 생성은 m6_route_validation.py와 같고 평가 부분만 다르다. 이하 원 설명)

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


def boot_ci(f, arrs, B=NBOOT):
    N = len(next(iter(arrs.values())))
    vals = []
    for _ in range(B):
        ix = RNG.integers(0, N, N)
        vals.append(f({k: v[ix] for k, v in arrs.items()}))
    return np.percentile(vals, [2.5, 97.5])


def pick(el, score, k):
    return el[np.argsort(-score[el])[:k]]


# ---------------- 4년 무이력 링크: 과거 4년 건수는 전부 0이라 순위를 못 매긴다 (동점)
zero4 = past4 == 0
log(f"과거 4년(2020~23) 무이력 링크 {zero4.sum():,}개 ({zero4.mean() * 100:.1f}%), 이 중 2024~25 사고 {y_eval[zero4].sum():,.0f}건 ({y_eval[zero4].sum() / y_eval.sum() * 100:.1f}%)")

# 전국 포착률: 무이력 링크 안에서 위험 상위 20%가 포착한 2024~25 사고 (셀 부트스트랩 CI)
cell = pd.factorize(np.floor(net.cx / 10_000).astype(np.int64) * 100000 + np.floor(net.cy / 10_000).astype(np.int64))[0]
ncell = cell.max() + 1
idx = np.where(zero4)[0]
NAT = {"M1": pred, "주변 300m 밀도": dens, "링크 길이": length, "무작위": RNG.random(n)}
wb = RNG.multinomial(ncell, np.full(ncell, 1 / ncell), size=300).astype(np.float64)
print(f"\n======== 전국, 과거 4년 무이력 링크({len(idx):,}개) 안에서 위험 상위 20%가 포착한 2024~25 사고 ========")
nat_parts = {}
for nm, sc in NAT.items():
    s_ = sc[idx] + RNG.random(len(idx)) * 1e-9
    top = idx[np.argsort(-s_)[: int(np.ceil(len(idx) * 0.2))]]
    sel = np.bincount(cell[top], weights=y_eval[top], minlength=ncell)
    tot = np.bincount(cell[idx], weights=y_eval[idx], minlength=ncell)
    nat_parts[nm] = (sel, tot)
    b = (wb @ sel) / (wb @ tot) * 100
    print(f"  {nm:14s} {sel.sum() / tot.sum() * 100:5.1f}%  [{np.percentile(b, 2.5):.1f}, {np.percentile(b, 97.5):.1f}]")
for nm in ("주변 300m 밀도", "링크 길이", "무작위"):
    d = (wb @ nat_parts["M1"][0]) / (wb @ nat_parts["M1"][1]) * 100 - (wb @ nat_parts[nm][0]) / (wb @ nat_parts[nm][1]) * 100
    print(f"  M1 − {nm}: {d.mean():+.1f}%p [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]")

# 경로 안에서: 무이력 링크만 대상, 경로당 상위 K
SC = {"M1": pct, "주변 300m 밀도(핫스팟식)": None, "링크 길이": None}
pc = np.zeros(n)
pc[valid] = pd.DataFrame({"r": rank[valid], "v": dens[valid] + tie[valid]}).groupby("r").v.rank(pct=True, method="first").values
SC["주변 300m 밀도(핫스팟식)"] = pc
SC["링크 길이"] = length


def evaluate(variant, routes):
    for kname in ("3", "5", "10", "상위20%"):
        H = {m: [] for m in list(SC) + ["무작위(기댓값)"]}
        Fc = {m: [] for m in H}
        A = {m: [] for m in H}
        for ls in routes:
            el = ls[valid[ls] & zero4[ls]]
            k = int(np.ceil(len(el) * 0.2)) if kname == "상위20%" else int(kname)
            if len(el) < max(k, 3):
                continue
            for m, sc in SC.items():
                sel = pick(el, sc, k)
                H[m].append((y_eval[sel] > 0).sum())
                Fc[m].append(k)
                A[m].append(y_eval[sel].sum())
            H["무작위(기댓값)"].append((y_eval[el] > 0).mean() * k)
            Fc["무작위(기댓값)"].append(k)
            A["무작위(기댓값)"].append(y_eval[el].mean() * k)
        nR = len(H["M1"])
        print(f"\n---- [{variant}] 4년 무이력 링크만, 경로당 상위 {kname}개 (경로 {nR}개) ----")
        print(f"{'방식':28s}{'사고난 링크 비율':>14s}{'95% CI':>18s}{'링크당 사고':>12s}")
        arrs = {m: (np.array(H[m], float), np.array(Fc[m], float), np.array(A[m], float)) for m in H}
        for m, (h, f, a) in arrs.items():
            fn = lambda x: x["h"].sum() / x["f"].sum() * 100
            lo, hi = boot_ci(fn, {"h": h, "f": f}, 300)
            print(f"{m:28s}{fn({'h': h, 'f': f}):13.1f}%{f'[{lo:.1f}, {hi:.1f}]':>18s}{a.sum() / f.sum():12.3f}")
        for ref in ("주변 300m 밀도(핫스팟식)", "링크 길이", "무작위(기댓값)"):
            d = lambda x: (x["a"].sum() / x["b"].sum() - x["c"].sum() / x["d"].sum()) * 100
            arg = {"a": arrs["M1"][0], "b": arrs["M1"][1], "c": arrs[ref][0], "d": arrs[ref][1]}
            lo, hi = boot_ci(d, arg, 300)
            print(f"  M1 − {ref}: {d(arg):+.1f}%p [{lo:+.1f}, {hi:+.1f}]")


for variant in ("일반도로", "고속포함"):
    log(f"== {variant} 경로 생성")
    routes = sample_routes(variant)
    evaluate(variant, routes)
    log(f"{variant} 완료")
log("완료")
