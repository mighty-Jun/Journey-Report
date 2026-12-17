"""관문 실험: 사고다발 방식(과거 사고 건수 순위)이 놓치는 구간의 위험을 미리 짚어낼 수 있는가.

- 단위: 표준노드링크 링크(도시 권역)
- 학습: 2020~2021 이력 특징 -> 2022~2023 사고 건수 / 평가: 2022~2023 이력 특징 -> 2024~2025 사고 건수
  (학습과 평가 모두 '직전 2년 이력 -> 다음 2년 사고'로 같은 구조)
- 비교:
  B1  과거 2년 사고 건수 순위(사고다발 방식)
  B2  과거 4년(2020~2023) 사고 건수 순위(더 긴 이력을 쓴 강한 기준선, 평가에서만 가능)
  M1  도로 속성 + 자기 이력(포아송 GBM)
  M2  M1 + 이웃 도로망(1·2-hop 이웃 이력·속성) + 주변 반경 사고 밀도
- 핵심 지표:
  (1) 전체 링크 중 위험 상위 k%가 다음 2년 사고의 몇 %를 포착하는가
  (2) [사각] 과거 2년 0건 링크만 놓고, 상위 k%가 그 링크들에서 난 사고의 몇 %를 포착하는가
      (사고다발 방식은 이 링크들을 구분하지 못하므로 기대값 = k%)
  (3) [사각] 과거 2년 1~2건(다발 기준 미달) 링크도 같은 방식

사용: python scripts/ml/blindspot_gate.py 수원   (또는 충주, 제천)
"""
import glob
import sys
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
CITY = {"수원": "경기도 수원시", "충주": "충청북도 충주시", "제천": "충청북도 제천시"}[sys.argv[1] if len(sys.argv) > 1 else "수원"]
RNG = np.random.default_rng(0)
KS = (1, 5, 10, 20)

# ---------------- 사고
frames = []
for f in sorted(glob.glob(str(ROOT / "data/taas_accidents_link/accidents_*.csv"))):
    d = pd.read_csv(f, dtype=str, low_memory=False,
                    usecols=["acdnt_year", "legaldong_name", "link_id", "lon", "lat", "x_crdnt", "y_crdnt", "acdnt_hdc"])
    frames.append(d[d.legaldong_name.str.startswith(CITY)])
acc = pd.concat(frames).dropna(subset=["link_id"])
acc["link_id"] = acc.link_id.astype(float).astype(np.int64)
acc["year"] = acc.acdnt_year.astype(int)
for c in ["lon", "lat", "x_crdnt", "y_crdnt"]:
    acc[c] = acc[c].astype(float)
acc["ped"] = (acc.acdnt_hdc.str.strip() == "차대사람").astype(int)
print(f"[{CITY}] 사고 {len(acc):,}건")

# ---------------- 권역 링크 (사고 위경도 1~99 백분위 bbox + 버퍼)
lo_lon, hi_lon = acc.lon.quantile([0.01, 0.99])
lo_lat, hi_lat = acc.lat.quantile([0.01, 0.99])
links = gpd.read_file(ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp")
for c in ["LINK_ID", "F_NODE", "T_NODE"]:
    links[c] = links[c].astype(np.int64)
l4326 = links.to_crs(4326)
idx = l4326.cx[lo_lon - 0.01:hi_lon + 0.01, lo_lat - 0.01:hi_lat + 0.01].index
L = links.loc[idx].reset_index(drop=True)
L = L.to_crs(5179)
print(f"권역 링크 {len(L):,}개")

# 도로 속성 + 기하 특징
for c in ["LANES", "MAX_SPD", "ROAD_RANK"]:
    L[c] = pd.to_numeric(L[c], errors="coerce").fillna(0)
L["LENGTH"] = L.geometry.length
L["is_bridge_tunnel"] = pd.to_numeric(L.ROAD_TYPE, errors="coerce").fillna(0)  # 도로유형 코드(일반/교량/터널 등) 그대로 사용
def ends(g):
    if g.geom_type == "LineString":
        return g.coords[0], g.coords[-1]
    return g.geoms[0].coords[0], g.geoms[-1].coords[-1]
e = L.geometry.apply(ends)
chord = np.array([np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in e])
L["sinuosity"] = np.clip(L.LENGTH / np.maximum(chord, 1.0), 1, 5)
cen = L.geometry.centroid
L["cenx"], L["ceny"] = cen.x.values, cen.y.values

# 선그래프: 교차점(F/T_NODE) 공유 링크끼리 연결
node_links = pd.concat([L[["F_NODE"]].rename(columns={"F_NODE": "n"}).reset_index(),
                        L[["T_NODE"]].rename(columns={"T_NODE": "n"}).reset_index()])
pairs = node_links.merge(node_links, on="n")
pairs = pairs[pairs.index_x != pairs.index_y][["index_x", "index_y"]].drop_duplicates()
nbr = pairs.groupby("index_x").index_y.apply(np.array).reindex(range(len(L))).apply(lambda v: v if isinstance(v, np.ndarray) else np.array([], int))
L["degree"] = nbr.apply(len).values
node_deg = node_links.n.value_counts()
L["node_deg_max"] = np.maximum(L.F_NODE.map(node_deg).values, L.T_NODE.map(node_deg).values)
print(f"엣지 {len(pairs):,}개")

pos = {lid: i for i, lid in enumerate(L.LINK_ID.values)}
acc = acc[acc.link_id.isin(pos)].copy()
acc["li"] = acc.link_id.map(pos)
tree_acc_all = acc


def counts(years, col=None):
    s = acc[acc.year.isin(years)]
    if col:
        s = s[s[col] == 1]
    return np.bincount(s.li.values, minlength=len(L)).astype(float)


def neighbor_agg(v):
    s1 = np.array([v[n].sum() for n in nbr])
    m1 = np.array([v[n].max() if len(n) else 0 for n in nbr])
    s2 = np.array([s1[n].sum() for n in nbr]) - L.degree.values * v  # 2-hop 근사(자기 제외)
    return s1, m1, s2


def features(hist_years):
    c = counts(hist_years)
    F = pd.DataFrame({
        "past": c, "past_last": counts(hist_years[-1:]), "past_ped": counts(hist_years, "ped"),
        "LANES": L.LANES, "MAX_SPD": L.MAX_SPD, "ROAD_RANK": L.ROAD_RANK, "LENGTH": L.LENGTH,
        "sinuosity": L.sinuosity, "degree": L.degree, "node_deg_max": L.node_deg_max, "is_bt": L.is_bridge_tunnel,
    })
    s1, m1, s2 = neighbor_agg(c)
    F["nb_sum"], F["nb_max"], F["nb2_sum"] = s1, m1, s2
    F["nb_lanes_max"] = [L.LANES.values[n].max() if len(n) else 0 for n in nbr]
    F["nb_spd_max"] = [L.MAX_SPD.values[n].max() if len(n) else 0 for n in nbr]
    h = acc[acc.year.isin(hist_years)]
    t = cKDTree(np.c_[h.x_crdnt.values, h.y_crdnt.values])
    cc = np.c_[L.cenx.values, L.ceny.values]
    F["dens100"] = np.array([len(x) for x in t.query_ball_point(cc, 100)])
    F["dens300"] = np.array([len(x) for x in t.query_ball_point(cc, 300)])
    return F


SELF = ["past", "past_last", "past_ped", "LANES", "MAX_SPD", "ROAD_RANK", "LENGTH", "sinuosity", "degree", "node_deg_max", "is_bt"]
GRAPH = SELF + ["nb_sum", "nb_max", "nb2_sum", "nb_lanes_max", "nb_spd_max", "dens100", "dens300"]

Ftr, ytr = features([2020, 2021]), counts([2022, 2023])
Fte, yte = features([2022, 2023]), counts([2024, 2025])
past4 = counts([2020, 2021, 2022, 2023])
print(f"학습 목표 사고 {int(ytr.sum()):,}건, 평가 목표 사고 {int(yte.sum()):,}건")


def fit(cols):
    m = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, max_depth=6,
                                      min_samples_leaf=40, l2_regularization=1.0, random_state=0)
    m.fit(Ftr[cols], ytr)
    return m.predict(Fte[cols])


scores = {
    "B1 과거 2년 건수 순위(사고다발 방식)": Fte.past.values,
    "B2 과거 4년 건수 순위": past4,
    "B3 주변 300m 사고밀도(핫스팟 지도식)": Fte.dens300.values,
    "B4 링크 길이만": Fte.LENGTH.values,
    "M1 속성+자기 이력": fit(SELF),
    "M2 +이웃 도로망·주변 밀도": fit(GRAPH),
}


def capture(score, y, mask, ks=KS):
    s = score[mask] + RNG.random(mask.sum()) * 1e-9  # 동점은 무작위
    yy = y[mask]
    o = np.argsort(-s)
    cy = np.cumsum(yy[o])
    n = len(o)
    return [cy[max(int(np.ceil(n * k / 100)) - 1, 0)] / max(cy[-1], 1) * 100 for k in ks]


groups = {
    "전체 링크": np.ones(len(L), bool),
    "[사각] 과거 2년 0건 링크": Fte.past.values == 0,
    "[사각] 과거 2년 1~2건 링크": (Fte.past.values >= 1) & (Fte.past.values <= 2),
}
print(f"\n평가기간(2024~25) 사고 {int(yte.sum()):,}건 중: 과거 2년 0건 링크 {yte[groups['[사각] 과거 2년 0건 링크']].sum():.0f}건 "
      f"({yte[groups['[사각] 과거 2년 0건 링크']].sum() / yte.sum() * 100:.1f}%), 1~2건 링크 {yte[groups['[사각] 과거 2년 1~2건 링크']].sum():.0f}건 "
      f"({yte[groups['[사각] 과거 2년 1~2건 링크']].sum() / yte.sum() * 100:.1f}%), 3건 이상 링크 {yte[Fte.past.values >= 3].sum():.0f}건")
for gname, mask in groups.items():
    print(f"\n=== {gname} ({mask.sum():,}개 링크, 다음 2년 사고 {yte[mask].sum():.0f}건): 위험 상위 k% 링크가 포착한 사고 % ===")
    print(f"{'모델':30s}" + "".join(f"{'상위' + str(k) + '%':>9s}" for k in KS) + "   AUC(사고 유무)")
    for name, s in scores.items():
        cap = capture(s, yte, mask)
        try:
            auc = roc_auc_score(yte[mask] > 0, s[mask] + RNG.random(mask.sum()) * 1e-9)
        except ValueError:
            auc = float("nan")
        print(f"{name:30s}" + "".join(f"{c:9.1f}" for c in cap) + f"   {auc:.3f}")

# 중요 특징
from sklearn.inspection import permutation_importance
m = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.05, max_depth=6, min_samples_leaf=40,
                                  l2_regularization=1.0, random_state=0).fit(Ftr[GRAPH], ytr)
zero = Fte.past.values == 0
pi = permutation_importance(m, Fte[GRAPH][zero], yte[zero], n_repeats=3, random_state=0, scoring="neg_mean_poisson_deviance")
print("\n[과거 0건 링크에서 M2가 의존한 특징 상위]")
for i in np.argsort(-pi.importances_mean)[:8]:
    print(f"  {GRAPH[i]:14s} {pi.importances_mean[i]:.4f}")
