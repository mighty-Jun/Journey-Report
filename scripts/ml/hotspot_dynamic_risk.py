"""사고다발 구간의 '시간 조건부 위험' 검증 (수원시).

질문: 사고가 반복된 구간(핫스팟) 안에서, 시간대·요일·기상·구조 정보로 '지금이 특히 위험한 시점'을
      골라낼 수 있는가? (정적 사고율만 쓰는 사고다발 방식 대비 얼마나 더 포착하는가)
- 핫스팟: 2020~2023년 사고 3건 이상인 수원시 링크
- 학습: 2020~2023(링크×시간, 비사고 시간은 2% 표본) / 평가: 2024~2025(비사고 5% 표본, 가중 복원)
- 비교: (a) 정적 사고율만, (b0) +시간·요일·월, (b) +기상, (c) +구조(차로·제한속도·굴곡도·연결도)
- 지표: 위험 상위 p% 링크-시간에 실제 사고가 몇 % 들어 있는가(capture@p), AUC
"""
import glob
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
RNG = np.random.default_rng(42)
H0 = pd.Timestamp("2020-01-01 00:00")
TRAIN_YEARS, TEST_YEARS = [2020, 2021, 2022, 2023], [2024, 2025]
Q_TRAIN, Q_TEST = 0.02, 0.05
HOT_MIN = 3


def hidx(ts):
    return ((ts - H0) / pd.Timedelta(hours=1)).astype(np.int64)


# ---- 사고 (수원시, 링크 매핑 완료분)
frames = []
for f in sorted(glob.glob(str(ROOT / "data/taas_accidents_link/accidents_*.csv"))):
    d = pd.read_csv(f, dtype=str, low_memory=False, usecols=["acdnt_no", "occrrnc_time_dc", "legaldong_name", "link_id"])
    frames.append(d[d.legaldong_name.str.startswith("경기도 수원시")])
acc = pd.concat(frames).dropna(subset=["link_id"])
acc["link_id"] = acc.link_id.astype(float).astype(np.int64)
acc["ts"] = pd.to_datetime(acc.acdnt_no.str[:8], format="%Y%m%d", errors="coerce") + pd.to_timedelta(acc.occrrnc_time_dc.str.strip().str[:2].astype(int), unit="h")
acc = acc.dropna(subset=["ts"])
acc["h"] = hidx(acc.ts)
acc["year"] = acc.ts.dt.year

# ---- 링크 속성 (수원 그래프 산출물 재사용)
nodes = pd.read_csv(ROOT / "data/gnn_suwon/nodes.csv", encoding="utf-8-sig")
geo = gpd.read_file(ROOT / "data/gnn_suwon/links.geojson").merge(nodes[["LINK_ID"]], on="LINK_ID")
g5179 = geo.to_crs(5179)
coords = g5179.geometry.apply(lambda g: (g.coords[0], g.coords[-1]) if g.geom_type == "LineString" else (g.geoms[0].coords[0], g.geoms[-1].coords[-1]))
chord = np.array([np.hypot(a[0] - b[0], a[1] - b[1]) for a, b in coords])
nodes = nodes.merge(pd.DataFrame({"LINK_ID": g5179.LINK_ID, "sinuosity": g5179.geometry.length.values / np.maximum(chord, 1.0)}), on="LINK_ID")
nodes["sinuosity"] = nodes.sinuosity.clip(upper=5)
edges = pd.read_csv(ROOT / "data/gnn_suwon/edges.csv", encoding="utf-8-sig")
deg = pd.concat([edges.iloc[:, 0], edges.iloc[:, 1]]).value_counts()
idx_to_id = nodes.LINK_ID.values  # edges는 인덱스 기준일 수 있으므로 아래에서 판별
if edges.iloc[:, 0].max() < len(nodes):
    nodes["degree"] = pd.Series(deg).reindex(range(len(nodes))).fillna(0).values
else:
    nodes["degree"] = nodes.LINK_ID.map(deg).fillna(0).values
nodes["ROAD_RANK"] = nodes.ROAD_RANK.astype(int)

# ---- 링크 → 최근접 ASOS 지점, 시간별 기상
stn = pd.read_csv(ROOT / "data/kma_stations.csv", encoding="utf-8-sig")
cen = geo.geometry.centroid
lon, lat = cen.x.values, cen.y.values
dd = (lon[:, None] - stn.lon.values[None]) ** 2 * 0.64 + (lat[:, None] - stn.lat.values[None]) ** 2
nodes["stn"] = stn.stn_id.values[dd.argmin(1)]
print("링크가 쓰는 관측지점:", nodes.stn.value_counts().to_dict())

wx = []
for s in nodes.stn.unique():
    for f in glob.glob(str(ROOT / f"data/asos_hourly/{s}_*.csv")):
        wx.append(pd.read_csv(f, encoding="utf-8-sig"))
wx = pd.concat(wx)
wx["h"] = hidx(pd.to_datetime(wx.tm))
wx = wx.sort_values(["stnId", "h"])
for c in ["rn", "dsnw"]:
    wx[c] = wx[c].fillna(0)
wx["rn3"] = wx.groupby("stnId").rn.transform(lambda s: s.rolling(3, min_periods=1).sum())
wx["rn24"] = wx.groupby("stnId").rn.transform(lambda s: s.rolling(24, min_periods=1).sum())
wx["dta3"] = wx.groupby("stnId").ta.transform(lambda s: s - s.shift(3))
WXC = ["ta", "ts", "rn", "rn3", "rn24", "ws", "hm", "dsnw", "vs", "dta3"]
wx = wx.set_index(["stnId", "h"])[WXC]

# ---- 핫스팟 정의 (학습기간 사고 3건 이상)
tr_acc = acc[acc.year.isin(TRAIN_YEARS)]
cnt_total = tr_acc.groupby("link_id").size()
hot = cnt_total[cnt_total >= HOT_MIN].index
L = nodes[nodes.LINK_ID.isin(hot)].reset_index(drop=True)
cnt_year = tr_acc.groupby(["link_id", "year"]).size().unstack(fill_value=0).reindex(L.LINK_ID).fillna(0)
print(f"핫스팟 링크 {len(L):,}개 (수원 전체 링크 {len(nodes):,}), 학습기간 사고 {int(cnt_total[hot].sum()):,}건")

pos_key = set(zip(acc.link_id, acc.h))


def build(years, q, loo):
    h_lo = int(hidx(pd.Series([pd.Timestamp(f"{years[0]}-01-01")]))[0])
    h_hi = int(hidx(pd.Series([pd.Timestamp(f"{years[-1]}-12-31 23:00")]))[0])
    rows = []
    n_hours = h_hi - h_lo + 1
    n_neg = int(n_hours * q)
    for i, r in L.iterrows():
        hs = RNG.choice(np.arange(h_lo, h_hi + 1), size=n_neg, replace=False)
        p = acc[(acc.link_id == r.LINK_ID) & (acc.h >= h_lo) & (acc.h <= h_hi)].h.unique()
        hs = np.unique(np.concatenate([hs, p]))
        rows.append(pd.DataFrame({"li": i, "h": hs}))
    d = pd.concat(rows, ignore_index=True)
    d["y"] = [int((L.LINK_ID.values[a], b) in pos_key) for a, b in zip(d.li.values, d.h.values)]
    d["w"] = np.where(d.y == 1, 1.0, 1.0 / q)
    ts = H0 + pd.to_timedelta(d.h, unit="h")
    d["hour"], d["dow"], d["month"], d["year"] = ts.dt.hour.values, ts.dt.dayofweek.values, ts.dt.month.values, ts.dt.year.values
    tot = cnt_total[L.LINK_ID].values
    if loo:
        yr_cnt = np.array([cnt_year.values[a, TRAIN_YEARS.index(b)] for a, b in zip(d.li.values, d.year.values)])
        d["rate"] = (tot[d.li.values] - yr_cnt) / (len(TRAIN_YEARS) - 1)
    else:
        d["rate"] = tot[d.li.values] / len(TRAIN_YEARS)
    for c in ["LANES", "MAX_SPD", "LENGTH", "ROAD_RANK", "sinuosity", "degree"]:
        d[c] = L[c].values[d.li.values].astype(float)
    key = pd.MultiIndex.from_arrays([L.stn.values[d.li.values], d.h.values])
    w = wx.reindex(key)
    for c in WXC:
        d[c] = w[c].values
    return d


print("학습/평가 표본 구성 중...")
train, test = build(TRAIN_YEARS, Q_TRAIN, True), build(TEST_YEARS, Q_TEST, False)
print(f"학습 {len(train):,}행(사고 {int(train.y.sum()):,}), 평가 {len(test):,}행(사고 {int(test.y.sum()):,}), 가중 평가 링크-시간 {test.w.sum():,.0f}")

TIME = ["hour", "dow", "month"]
STRUCT = ["LANES", "MAX_SPD", "LENGTH", "ROAD_RANK", "sinuosity", "degree"]
SETS = {"(b0) 정적+시간·요일·월": ["rate"] + TIME, "(b) +기상": ["rate"] + TIME + WXC, "(c) +구조": ["rate"] + TIME + WXC + STRUCT}


def capture(score, y, w, ps=(1, 2, 5, 10, 20)):
    o = np.argsort(-score, kind="stable")
    cw, cy = np.cumsum(w[o]), np.cumsum((y * w)[o])
    tot_w, tot_y = cw[-1], cy[-1]
    return {p: float(cy[np.searchsorted(cw, tot_w * p / 100)] / tot_y * 100) for p in ps}


res = {}
sa = test.rate.values + RNG.random(len(test)) * 1e-6  # (a) 정적: 동점은 무작위
res["(a) 정적 사고율만(사고다발 방식)"] = (capture(sa, test.y.values, test.w.values), roc_auc_score(test.y, sa, sample_weight=test.w))
for name, cols in SETS.items():
    m = HistGradientBoostingClassifier(max_iter=250, learning_rate=0.06, max_depth=6, min_samples_leaf=60, l2_regularization=1.0, random_state=0)
    m.fit(train[cols], train.y)
    s = m.predict_proba(test[cols])[:, 1]
    res[name] = (capture(s, test.y.values, test.w.values), roc_auc_score(test.y, s, sample_weight=test.w))

print("\n=== 사고다발 링크의 링크-시간 중 위험 상위 p%가 포착한 실제 사고 비율(%) / 균등 기대 = p% ===")
print(f"{'모델':32s}" + "".join(f"{'상위'+str(p)+'%':>9s}" for p in (1, 2, 5, 10, 20)) + "     AUC")
for k, (c, a) in res.items():
    print(f"{k:32s}" + "".join(f"{c[p]:9.1f}" for p in (1, 2, 5, 10, 20)) + f"   {a:.3f}")
