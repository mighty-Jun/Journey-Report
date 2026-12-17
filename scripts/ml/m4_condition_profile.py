"""M4: 도로 등급별 조건 프로파일 — 같은 기상 조건이 도로 유형마다 사고를 다르게 늘리는가.

전국 ASOS 96개 지점 x 2020~2025 모든 시간. 도로등급 그룹별로 (지점,시간) 사고 건수를 따로 세고,
지점 고정효과·시간대x평일/주말·월·연도를 통제한 포아송 회귀로 조건별 상대위험(IRR)과 95% 신뢰구간을 구한다.
출력: data/model_outputs/m4_irr.csv  (리포트는 '신뢰구간 하한 > 1.10' 이고 시간 수가 충분한 조건만 문장으로 사용)
"""
import glob
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

ROOT = Path(__file__).resolve().parents[2]
H0 = pd.Timestamp("2020-01-01 00:00")
SAMPLE = 0.2
GROUPS = {"고속·도시고속(101,102)": [101, 102], "일반국도(103)": [103], "특별·광역시도(104)": [104], "지방도(105,106)": [105, 106], "시군도(107)": [107]}
t0 = time.time()
rng = np.random.default_rng(0)

wx = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(str(ROOT / "data/asos_hourly/*.csv"))])
wx["h"] = ((pd.to_datetime(wx.tm) - H0) / pd.Timedelta(hours=1)).astype(np.int64)
wx = wx.sort_values(["stnId", "h"]).reset_index(drop=True)
for c in ["rn", "dsnw"]:
    wx[c] = wx[c].fillna(0)
wx["rn24"] = wx.groupby("stnId").rn.transform(lambda s: s.rolling(24, min_periods=1).sum())
wx = wx.dropna(subset=["ta", "ts", "ws", "hm", "vs"])

acc = pd.concat([pd.read_csv(f, dtype=str, low_memory=False, usecols=["acdnt_no", "nearest_stn_id", "weather_tm"]).merge(
    pd.read_csv(ROOT / f"data/taas_accidents_link/{Path(f).name}", dtype=str, low_memory=False, usecols=["acdnt_no", "road_rank"]), on="acdnt_no")
    for f in sorted(glob.glob(str(ROOT / "data/taas_accidents_weather/*.csv")))]).dropna()
acc["stnId"] = acc.nearest_stn_id.astype(float).astype(int)
acc["h"] = ((pd.to_datetime(acc.weather_tm) - H0) / pd.Timedelta(hours=1)).astype(np.int64)
acc["rank"] = acc.road_rank.astype(float).astype(int)
print(f"사고 {len(acc):,}건, 도로등급 분포:", acc["rank"].value_counts().sort_index().to_dict(), flush=True)

keep = rng.random(len(wx)) < SAMPLE
wxs = wx[keep].reset_index(drop=True)
ts = H0 + pd.to_timedelta(wxs.h, unit="h")
hour, month, year = ts.dt.hour.values, ts.dt.month.values, ts.dt.year.values
weekend = (ts.dt.dayofweek.values >= 5).astype(int)
night = ((hour >= 20) | (hour <= 5)).astype(float)
rn, rn24, ta, ts_, ws, ds, vs = (wxs[c].values for c in ["rn", "rn24", "ta", "ts", "ws", "dsnw", "vs"])

cols = {}
def dummies(prefix, values, drop):
    for v in np.unique(values):
        if v != drop:
            cols[f"{prefix}_{v}"] = (values == v).astype(np.float32)
dummies("stn", wxs.stnId.values, wxs.stnId.values[0])
dummies("hrwk", hour * 2 + weekend, 6)
dummies("mon", month, 5)
dummies("yr", year, 2020)
N_CTRL = len(cols)
COND = {
    "강수 x 야간(20~05시)": (rn > 0) & (night > 0),
    "강수 x 주간": (rn > 0) & (night == 0),
    "강한 비(5mm/h 이상)": rn > 5,
    "안개(시정 1km 미만)": vs < 100,
    "폭염(30℃ 이상)": ta >= 30,
    "지면 결빙권(지면온도 ≤0℃, 기온 ≤3℃)": (ts_ <= 0) & (ta <= 3),
    "신적설 있음": ds > 0,
    "강풍(8m/s 이상)": ws >= 8,
}
for k, v in COND.items():
    cols[k] = v.astype(np.float32)
names = list(cols)
X = np.column_stack([cols[c] for c in names]).astype(np.float64)

rows = []
for gname, ranks in GROUPS.items():
    a = acc[acc["rank"].isin(ranks)]
    cnt = a.groupby(["stnId", "h"]).size().rename("y")
    y = wxs.merge(cnt, left_on=["stnId", "h"], right_index=True, how="left")["y"].fillna(0).values
    m = PoissonRegressor(alpha=1e-6, max_iter=400, tol=1e-6).fit(X, y)
    mu = m.predict(X)
    Xa = np.column_stack([np.ones(len(X)), X])
    se = np.sqrt(np.diag(np.linalg.pinv((Xa * mu[:, None]).T @ Xa)))[1:]
    for i, n in enumerate(names):
        if i >= N_CTRL:
            irr = float(np.exp(m.coef_[i]))
            rows.append({"도로그룹": gname, "조건": n, "IRR": round(irr, 3), "하한": round(float(np.exp(m.coef_[i] - 1.96 * se[i])), 3),
                         "상한": round(float(np.exp(m.coef_[i] + 1.96 * se[i])), 3), "해당시간수": int(X[:, i].sum()),
                         "해당사고수": int(y[X[:, i] > 0].sum()), "그룹사고수": int(y.sum())})
    print(f"[{time.time() - t0:5.0f}s] {gname} 완료 (사고 {int(y.sum()):,})", flush=True)

df = pd.DataFrame(rows)
df.to_csv(Path(ROOT / "data/model_outputs/m4_irr.csv"), index=False, encoding="utf-8-sig")
print("\n=== 도로 그룹 x 조건 상대위험 (IRR, 95% CI 하한) — 하한>1.10 표시 ===")
piv = df.assign(txt=df.apply(lambda r: f"{r.IRR:.2f}({r.하한:.2f})" + ("*" if r.하한 > 1.10 else ""), axis=1)).pivot(index="조건", columns="도로그룹", values="txt")
print(piv[list(GROUPS)].to_string())
