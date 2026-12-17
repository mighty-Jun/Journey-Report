"""시간대·요일·계절·지점·연도를 통제한 뒤에도 기상이 사고 발생과 연관되는가? (전국, 지점-시간 포아송 회귀)

- 단위: ASOS 96개 지점 x 2020~2025 모든 시간(약 500만 행), 사고는 최근접 지점·발생 시각으로 집계
- 통제: 지점 고정효과(교통량·도로환경의 지점별 차이 흡수), 시간대x평일/주말, 월, 연도
- 기상: 강수 강도, 직전 24h 강수(젖은 노면), 기온 구간, 지면 결빙, 적설, 안개, 강풍
- 결과: 상대위험(IRR) = 해당 조건일 때 사고율 / 기준 조건일 때 사고율 (시간대 등 통제 후)
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

ROOT = Path(__file__).resolve().parents[2]
H0 = pd.Timestamp("2020-01-01 00:00")
SAMPLE = 0.25
rng = np.random.default_rng(0)

wx = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(str(ROOT / "data/asos_hourly/*.csv"))])
wx["h"] = ((pd.to_datetime(wx.tm) - H0) / pd.Timedelta(hours=1)).astype(np.int64)
wx = wx.sort_values(["stnId", "h"]).reset_index(drop=True)
for c in ["rn", "dsnw"]:
    wx[c] = wx[c].fillna(0)
wx["rn24"] = wx.groupby("stnId").rn.transform(lambda s: s.rolling(24, min_periods=1).sum())
wx = wx.dropna(subset=["ta", "ts", "ws", "hm", "vs"])

acc = pd.concat([pd.read_csv(f, dtype=str, low_memory=False, usecols=["nearest_stn_id", "weather_tm"]) for f in sorted(glob.glob(str(ROOT / "data/taas_accidents_weather/*.csv")))]).dropna()
acc["stnId"] = acc.nearest_stn_id.astype(float).astype(int)
acc["h"] = ((pd.to_datetime(acc.weather_tm) - H0) / pd.Timedelta(hours=1)).astype(np.int64)
cnt = acc.groupby(["stnId", "h"]).size().rename("y")
wx = wx.merge(cnt, left_on=["stnId", "h"], right_index=True, how="left")
wx["y"] = wx.y.fillna(0)
wx = wx[rng.random(len(wx)) < SAMPLE].reset_index(drop=True)
print(f"행 {len(wx):,}, 사고 {int(wx.y.sum()):,}")

ts = H0 + pd.to_timedelta(wx.h, unit="h")
hour, month, year = ts.dt.hour.values, ts.dt.month.values, ts.dt.year.values
weekend = (ts.dt.dayofweek.values >= 5).astype(int)
night = ((hour >= 20) | (hour <= 5)).astype(float)
morning = ((hour >= 6) & (hour <= 9)).astype(float)

cols, names = {}, {}
def dummies(prefix, values, drop):
    for v in np.unique(values):
        if v != drop:
            cols[f"{prefix}_{v}"] = (values == v).astype(np.float32)
dummies("stn", wx.stnId.values, wx.stnId.values[0])
dummies("hrwk", hour * 2 + weekend, 3 * 2)  # 기준: 03시 평일
dummies("mon", month, 5)
dummies("yr", year, 2020)

rn, rn24, ta, ts_, ws, ds, vs = (wx[c].values for c in ["rn", "rn24", "ta", "ts", "ws", "dsnw", "vs"])
W = {
    "강수 약(0~1mm/h)": ((rn > 0) & (rn <= 1)),
    "강수 중(1~5mm/h)": ((rn > 1) & (rn <= 5)),
    "강수 강(5mm/h 이상)": (rn > 5),
    "강수 없음+직전24h 5mm 이상(젖은 노면)": ((rn == 0) & (rn24 >= 5)),
    "기온 -5℃ 미만": (ta < -5),
    "기온 -5~0℃": ((ta >= -5) & (ta < 0)),
    "기온 0~3℃": ((ta >= 0) & (ta < 3)),
    "기온 3~10℃": ((ta >= 3) & (ta < 10)),
    "기온 25~30℃": ((ta >= 25) & (ta < 30)),
    "기온 30℃ 이상": (ta >= 30),
    "지면온도 0℃ 이하(기온 3℃ 이하)": ((ts_ <= 0) & (ta <= 3)),
    "신적설 있음": (ds > 0),
    "시정 1km 미만(안개)": (vs < 100),
    "풍속 8m/s 이상": (ws >= 8),
    "풍속 14m/s 이상": (ws >= 14),
}
for k, v in W.items():
    cols[k] = v.astype(np.float32)
# 상호작용: 같은 기상이 시간대에 따라 다르게 작용하는가
rain_any = (rn > 0)
cols["[교호] 강수 x 야간(20~05시)"] = (rain_any * night).astype(np.float32)
cols["[교호] 기온 3℃ 이하 x 출근(06~09시)"] = ((ta <= 3) * morning).astype(np.float32)
names = list(cols)
X = np.column_stack([cols[c] for c in names]).astype(np.float64)
y = wx.y.values
print("회귀 적합 중...", X.shape)
m = PoissonRegressor(alpha=1e-6, max_iter=500, tol=1e-6).fit(X, y)
mu = m.predict(X)
Xa = np.column_stack([np.ones(len(X)), X])
cov = np.linalg.pinv((Xa * mu[:, None]).T @ Xa)
se = np.sqrt(np.diag(cov))[1:]
coef = m.coef_
rows = []
for i, n in enumerate(names):
    if n in W or n.startswith("[교호]"):
        irr, lo, hi = np.exp(coef[i]), np.exp(coef[i] - 1.96 * se[i]), np.exp(coef[i] + 1.96 * se[i])
        rows.append((n, irr, lo, hi, int(cols[n].sum()), float(cols[n].astype(bool) @ y)))
print("\n조건 | 상대위험 IRR (95% CI) | 해당 시간 수 | 해당 사고 수  (기준: 기온 10~25℃·강수 없음·시정/풍속 양호, 시간대·요일·월·연도·지점 통제)")
for n, irr, lo, hi, nh, na in rows:
    print(f"{n:40s} {irr:5.2f} ({lo:4.2f}~{hi:4.2f})  {nh:>8,}h  {int(na):>7,}건")
