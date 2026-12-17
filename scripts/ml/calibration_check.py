"""v8 보완 2: M1·M2·M3 확률/기대값의 calibration 검증 (ML 6주차 §13, 5주차 §11 절차).

지금까지 지표(AUC, 상위 k% 포착률, 로그손실)는 순위·분류 품질이었다. 리포트는 "기대 위험 = M1 × M2 확률", "사망 위험",
"약 1.4배" 같이 값 자체를 쓰므로, 예측값이 실제 빈도와 맞는지(calibration)를 따로 확인한다.

구성
  A. 기존 설정(학습 2020~23 → 평가 2024~25) 그대로의 raw 진단: Brier, ECE, 분위(decile)별 예측 vs 실제 (M2·M3)
  B. 3분할 설정(학습 2020~22 / calibration 2023 / 평가 2024~25)에서 isotonic 보정 전·후 비교 (M2·M3)
  C. M1: 평가 전이(2022~23 이력 → 2024~25 사고)의 decile별 예측 건수 vs 실제 건수, Poisson deviance, 보정 전·후
     보정 전이는 (2021~22 이력 → 2023~24 사고)로 학습 전이(2020~21 → 2022~23)와 평가 전이 사이에 둔다. 연도가 일부 겹친다(한계).
실행: python -X utf8 scripts/ml/calibration_check.py   (수 분~십수 분)
"""
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import log_loss, mean_poisson_deviance

from risk_core import (OUT, TYPES, Net, accident_features_loo, attach_link_index, context_frame, link_history_features,
                       load_accidents)

t0 = time.time()
OUTDIR = OUT


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


def brier(y, p):
    return float(np.mean((p - y) ** 2))


def ece(y, p, bins=10):
    """분위수 bin 기반 기대 보정 오차(가중 평균 |평균예측 - 실제비율|)."""
    q = pd.qcut(p, bins, labels=False, duplicates="drop")
    d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(n=("y", "size"), y=("y", "mean"), p=("p", "mean"))
    return float((d.n * (d.p - d.y).abs()).sum() / d.n.sum()), d


def reliability(y, p, name, extra_top=True):
    e, d = ece(y, p)
    print(f"\n[{name}] Brier {brier(y, p):.5f}  ECE {e:.5f}  (평균 예측 {p.mean():.4f} / 실제 {y.mean():.4f})")
    print("  decile  n         평균예측   실제비율   비(실제/예측)")
    for i, r in d.iterrows():
        print(f"  {int(i) + 1:>3d}  {int(r.n):>8d}   {r.p:8.4f}   {r.y:8.4f}   {r.y / max(r.p, 1e-9):6.2f}")
    if extra_top:
        top = p >= np.quantile(p, 0.99)
        print(f"  상위1%  {top.sum():>8d}   {p[top].mean():8.4f}   {y[top].mean():8.4f}   {y[top].mean() / max(p[top].mean(), 1e-9):6.2f}")
    return e


def clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)


def poisson_gbm():
    return HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, max_depth=8, min_samples_leaf=200,
                                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=25, random_state=0)


acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
log(f"사고 {len(acc):,}건, 링크 {net.n:,}개")

# ================= C. M1 =================
log("M1: 3개 전이 특징 생성")
FA_, FM_, FB_ = (link_history_features(acc, net, list(w)) for w in ((2020, 2021), (2021, 2022), (2022, 2023)))


def yv(years):
    return np.bincount(acc.li.values[acc.year.isin(years).values], minlength=net.n).astype(np.float32)


yA, yMid, yB = yv([2022, 2023]), yv([2023, 2024]), yv([2024, 2025])
m1 = poisson_gbm().fit(FA_, yA)
pM, pB = m1.predict(FM_).astype(float), m1.predict(FB_).astype(float)
past2 = FB_["link_all"].values


def m1_table(y, p, name, mask=None):
    if mask is not None:
        y, p = y[mask], p[mask]
    q = pd.qcut(pd.Series(p).rank(method="first"), 10, labels=False)
    d = pd.DataFrame({"y": y, "p": p, "q": q}).groupby("q").agg(n=("y", "size"), p=("p", "mean"), y=("y", "mean"))
    dev = mean_poisson_deviance(y, np.clip(p, 1e-9, None))
    dev0 = mean_poisson_deviance(y, np.full_like(p, y.mean() if mask is None else y.mean()))
    print(f"\n[{name}] 합계 예측 {p.sum():,.0f} / 실제 {y.sum():,.0f} (비 {y.sum() / p.sum():.3f})  Poisson deviance {dev:.4f} (평균만 쓰면 {dev0:.4f})")
    print("  decile  평균예측(건/링크)  실제(건/링크)   비(실제/예측)")
    for i, r in d.iterrows():
        print(f"  {int(i) + 1:>3d}  {r.p:14.5f}  {r.y:14.5f}   {r.y / max(r.p, 1e-12):7.2f}")
    top = p >= np.quantile(p, 0.99)
    print(f"  상위1%  {p[top].mean():12.5f}  {y[top].mean():14.5f}   {y[top].mean() / p[top].mean():7.2f}")
    return d, dev


log("M1 보정 전(raw) 진단 — 평가 전이(2022~23 → 2024~25)")
m1_table(yB, pB, "M1 raw 전체")
m1_table(yB, pB, "M1 raw 과거2년0건 링크", past2 == 0)
m1_table(yB, pB, "M1 raw 과거2년1~2건 링크", (past2 >= 1) & (past2 <= 2))

iso1 = IsotonicRegression(y_min=0, out_of_bounds="clip").fit(pM, yMid)
pB_cal = iso1.predict(pB)
m1_table(yB, pB_cal, "M1 isotonic 보정 후 전체")
m1_table(yB, pB_cal, "M1 isotonic 보정 후 과거2년0건 링크", past2 == 0)
s = yMid.sum() / pM.sum()
print(f"\n(참고) 단순 배율 보정: 보정 전이 실제/예측 = {s:.3f} → 평가 합계 예측 {pB.sum() * s:,.0f} / 실제 {yB.sum():,.0f}")
del FA_, FM_, FB_

# ================= A/B. M2·M3 =================
ctx = context_frame(acc)
K = len(TYPES)


def build(train_years):
    FA = accident_features_loo(acc, net, train_years)
    return pd.concat([ctx, FA], axis=1)


# ---- A. 기존 설정: 학습 2020~23, 평가 2024~25 (raw 진단만)
log("M2/M3 A: 기존 설정 raw 진단")
tr = acc.year.isin([2020, 2021, 2022, 2023]).values
te = ~tr
X = build([2020, 2021, 2022, 2023])
m2 = clf().fit(X[tr], acc.ty.values[tr])
P = m2.predict_proba(X[te])
yt = acc.ty.values[te]
Y1 = np.eye(K)[yt]
print(f"\n[M2 raw, 기존 설정] 다중 Brier {np.mean(np.sum((P - Y1) ** 2, 1)):.4f}  로그손실 {log_loss(yt, P, labels=range(K)):.4f}")
for name, cols in [("보행자(횡단중+기타)", [4, 5]), ("차량단독", [6]), ("추돌", [0]), ("측면충돌", [1])]:
    reliability(Y1[:, cols].sum(1), P[:, cols].sum(1), f"M2 raw {name}")
for tgt, nm in [("severe", "M3 raw 중상 이상"), ("fatal", "M3 raw 사망")]:
    m3 = clf().fit(X[tr], acc[tgt].values[tr])
    reliability(acc[tgt].values[te].astype(float), m3.predict_proba(X[te])[:, 1], nm)
del X

# ---- B. 3분할: 학습 2020~22, calibration 2023, 평가 2024~25
log("M2/M3 B: 3분할(학습 2020~22 / calibration 2023 / 평가 2024~25) isotonic 보정")
trB = acc.year.isin([2020, 2021, 2022]).values
cal = (acc.year == 2023).values
X = build([2020, 2021, 2022])
print(f"\n행 수: 학습 {trB.sum():,} / calibration {cal.sum():,} / 평가 {te.sum():,}")

m2b = clf().fit(X[trB], acc.ty.values[trB])
Pc, Pt = m2b.predict_proba(X[cal]), m2b.predict_proba(X[te])
yc = acc.ty.values[cal]
Pt_cal = np.zeros_like(Pt)
for k in range(K):
    Pt_cal[:, k] = IsotonicRegression(y_min=1e-6, y_max=1, out_of_bounds="clip").fit(Pc[:, k], (yc == k).astype(float)).predict(Pt[:, k])
Pt_cal = Pt_cal / Pt_cal.sum(1, keepdims=True)
for nm, Q in [("보정 전", Pt), ("isotonic 보정 후", Pt_cal)]:
    print(f"\n[M2 {nm}, 3분할] 다중 Brier {np.mean(np.sum((Q - Y1) ** 2, 1)):.4f}  로그손실 {log_loss(yt, np.clip(Q, 1e-6, 1), labels=range(K)):.4f}")
    reliability(Y1[:, [4, 5]].sum(1), Q[:, [4, 5]].sum(1), f"M2 {nm} 보행자", extra_top=True)
    reliability(Y1[:, 6], Q[:, 6], f"M2 {nm} 차량단독", extra_top=True)

for tgt, nm in [("severe", "M3 중상 이상"), ("fatal", "M3 사망")]:
    y = acc[tgt].values
    m = clf().fit(X[trB], y[trB])
    pc, pt = m.predict_proba(X[cal])[:, 1], m.predict_proba(X[te])[:, 1]
    iso = IsotonicRegression(y_min=0, y_max=1, out_of_bounds="clip").fit(pc, y[cal])
    ptc = iso.predict(pt)
    print(f"\n[{nm}] 로그손실 보정 전 {log_loss(y[te], np.clip(pt, 1e-6, 1 - 1e-6)):.5f} / 후 {log_loss(y[te], np.clip(ptc, 1e-6, 1 - 1e-6)):.5f}")
    reliability(y[te].astype(float), pt, f"{nm} 보정 전")
    reliability(y[te].astype(float), ptc, f"{nm} isotonic 보정 후")
log("완료")
