"""v8 보완 5·6: M2(사고 유형)·M3(심각도) 견고성 — 로지스틱 기준선, 반복 윈도, 지역 블록 부트스트랩 CI, 쌍 비교.

윈도 (사고 단위. 이력 특징은 학습 기간 사고로만 만들고 학습 행은 자기 제외)
  WA: 학습 2020~22  ->  평가 2023
  WB: 학습 2020~23  ->  평가 2024~25   (기존 보고 설정)
비교
  B2 언제·날씨·지역만 쓴 GBM(구간 정보 없음), M 구간 정보까지 쓴 GBM, LR 같은 특징을 쓴 로지스틱(표준화 + log1p, 다항/이진)
CI: 사고가 난 링크의 10km 격자 셀을 단위로 복원추출 부트스트랩(NBOOT회), 차이는 같은 재표본에서 계산(paired).
지표: M2 로그손실·다중 Brier·보행자 AUC·차량단독 AUC·보행자 확률 상위 10%의 실제 보행자 비율
      M3 (중상 이상 / 사망) ROC-AUC·AP(PR-AUC)·AP의 prevalence 대비 배수·상위 10% 실제 비율
실행: python -X utf8 scripts/ml/m2_m3_robustness.py   (수십 분)

(11/16 확장, 전면 재검토 실험 ③) M2 유형별 AUC를 보행자·차량단독 2종에서 7유형 전체 + 보행자(통합)로
  확장해 CI를 붙인다(14절에는 2종만 있었음). 1차 로그는 logs/m2_m3_robustness_log.txt에 보존,
  확장 실행은 logs/m2_m3_robustness_alltypes_log.txt. CSV는 같은 파일(수퍼셋)로 갱신.
"""
import gc
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

from risk_core import CTX, OUT, TYPES, Net, accident_features_loo, attach_link_index, context_frame, load_accidents

t0 = time.time()
NBOOT = 500   # 12/3: 80 → 500 (95% 구간의 끝이 재표본 몇 개에 좌우되지 않게)
CELL = 10_000.0
RNG = np.random.default_rng(0)
K = len(TYPES)
PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
SINGLE = TYPES.index("차량단독")


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
link_cell = pd.factorize(np.floor(net.cx / CELL).astype(np.int64) * 100000 + np.floor(net.cy / CELL).astype(np.int64))[0]
ncell = link_cell.max() + 1
cell_acc = link_cell[acc.li.values]
ctx = context_frame(acc)
CTX_B2 = CTX + ["ROAD_RANK"]
WEATHER = ["ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
log(f"사고 {len(acc):,}건, 셀 {ncell:,}개")


def gbm():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)


def lr_design(X, fit_on=None, state=None):
    """로지스틱용 설계행렬: 시간대·요일·월은 sin/cos, 시도는 원-핫, 나머지는 log1p(비음수) 후 표준화."""
    D = {}
    for c, per in (("hour", 24), ("dow", 7), ("month", 12)):
        v = X[c].values.astype(np.float64)
        D[c + "_s"], D[c + "_c"] = np.sin(2 * np.pi * v / per), np.cos(2 * np.pi * v / per)
    num = [c for c in X.columns if c not in ("hour", "dow", "month", "sido")]
    med = state["med"] if state else X.iloc[fit_on][num].median()
    for c in num:
        v = X[c].fillna(med[c]).values.astype(np.float64)
        D[c] = np.log1p(np.clip(v, 0, None)) if (c not in WEATHER or c in ("rn", "dsnw", "ws", "hm", "vs")) else v
    df = pd.DataFrame(D)
    sido = pd.get_dummies(X["sido"].astype(int), prefix="s").astype(np.float64)
    df = pd.concat([df, sido.reset_index(drop=True)], axis=1)
    if state:
        df = df.reindex(columns=state["cols"], fill_value=0.0)
        return state["sc"].transform(df.values), state
    sc = StandardScaler().fit(df.iloc[fit_on].values)
    st = {"med": med, "cols": list(df.columns), "sc": sc}
    return sc.transform(df.values).astype(np.float32), st


def run_window(name, train_years, test_mask):
    log(f"== {name}: 학습 {train_years}, 평가 행 {test_mask.sum():,}")
    tr = acc.year.isin(train_years).values
    FA = accident_features_loo(acc, net, train_years)
    X = pd.concat([ctx, FA], axis=1)
    X["ROAD_RANK"] = FA["ROAD_RANK"].values
    FULL = list(X.columns)
    B2 = [c for c in FULL if c in CTX_B2]
    itr = np.where(tr)[0]
    ite = np.where(test_mask)[0]
    sub = RNG.choice(itr, min(450_000, len(itr)), replace=False)  # LR 학습 표본(속도)
    Z, st = lr_design(X, fit_on=sub)
    out = {"M2": {}, "M3s": {}, "M3f": {}}
    # ---- M2
    y = acc.ty.values
    prior = np.bincount(y[tr], minlength=K) / tr.sum()
    out["M2"]["B0 전체 분포"] = np.tile(prior, (len(ite), 1))
    out["M2"]["B2 구간 정보 없음 GBM"] = gbm().fit(X.iloc[itr][B2], y[tr]).predict_proba(X.iloc[ite][B2])
    log("  M2 B2 완료")
    out["M2"]["M GBM"] = gbm().fit(X.iloc[itr][FULL], y[tr]).predict_proba(X.iloc[ite][FULL])
    log("  M2 M 완료")
    lr = LogisticRegression(C=1.0, max_iter=300).fit(Z[sub], y[sub])
    out["M2"]["LR 로지스틱"] = lr.predict_proba(Z[ite])
    log("  M2 LR 완료")
    # ---- M3
    for key, tgt in (("M3s", "severe"), ("M3f", "fatal")):
        yy = acc[tgt].values
        out[key]["B0 전체 비율"] = np.full(len(ite), yy[tr].mean())
        out[key]["B2 구간 정보 없음 GBM"] = gbm().fit(X.iloc[itr][B2], yy[tr]).predict_proba(X.iloc[ite][B2])[:, 1]
        out[key]["M GBM"] = gbm().fit(X.iloc[itr][FULL], yy[tr]).predict_proba(X.iloc[ite][FULL])[:, 1]
        out[key]["LR 로지스틱"] = LogisticRegression(C=1.0, max_iter=300).fit(Z[sub], yy[sub]).predict_proba(Z[ite])[:, 1]
        log(f"  {key} 완료")
    del X, Z, FA
    gc.collect()
    return ite, out


def wavg(v, w):
    return float((v * w).sum() / w.sum())


def top_rate(y, s, w, q=0.9):
    m = s >= np.quantile(s, q)
    return wavg(y[m].astype(float), w[m])


def metrics(ite, out, w):
    """한 가중치 w(행별)에서 모든 (모델, 지표) 값을 dict로."""
    res = {}
    yt = acc.ty.values[ite]
    Y1 = np.eye(K)[yt]
    isped = np.isin(yt, PED)
    for m, P in out["M2"].items():
        Pc = np.clip(P, 1e-6, 1)
        Pc = Pc / Pc.sum(1, keepdims=True)
        res[("M2", m, "로그손실")] = wavg(-np.log(Pc[np.arange(len(yt)), yt]), w)
        res[("M2", m, "다중 Brier")] = wavg(np.sum((Pc - Y1) ** 2, 1), w)
        sp = Pc[:, PED].sum(1)
        if m != "B0 전체 분포":
            res[("M2", m, "보행자(통합) AUC")] = roc_auc_score(isped, sp, sample_weight=w)
            for i, t in enumerate(TYPES):
                res[("M2", m, f"{t} AUC")] = roc_auc_score(yt == i, Pc[:, i], sample_weight=w)
            res[("M2", m, "보행자 상위10% 실제비율")] = top_rate(isped, sp, w)
    for key, tgt in (("M3s", "중상 이상"), ("M3f", "사망")):
        yy = acc["severe" if key == "M3s" else "fatal"].values[ite]
        prev = wavg(yy.astype(float), w)
        for m, s in out[key].items():
            if m == "B0 전체 비율":
                continue
            ap = average_precision_score(yy, s, sample_weight=w)
            res[(tgt, m, "ROC-AUC")] = roc_auc_score(yy, s, sample_weight=w)
            res[(tgt, m, "AP")] = ap
            res[(tgt, m, "AP/prevalence")] = ap / prev
            res[(tgt, m, "상위10% 실제비율(%)")] = top_rate(yy, s, w) * 100
    return res


rows = []
for name, train_years, test_mask in (("WA 학습 2020~22 → 평가 2023", [2020, 2021, 2022], (acc.year == 2023).values),
                                      ("WB 학습 2020~23 → 평가 2024~25", [2020, 2021, 2022, 2023], acc.year.isin([2024, 2025]).values)):
    ite, out = run_window(name, train_years, test_mask)
    cells = cell_acc[ite]
    w0 = np.ones(len(ite))
    point = metrics(ite, out, w0)
    log("  부트스트랩 시작")
    boots = []
    wb = RNG.multinomial(ncell, np.full(ncell, 1 / ncell), size=NBOOT).astype(np.float64)
    for b in range(NBOOT):
        boots.append(metrics(ite, out, wb[b][cells]))
        if b % 100 == 99:
            log(f"    {b + 1}/{NBOOT}")
    B = {k: np.array([bb[k] for bb in boots]) for k in point}
    print(f"\n======== {name}  (평가 사고 {len(ite):,}건, 셀 부트스트랩 {NBOOT}회) ========")
    cur = None
    for k in point:
        grp, m, met = k
        if grp != cur:
            print(f"\n[{grp}]")
            print(f"{'모델':26s}{'지표':22s}{'값':>10s}{'95% CI':>22s}")
            cur = grp
        lo, hi = np.percentile(B[k], [2.5, 97.5])
        print(f"{m:26s}{met:22s}{point[k]:10.4f}{f'[{lo:.4f}, {hi:.4f}]':>22s}")
        rows.append({"window": name, "group": grp, "model": m, "metric": met, "value": point[k], "lo": lo, "hi": hi})
    print("\n  -- 쌍 비교 (같은 재표본): M GBM − B2, M GBM − LR  (로그손실·Brier는 음수가 개선) --")
    for grp, met in sorted({(k[0], k[2]) for k in point}):
        for ref in ("B2 구간 정보 없음 GBM", "LR 로지스틱"):
            ka, kb = (grp, "M GBM", met), (grp, ref, met)
            if ka in B and kb in B:
                d = B[ka] - B[kb]
                lo, hi = np.percentile(d, [2.5, 97.5])
                print(f"  {grp:8s}{met:22s} M − {ref[:6]:8s}{point[ka] - point[kb]:+10.4f}  [{lo:+.4f}, {hi:+.4f}]")
                rows.append({"window": name, "group": grp, "model": f"M-{ref}", "metric": met, "value": point[ka] - point[kb], "lo": lo, "hi": hi})
    log(f"{name} 완료")

pd.DataFrame(rows).to_csv(OUT / "m2_m3_robustness.csv", index=False, encoding="utf-8-sig")
log("완료")
