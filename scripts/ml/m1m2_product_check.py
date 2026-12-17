"""M1×M2·M1×M3 곱 검증: "유형별 기대 사고"가 링크 단위 실제 건수와 맞는가 (전면 재검토 실험 2).

배경: 통합 위험 산식(지적사항_재검토_2026-11.md 3절)은
    유형별 기대 사고(링크) = M1(총 기대 사고) × M2(유형 확률),  기대 사망 = M1 × M3(사망 확률)
  의 곱 구조다. 곱은 "사고 발생"과 "사고 시 유형·심각도"가 특징 조건부로 독립이라는 근사 위에 있고
  (계획서 11.1절), 12.5절 4항에서 "곱 자체의 보정은 별도 검증 필요"로 미뤄 두었다. 이 실험이 그 검증이다.

설계 (2024~25 정보를 예측에 쓰지 않음):
  - M1: 학습 전이 T1(2020~21 이력 → 2022~23 사고), 예측은 2022~23 이력 → 2024~25 기대 사고
    (12.1절 calibration과 같은 전이).
  - M2(유형)·M3(사망): 2020~23 사고로 학습(사고 단위 LOO 특징, train_final_models.py와 동일 설정).
  - 링크 추론 특징: 2020~23 이력(학습 윈도와 같은 4년 길이; 배포본은 2022~25 윈도 사용).
    주의: 학습은 사고 좌표 기준 d300, 추론은 링크 중심점 기준 — 서비스와 같은 train/serve 구성이므로
    이 실험은 "서비스가 실제로 쓰는 곱"을 검증하는 것이다.
  - 링크별 유형 확률 π_t: 학습 기간 사고의 (시각·요일·월·기상) 분포에서 뽑은 참조 컨텍스트 K=12개에
    대한 예측 확률 평균(시도는 링크 값). 추가로 서비스 현행 고정 시나리오(평일 아침 8시·맑음 10월,
    route_report.py sc0)의 π도 산출해 총합 편향을 비교한다.

평가 (링크 단위, 2024~25 실제):
  1) 총합 비(실제/예측): 유형별 Σλ_t 대 실제 건수 — 곱의 수준(calibration)
  2) 분위 보정: λ_t 상위 1% / 1~5% / 5~10% / 10~20% / 20~50% / 나머지 구간별 예측 합 대 실제 합
  3) 순위 가치: λ_t 상위 k% 링크가 포착한 해당 유형 사고 % + AUC.
     비교: M1 단독(유형 무시), 과거 4년 해당 유형 건수, 과거 4년 전체 건수
     → "곱이 유형별 타게팅을 과거 유형 건수·M1 단독보다 잘하는가"

실행: 약 15~25분. 로그 logs/m1m2_product_check_log.txt,
  표 data/model_outputs/m1m2_product_check.csv, 요약 data/model_outputs/m1m2_product_check.json

(2b, 11/16 확장) "지도를 보는 상식" 기준선까지 포함한 2차 실행:
  - 주변 300m 해당 유형 밀도(2020~23, 링크 중심점) 기준선 추가 — 10/17의 교훈(링크 건수 대비 우위는
    커도 공간 밀도 대비는 작다)을 유형별 곱에서도 확인한다.
  - 연장(km) 기준 포착률 추가(선택 점수는 km당 값, 밀도는 그대로).
  - 10km 셀 부트스트랩 CI(60회, 같은 재표본에서 차이 계산, 13절 방식): 핵심 3대상(보행자 통합·차량단독·
    사망)에서 곱 − {M1 단독, 과거 4년 해당 건수, 밀도300} 차이의 95% CI.
  1차 결과(20절)는 logs/m1m2_product_check_log.txt에 보존하고, 2차는 *_b 파일로 저장한다:
  logs/m1m2_product_check_b_log.txt, data/model_outputs/m1m2_product_check_b.{csv,json}
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from risk_core import (CTX, OUT, TYPES, Net, accident_features_loo, attach_link_index,
                       context_frame, link_history_features, load_accidents)

t0 = time.time()
K_CTX = 12
SEED = 0
TRAIN = [2020, 2021, 2022, 2023]
EVAL = [2024, 2025]
SC0 = dict(hour=8, dow=1, month=10, ta=15, ts=15, rn=0, hm=60, vs=5000, ws=2, dsnw=0)  # route_report.py sc0


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


acc, sido_cats = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
tr = acc.year.isin(TRAIN).values
ev = acc.year.isin(EVAL).values
log(f"사고 {len(acc):,}건 (학습 {tr.sum():,} / 평가 {ev.sum():,}), 링크 {net.n:,}개")

# ---------------- M1: T1 학습 → 2022~23 이력으로 2024~25 기대 사고
F_a = link_history_features(acc, net, [2020, 2021])
y_a = np.bincount(acc.li.values[acc.year.isin([2022, 2023]).values], minlength=net.n).astype(np.float32)
m1 = HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, max_depth=8, min_samples_leaf=200,
                                   l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                   n_iter_no_change=25, random_state=0).fit(F_a, y_a)
F_b = link_history_features(acc, net, [2022, 2023])
m1_hat = m1.predict(F_b[list(F_a.columns)]).astype(np.float64)
del F_a, F_b
y_all = np.bincount(acc.li.values[ev], minlength=net.n).astype(float)
log(f"M1 완료 (반복 {m1.n_iter_}회). 예측 합 {m1_hat.sum():,.0f} / 실제 {y_all.sum():,.0f} (비 {y_all.sum() / m1_hat.sum():.3f})")

# ---------------- M2(유형)·M3(사망) 학습 (2020~23, 사고 단위 LOO)
FA = accident_features_loo(acc, net, TRAIN)
LINKF = list(FA.columns)
X = pd.concat([context_frame(acc), FA], axis=1)
COLS = list(X.columns)


def clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=0)


m2 = clf().fit(X[tr], acc.ty.values[tr])
m3f = clf().fit(X[tr], acc.fatal.values[tr])
log(f"M2 학습 완료 (반복 {m2.n_iter_}회), M3 사망 (반복 {m3f.n_iter_}회)")
del X, FA

# ---------------- 링크 추론 특징 (2020~23 윈도) + 링크 시도
Fi = link_history_features(acc, net, TRAIN)
xy_tr = acc.loc[tr, ["x_crdnt", "y_crdnt"]].values
d, i = cKDTree(xy_tr).query(np.c_[net.cx, net.cy], k=1, distance_upper_bound=20000)
sido_tr = acc.sido.values[tr]
link_sido = np.where(np.isfinite(d), sido_tr[np.minimum(i, len(sido_tr) - 1)], -1)
sido_mode = int(pd.Series(link_sido[link_sido >= 0]).mode().iloc[0])
link_sido = np.where(link_sido >= 0, link_sido, sido_mode).astype(np.float32)
log("링크 추론 특징·시도 완료")

# ---------------- π_t: 참조 컨텍스트 K개 평균 + 고정 시나리오(sc0)
WCOLS = ["hour", "dow", "month", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
pool = acc.loc[tr, WCOLS].dropna()
draws = pool.sample(K_CTX, random_state=SEED)
XL = pd.DataFrame(np.zeros((net.n, len(COLS)), dtype=np.float32), columns=COLS)
XL[LINKF] = Fi[LINKF].values
XL["sido"] = link_sido

pi = np.zeros((net.n, len(TYPES)))
pfat = np.zeros(net.n)
for j, (_, row) in enumerate(draws.iterrows(), 1):
    for c in WCOLS:
        XL[c] = np.float32(row[c])
    pi += m2.predict_proba(XL[COLS])
    pfat += m3f.predict_proba(XL[COLS])[:, 1]
    log(f"  참조 컨텍스트 {j}/{K_CTX} 예측 완료")
pi /= K_CTX
pfat /= K_CTX

for c in WCOLS:
    XL[c] = np.float32(SC0[c])
pi_sc0 = m2.predict_proba(XL[COLS])
pfat_sc0 = m3f.predict_proba(XL[COLS])[:, 1]
del XL
log("π (참조 평균·고정 시나리오) 완료")

# ---------------- 실제 유형별 건수와 곱
ped_idx = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
targets = {}  # name -> (λ 참조평균, λ sc0, 실제 건수, 과거 4년 해당 건수)
for i_t, t in enumerate(TYPES):
    yt = np.bincount(acc.li.values[ev & (acc.ty.values == i_t)], minlength=net.n).astype(float)
    targets[t] = (m1_hat * pi[:, i_t], m1_hat * pi_sc0[:, i_t], yt, Fi[f"link_{t}"].values.astype(float))
y_ped = np.bincount(acc.li.values[ev & np.isin(acc.ty.values, ped_idx)], minlength=net.n).astype(float)
targets["보행자(통합)"] = (m1_hat * pi[:, ped_idx].sum(1), m1_hat * pi_sc0[:, ped_idx].sum(1), y_ped,
                       Fi["link_보행자_횡단중"].values + Fi["link_보행자_기타"].values)
y_fatal = np.bincount(acc.li.values[ev & (acc.fatal.values == 1)], minlength=net.n).astype(float)
past_fatal = np.bincount(acc.li.values[tr & (acc.fatal.values == 1)], minlength=net.n).astype(float)
targets["사망(M1×M3)"] = (m1_hat * pfat, m1_hat * pfat_sc0, y_fatal, past_fatal)
log(f"일관성: Σ_t λ_t = {sum(v[0].sum() for k, v in targets.items() if k in TYPES):,.0f} = M1 합 {m1_hat.sum():,.0f} (π 합 1)")

# ---------------- (2b) 주변 300m 해당 유형 밀도 기준선 (2020~23, 링크 중심점) — "사고 지도를 보는 상식"
cc = np.c_[net.cx, net.cy]
dens = {}
for i_t, t in enumerate(TYPES):
    m = tr & (acc.ty.values == i_t)
    dens[t] = cKDTree(acc.loc[m, ["x_crdnt", "y_crdnt"]].values).query_ball_point(cc, 300, return_length=True).astype(float)
dens["보행자(통합)"] = dens["보행자_횡단중"] + dens["보행자_기타"]
mf = tr & (acc.fatal.values == 1)
dens["사망(M1×M3)"] = cKDTree(acc.loc[mf, ["x_crdnt", "y_crdnt"]].values).query_ball_point(cc, 300, return_length=True).astype(float)
log("밀도 기준선 완료")

# ---------------- 평가
rng = np.random.default_rng(SEED)
tie = rng.random(net.n) * 1e-9
past4_all = Fi["link_all"].values.astype(float)
len_km = np.maximum(net.L.LENGTH.values.astype(float), 1.0) / 1000.0


def caps_cnt(score, y, tie_v, ks):
    o = np.argsort(-(score + tie_v))
    cy = np.cumsum(y[o])
    tot = max(cy[-1], 1)
    return {k: float(cy[max(int(np.ceil(len(o) * k / 100)) - 1, 0)] / tot * 100) for k in ks}


def caps_len(score, y, ln, tie_v, ks):
    o = np.argsort(-(score + tie_v))
    cl = np.cumsum(ln[o])
    cy = np.cumsum(y[o])
    tot = max(cy[-1], 1)
    return {k: float(cy[min(int(np.searchsorted(cl, cl[-1] * k / 100.0)), len(o) - 1)] / tot * 100) for k in ks}


BINS = [0, 1, 5, 10, 20, 50, 100]
rows_csv, summary = [], {}
log("\n================ ① 총합·분위 보정 (참조 컨텍스트 평균 π 기준) ================")
for name, (lam, lam0, y, past_t) in targets.items():
    ratio = y.sum() / lam.sum()
    ratio0 = y.sum() / lam0.sum()
    o = np.argsort(-(lam + tie))
    bin_txt = []
    for a, b in zip(BINS[:-1], BINS[1:]):
        s = o[int(net.n * a / 100):int(net.n * b / 100)]
        r = y[s].sum() / max(lam[s].sum(), 1e-9)
        bin_txt.append(f"{a}~{b}%: {r:.2f}")
        rows_csv.append(dict(target=name, metric=f"bin_ratio_{a}_{b}", value=round(float(r), 3)))
    log(f"[{name}] 총합 실제/예측 {ratio:.3f} (고정 시나리오 π면 {ratio0:.3f}) | 분위 비: " + ", ".join(bin_txt))
    summary[name] = {"total_ratio": round(float(ratio), 3), "total_ratio_sc0": round(float(ratio0), 3),
                     "actual": int(y.sum()), "pred": round(float(lam.sum()))}

KS = (1, 5, 10, 20)
log("\n================ ② 순위 가치 A: 링크 개수 기준 상위 k% 포착률(%)과 AUC (평가 2024~25) ================")
hdr = f"{'대상':14s}{'방식':20s}" + "".join(f"{'상위' + str(k) + '%':>9s}" for k in KS) + f"{'AUC':>8s}"
for name, (lam, lam0, y, past_t) in targets.items():
    log(f"\n{hdr}")
    methods = {"곱 λ=M1×π": lam, "M1 단독": m1_hat, "과거4년 해당건수": past_t, "과거4년 전체건수": past4_all,
               "주변300m 해당밀도": dens[name]}
    for mname, s in methods.items():
        caps = caps_cnt(s, y, tie, KS)
        auc = float(roc_auc_score(y > 0, s + tie))
        log(f"{name:14s}{mname:20s}" + "".join(f"{caps[k]:9.1f}" for k in KS) + f"{auc:8.3f}")
        rows_csv += [dict(target=name, metric=f"capture_cnt_top{k}_{mname}", value=round(caps[k], 1)) for k in KS]
        rows_csv.append(dict(target=name, metric=f"auc_{mname}", value=round(auc, 3)))
        summary.setdefault(name, {})[mname] = {"top10": round(caps[10], 1), "top20": round(caps[20], 1), "auc": round(auc, 3)}

log("\n================ ③ 순위 가치 B: 연장(km) 기준 — 총연장 상위 k% 선택 (점수는 km당 값, 밀도는 그대로) ================")
hdr = f"{'대상':14s}{'방식':20s}" + "".join(f"{'연장' + str(k) + '%':>9s}" for k in KS)
for name, (lam, lam0, y, past_t) in targets.items():
    log(f"\n{hdr}")
    methods_km = {"곱(km당)": lam / len_km, "M1 단독(km당)": m1_hat / len_km, "과거4년 해당건수(km당)": past_t / len_km,
                  "주변300m 해당밀도": dens[name]}
    for mname, s in methods_km.items():
        caps = caps_len(s, y, len_km, tie, KS)
        log(f"{name:14s}{mname:20s}" + "".join(f"{caps[k]:9.1f}" for k in KS))
        rows_csv += [dict(target=name, metric=f"capture_len_top{k}_{mname}", value=round(caps[k], 1)) for k in KS]
        summary.setdefault(name, {})[f"len_{mname}"] = {"top10": round(caps[10], 1), "top20": round(caps[20], 1)}

# ---------------- ④ 10km 셀 부트스트랩 CI (13절 방식: 같은 재표본에서 차이 계산)
B_REP = 500   # 12/3: 60 → 500 (95% 구간의 끝이 재표본 몇 개에 좌우되지 않게)
CI_TARGETS = ["보행자(통합)", "차량단독", "사망(M1×M3)"]
codes = pd.factorize((net.cx // 10000).astype(np.int64) * 100000 + (net.cy // 10000).astype(np.int64))[0]
idx_sorted = np.argsort(codes, kind="stable")
cuts = np.flatnonzero(np.diff(codes[idx_sorted])) + 1
cells = np.split(idx_sorted, cuts)
log(f"\n================ ④ 부트스트랩 CI ({len(cells)}개 10km 셀, {B_REP}회, 곱 − 기준선 차이) ================")
rng_b = np.random.default_rng(1)
diffs = {}  # (target, basis, k, method) -> list
for b in range(B_REP):
    pick = rng_b.integers(0, len(cells), len(cells))
    idx = np.concatenate([cells[c] for c in pick])
    tie_b = rng_b.random(len(idx)) * 1e-9
    ln_b = len_km[idx]
    for name in CI_TARGETS:
        lam, lam0, yv, past_t = targets[name]
        yb = yv[idx]
        sc_cnt = {"곱": lam[idx], "M1 단독": m1_hat[idx], "과거4년 해당건수": past_t[idx], "주변300m 해당밀도": dens[name][idx]}
        sc_len = {"곱": lam[idx] / ln_b, "M1 단독": m1_hat[idx] / ln_b, "과거4년 해당건수": past_t[idx] / ln_b,
                  "주변300m 해당밀도": dens[name][idx]}
        cc_ = {mn: caps_cnt(v, yb, tie_b, (10, 20)) for mn, v in sc_cnt.items()}
        cl_ = {mn: caps_len(v, yb, ln_b, tie_b, (10, 20)) for mn, v in sc_len.items()}
        for k in (10, 20):
            for mn in ("M1 단독", "과거4년 해당건수", "주변300m 해당밀도"):
                diffs.setdefault((name, "개수", k, mn), []).append(cc_["곱"][k] - cc_[mn][k])
                diffs.setdefault((name, "연장", k, mn), []).append(cl_["곱"][k] - cl_[mn][k])
    if (b + 1) % 100 == 0:
        log(f"  부트스트랩 {b + 1}/{B_REP}")

ci_out = {}
log(f"\n{'대상':14s}{'기준':6s}{'k':>4s}  {'곱 − 기준선':22s}{'차이 중앙값':>9s}{'95% CI':>18s}")
for (name, basis, k, mn), v in diffs.items():
    lo, md, hi = np.percentile(v, [2.5, 50, 97.5])
    ci_out[f"{name}|{basis}|top{k}|{mn}"] = [round(float(lo), 1), round(float(md), 1), round(float(hi), 1)]
    log(f"{name:14s}{basis:6s}{k:4d}  {'− ' + mn:22s}{md:9.1f}  [{lo:6.1f}, {hi:6.1f}]")

pd.DataFrame(rows_csv).to_csv(OUT / "m1m2_product_check_b.csv", index=False, encoding="utf-8-sig")
meta = {"experiment": "m1m2_product_check 2차(2b): 밀도 기준선·연장 기준·부트스트랩 CI", "date": "2026-11-16",
        "design": {"m1": "T1(2020~21→2022~23) 학습, 2022~23 이력으로 2024~25 예측", "m2_m3": "2020~23 학습(LOO)",
                   "link_feat_window": TRAIN, "k_ctx": K_CTX, "seed": SEED, "sc0": SC0, "bootstrap": {"cells_10km": len(cells), "reps": B_REP},
                   "contexts": draws.round(2).to_dict("records")},
        "m1_total_ratio": round(float(y_all.sum() / m1_hat.sum()), 3), "results": summary, "ci_diffs": ci_out,
        "notes": ["링크 중심점 특징(서비스와 같은 train/serve 구성)을 검증", "π는 전국 사고 시각·기상 분포 기준 근사",
                  "곱은 독립 가정 근사(계획서 11.1절)", "연장 기준 선택 점수는 km당 값, 밀도 기준선은 지역 밀도값 그대로"]}
(OUT / "m1m2_product_check_b.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"\n저장: {OUT / 'm1m2_product_check_b.csv'}, {OUT / 'm1m2_product_check_b.json'}")
