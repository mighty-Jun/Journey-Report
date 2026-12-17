"""M3 사망 문장 출력 기준 — 사전 등록 규칙으로 고정 (12/3 "얇은 수치" 점검 후속, M2 문장 규칙(19절)과 같은 절차).

문제: 엔진 v1.1의 사망 문장은 구간별 값(M3 예측 ÷ 전국 평균)을 소수 1자리로 적고("약 3.7배"), 출력 기준 1.5배는
손으로 정한 값이다(engine/v1/engine.py). 사망 사고는 연 2,400~3,000건, 최근 4년에 사망 사고가 난 링크는 9,806개
(전체의 0.6%)라 구간별 값은 구간 단위로 확인할 수 없다. M2(유형)·M4(조건) 문장은 보정 구간에서 고정한 기준과
manifest가 있는데 M3만 없다.

설계 (m2_sentence_rule.py와 같은 3분할, 같은 채택 기준. 아래 상수는 결과를 보기 전에 고정했다)
  - 학습 2020~22 / 보정 2023 / test 2024~25. 특징·모델 설정은 배포 M3(train_final_models.py)와 같다
    (이력 특징은 학습 기간만, 학습 행은 자기 제외).
  - 규칙: 사망 문장은 p_fatal >= m × base 일 때만 낸다. base = 학습 기간 사망 비율(배포 시점에 아는 상수).
  - m 고정 기준(보정 2023): precision >= PREC_MULT × 보정 실제 비율, coverage >= MIN_COVER,
    문장이 나온 사고 중 사망 사고 >= MIN_EVENTS건(희귀 사건이라 추가한 조건: 배수의 상대 표준오차를 약 6% 이하로).
    모두 만족하는 가장 작은 m(가장 넓은 적용 범위). 없으면 사망 문장을 내지 않는다.
  - test 2024~25는 고정한 m으로 1회만 본다. 향상 배수(precision ÷ 기간 실제 비율)의 95% CI는 10km 셀 부트스트랩
    NBOOT회(13·14절과 같은 셀 단위).
  - 문장에 적는 숫자: 구간별 값이 아니라 test의 향상 배수(0.5 단위 반올림, M2 문장과 같은 표기).
    단 test 향상 배수의 CI 하한 >= SHOW_NUMBER_MIN_LO일 때만 숫자를 적고, 미달이면 "평균보다 높은 구간"까지만 쓴다.

참고로만 보는 것(채택에 쓰지 않음)
  - 배포 모델(models/m3_fatal.joblib, 학습 2020~23)에 같은 m을 적용한 2024~25 결과. 배포 모델에게 2024~25는
    학습에 쓰지 않은 기간이다. base는 2020~23 사망 비율.
  - 주간·야간으로 나눈 향상 배수: 배수의 얼마가 "장소"가 아니라 "시각"에서 오는지(문장의 조건 문구 근거).

한계: 사고 단위 평가(사고 많은 링크에 가중). 엔진은 구간 안 링크 예측의 M1 가중 평균에 이 기준을 적용하고 조건은
사고 시각이 아니라 주행 시각이다. 보정(2023)과 test(2024~25)가 인접 연도다.

실행: 약 5분. 로그 logs/m3_sentence_rule_log.txt, manifest data/model_outputs/m3_sentence_rule.json
"""
import hashlib
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

from risk_core import MODELS, OUT, Net, accident_features_loo, attach_link_index, context_frame, load_accidents

T0 = time.time()
TRAIN_YEARS = [2020, 2021, 2022]
CAL_YEARS = [2023]
TEST_YEARS = [2024, 2025]
DEPLOY_TRAIN_YEARS = [2020, 2021, 2022, 2023]
M_GRID = [1.5, 2.0, 2.5, 3.0, 4.0, 5.0]
PREC_MULT = 2.0             # precision이 보정 구간 실제 사망 비율의 2배 이상 (M2 규칙과 같은 값)
MIN_COVER = 0.02            # 사고의 2% 이상에서 문장이 나와야 함 (M2 규칙과 같은 값)
MIN_EVENTS = 300            # 문장이 나온 사고 중 사망 사고가 300건 이상
SHOW_NUMBER_MIN_LO = 2.0    # test 향상 배수의 CI 하한이 이 값 이상일 때만 문장에 배수를 적는다
NBOOT = 1000
CELL_M = 10_000
SEED = 0


def log(msg=""):
    print(msg, flush=True)


def clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=0)


def stats(p, fatal, thr):
    emit = p >= thr
    n_emit, n_f = int(emit.sum()), int(fatal[emit].sum())
    prec, share = (n_f / n_emit if n_emit else float("nan")), float(fatal.mean())
    return dict(coverage=float(emit.mean()), precision=float(prec), period_share=share,
                lift=float(prec / share) if n_emit else float("nan"), n_emit=n_emit, n_fatal_emit=n_f)


def lift_ci(p, fatal, thr, cell, rng):
    """10km 셀 복원추출로 향상 배수(precision ÷ 기간 실제 비율)의 95% CI."""
    emit = (p >= thr).astype(float)
    codes = pd.factorize(cell)[0]
    k = codes.max() + 1
    n = np.bincount(codes, minlength=k).astype(float)
    f = np.bincount(codes, weights=fatal, minlength=k)
    e = np.bincount(codes, weights=emit, minlength=k)
    ef = np.bincount(codes, weights=emit * fatal, minlength=k)
    out = np.empty(NBOOT)
    for b in range(NBOOT):
        w = np.bincount(rng.integers(0, k, k), minlength=k).astype(float)
        out[b] = ((w @ ef) / (w @ e)) / ((w @ f) / (w @ n))
    lo, hi = np.quantile(out, [0.025, 0.975])
    return float(lo), float(hi), int(k)


sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
log(f"스크립트 sha256 {sha}  (실행 시각 {time.strftime('%Y-%m-%d %H:%M:%S')})")
log(f"고정 기준: m 후보 {M_GRID}, precision >= {PREC_MULT}×보정 실제비율, coverage >= {MIN_COVER * 100:.0f}%, "
    f"문장 속 사망 사고 >= {MIN_EVENTS}건, 숫자 표기 조건 = test 향상 배수 CI 하한 >= {SHOW_NUMBER_MIN_LO}")

acc, _ = load_accidents()
net = Net(with_geometry=False)
acc = attach_link_index(acc, net)
tr, ca, te = (acc.year.isin(ys).values for ys in (TRAIN_YEARS, CAL_YEARS, TEST_YEARS))
fatal = acc.fatal.values.astype(float)
cell = (acc.x_crdnt.values // CELL_M).astype(np.int64) * 100_000 + (acc.y_crdnt.values // CELL_M).astype(np.int64)
night = (acc.hour.values >= 20) | (acc.hour.values <= 5)
log(f"사고 {len(acc):,}건 (학습 {tr.sum():,} / 보정 {ca.sum():,} / test {te.sum():,}), "
    f"사망 사고 학습 {int(fatal[tr].sum()):,} / 보정 {int(fatal[ca].sum()):,} / test {int(fatal[te].sum()):,}  [{time.time() - T0:.0f}초]")

# ---------------- 3분할 모델
X = pd.concat([context_frame(acc), accident_features_loo(acc, net, TRAIN_YEARS)], axis=1)
model = clf().fit(X[tr], fatal[tr])
p = model.predict_proba(X)[:, 1]
base = float(fatal[tr].mean())
log(f"학습 완료(반복 {model.n_iter_}회). 학습 기간 사망 비율 base = {base * 100:.3f}%, "
    f"AUC 보정 {roc_auc_score(fatal[ca], p[ca]):.3f} / test {roc_auc_score(fatal[te], p[te]):.3f}  [{time.time() - T0:.0f}초]")

# ---------------- 보정 구간에서 m 고정
log("\n================ 보정 2023: p_fatal >= m × base ================")
log(f"보정 실제 사망 비율 {fatal[ca].mean() * 100:.3f}% → precision 목표 >= {PREC_MULT * fatal[ca].mean() * 100:.3f}%")
log(f"{'m':>6s}{'coverage':>10s}{'precision':>11s}{'향상(배)':>9s}{'문장 사고':>10s}{'그중 사망':>9s}")
chosen, cal_rows = None, {}
for m in M_GRID:
    s = stats(p[ca], fatal[ca], m * base)
    cal_rows[str(m)] = s
    ok = s["n_emit"] > 0 and s["precision"] >= PREC_MULT * s["period_share"] and s["coverage"] >= MIN_COVER and s["n_fatal_emit"] >= MIN_EVENTS
    mark = "  <= 채택" if ok and chosen is None else ""
    log(f"{m:6.2f}{s['coverage'] * 100:9.1f}%{s['precision'] * 100:10.2f}%{s['lift']:9.2f}{s['n_emit']:10,d}{s['n_fatal_emit']:9,d}{mark}")
    if ok and chosen is None:
        chosen = m
if chosen is None:
    log("  → 기준을 만족하는 m 없음: 사망 문장을 내지 않는다")

# ---------------- test 1회
rng = np.random.default_rng(SEED)
test_row, show_number, by_time = None, False, {}
if chosen is not None:
    log(f"\n================ 고정 m = {chosen} → test 2024~25 (1회) ================")
    test_row = stats(p[te], fatal[te], chosen * base)
    lo, hi, k = lift_ci(p[te], fatal[te], chosen * base, cell[te], rng)
    test_row.update(lift_lo=lo, lift_hi=hi, n_cells=k)
    show_number = lo >= SHOW_NUMBER_MIN_LO
    log(f"coverage {test_row['coverage'] * 100:.1f}%, precision {test_row['precision'] * 100:.2f}% (기간 실제 {test_row['period_share'] * 100:.2f}%), "
        f"향상 {test_row['lift']:.2f}배 [{lo:.2f}, {hi:.2f}] (10km 셀 {k}개, {NBOOT}회), 문장 사고 {test_row['n_emit']:,}건 중 사망 {test_row['n_fatal_emit']:,}건")
    log(f"숫자 표기 판정: CI 하한 {lo:.2f} {'>=' if show_number else '<'} {SHOW_NUMBER_MIN_LO} → "
        + ("문장에 배수를 적는다" if show_number else "숫자 없이 '평균보다 높은 구간'까지만"))

    log("\n---- 참고: 주간·야간(20~05시)으로 나눈 test 결과 (향상 = 문장 사고의 사망 비율 ÷ 기준 비율)")
    log(f"{'':8s}{'사고':>10s}{'실제 사망비율':>12s}{'coverage':>10s}{'precision':>11s}{'÷ 전체 평균':>11s}{'÷ 같은 시간대 평균':>16s}")
    all_share = float(fatal[te].mean())
    for name, g in (("주간", te & ~night), ("야간", te & night)):
        s = stats(p[g], fatal[g], chosen * base)
        by_time[name] = dict(s, lift_vs_all=s["precision"] / all_share)
        log(f"{name:8s}{int(g.sum()):10,d}{s['period_share'] * 100:11.2f}%{s['coverage'] * 100:9.1f}%{s['precision'] * 100:10.2f}%"
            f"{s['precision'] / all_share:11.2f}{s['lift']:16.2f}")

    log("\n---- 참고: 구간별 값(p ÷ base)의 크기별 실제 사망 비율 (test, 구간별 배수를 그대로 적을 때의 정확도)")
    log(f"{'p÷base 구간':>14s}{'사고':>10s}{'사망':>7s}{'예측 평균 배수':>13s}{'실제 배수':>9s}")
    ratio = p[te] / base
    for a, b in ((1.5, 2), (2, 3), (3, 4), (4, 6), (6, 10), (10, 1e9)):
        g = (ratio >= a) & (ratio < b)
        if g.sum():
            log(f"{f'{a:g}~{b:g}' if b < 1e8 else f'{a:g} 이상':>14s}{int(g.sum()):10,d}{int(fatal[te][g].sum()):7,d}"
                f"{ratio[g].mean():13.2f}{fatal[te][g].mean() / all_share:9.2f}")

# ---------------- 참고: 배포 모델에 같은 m
deploy_row = None
if chosen is not None:
    log("\n================ 참고: 배포 모델(학습 2020~23)에 같은 m 적용, 2024~25 ================")
    dep = joblib.load(MODELS / "m3_fatal.joblib")
    Xd = pd.concat([context_frame(acc)[te].reset_index(drop=True),
                    accident_features_loo(acc, net, DEPLOY_TRAIN_YEARS)[te].reset_index(drop=True)], axis=1)[dep["cols"]]
    pd_ = dep["model"].predict_proba(Xd)[:, 1]
    base_d = float(fatal[acc.year.isin(DEPLOY_TRAIN_YEARS).values].mean())
    deploy_row = stats(pd_, fatal[te], chosen * base_d)
    lo, hi, k = lift_ci(pd_, fatal[te], chosen * base_d, cell[te], rng)
    deploy_row.update(lift_lo=lo, lift_hi=hi, base=base_d, auc=float(roc_auc_score(fatal[te], pd_)))
    log(f"base(2020~23) {base_d * 100:.3f}%, AUC {deploy_row['auc']:.3f}, coverage {deploy_row['coverage'] * 100:.1f}%, "
        f"precision {deploy_row['precision'] * 100:.2f}%, 향상 {deploy_row['lift']:.2f}배 [{lo:.2f}, {hi:.2f}], "
        f"문장 사고 {deploy_row['n_emit']:,}건 중 사망 {deploy_row['n_fatal_emit']:,}건")

out = {
    "experiment": "m3_sentence_rule (사망 문장 출력 기준, 사전 등록)",
    "date": time.strftime("%Y-%m-%d"),
    "script_sha256": sha,
    "rule": "사망 문장은 p_fatal >= m * base_train 일 때만 출력. 문장의 숫자는 구간별 값이 아니라 test 향상 배수",
    "split": {"train": TRAIN_YEARS, "calibration": CAL_YEARS, "test": TEST_YEARS},
    "criteria": {"prec_mult": PREC_MULT, "min_cover": MIN_COVER, "min_events": MIN_EVENTS, "m_grid": M_GRID,
                 "show_number_min_lo": SHOW_NUMBER_MIN_LO, "bootstrap": {"unit": "10km 셀", "reps": NBOOT, "seed": SEED}},
    "base_train": base,
    "selected_m": chosen,
    "calibration": cal_rows,
    "test_result": test_row,
    "show_number": bool(show_number),
    "test_by_time": by_time,
    "deployed_model_check": deploy_row,
    "model": {"type": "HistGradientBoostingClassifier", "max_iter": 300, "learning_rate": 0.08, "max_depth": 8,
              "min_samples_leaf": 100, "l2_regularization": 1.0, "n_iter_": int(model.n_iter_), "random_state": 0},
    "notes": ["사고 단위 평가", "엔진은 구간 안 링크 예측의 M1 가중 평균에 기준을 적용하고 조건은 주행 시각",
              "엔진 재학습 시 같은 절차로 m을 다시 고정하고 manifest 갱신"],
}
dst = OUT / "m3_sentence_rule.json"
dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
log(f"\nmanifest 저장: {dst}  [총 {time.time() - T0:.0f}초]")
