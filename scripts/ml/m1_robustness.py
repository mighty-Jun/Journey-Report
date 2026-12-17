"""v8 보완 3~5: M1 견고성 — 반복 윈도 + 지역 블록 부트스트랩 CI, 지역 블록 early stopping, GLM 기준선, 특징 그룹 ablation.

평가 전이(이력 2년 -> 다음 2년 사고)
  W2: 2021~22 이력 -> 2023~24 사고
  W3: 2022~23 이력 -> 2024~25 사고   (관문 실험·전국 1차와 같은 평가)
학습 전이는 둘 다 T1(2020~21 이력 -> 2022~23 사고) 하나다. T2의 정답(2023~24)이 W3 정답(2024)과 겹치므로 W3 학습에 쓸 수 없다.
W2는 W3와 달리 학습 정답(2022~23)과 평가 이력(2021~22)의 연도가 겹친다(정답 누수는 아니고 분포 중복). 2개 윈도뿐인 한계를 보고서에 명시한다.

비교 대상 (이력 0건 링크 / 전체 링크에서 위험 상위 20%가 포착한 사고 비율, AUC)
  B2 과거 3~4년 건수(W2: 2020~22, W3: 2020~23), B3 주변 300m 밀도, B4 링크 길이
  GLM  정규화 Poisson 회귀(Ridge, log1p 변환 + 표준화, 알파는 지역 블록 검증으로 선택)
  GBM  기존 설정(행 단위 무작위 early stopping)
  GBM-B 지역 블록 검증으로 반복 수를 정한 GBM
  A1/A2/A3 ablation: 속성+자기 이력 / +이웃 / +주변 밀도(=GBM-B 전체)
CI: 10km 격자 셀을 단위로 복원추출 부트스트랩(B회). 차이는 같은 재표본에서 계산(paired).
실행: python -X utf8 scripts/ml/m1_robustness.py
"""
import gc
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import PoissonRegressor
from sklearn.metrics import mean_poisson_deviance, roc_auc_score
from sklearn.preprocessing import StandardScaler

from risk_core import OUT, Net, _counts, attach_link_index, link_history_features, load_accidents

t0 = time.time()
RNG = np.random.default_rng(0)
NBOOT = 1000      # 12/3: 100 → 1000 (95% 구간의 끝이 재표본 몇 개에 좌우되지 않게)
NBOOT_AUC = 200   # 12/3: 30 → 200 (가중 AUC는 재표본마다 다시 계산해 느리다)
CELL = 10_000.0  # 10km 격자
MAXIT = 800  # 블록 검증 early stopping 상한 (기존 설정 400이 상한에 닿았는지 확인용)


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
cell = pd.factorize(np.floor(net.cx / CELL).astype(np.int64) * 100000 + np.floor(net.cy / CELL).astype(np.int64))[0]
ncell = cell.max() + 1
log(f"사고 {len(acc):,}건, 링크 {net.n:,}개, 10km 셀 {ncell:,}개")


def yv(years):
    return np.bincount(acc.li.values[acc.year.isin(years).values], minlength=net.n).astype(np.float64)


F1 = link_history_features(acc, net, [2020, 2021])  # T1 학습
F2 = link_history_features(acc, net, [2021, 2022])  # W2 평가
F3 = link_history_features(acc, net, [2022, 2023])  # W3 평가
y1, y2, y3 = yv([2022, 2023]), yv([2023, 2024]), yv([2024, 2025])
COLS = list(F1.columns)
STRUCT = ["LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH", "degree", "node_deg_max"]
SELF = [c for c in COLS if c.startswith("link_") or c == "last_year_all"]
NBR = [c for c in COLS if c.startswith("nb")]
DENS = [c for c in COLS if c.startswith("d100") or c.startswith("d300")]
G1 = STRUCT + SELF
G2 = G1 + NBR
G3 = G2 + DENS
assert set(G3) == set(COLS), set(COLS) - set(G3)
log(f"특징 {len(COLS)}개 (속성 {len(STRUCT)} / 자기 {len(SELF)} / 이웃 {len(NBR)} / 밀도 {len(DENS)})")

# ---------------- 지역 블록 검증 분할 (학습 전이 안에서 셀 10%를 검증으로)
val_cells = RNG.choice(ncell, size=int(ncell * 0.1), replace=False)
is_val = np.isin(cell, val_cells)
log(f"블록 검증: 학습 {np.sum(~is_val):,} / 검증 {is_val.sum():,} 링크")


def gbm(max_iter, early):
    return HistGradientBoostingRegressor(loss="poisson", max_iter=max_iter, learning_rate=0.06, max_depth=8, min_samples_leaf=200,
                                         l2_regularization=1.0, early_stopping=early, validation_fraction=0.1,
                                         n_iter_no_change=25, random_state=0)


def fit_gbm_block(cols):
    """셀 단위 검증으로 반복 수를 고른 뒤 전체 학습 데이터로 다시 학습."""
    m = gbm(MAXIT, False).fit(F1.loc[~is_val, cols], y1[~is_val])
    devs = [mean_poisson_deviance(y1[is_val], np.clip(p, 1e-9, None)) for p in m.staged_predict(F1.loc[is_val, cols])]
    best = int(np.argmin(devs)) + 1
    del m
    gc.collect()
    return gbm(best, False).fit(F1[cols], y1), best, devs[best - 1]


def make_glm_X(df, cols):
    return np.log1p(df[cols].values.astype(np.float64))


def fit_glm():
    cols = COLS
    Xtr, Xva = make_glm_X(F1.loc[~is_val], cols), make_glm_X(F1.loc[is_val], cols)
    sc = StandardScaler().fit(Xtr)
    sub = RNG.choice(len(Xtr), 400_000, replace=False)
    res = {}
    for a in (1e-4, 1e-2, 1.0):
        g = PoissonRegressor(alpha=a, max_iter=300).fit(sc.transform(Xtr[sub]), y1[~is_val][sub])
        res[a] = mean_poisson_deviance(y1[is_val], np.clip(g.predict(sc.transform(Xva)), 1e-9, None))
        log(f"  GLM alpha={a:g}: 블록 검증 deviance {res[a]:.4f}")
    a = min(res, key=res.get)
    scf = StandardScaler().fit(make_glm_X(F1, cols))
    g = PoissonRegressor(alpha=a, max_iter=300).fit(scf.transform(make_glm_X(F1, cols)), y1)
    return (scf, g), a, res[a]


# ---------------- 학습 (모델은 두 평가 윈도의 예측만 남기고 바로 버린다: 메모리)
EVALF = {"W2": F2, "W3": F3}
PRED = {w: {} for w in EVALF}


def keep(name, model, cols, tf=None):
    for w, F in EVALF.items():
        PRED[w][name] = model.predict(F[cols]) if tf is None else model.predict(tf(F))


log("기존 GBM(행 단위 early stopping, 상한 400) 학습")
m_orig = gbm(400, True).fit(F1[COLS], y1)
n_orig = m_orig.n_iter_
keep("GBM 기존 early stopping", m_orig, COLS)
del m_orig
gc.collect()
log(f"  기존 설정 반복 수 {n_orig}")
log(f"GBM-B(지역 블록 early stopping, 상한 {MAXIT}) 전체 특징")
mB, nB, dB = fit_gbm_block(COLS)
keep("GBM-B 블록 early stopping", mB, COLS)
del mB
gc.collect()
log(f"  블록 검증 최적 반복 수 {nB} (deviance {dB:.4f}) / 기존 설정 반복 수 {n_orig}")
for nm, g in (("A1 속성+자기 이력", G1), ("A2 +이웃", G2)):
    mm, nn, dd = fit_gbm_block(g)
    keep(nm, mm, g)
    del mm
    gc.collect()
    log(f"  {nm}: 반복 {nn}, 블록 검증 deviance {dd:.4f}")
log("GLM")
(glm_sc, glm), glm_alpha, glm_dev = fit_glm()
keep("GLM(Ridge Poisson)", glm, None, tf=lambda F: glm_sc.transform(make_glm_X(F, COLS)))
log(f"  선택 알파 {glm_alpha:g}")

# ---------------- 평가
EVAL = {"W2": (F2, y2, [2020, 2021, 2022]), "W3": (F3, y3, [2020, 2021, 2022, 2023])}
rows = []


def capture_parts(score, y, mask, k=20):
    """마스크 안에서 상위 k% 링크가 포착한 사고: 셀별 (선택 사고합, 전체 사고합)."""
    idx = np.where(mask)[0]
    s = score[idx] + np.random.default_rng(1).random(len(idx)) * 1e-9
    top = idx[np.argsort(-s)[: int(np.ceil(len(idx) * k / 100))]]
    sel = np.bincount(cell[top], weights=y[top], minlength=ncell)
    tot = np.bincount(cell[idx], weights=y[idx], minlength=ncell)
    return sel, tot


def auc_w(score, y, mask, w):
    idx = np.where(mask & (w > 0))[0]
    return roc_auc_score(y[idx] > 0, score[idx] + np.random.default_rng(2).random(len(idx)) * 1e-9, sample_weight=w[idx])


results = {}
for wname, (F, y, hist4) in EVAL.items():
    past2 = F["link_all"].values
    scores = {
        "B2 과거3~4년 건수": sum(_counts(acc, net, [yy]) for yy in hist4),
        "B3 주변300m 밀도": F["d300_all"].values.astype(np.float64),
        "B4 링크 길이": F["LENGTH"].values.astype(np.float64),
        **PRED[wname],
    }
    groups = {"이력0건": past2 == 0, "전체": np.ones(net.n, bool)}
    wb = RNG.multinomial(ncell, np.full(ncell, 1 / ncell), size=NBOOT).astype(np.float64)  # 셀 재표본 가중치
    for gname, mask in groups.items():
        parts = {n: capture_parts(s, y, mask) for n, s in scores.items()}
        pt = {n: parts[n][0].sum() / parts[n][1].sum() * 100 for n in parts}
        boots = {n: (wb @ parts[n][0]) / (wb @ parts[n][1]) * 100 for n in parts}
        aucs = {n: roc_auc_score(y[mask] > 0, s[mask] + np.random.default_rng(2).random(mask.sum()) * 1e-9) for n, s in scores.items()}
        ref = "A2 +이웃" if False else "B2 과거3~4년 건수"
        print(f"\n==== {wname} / {gname}: 링크 {mask.sum():,}, 사고 {y[mask].sum():,.0f}, 상위 20% 포착률(%) 와 95% CI (셀 부트스트랩 {NBOOT}회) ====")
        print(f"{'방식':28s}{'포착률':>8s}{'95% CI':>18s}{'AUC':>8s}{'vs B2 차이':>12s}{'차이 95% CI':>18s}")
        for n in scores:
            lo, hi = np.percentile(boots[n], [2.5, 97.5])
            d = boots[n] - boots[ref]
            dl, dh = np.percentile(d, [2.5, 97.5])
            print(f"{n:28s}{pt[n]:8.1f}{f'[{lo:.1f}, {hi:.1f}]':>18s}{aucs[n]:8.3f}{pt[n] - pt[ref]:12.1f}{f'[{dl:.1f}, {dh:.1f}]':>18s}")
            rows.append({"window": wname, "group": gname, "method": n, "capture20": pt[n], "ci_lo": lo, "ci_hi": hi, "auc": aucs[n],
                         "diff_vs_B2": pt[n] - pt[ref], "diff_lo": dl, "diff_hi": dh})
        # 모델 간 직접 비교 (paired)
        for a, b in [("GBM-B 블록 early stopping", "GLM(Ridge Poisson)"), ("GBM-B 블록 early stopping", "GBM 기존 early stopping"),
                     ("GBM-B 블록 early stopping", "A2 +이웃"), ("A2 +이웃", "A1 속성+자기 이력")]:
            d = boots[a] - boots[b]
            print(f"  차이 {a} - {b}: {pt[a] - pt[b]:+.1f}%p, 95% CI [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]")
        # 0건 그룹 AUC CI (핵심 3개)
        if gname == "이력0건":
            for n in ("B2 과거3~4년 건수", "GLM(Ridge Poisson)", "GBM-B 블록 early stopping"):
                v = [auc_w(scores[n], y, mask, wb[b][cell]) for b in range(NBOOT_AUC)]
                print(f"  AUC 95% CI ({NBOOT_AUC}회) {n}: [{np.percentile(v, 2.5):.3f}, {np.percentile(v, 97.5):.3f}]")
    # 보정(합계) 점검
    for n in ("GLM(Ridge Poisson)", "GBM 기존 early stopping", "GBM-B 블록 early stopping"):
        print(f"  {wname} 예측 합 / 실제 합 {n}: {scores[n].sum():,.0f} / {y.sum():,.0f}, deviance {mean_poisson_deviance(y, np.clip(scores[n], 1e-9, None)):.4f}")
    log(f"{wname} 완료")

pd.DataFrame(rows).to_csv(OUT / "m1_robustness.csv", index=False, encoding="utf-8-sig")
log("완료")
