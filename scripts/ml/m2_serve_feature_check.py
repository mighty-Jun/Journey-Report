"""M2·M3 train/serve 특징 불일치 영향 분리 (전면 재검토 실험 3, 재검토 문서 9절 ②).

배경: M2·M3의 반경 300m 특징은 학습 때 '사고 좌표' 중심으로 만들지만, 서비스(링크 위험표·route_report)는
  '링크 중심점' 기준으로 만든다(11/1 점검 ④, train/serve 불일치 — 영향 미측정). 실험 2(20절)의 링크 단위
  수준 편향(희귀 유형 13~27% 과소)에는 이 불일치와 컨텍스트 주변화가 섞여 있다. 이 실험은 같은 평가
  사고에 대해 반경 특징만 (A) 사고 좌표 기준 ↔ (B) 소속 링크 중심점 기준으로 바꿔 차이를 분리한다.
  컨텍스트(실제 사고 시각·기상)와 나머지 특징(link_*/nb_*는 링크 값이라 동일)은 둘 다 같다.

설계: 학습 2020~23(사고 단위 LOO, 기존과 동일) → 평가 2024~25 사고.
  (A) 평가 행의 d300_*를 사고 좌표 기준으로(학습과 같은 조건, 5·14절 재현)
  (B) 평가 행의 d300_*(와 share)를 소속 링크 중심점 기준 값(link_history_features)으로 교체
  비교: 유형별 AUC, 평균 예측 대 실제(수준), 보행자 상위 10% 실제 비율, M3 사망 AUC·AP·상위 10%.

실행: 약 10분. 로그 logs/m2_serve_feature_check_log.txt, 요약 data/model_outputs/m2_serve_feature_check.json
"""
import json
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score

from risk_core import (OUT, TYPES, Net, accident_features_loo, attach_link_index,
                       context_frame, link_history_features, load_accidents)

t0 = time.time()
TRAIN = [2020, 2021, 2022, 2023]
EVAL = [2024, 2025]


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
tr = acc.year.isin(TRAIN).values
ev = acc.year.isin(EVAL).values
log(f"사고 {len(acc):,}건 (학습 {tr.sum():,} / 평가 {ev.sum():,})")

FA = accident_features_loo(acc, net, TRAIN)
X = pd.concat([context_frame(acc), FA], axis=1)
COLS = list(X.columns)


def clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=0)


m2 = clf().fit(X[tr], acc.ty.values[tr])
m3f = clf().fit(X[tr], acc.fatal.values[tr])
log(f"학습 완료 (M2 {m2.n_iter_}회, M3 사망 {m3f.n_iter_}회)")

Fi = link_history_features(acc, net, TRAIN)
li_ev = acc.li.values[ev]
D300 = ["d300_all", "d300_ped", "d300_single", "d300_sev", "d300_ped_share", "d300_single_share", "d300_sev_share"]
XA = X.loc[ev, COLS]
XB = XA.copy()
for c in D300:
    XB[c] = Fi[c].values[li_ev].astype(np.float32)

# 특징 이동량: 사고 좌표 ↔ 링크 중심점
dist = np.hypot(acc.x_crdnt.values[ev] - net.cx[li_ev], acc.y_crdnt.values[ev] - net.cy[li_ev])
dd = np.abs(XA["d300_all"].values - XB["d300_all"].values)
log(f"사고-링크중심 거리 중앙값 {np.median(dist):.0f}m (90% {np.percentile(dist, 90):.0f}m) | "
    f"|Δd300_all| 중앙값 {np.median(dd):.1f}건 (90% {np.percentile(dd, 90):.1f}건), 상관 {np.corrcoef(XA.d300_all, XB.d300_all)[0, 1]:.3f}")

PA = m2.predict_proba(XA)
PB = m2.predict_proba(XB[COLS])
fA = m3f.predict_proba(XA)[:, 1]
fB = m3f.predict_proba(XB[COLS])[:, 1]
log("평가 예측 완료 (A 사고 좌표 / B 링크 중심점)")

yy = acc.ty.values[ev]
PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
y_fatal = acc.fatal.values[ev]

log("\n================ 유형별: A(사고 좌표, 학습과 동일) 대 B(링크 중심점, 서비스 조건) ================")
log(f"{'유형':12s}{'실제비율':>8s}{'AUC A':>8s}{'AUC B':>8s}{'ΔAUC':>8s}{'평균예측 A':>9s}{'평균예측 B':>9s}")
res = {}
items = [(t, [i]) for i, t in enumerate(TYPES)] + [("보행자(통합)", PED)]
for name, idx in items:
    truth = np.isin(yy, idx)
    pa, pb = PA[:, idx].sum(1), PB[:, idx].sum(1)
    aA, aB = roc_auc_score(truth, pa), roc_auc_score(truth, pb)
    log(f"{name:12s}{truth.mean() * 100:7.1f}%{aA:8.3f}{aB:8.3f}{aB - aA:+8.3f}{pa.mean() * 100:8.1f}%{pb.mean() * 100:8.1f}%")
    res[name] = {"share": round(float(truth.mean()), 4), "auc_A": round(float(aA), 3), "auc_B": round(float(aB), 3),
                 "mean_pred_A": round(float(pa.mean()), 4), "mean_pred_B": round(float(pb.mean()), 4)}

ped_truth = np.isin(yy, PED)
for lbl, p in [("A 사고 좌표", PA[:, PED].sum(1)), ("B 링크 중심점", PB[:, PED].sum(1))]:
    top = p >= np.quantile(p, 0.9)
    log(f"보행자 확률 상위 10% 실제 비율 [{lbl}]: {ped_truth[top].mean() * 100:.1f}% (Brier {brier_score_loss(ped_truth, np.clip(p, 0, 1)):.4f})")
    res.setdefault("ped_top10", {})[lbl[:1]] = round(float(ped_truth[top].mean()), 4)

log("\n================ M3 사망 ================")
for lbl, f in [("A", fA), ("B", fB)]:
    top = f >= np.quantile(f, 0.9)
    log(f"[{lbl}] AUC {roc_auc_score(y_fatal, f):.3f}, AP {average_precision_score(y_fatal, f):.4f}, "
        f"상위10% 실제 {y_fatal[top].mean() * 100:.2f}%, 평균 예측 {f.mean() * 100:.3f}% (실제 {y_fatal.mean() * 100:.3f}%)")
    res.setdefault("fatal", {})[lbl] = {"auc": round(float(roc_auc_score(y_fatal, f)), 3),
                                        "top10": round(float(y_fatal[top].mean()), 5),
                                        "mean_pred": round(float(f.mean()), 5)}

meta = {"experiment": "m2_serve_feature_check (전면 재검토 실험 3: train/serve 반경 특징 분리)", "date": "2026-11-16",
        "design": {"train": TRAIN, "eval": EVAL, "swapped_features": D300,
                   "dist_acc_to_centroid_m": {"median": round(float(np.median(dist)), 1), "p90": round(float(np.percentile(dist, 90)), 1)},
                   "d300_all_absdiff": {"median": round(float(np.median(dd)), 1), "p90": round(float(np.percentile(dd, 90)), 1)}},
        "results": res}
(OUT / "m2_serve_feature_check.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"\n저장: {OUT / 'm2_serve_feature_check.json'}")
