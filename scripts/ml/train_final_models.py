"""M1(구간 위험)·M2(사고 유형)·M3(심각도) 최종 모델 학습 + 전국 링크 위험표 생성.

- M1: 직전 2년 이력 → 다음 2년 사고 건수(포아송 GBM). 평가 = (2022~23 이력 → 2024~25 사고).
      최종 모델은 두 전이(2020~21→2022~23, 2022~23→2024~25)로 학습하고 2024~25 이력으로 2026~27 기대 사고 건수를 전국 링크에 대해 산출.
- M2/M3: 사고가 난다고 가정했을 때의 유형·심각도 확률. 학습 2020~23 사고(자기 제외 이력), 추론은 2022~25 이력으로 링크별 특징 생성.
산출물: models/*.joblib, data/model_outputs/{link_base.npz, link_feat_2022_25.pkl, m1_pred.npy, meta.json}
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.metrics import roc_auc_score

from risk_core import (CTX, MODELS, OUT, TYPES, Net, accident_features_loo, attach_link_index, link_history_features, context_frame)

t0 = time.time()


def log(msg):
    print(f"[{time.time() - t0:6.0f}s] {msg}", flush=True)


from risk_core import load_accidents

acc, sido_cats = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
log(f"사고 {len(acc):,}건, 링크 {net.n:,}개, 인접 {net.A.nnz:,}")

# ---------------- 링크별 시도 (가장 가까운 사고의 시도, 20km 이내)
tree = cKDTree(acc[["x_crdnt", "y_crdnt"]].values)
d, i = tree.query(np.c_[net.cx, net.cy], k=1, distance_upper_bound=20000)
link_sido = np.where(np.isfinite(d), acc.sido.values[np.minimum(i, len(acc) - 1)], -1).astype(np.int16)
np.savez(OUT / "link_base.npz", link_id=net.L.LINK_ID.values, cx=net.cx, cy=net.cy, sido=link_sido,
         rank=net.L.ROAD_RANK.values, lanes=net.L.LANES.values, spd=net.L.MAX_SPD.values, length=net.L.LENGTH.values,
         road_type=net.L.ROAD_TYPE.values, f_node=net.L.F_NODE.values, t_node=net.L.T_NODE.values)
log("link_base 저장")

# ================= M1 =================
log("M1 특징 생성 (3개 윈도)")
F_a = link_history_features(acc, net, [2020, 2021])
F_b = link_history_features(acc, net, [2022, 2023])
F_c = link_history_features(acc, net, [2024, 2025])
y_a = np.bincount(acc.li.values[acc.year.isin([2022, 2023]).values], minlength=net.n).astype(np.float32)
y_b = np.bincount(acc.li.values[acc.year.isin([2024, 2025]).values], minlength=net.n).astype(np.float32)
M1_COLS = list(F_a.columns)


def poisson_gbm():
    return HistGradientBoostingRegressor(loss="poisson", max_iter=400, learning_rate=0.06, max_depth=8, min_samples_leaf=200,
                                         l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=25, random_state=0)


m1_eval = poisson_gbm().fit(F_a, y_a)
pred_b = m1_eval.predict(F_b)
past2 = F_b["link_all"].values
past4 = F_b["link_all"].values + F_a["link_all"].values


def capture(score, y, mask, k):
    s = score[mask] + np.random.default_rng(0).random(mask.sum()) * 1e-9
    yy = y[mask]
    o = np.argsort(-s)
    cy = np.cumsum(yy[o])
    return float(cy[max(int(np.ceil(len(o) * k / 100)) - 1, 0)] / max(cy[-1], 1) * 100)


m1_report = {}
for gname, mask in {"전체": np.ones(net.n, bool), "과거2년0건": past2 == 0, "과거2년1~2건": (past2 >= 1) & (past2 <= 2)}.items():
    m1_report[gname] = {"링크수": int(mask.sum()), "사고수": int(y_b[mask].sum())}
    for name, s in {"B1 과거2년건수": past2, "B2 과거4년건수": past4, "M1": pred_b}.items():
        m1_report[gname][name] = {f"상위{k}%": round(capture(s, y_b, mask, k), 1) for k in (1, 5, 10, 20)}
        try:
            m1_report[gname][name]["AUC"] = round(float(roc_auc_score(y_b[mask] > 0, s[mask] + np.random.default_rng(1).random(mask.sum()) * 1e-9)), 3)
        except ValueError:
            pass
log("M1 전국 평가: " + json.dumps(m1_report, ensure_ascii=False))

m1_final = poisson_gbm().fit(pd.concat([F_a, F_b], ignore_index=True), np.r_[y_a, y_b])
m1_pred = m1_final.predict(F_c).astype(np.float32)
np.save(OUT / "m1_pred.npy", m1_pred)
F_c.to_pickle(OUT / "link_feat_m1_2024_25.pkl")
joblib.dump({"model": m1_final, "cols": M1_COLS}, MODELS / "m1.joblib")
log(f"M1 최종 모델 저장, 예측 합 {m1_pred.sum():,.0f} (2년 기대 사고), 최댓값 {m1_pred.max():.2f}")
del F_a, F_b

# ================= M2 / M3 =================
TRAIN = [2020, 2021, 2022, 2023]
tr = acc.year.isin(TRAIN).values
te = ~tr
log("사고 단위 특징 생성(M2/M3)")
FA = accident_features_loo(acc, net, TRAIN)
LINKF = list(FA.columns)
ctx = context_frame(acc)
X = pd.concat([ctx, FA], axis=1)
COLS = list(X.columns)


def clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)


m2 = clf().fit(X[tr], acc.ty.values[tr])
m3s = clf().fit(X[tr], acc.severe.values[tr])
m3f = clf().fit(X[tr], acc.fatal.values[tr])
log("M2/M3 학습 완료(평가는 m2_m3_type_severity.py와 동일 설정)")
joblib.dump({"model": m2, "cols": COLS, "types": TYPES}, MODELS / "m2.joblib")
joblib.dump({"model": m3s, "cols": COLS}, MODELS / "m3_severe.joblib")
joblib.dump({"model": m3f, "cols": COLS}, MODELS / "m3_fatal.joblib")

# 추론용 링크 특징: 2022~25(4년 윈도, 학습 윈도와 같은 길이)
Fi = link_history_features(acc, net, [2022, 2023, 2024, 2025])
Fi.to_pickle(OUT / "link_feat_2022_25.pkl")
medians = {c: float(np.median(FA[c].values)) for c in LINKF}
meta = {"sido_cats": sido_cats, "types": TYPES, "ctx_cols": CTX, "link_cols": LINKF, "m1_cols": M1_COLS,
        "m1_eval": m1_report, "feat_median": medians, "infer_window": [2022, 2025], "m1_target": "2026-27 기대 사고 건수(2년)"}
(OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log("저장 완료")
