"""M5: 결빙 모듈 — 추운 날(기온 ≤3℃) 사고가 난다면 그 노면이 결빙(서리/결빙·해빙)일 가능성을 구간별로 추정.

리포트 문장: "겨울 아침, 이 구간에서 사고가 나면 결빙 노면일 가능성이 높은 유형의 구간이에요."
- 대상: 기온 ≤3℃에서 발생한 사고(결빙 비율은 낮은 기온·새벽·습도 등으로 이미 크게 갈리므로, 구간 정보가 그 위에 보태는 것이 있는지가 질문)
- 학습 2020~23 / 평가 2024~25. 구간·이웃의 결빙 사고 이력은 학습 행에서 자기 자신을 뺀다.
- 비교: B 기온·시간·습도·지면온도 등 언제·날씨만 / M5 + 도로 구조 + 구간·이웃 결빙 이력
산출물: models/m5_ice.joblib, data/model_outputs/link_ice_feat.pkl
"""
import json
import time

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.inspection import permutation_importance
from sklearn.metrics import average_precision_score, roc_auc_score

from risk_core import CTX, OUT, MODELS, STRUCT, Net, attach_link_index, load_accidents

t0 = time.time()
acc, sido_cats = load_accidents()
net = Net(with_geometry=False)
acc = attach_link_index(acc, net)
cold = acc[acc.ta <= 3].reset_index(drop=True)
TRAIN = [2020, 2021, 2022, 2023]
tr = cold.year.isin(TRAIN).values
te = ~tr
print(f"추운 날 사고 {len(cold):,}건 (학습 {tr.sum():,} / 평가 {te.sum():,}), 결빙 비율 {cold.ice.mean() * 100:.2f}% (평가 {cold.ice[te].mean() * 100:.2f}%)", flush=True)


def link_feats(years, loo_rows=None):
    """링크별 추운 날 사고 수·결빙 사고 수와 이웃 합. loo_rows가 있으면 사고 행의 자기 기여를 뺀다."""
    m = cold.year.isin(years).values
    n_cold = np.bincount(cold.li.values[m], minlength=net.n).astype(float)
    n_ice = np.bincount(cold.li.values[m & (cold.ice.values == 1)], minlength=net.n).astype(float)
    nb_cold, nb_ice = net.A @ n_cold, net.A @ n_ice
    return n_cold, n_ice, nb_cold, nb_ice


n_cold, n_ice, nb_cold, nb_ice = link_feats(TRAIN)
li = cold.li.values
own_cold = tr.astype(float)
own_ice = (tr & (cold.ice.values == 1)).astype(float)
F = pd.DataFrame({
    "link_cold": n_cold[li] - own_cold, "link_ice": n_ice[li] - own_ice,
    "nb_cold": nb_cold[li], "nb_ice": nb_ice[li],
})
F["link_ice_share"] = (F.link_ice + 0.2) / (F.link_cold + 4)
F["nb_ice_share"] = (F.nb_ice + 0.2) / (F.nb_cold + 4)
for c in STRUCT:
    F[c] = net.L[c].values[li]
CTXC = [c for c in CTX]
X = pd.concat([cold[CTXC].astype(np.float32).reset_index(drop=True), F.astype(np.float32)], axis=1)
y = cold.ice.values


def clf():
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.06, max_depth=6, min_samples_leaf=100, l2_regularization=1.0,
                                          early_stopping=True, validation_fraction=0.1, n_iter_no_change=20, random_state=0)


res = {}
base = clf().fit(X.loc[tr, CTXC], y[tr])
res["B 언제·날씨만"] = base.predict_proba(X.loc[te, CTXC])[:, 1]
m5 = clf().fit(X[tr], y[tr])
res["M5 + 구조 + 구간·이웃 결빙 이력"] = m5.predict_proba(X[te])[:, 1]
yt = y[te]
print(f"\n=== M5 (평가: 2024~25 추운 날 사고 {te.sum():,}건, 결빙 {int(yt.sum())}건 = {yt.mean() * 100:.2f}%) ===")
print(f"{'모델':32s}{'ROC-AUC':>9s}{'PR-AUC':>9s}{'상위10% 결빙비율':>14s}")
report = {}
for k, s in res.items():
    top = s >= np.quantile(s, 0.9)
    report[k] = {"ROC-AUC": round(float(roc_auc_score(yt, s)), 3), "PR-AUC": round(float(average_precision_score(yt, s)), 3),
                 "상위10%결빙비율": round(float(yt[top].mean() * 100), 2)}
    print(f"{k:32s}{report[k]['ROC-AUC']:9.3f}{report[k]['PR-AUC']:9.3f}{report[k]['상위10%결빙비율']:13.2f}%")

# 구간 정보가 도움 되는지: 같은 기온·시간대 조건 안에서도 구분하는가 -> 아침(06~09시) 한정 평가
morning = te & cold.hour.between(6, 9).values
mm = morning[te]
for k, s in res.items():
    print(f"  [06~09시 한정] {k}: ROC-AUC {roc_auc_score(yt[mm], s[mm]):.3f}")

idx = np.where(te)[0]
smp = np.random.default_rng(0).choice(idx, min(30000, len(idx)), replace=False)
pi = permutation_importance(m5, X.loc[smp], y[smp], n_repeats=2, random_state=0, scoring="roc_auc")
print("\n[M5가 의존한 특징 상위 8]")
for i in np.argsort(-pi.importances_mean)[:8]:
    print(f"  {X.columns[i]:16s} {pi.importances_mean[i]:.4f}")

# 추론용 링크 특징: 2022~25 윈도
nc, ni, nbc, nbi = link_feats([2022, 2023, 2024, 2025])
LF = pd.DataFrame({"link_cold": nc, "link_ice": ni, "nb_cold": nbc, "nb_ice": nbi})
LF["link_ice_share"] = (LF.link_ice + 0.2) / (LF.link_cold + 4)
LF["nb_ice_share"] = (LF.nb_ice + 0.2) / (LF.nb_cold + 4)
LF.astype(np.float32).to_pickle(OUT / "link_ice_feat.pkl")
joblib.dump({"model": m5, "cols": list(X.columns)}, MODELS / "m5_ice.joblib")
(OUT / "m5_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"\n[{time.time() - t0:.0f}s] 저장 완료")
