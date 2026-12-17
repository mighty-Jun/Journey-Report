"""M2(사고 유형 예측)·M3(심각도 예측): 구간 정보가 기존 기준선보다 실제로 도움이 되는가 (전국).

리포트 문장
  M2 "이 구간에서 사고가 난다면 ○○ 사고일 가능성이 높아요"
  M3 "이 구간에서 사고가 나면 중상 이상으로 이어질 위험이 높아요"

중요: 리포트는 사고가 나기 '전'에 쓰는 것이므로, 사고 기록에만 있는 정보(사고유형, 법규위반, 도로형태 기입값 등)는
      특징으로 쓰지 않는다. 쓸 수 있는 것은 [언제·어떤 날씨](시간대·요일·월·기상) + [어느 구간](도로 속성, 구간·이웃·주변의 과거 사고 이력)뿐이다.
      (이전 심각도 분류기 ROC-AUC 0.79는 사고유형을 특징으로 썼으므로 이 실험과 직접 비교할 수 없다.)

분할: 2020~2023 사고로 학습, 2024~2025 사고로 평가.
      구간·주변 이력 특징은 2020~2023 사고로만 만들고, 학습 행에서는 자기 자신을 뺀다(leave-one-out).

비교
  B0 전체 사전분포 / B1 시도×도로등급별 분포 / B2 시간·요일·월·기상·시도·도로등급만 쓴 GBM(구간 정보 없음)
  M  B2 + 구간 정보(도로 속성, 구간·이웃·주변 300m 과거 사고 이력) GBM
"""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
TRAIN = [2020, 2021, 2022, 2023]

# ---------------- 사고 (링크 매칭 + 기상)
rows = []
for y in range(2020, 2026):
    a = pd.read_csv(ROOT / f"data/taas_accidents_link/accidents_{y}.csv", dtype=str, low_memory=False,
                    usecols=["acdnt_no", "link_id", "x_crdnt", "y_crdnt", "dist_to_link_m"])
    w = pd.read_csv(ROOT / f"data/taas_accidents_weather/accidents_{y}.csv", dtype=str, low_memory=False,
                    usecols=["acdnt_no", "occrrnc_time_dc", "dfk_dc", "legaldong_name", "acdnt_hdc", "acdnt_mdc",
                             "acdnt_gae_dc", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"])
    rows.append(w.merge(a, on="acdnt_no"))
acc = pd.concat(rows, ignore_index=True)
for c in ["occrrnc_time_dc", "dfk_dc", "acdnt_hdc", "acdnt_mdc", "acdnt_gae_dc", "legaldong_name"]:
    acc[c] = acc[c].str.strip()
acc = acc.dropna(subset=["link_id"])
acc["link_id"] = acc.link_id.astype(float).astype(np.int64)
acc["year"] = acc.acdnt_no.str[:4].astype(int)
acc["month"] = acc.acdnt_no.str[4:6].astype(int)
acc["hour"] = acc.occrrnc_time_dc.str[:2].astype(int)
acc["dow"] = acc.dfk_dc.map({d: i for i, d in enumerate(["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"])})
sido = acc.legaldong_name.str.split().str[0].replace({"강원특별자치도": "강원도", "전북특별자치도": "전라북도"})
acc["sido"] = sido.astype("category").cat.codes
for c in ["ta", "rn", "ws", "hm", "vs", "ts", "dsnw", "x_crdnt", "y_crdnt"]:
    acc[c] = pd.to_numeric(acc[c], errors="coerce")
acc["rn"] = acc.rn.fillna(0)
acc["dsnw"] = acc.dsnw.fillna(0)


def type_of(h, m):
    if h == "차대차":
        return {"추돌": "추돌", "측면충돌": "측면충돌", "정면충돌": "정면충돌"}.get(m, "차대차기타")
    if h == "차대사람":
        return "보행자_횡단중" if m == "횡단중" else "보행자_기타"
    if h == "차량단독":
        return "차량단독"
    return None


acc["type"] = [type_of(h, m) for h, m in zip(acc.acdnt_hdc, acc.acdnt_mdc)]
acc = acc.dropna(subset=["type", "x_crdnt", "y_crdnt"]).reset_index(drop=True)
TYPES = ["추돌", "측면충돌", "정면충돌", "차대차기타", "보행자_횡단중", "보행자_기타", "차량단독"]
acc["ty"] = acc.type.map({t: i for i, t in enumerate(TYPES)})
acc["severe"] = acc.acdnt_gae_dc.isin(["사망사고", "중상사고"]).astype(int)
acc["fatal"] = (acc.acdnt_gae_dc == "사망사고").astype(int)
print(f"사고 {len(acc):,}건 (학습 {acc.year.isin(TRAIN).sum():,} / 평가 {(~acc.year.isin(TRAIN)).sum():,}), 중상 이상 {acc.severe.mean() * 100:.1f}%")

# ---------------- 링크 속성 (전국, 속성 테이블만)
L = pyogrio.read_dataframe(ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp", read_geometry=False,
                           columns=["LINK_ID", "F_NODE", "T_NODE", "LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH"])
for c in L.columns:
    L[c] = pd.to_numeric(L[c], errors="coerce").fillna(0)
L["LINK_ID"] = L.LINK_ID.astype(np.int64)
pos = pd.Series(np.arange(len(L)), index=L.LINK_ID.values)
acc = acc[acc.link_id.isin(pos.index)].reset_index(drop=True)
acc["li"] = pos.reindex(acc.link_id.values).values

# 선그래프 인접행렬: 같은 노드(F/T)를 공유하면 이웃
nodes = pd.Index(np.unique(np.r_[L.F_NODE.values, L.T_NODE.values]))
B = sp.csr_matrix((np.ones(2 * len(L)), (np.r_[np.arange(len(L)), np.arange(len(L))],
                                          np.r_[nodes.get_indexer(L.F_NODE), nodes.get_indexer(L.T_NODE)])),
                  shape=(len(L), len(nodes)))
A = (B @ B.T).tocsr()
A.setdiag(0)
A.eliminate_zeros()
A.data[:] = 1
L["degree"] = np.asarray(A.sum(1)).ravel()
node_deg = np.asarray(B.sum(0)).ravel()
L["node_deg_max"] = np.maximum(node_deg[nodes.get_indexer(L.F_NODE)], node_deg[nodes.get_indexer(L.T_NODE)])
print(f"링크 {len(L):,}개, 인접 {A.nnz:,}")

# ---------------- 구간·이웃·주변 이력 (학습 기간 사고만, 학습 행은 자기 제외)
tr = acc.year.isin(TRAIN).values
n = len(L)


def link_counts(mask):
    return np.bincount(acc.li.values[mask], minlength=n).astype(float)


H = {"all": link_counts(tr), "sev": link_counts(tr & (acc.severe.values == 1))}
for i, t in enumerate(TYPES):
    H[t] = link_counts(tr & (acc.ty.values == i))
NB = {k: A @ v for k, v in H.items()}

feat = pd.DataFrame(index=acc.index)
self_all = tr.astype(float)
for k in H:
    own = self_all * (1.0 if k == "all" else (acc.severe.values == 1) if k == "sev" else (acc.ty.values == TYPES.index(k)))
    c_link = H[k][acc.li.values] - own
    feat[f"link_{k}"] = c_link
    feat[f"nb_{k}"] = NB[k][acc.li.values]
# 비율 특징 (사고가 많을수록 안정적인 값)
for k in list(H):
    if k != "all":
        feat[f"link_{k}_share"] = (feat[f"link_{k}"] + 0.5) / (feat["link_all"] + 3.5)
        feat[f"nb_{k}_share"] = (feat[f"nb_{k}"] + 0.5) / (feat["nb_all"] + 3.5)

# 주변 300m 밀도 (전체·보행자·차량단독·중상)
xy = acc[["x_crdnt", "y_crdnt"]].values
for k, m in {"all": tr, "ped": tr & acc.type.str.startswith("보행자").values,
             "single": tr & (acc.type.values == "차량단독"), "sev": tr & (acc.severe.values == 1)}.items():
    t = cKDTree(xy[m])
    cnt = t.query_ball_point(xy, 300, return_length=True).astype(float)
    cnt -= m.astype(float)  # 자기 제외
    feat[f"d300_{k}"] = cnt
for k in ["ped", "single", "sev"]:
    feat[f"d300_{k}_share"] = (feat[f"d300_{k}"] + 0.5) / (feat["d300_all"] + 3.5)
for c in ["LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH", "degree", "node_deg_max"]:
    feat[c] = L[c].values[acc.li.values]

CTX = ["hour", "dow", "month", "sido", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
for c in CTX:
    feat[c] = acc[c].values
feat["ROAD_RANK_ctx"] = feat.ROAD_RANK
LINKF = [c for c in feat.columns if c not in CTX + ["ROAD_RANK_ctx"]]
B2_COLS = CTX + ["ROAD_RANK_ctx"]
M_COLS = B2_COLS + LINKF
te = ~tr


def gbm(multi):
    return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                          l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                          n_iter_no_change=20, random_state=0,
                                          categorical_features=None)


def group_dist(y, k, key):
    """시도×도로등급별 분포(학습)로 평가 행 예측 (B1)."""
    g = pd.DataFrame({"key": key, "y": y})
    tab = pd.crosstab(g.key[tr], g.y[tr]).reindex(columns=range(k), fill_value=0) + 1
    tab = tab.div(tab.sum(1), axis=0)
    prior = np.bincount(y[tr], minlength=k) / tr.sum()
    out = tab.reindex(key[te]).values
    out[np.isnan(out).any(1)] = prior
    return out


key = (acc.sido.astype(str) + "_" + feat.ROAD_RANK.astype(int).astype(str)).values

# ================= M2 사고 유형
y = acc.ty.values
K = len(TYPES)
prior = np.bincount(y[tr], minlength=K) / tr.sum()
P = {"B0 전체 분포": np.tile(prior, (te.sum(), 1)), "B1 시도×도로등급 분포": group_dist(y, K, key)}
for name, cols in [("B2 언제·날씨·지역만(구간 정보 없음)", B2_COLS), ("M2 + 구간 정보", M_COLS)]:
    m = gbm(True).fit(feat.loc[tr, cols], y[tr])
    P[name] = m.predict_proba(feat.loc[te, cols])
    if name.startswith("M2"):
        m2 = m
print("\n================ M2 사고 유형 (평가 2024~2025, 7개 유형) ================")
print(f"{'모델':34s}{'로그손실':>9s}{'정확도':>8s}" + "".join(f"{t[:6]:>9s}" for t in TYPES))
yt = y[te]
for name, p in P.items():
    p = np.clip(p, 1e-6, 1)
    p = p / p.sum(1, keepdims=True)
    aucs = [roc_auc_score(yt == i, p[:, i]) for i in range(K)]
    print(f"{name:34s}{log_loss(yt, p, labels=range(K)):9.4f}{(p.argmax(1) == yt).mean() * 100:7.1f}%" + "".join(f"{a:9.3f}" for a in aucs))
print("(오른쪽 열 = 유형별 AUC: 그 유형일지를 얼마나 잘 가려내는가)")
print("평가 유형 분포(%):", {t: round((yt == i).mean() * 100, 1) for i, t in enumerate(TYPES)})

# 리포트 문장 기준: '보행자 사고 가능성 높음'을 상위 10% 구간에 띄우면 실제 보행자 사고 비율은?
ped = np.isin(yt, [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")])
for name in ["B1 시도×도로등급 분포", "M2 + 구간 정보"]:
    s = P[name][:, TYPES.index("보행자_횡단중")] + P[name][:, TYPES.index("보행자_기타")]
    top = s >= np.quantile(s, 0.9)
    print(f"  [{name}] 보행자 확률 상위 10% 사고 중 실제 보행자 사고 {ped[top].mean() * 100:.1f}% (전체 평균 {ped.mean() * 100:.1f}%)")

# ================= M3 심각도
print("\n================ M3 심각도 (사고 시 중상 이상 / 사망) ================")
for target in ["severe", "fatal"]:
    y = acc[target].values
    yt = y[te]
    res = {"B0 전체 비율": np.full(te.sum(), y[tr].mean()), "B1 시도×도로등급 비율": group_dist(y, 2, key)[:, 1]}
    for name, cols in [("B2 언제·날씨·지역만(구간 정보 없음)", B2_COLS), ("M3 + 구간 정보", M_COLS)]:
        res[name] = gbm(False).fit(feat.loc[tr, cols], y[tr]).predict_proba(feat.loc[te, cols])[:, 1]
    label = "중상 이상" if target == "severe" else "사망"
    print(f"\n[{label}] 평가 비율 {yt.mean() * 100:.2f}%")
    print(f"{'모델':34s}{'ROC-AUC':>9s}{'PR-AUC':>9s}{'상위10% 실제비율':>14s}")
    for name, s in res.items():
        top = s >= np.quantile(s, 0.9)
        try:
            auc = roc_auc_score(yt, s)
        except ValueError:
            auc = float("nan")
        print(f"{name:34s}{auc:9.3f}{average_precision_score(yt, s):9.3f}{yt[top].mean() * 100:13.1f}%")

# 중요 특징 (M2 상위 기여)
from sklearn.inspection import permutation_importance
idx = np.where(te)[0]
smp = np.random.default_rng(0).choice(idx, 20000, replace=False)
pi = permutation_importance(m2, feat.loc[smp, M_COLS], acc.ty.values[smp], n_repeats=2, random_state=0, scoring="neg_log_loss")
print("\n[M2가 의존한 특징 상위 10]")
for i in np.argsort(-pi.importances_mean)[:10]:
    print(f"  {M_COLS[i]:22s} {pi.importances_mean[i]:.4f}")
