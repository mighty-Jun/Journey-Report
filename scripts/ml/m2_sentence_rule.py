"""M2 사고 유형 문장 출력 기준 재설계: argmax 대신 기저율 대비 상승 배수 기준 (전면 재검토 실험 1).

문제(지적사항_재검토_2026-11.md 8.3절): 데모 리포트의 유형 문장은 구간 유형 확률의 argmax를 쓴다
(route_report.py 375행). 기저율상 대부분 구간에서 1위는 측면충돌(33%)·차대차기타(25%)인데, 이 둘은
M2가 가장 못 가려내는 유형(AUC 0.62·0.61)이다. 화면에 가장 자주 나올 문장이 가장 신뢰도 낮은
유형에서 나오는 구조라, 출력 규칙을 "기저율 대비 상승 배수가 큰 유형만"으로 바꾸는 것을 검토한다.

설계: 3분할(학습 2020~22 / 보정 2023 / test 2024~25, 계획서 v10 8.1절).
  - 구간·이웃·주변 이력 특징은 학습 기간(2020~22) 사고로만 만들고 학습 행은 자기 제외(LOO).
  - 규칙: 유형 t의 문장은 p_t >= m × base_t 일 때만 낸다. base_t = 학습 기간 유형 비율(배포 시점에
    아는 상수). m은 보정 구간에서 아래 기준으로 유형별로 고정하고, test는 한 번만 본다.
  - 고정 기준(코드 상수): precision >= PREC_MULT × 보정 구간 실제 비율, coverage >= MIN_COVER.
    둘 다 만족하는 가장 작은 m(가장 넓은 적용 범위)을 채택. 만족하는 m이 없으면 그 유형은 문장 제외.
  - 문장 후보: 7개 유형 각각 + 보행자 통합(횡단중+기타; 데모 문장 "보행자 사고"에 대응).

비교 진단: 현재 argmax 규칙에서 유형별 문장 점유율(얼마나 자주 그 유형이 1위가 되나)과 precision
  (1위라고 말했을 때 실제 그 유형일 비율), 기저율 대비 향상.

한계(해석 주의):
  - 사고 단위 평가라 사고 많은 링크에 가중된다(링크 단위 재평가는 별도 실험 3).
  - 특징이 사고 좌표 기준이다. 서비스는 링크 중심점 특징을 쓴다(train/serve 불일치, 별도 실험 3).
  - 여기서 고정한 m은 이 3분할 모델 기준이다. 전면 개선 엔진을 재학습하면 같은 절차(보정 구간)로
    다시 고정하고 manifest에 기록한다.

실행: 약 10분. 로그 logs/m2_sentence_rule_log.txt, 결과 JSON data/model_outputs/m2_sentence_rule.json
"""
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import scipy.sparse as sp
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
T0 = time.time()
TRAIN_YEARS = [2020, 2021, 2022]
CAL_YEARS = [2023]
TEST_YEARS = [2024, 2025]
M_GRID = [1.25, 1.5, 2.0, 2.5, 3.0, 4.0]
PREC_MULT = 2.0   # precision이 보정 구간 실제 비율의 2배 이상
MIN_COVER = 0.02  # 사고의 2% 이상에서 문장이 나와야 함


def log(msg=""):
    print(msg, flush=True)


# ---------------- 사고 (링크 매칭 + 기상) — m2_m3_type_severity.py와 동일
rows = []
for y in range(2020, 2026):
    a = pd.read_csv(ROOT / f"data/taas_accidents_link/accidents_{y}.csv", dtype=str, low_memory=False,
                    usecols=["acdnt_no", "link_id", "x_crdnt", "y_crdnt"])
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

tr = acc.year.isin(TRAIN_YEARS).values
ca = acc.year.isin(CAL_YEARS).values
te = acc.year.isin(TEST_YEARS).values
log(f"사고 {len(acc):,}건 (학습 {tr.sum():,} / 보정 {ca.sum():,} / test {te.sum():,})  [{time.time() - T0:.0f}초]")

# ---------------- 링크 속성·인접 — 동일
L = pyogrio.read_dataframe(ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp", read_geometry=False,
                           columns=["LINK_ID", "F_NODE", "T_NODE", "LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH"])
for c in L.columns:
    L[c] = pd.to_numeric(L[c], errors="coerce").fillna(0)
L["LINK_ID"] = L.LINK_ID.astype(np.int64)
pos = pd.Series(np.arange(len(L)), index=L.LINK_ID.values)
acc = acc[acc.link_id.isin(pos.index)].reset_index(drop=True)
tr = acc.year.isin(TRAIN_YEARS).values
ca = acc.year.isin(CAL_YEARS).values
te = acc.year.isin(TEST_YEARS).values
acc["li"] = pos.reindex(acc.link_id.values).values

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
log(f"링크 {len(L):,}개, 인접 {A.nnz:,}  [{time.time() - T0:.0f}초]")

# ---------------- 이력 특징: 학습 기간(2020~22)만 사용, 학습 행은 자기 제외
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
    feat[f"link_{k}"] = H[k][acc.li.values] - own
    feat[f"nb_{k}"] = NB[k][acc.li.values]
for k in list(H):
    if k != "all":
        feat[f"link_{k}_share"] = (feat[f"link_{k}"] + 0.5) / (feat["link_all"] + 3.5)
        feat[f"nb_{k}_share"] = (feat[f"nb_{k}"] + 0.5) / (feat["nb_all"] + 3.5)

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
M_COLS = CTX + ["ROAD_RANK_ctx"] + [c for c in feat.columns if c not in CTX + ["ROAD_RANK_ctx"]]
log(f"특징 {len(M_COLS)}개 생성  [{time.time() - T0:.0f}초]")

# ---------------- 학습 (현재 M2와 같은 설정)
y = acc.ty.values
model = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                       l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                       n_iter_no_change=20, random_state=0)
model.fit(feat.loc[tr, M_COLS], y[tr])
P_ca = model.predict_proba(feat.loc[ca, M_COLS])
P_te = model.predict_proba(feat.loc[te, M_COLS])
log(f"학습 완료 (반복 {model.n_iter_}회)  [{time.time() - T0:.0f}초]")

PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
K = len(TYPES)
base_train = {TYPES[i]: float((y[tr] == i).mean()) for i in range(K)}
base_train["보행자(통합)"] = float(np.isin(y[tr], PED).mean())

# 문장 후보: (이름, 해당 기간 예측 확률 벡터 함수, 실제 여부 벡터 함수)
CANDS = [(t, lambda P, i=i: P[:, i], lambda yy, i=i: yy == i) for i, t in enumerate(TYPES)]
CANDS.append(("보행자(통합)", lambda P: P[:, PED].sum(1), lambda yy: np.isin(yy, PED)))

# ---------------- 유형별 AUC (3분할 모델 확인용)
log("\n================ 3분할 모델 유형별 AUC (참고: 기존 2020~23 학습 모델과 비교용) ================")
log(f"{'유형':12s}{'기저율(학습)':>10s}{'보정 2023':>10s}{'test 24~25':>10s}")
for name, pf, yf in CANDS:
    a_ca = roc_auc_score(yf(y[ca]), pf(P_ca))
    a_te = roc_auc_score(yf(y[te]), pf(P_te))
    log(f"{name:12s}{base_train[name] * 100:9.1f}%{a_ca:10.3f}{a_te:10.3f}")

# ---------------- 진단: 현재 argmax 규칙
log("\n================ 현재 규칙(argmax) 진단 — 문장 '○○일 가능성이 가장 높아요' ================")
for label, P, mask in [("보정 2023", P_ca, ca), ("test 2024~25", P_te, te)]:
    yy = y[mask]
    am = P.argmax(1)
    log(f"\n[{label}] (점유율 = 전체 사고 중 그 유형이 1위가 된 비율, precision = 1위라 했을 때 실제 그 유형 비율)")
    log(f"{'유형':12s}{'점유율':>8s}{'precision':>10s}{'기간 실제비율':>10s}{'향상(배)':>8s}")
    for i, t in enumerate(TYPES):
        sel = am == i
        share = sel.mean()
        if sel.sum() == 0:
            log(f"{t:12s}{share * 100:7.1f}%{'—':>10s}{(yy == i).mean() * 100:9.1f}%{'—':>8s}")
            continue
        prec = (yy[sel] == i).mean()
        log(f"{t:12s}{share * 100:7.1f}%{prec * 100:9.1f}%{(yy == i).mean() * 100:9.1f}%{prec / max((yy == i).mean(), 1e-9):8.2f}")

# ---------------- 상승 배수 규칙: 보정 구간 탐색
log("\n================ 상승 배수 규칙 탐색 (보정 2023) — p_t >= m × 기저율_t(학습) ================")
log(f"고정 기준: precision >= {PREC_MULT}×보정 실제비율, coverage >= {MIN_COVER * 100:.0f}%  /  m 후보 {M_GRID}")
yy_ca, yy_te = y[ca], y[te]
selected = {}
for name, pf, yf in CANDS:
    p_ca = pf(P_ca)
    truth = yf(yy_ca)
    share_ca = truth.mean()
    log(f"\n[{name}] 보정 실제비율 {share_ca * 100:.1f}% → precision 목표 >= {PREC_MULT * share_ca * 100:.1f}%")
    log(f"{'m':>6s}{'coverage':>10s}{'precision':>10s}{'향상(배)':>8s}")
    chosen = None
    for m in M_GRID:
        sel = p_ca >= m * base_train[name]
        cov = sel.mean()
        prec = truth[sel].mean() if sel.sum() else float("nan")
        ok = sel.sum() > 0 and prec >= PREC_MULT * share_ca and cov >= MIN_COVER
        log(f"{m:6.2f}{cov * 100:9.1f}%{(prec * 100 if sel.sum() else float('nan')):9.1f}%{(prec / share_ca if sel.sum() else float('nan')):8.2f}{'  <= 채택' if ok and chosen is None else ''}")
        if ok and chosen is None:
            chosen = m
    selected[name] = chosen
    if chosen is None:
        log("  → 기준을 만족하는 m 없음: 이 유형은 문장을 내지 않는다")

# ---------------- 고정된 기준으로 test 1회 평가
log("\n================ 고정 기준 → test 2024~25 (1회) ================")
log(f"{'유형':12s}{'m':>6s}{'coverage':>10s}{'precision':>10s}{'test 실제비율':>10s}{'향상(배)':>8s}")
test_rows = {}
for name, pf, yf in CANDS:
    m = selected[name]
    if m is None:
        continue
    p_te_ = pf(P_te)
    truth = yf(yy_te)
    sel = p_te_ >= m * base_train[name]
    cov, prec, share = sel.mean(), truth[sel].mean(), truth.mean()
    test_rows[name] = dict(m=m, coverage=float(cov), precision=float(prec), period_share=float(share), lift=float(prec / share), n_emit=int(sel.sum()))
    log(f"{name:12s}{m:6.2f}{cov * 100:9.1f}%{prec * 100:9.1f}%{share * 100:9.1f}%{prec / share:8.2f}")

# 참고: argmax와의 비교 요약 (test에서 약한 두 유형이 문장을 차지하는 비율)
am_te = P_te.argmax(1)
weak = [TYPES.index("측면충돌"), TYPES.index("차대차기타")]
log(f"\n참고: test에서 argmax 규칙이면 문장의 {np.isin(am_te, weak).mean() * 100:.1f}%가 측면충돌·차대차기타(최저 판별 유형)에서 나온다.")
log(f"새 규칙에서 문장이 나오는 유형: {[k for k, v in selected.items() if v is not None]}")

# ---------------- manifest 저장
out = {
    "experiment": "m2_sentence_rule (전면 재검토 실험 1)",
    "date": "2026-11-16",
    "rule": "유형 t 문장은 p_t >= m_t * base_train_t 일 때만 출력 (argmax 규칙 대체)",
    "split": {"train": TRAIN_YEARS, "calibration": CAL_YEARS, "test": TEST_YEARS},
    "criteria": {"prec_mult": PREC_MULT, "min_cover": MIN_COVER, "m_grid": M_GRID},
    "base_train": base_train,
    "selected_m": selected,
    "test_result": test_rows,
    "model": {"type": "HistGradientBoostingClassifier", "max_iter": 300, "learning_rate": 0.08, "max_depth": 8,
              "min_samples_leaf": 100, "l2_regularization": 1.0, "n_iter_": int(model.n_iter_), "random_state": 0},
    "notes": ["사고 단위 평가(링크 단위 재평가는 실험 3)", "특징은 사고 좌표 기준(서비스는 링크 중심점)",
              "전면 개선 엔진 재학습 시 같은 절차로 m을 다시 고정하고 manifest 갱신"],
}
dst = ROOT / "data" / "model_outputs" / "m2_sentence_rule.json"
dst.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
log(f"\nmanifest 저장: {dst}  [총 {time.time() - T0:.0f}초]")
