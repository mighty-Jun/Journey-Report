"""보행자 곱 채널의 배포 표: 링크별 λ_보행자 = M1 × π_보행자와 그 도로유형 내 분위 (엔진 v1.2가 읽는다).

근거: 검증결과 25절(경로당 상위 5개를 곱으로 고르면 M1 단독보다 보행자 사고를 더 포착, 사전 등록 규칙으로 채택),
27절(엔진 반영 전 확인: 참조 컨텍스트 민감도, M1 목록에 보태는 링크만 따로 잰 결과).

시험과 같은 방식으로 만든다(검증한 것과 같은 값으로 고르기 위해):
  - M1: 배포 예측(m1_pred.npy, 2024~25 이력 → 2026~27 기대 사고).
  - π_보행자: 배포 M2(models/m2.joblib, 학습 2020~23)에 링크 추론 특징(link_feat_2022_25.pkl)을 넣고, 조건은 학습 기간
    사고에서 뽑은 참조 컨텍스트 K_CTX개씩(SEEDS마다)의 평균. 주행 시각·날씨는 쓰지 않는다 — 시험이 검증한 것은
    "평소 조건 평균의 π"로 고른 구간이고, 주행 조건별 π로 고르는 것은 검증하지 않았다(25.2절).
  - 분위: λ ÷ km을 도로유형(ROAD_RANK) 안에서 백분위로(100m 이상 링크, 22·25절과 같은 정규화).
    고속국도·도시고속은 엔진이 채널에서 뺀다(보행자 사고가 연 159건·201건뿐).

SEEDS: 27절 A에서 seed 0·1·2의 결과가 같으면 시험(25절)과 같은 seed 0만 쓴다. 다르면 세 묶음 평균으로 바꾼다.

실행: 약 5분, 메모리 3GB 안팎. 산출 data/model_outputs/ped_channel.npz(pi·lam·pct), ped_channel.json(기록)
"""
import json
import sys
import time

import joblib
import numpy as np
import pandas as pd

from risk_core import MODELS, OUT, TYPES, load_accidents

t0 = time.time()
K_CTX = 12
SEEDS = tuple(int(x) for x in sys.argv[1].split(",")) if len(sys.argv) > 1 else (0,)
TRAIN = [2020, 2021, 2022, 2023]          # 배포 M2의 학습 기간(train_final_models.py)
WCOLS = ["hour", "dow", "month", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
TIERS = (0.99, 0.97, 0.95, 0.90)          # 엔진 SEG_QUANTILES와 같다
EXCLUDED = (101, 102)                     # 엔진 rules.PED_EXCLUDED_RANKS와 같다


def log(m):
    print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)


base = np.load(OUT / "link_base.npz")
link_id, rank, length, sido = base["link_id"].astype(np.int64), base["rank"], base["length"].astype(float), base["sido"]
n = len(link_id)
m1 = np.load(OUT / "m1_pred.npy")
meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
link_cols = meta["link_cols"]
M2 = joblib.load(MODELS / "m2.joblib")
cols = M2["cols"]
if list(M2.get("types", TYPES)) != TYPES:
    raise RuntimeError("m2.joblib의 유형 순서가 TYPES와 다릅니다")

# 참조 컨텍스트: 시험(m1_product_channel.py)과 같은 표본 틀 — 링크가 붙은 사고 중 학습 기간, 날씨 결측 없는 행
acc, _ = load_accidents()
acc = acc[acc.link_id.isin(link_id)].reset_index(drop=True)
tr = acc.year.isin(TRAIN).values
log(f"사고 {len(acc):,}건(학습 기간 {tr.sum():,}건), 링크 {n:,}개, 참조 컨텍스트 {K_CTX}개 × seed {SEEDS}")

Fi = pd.read_pickle(OUT / "link_feat_2022_25.pkl")
XL = pd.DataFrame(np.zeros((n, len(cols)), dtype=np.float32), columns=cols)
XL[link_cols] = Fi[link_cols].values
mode = int(pd.Series(sido[sido >= 0]).mode().iloc[0])
XL["sido"] = np.where(sido >= 0, sido, mode).astype(np.float32)   # 엔진 _ctx_frame과 같은 채움
past_ped = (Fi["link_보행자_횡단중"] + Fi["link_보행자_기타"]).values
del Fi

pi, contexts = np.zeros(n), []
for seed in SEEDS:
    draws = acc.loc[tr, WCOLS].dropna().sample(K_CTX, random_state=seed)
    for _, row in draws.iterrows():
        for c in WCOLS:
            XL[c] = np.float32(row[c])
        pi += M2["model"].predict_proba(XL[cols])[:, PED].sum(1)
        contexts.append({"seed": seed, **{c: float(row[c]) for c in WCOLS}})
    log(f"  seed {seed} 완료")
pi /= len(contexts)

lam = m1 * pi
valid = length >= 100
pct = np.zeros(n)
pct[valid] = pd.DataFrame({"r": rank[valid], "v": (lam / np.maximum(length / 1000, 0.1))[valid]}).groupby("r").v.rank(pct=True, method="first").values
np.savez_compressed(OUT / "ped_channel.npz", pi=pi.astype(np.float32), lam=lam.astype(np.float32), pct=pct.astype(np.float32))

# 기록: 분위별로 몇 개 링크가 해당하고, 그중 M1 단독의 같은 분위에도 드는 링크가 얼마나 되는지
m1_pct = np.zeros(n)
m1_pct[valid] = pd.DataFrame({"r": rank[valid], "v": (m1 / np.maximum(length / 1000, 0.1))[valid]}).groupby("r").v.rank(pct=True, method="first").values
use = valid & ~np.isin(rank, EXCLUDED)
tiers = {}
for q in TIERS:
    sel = use & (pct >= q)
    tiers[f"상위 {round((1 - q) * 100)}%"] = dict(
        links=int(sel.sum()), also_m1_same_tier=float((m1_pct[sel] >= q).mean()),
        past4_ped_accidents=int(past_ped[sel].sum()), links_with_past_ped=float((past_ped[sel] > 0).mean()))
    log(f"  상위 {round((1 - q) * 100):2d}%: 링크 {sel.sum():,}개(고속 제외), 그중 M1 단독으로도 같은 분위 {(m1_pct[sel] >= q).mean() * 100:.1f}%, "
        f"최근 4년 보행자 사고 {int(past_ped[sel].sum()):,}건(보행자 사고가 있었던 링크 {(past_ped[sel] > 0).mean() * 100:.1f}%)")
out = {"date": time.strftime("%Y-%m-%d"), "k_ctx": K_CTX, "seeds": list(SEEDS), "context_train_years": TRAIN,
       "m1": "m1_pred.npy", "m2": "models/m2.joblib", "link_features": "link_feat_2022_25.pkl",
       "normalization": "λ ÷ km → 도로유형(ROAD_RANK) 내 백분위, 100m 이상 링크", "tiers": tiers,
       "excluded_ranks_in_engine": list(EXCLUDED), "pi_mean": float(pi.mean()), "contexts": contexts,
       "evidence": ["구간위험_검증결과.md 25절(m1_product_channel.json)", "27절(m1_product_channel_check.json)"]}
(OUT / "ped_channel.json").write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"저장: {OUT / 'ped_channel.npz'}, ped_channel.json")
