"""곱 채널 시험: 경로 안에서 '보행자 사고'·'사망 사고' 주의 구간을 M1×M2·M1×M3 곱으로 고르는 것이 M1 단독보다 나은가.

배경 (12/3 지적 3 재점검):
  - 20절은 전국 링크 순위에서 곱 λ_t = M1×π_t가 M1 단독·과거 유형 건수·주변 밀도보다 해당 유형 사고를 더 포착함을
    보였다(보행자 상위 10% 69.3% 대 63.5%, 사망 48.1% 대 40.9%). 그러나 엔진 v1은 이 곱을 쓰지 않는다.
    화면에 어떤 구간이 오르는지는 M1 혼자 정하고(22절), M2·M3는 이미 뽑힌 구간의 문장에만 쓰인다.
  - 20절은 전국 순위 평가다. 엔진이 하는 일은 "한 경로 안에서 몇 곳을 고르는 것"이므로, 곱 채널을 넣으려면
    22절과 같은 경로 안 선정 기준에서 따로 확인해야 한다(7.1절: 검증을 통과한 출력만 쓴다).

실행 전 고정 사항 (18·22절 방식. 결과를 본 뒤 바꾸지 않는다):
  - 경로: 22절과 같은 그래프·seed(11) → 같은 600개 × 2유형(일반도로, 고속포함).
  - 대상 유형 2개: 보행자(통합 = 횡단중 + 기타), 사망. 대상마다 따로 판정한다.
  - 후보 점수(모두 km당 → 도로유형 내 백분위, 100m 이상 링크, 경로당 상위 K=5):
      M1 단독        pct(M1 / km)                      ← 현행 선정 규칙
      곱             pct(M1 × π_t / km)                ← 시험 대상
      과거 유형 건수  pct(직전 4년 해당 유형 건수 / km)   ← "그 유형 사고가 났던 곳"이라는 상식
      유형 확률만     pct(π_t)                          ← 참고(채택 후보 아님)
  - π_t(링크별 유형·사망 확률): M2·M3를 정답 연도 이전 4년 사고로만 학습(사고 단위 LOO 특징, train_final_models.py와
    같은 설정), 링크 추론 특징도 같은 4년 창, 컨텍스트는 학습 기간 사고에서 뽑은 참조 12개의 평균(20절과 같은 방식).
      선택 단계: 정답 2024, M1 = sel_D0(2022~23 이력), M2·M3 학습·특징 = 2020~23
      test 단계: 정답 2025, M1 = test_D0(2023~24 이력), M2·M3 학습·특징 = 2021~24
  - 지표(주): 고른 링크의 해당 유형 사고 합 ÷ 길이 합(km당 해당 유형 사고). 보조: 해당 유형 사고가 난 링크 비율,
    곱이 고른 5개 중 M1 단독이 고르지 않은 링크 비율(새로 드러나는 구간).
  - 채택 규칙(대상별):
      (a) 선택 단계에서 (곱 − M1 단독)의 95% CI 하한 > 0 이 두 경로 유형 모두에서 성립하고
      (b) 선택 단계에서 (곱 − 과거 유형 건수)의 95% CI 상한 > 0 이 두 경로 유형 모두에서 성립(상식보다 명확히 못하지 않음)
      → 채택 후보. 그다음 test(2025)를 1회 계산해, 두 경로 유형 모두 (곱 − M1 단독)의 점추정 > 0 이면 엔진 반영,
        하나라도 아니면 "선택 단계에서만 성립 — 보류"로 기록한다.
      채택 후보가 아니면 test는 참고로만 출력한다(판정에 쓰지 않는다).
  - CI: 경로 부트스트랩 500회, 같은 재표본에서 차이 계산(22절과 같음).
  - 알려진 약점: 사망 사고는 1년·경로당 5개 링크 기준으로 건수가 매우 적어 검정력이 낮다. 채택되지 않아도
    "효과 없음"이 아니라 "이 틀에서는 확인 불가"로 읽는다.

입력: m1_history_horizon_pred.npz(sel_D0, test_D0). π는 처음 실행 때 계산해 m1_product_channel_pi.npz에 저장한다.
실행: 약 20분, 메모리 5GB 안팎. python scripts/ml/m1_product_channel.py > logs/m1_product_channel_log.txt
산출: data/model_outputs/m1_product_channel.{csv,json}
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from sklearn.ensemble import HistGradientBoostingClassifier

from risk_core import (OUT, TYPES, Net, _counts, accident_features_loo, attach_link_index, context_frame,
                       link_history_features, load_accidents)

t0 = time.time()
NROUTE, NBOOT, K = 600, 500, 5
K_CTX, SEED = 12, 0
VARIANTS = ("일반도로", "고속포함")
STAGES = {"선택 2024": dict(T=2024, m1="sel_D0", train=[2020, 2021, 2022, 2023]),
          "test 2025": dict(T=2025, m1="test_D0", train=[2021, 2022, 2023, 2024])}
TARGETS = ("보행자(통합)", "사망")
M1, PROD, PAST, PONLY, RAND = "M1 단독", "곱 M1×π", "과거 4년 해당 유형 건수", "유형 확률만(참고)", "무작위(기댓값)"
PI_FILE = OUT / "m1_product_channel_pi.npz"


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
n = net.n
length, rank = net.L.LENGTH.values.astype(float), net.L.ROAD_RANK.values
net.geometry = None   # 중심점만 쓴다(메모리)
PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
is_ped = np.isin(acc.ty.values, PED)
is_fatal = acc.fatal.values == 1
Y_ALL = {yr: _counts(acc, net, [yr]) for yr in range(2020, 2026)}
log(f"사고 {len(acc):,}건, 링크 {n:,}개")


# ---------------- π_t: 단계별로 M2·M3를 다시 학습(정답 연도 이전 4년만)
def compute_pi(train_years):
    tr = acc.year.isin(train_years).values
    FA = accident_features_loo(acc, net, train_years)
    linkf = list(FA.columns)
    X = pd.concat([context_frame(acc), FA], axis=1)
    cols = list(X.columns)

    def clf():
        return HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                              l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                              n_iter_no_change=20, random_state=0)

    m2 = clf().fit(X[tr], acc.ty.values[tr])
    m3 = clf().fit(X[tr], acc.fatal.values[tr])
    log(f"  M2(반복 {m2.n_iter_})·M3 사망(반복 {m3.n_iter_}) 학습 완료: {train_years[0]}~{train_years[-1]}, 사고 {tr.sum():,}건")
    del X, FA
    Fi = link_history_features(acc, net, train_years)
    d, i = cKDTree(acc.loc[tr, ["x_crdnt", "y_crdnt"]].values).query(np.c_[net.cx, net.cy], k=1, distance_upper_bound=20000)
    sido_tr = acc.sido.values[tr]
    link_sido = np.where(np.isfinite(d), sido_tr[np.minimum(i, len(sido_tr) - 1)], -1)
    mode = int(pd.Series(link_sido[link_sido >= 0]).mode().iloc[0])
    wcols = ["hour", "dow", "month", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
    draws = acc.loc[tr, wcols].dropna().sample(K_CTX, random_state=SEED)
    XL = pd.DataFrame(np.zeros((n, len(cols)), dtype=np.float32), columns=cols)
    XL[linkf] = Fi[linkf].values
    XL["sido"] = np.where(link_sido >= 0, link_sido, mode).astype(np.float32)
    del Fi
    pped, pfat = np.zeros(n), np.zeros(n)
    for j, (_, row) in enumerate(draws.iterrows(), 1):
        for c in wcols:
            XL[c] = np.float32(row[c])
        pped += m2.predict_proba(XL[cols])[:, PED].sum(1)
        pfat += m3.predict_proba(XL[cols])[:, 1]
        if j % 4 == 0:
            log(f"    참조 컨텍스트 {j}/{K_CTX}")
    return pped / K_CTX, pfat / K_CTX


PI = dict(np.load(PI_FILE)) if PI_FILE.exists() else {}
for stage, cfg in STAGES.items():
    kp, kf = f"ped_{cfg['T']}", f"fatal_{cfg['T']}"
    if kp in PI and kf in PI:
        log(f"π 재사용: {stage}")
        continue
    log(f"π 계산: {stage}")
    PI[kp], PI[kf] = compute_pi(cfg["train"])
    np.savez_compressed(PI_FILE, **PI)
P = dict(np.load(OUT / "m1_history_horizon_pred.npz"))

# ---------------- 경로: m1_selection_score.py(22절)와 같은 그래프·seed → 같은 경로
valid = length >= 100
len_km = np.maximum(length / 1000, 0.1)
tie = np.random.default_rng(5).random(n) * 1e-6


def class_pct(v):
    out = np.zeros(n)
    out[valid] = pd.DataFrame({"r": rank[valid], "v": v[valid]}).groupby("r").v.rank(pct=True, method="first").values
    return out


def past_all(T, k):
    return sum(Y_ALL[yr] for yr in range(T - k, T))


f_node, t_node, spd = net.L.F_NODE.values, net.L.T_NODE.values, net.L.MAX_SPD.values
nodes = np.unique(np.r_[f_node, t_node])
fi, ti = np.searchsorted(nodes, f_node), np.searchsorted(nodes, t_node)
w0 = length / (np.where(spd > 0, spd, 30) * 1000 / 3600)


def build_graph(variant):
    w = np.where(np.isin(rank, [101, 102]), w0 * 60, w0) if variant == "일반도로" else w0
    E = pd.DataFrame({"u": np.r_[fi, ti], "v": np.r_[ti, fi], "w": np.r_[w, w], "li": np.r_[np.arange(n), np.arange(n)]})
    E = E.sort_values("w").drop_duplicates(["u", "v"])
    G = csr_matrix((E.w.values, (E.u.values, E.v.values)), shape=(len(nodes), len(nodes)))
    return G, pd.Series(E.li.values, index=E.u.values.astype(np.int64) * len(nodes) + E.v.values)


def path_links(edge_link, src, dst, pred_):
    seq, cur = [dst], dst
    while cur != src:
        cur = pred_[cur]
        if cur < 0:
            return None
        seq.append(cur)
    seq = seq[::-1]
    return [int(edge_link[int(a) * len(nodes) + int(b)]) for a, b in zip(seq[:-1], seq[1:])]


def sample_routes(variant, rng, active):
    G, edge_link = build_graph(variant)
    routes, tries = [], 0
    while len(routes) < NROUTE and tries < NROUTE * 3:
        tries += 1
        s = int(rng.choice(active))
        dist, pr = dijkstra(G, directed=False, indices=int(fi[s]), return_predecessors=True, limit=40 * 60)
        ok = np.where((dist > 8 * 60) & (dist < 40 * 60))[0]
        if len(ok) == 0:
            continue
        ls = path_links(edge_link, int(fi[s]), int(rng.choice(ok)), pr)
        if ls is None or len(ls) < 5:
            continue
        ls = list(dict.fromkeys(ls))
        if length[ls].sum() / 1000 < 4:
            continue
        routes.append(np.array(ls))
    return routes


active = np.where(past_all(2024, 4) > 0)[0]
rng_route = np.random.default_rng(11)
ROUTES = {}
for v in VARIANTS:
    ROUTES[v] = sample_routes(v, rng_route, active)
    log(f"경로 {v}: {len(ROUTES[v])}개, 평균 {np.mean([length[r].sum() for r in ROUTES[v]]) / 1000:.1f}km (22절: 27.6 / 32.7km)")

# ---------------- 평가
ROWS = []


def eval_stage(stage, cfg):
    T = cfg["T"]
    years = list(range(T - 4, T))
    m1 = P[cfg["m1"]]
    pct_m1 = class_pct(m1 / len_km)
    out = {}
    for target in TARGETS:
        mask = is_ped if target == "보행자(통합)" else is_fatal
        y = _counts(acc, net, [T], mask)
        past_t = _counts(acc, net, years, mask)
        pi = PI[f"{'ped' if target == '보행자(통합)' else 'fatal'}_{T}"]
        scores = {M1: pct_m1, PROD: class_pct(m1 * pi / len_km), PAST: class_pct(past_t / len_km + tie),
                  PONLY: class_pct(pi + tie)}
        for variant in VARIANTS:
            S = {m: {"hit": [], "acc": [], "km": []} for m in list(scores) + [RAND]}
            new = []
            for ls in ROUTES[variant]:
                el = ls[valid[ls]]
                if len(el) < K:
                    continue
                picks = {}
                for m, p in scores.items():
                    sel = el[np.argsort(-p[el])[:K]]
                    picks[m] = sel
                    S[m]["hit"].append((y[sel] > 0).sum())
                    S[m]["acc"].append(y[sel].sum())
                    S[m]["km"].append(length[sel].sum() / 1000)
                S[RAND]["hit"].append((y[el] > 0).mean() * K)
                S[RAND]["acc"].append(y[el].mean() * K)
                S[RAND]["km"].append(length[el].mean() / 1000 * K)
                new.append(len(set(picks[PROD]) - set(picks[M1])) / K)
            A = {m: {k2: np.asarray(v2, float) for k2, v2 in d.items()} for m, d in S.items()}
            out[(target, variant)] = A
            N = len(A[RAND]["hit"])
            print(f"\n---- [{stage}] {target} / {variant} / 상위 {K}개 (경로 {N}개, 그해 해당 사고 전국 {int(y.sum()):,}건) ----")
            print(f"  {'방식':22s}{'km당 해당 사고':>12s}{'해당 사고 난 링크 %':>16s}{'고른 링크의 사고 합':>16s}")
            for m, a in A.items():
                apk, hit = a["acc"].sum() / a["km"].sum(), a["hit"].sum() / (N * K) * 100
                print(f"  {m:22s}{apk:12.4f}{hit:16.2f}{a['acc'].sum():16.1f}")
                ROWS.append(dict(stage=stage, target=target, variant=variant, method=m, acc_per_km=apk, hit_pct=hit,
                                 acc_sum=a["acc"].sum(), n_routes=N))
            print(f"  곱이 고른 5개 중 M1 단독이 고르지 않은 링크: {np.mean(new) * 100:.1f}%")
            ROWS.append(dict(stage=stage, target=target, variant=variant, method="곱의 새 링크 비율(%)",
                             acc_per_km=np.nan, hit_pct=np.mean(new) * 100, acc_sum=np.nan, n_routes=N))
    return out


def diff_ci(A, m_a, m_b, seed):
    a, b = A[m_a], A[m_b]
    N = len(a["acc"])
    bi = np.random.default_rng(seed).integers(0, N, (NBOOT, N))
    d = a["acc"][bi].sum(1) / a["km"][bi].sum(1) - b["acc"][bi].sum(1) / b["km"][bi].sum(1)
    pt = a["acc"].sum() / a["km"].sum() - b["acc"].sum() / b["km"].sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


log("\n================ 선택 단계 (정답 2024) ================")
SEL = eval_stage("선택 2024", STAGES["선택 2024"])

log("\n================ 채택 규칙 적용 (실행 전 고정) ================")
decision = {}
for ti_, target in enumerate(TARGETS):
    a_ok, b_ok, detail = [], [], {}
    for vi, variant in enumerate(VARIANTS):
        A = SEL[(target, variant)]
        d1 = diff_ci(A, PROD, M1, seed=31000 + ti_ * 10 + vi)
        d2 = diff_ci(A, PROD, PAST, seed=32000 + ti_ * 10 + vi)
        a_ok.append(d1[1] > 0)
        b_ok.append(d2[2] > 0)
        detail[variant] = {"곱−M1 단독": [round(x, 4) for x in d1], "곱−과거 유형 건수": [round(x, 4) for x in d2]}
        log(f"  [{target} / {variant}] 곱 − M1 단독 {d1[0]:+.4f} [{d1[1]:+.4f}, {d1[2]:+.4f}] (a){'통과' if d1[1] > 0 else '불통과'}"
            f" | 곱 − 과거 유형 건수 {d2[0]:+.4f} [{d2[1]:+.4f}, {d2[2]:+.4f}] (b){'통과' if d2[2] > 0 else '불통과'}")
    cand = all(a_ok) and all(b_ok)
    decision[target] = {"selection": detail, "candidate": bool(cand)}
    log(f"  >>> {target}: {'채택 후보' if cand else '채택 후보 아님'} ((a) {a_ok}, (b) {b_ok})")

log("\n================ test (정답 2025) — 1회 ================")
TEST = eval_stage("test 2025", STAGES["test 2025"])
for ti_, target in enumerate(TARGETS):
    detail, pos = {}, []
    for vi, variant in enumerate(VARIANTS):
        A = TEST[(target, variant)]
        d1 = diff_ci(A, PROD, M1, seed=41000 + ti_ * 10 + vi)
        d2 = diff_ci(A, PROD, PAST, seed=42000 + ti_ * 10 + vi)
        pos.append(d1[0] > 0)
        detail[variant] = {"곱−M1 단독": [round(x, 4) for x in d1], "곱−과거 유형 건수": [round(x, 4) for x in d2]}
        log(f"  [test] [{target} / {variant}] 곱 − M1 단독 {d1[0]:+.4f} [{d1[1]:+.4f}, {d1[2]:+.4f}]"
            f" | 곱 − 과거 유형 건수 {d2[0]:+.4f} [{d2[1]:+.4f}, {d2[2]:+.4f}]")
    decision[target]["test"] = detail
    if decision[target]["candidate"]:
        decision[target]["verdict"] = "엔진 반영" if all(pos) else "선택 단계에서만 성립 — 보류"
    else:
        decision[target]["verdict"] = "채택하지 않음(선택 단계 규칙 불통과). test는 참고"
    log(f"  >>> {target}: {decision[target]['verdict']}")

pd.DataFrame(ROWS).to_csv(OUT / "m1_product_channel.csv", index=False, encoding="utf-8-sig")
meta = {"experiment": "m1_product_channel (곱 채널: 경로 안 유형별 주의 구간 선정)", "date": "2026-12-03",
        "fixed_before_run": {
            "routes": "22절과 같은 seed 11, 600개 × 2유형", "K": K, "normalization": "km당 → 도로유형 내 백분위",
            "candidates": [M1, PROD, PAST, PONLY], "metric": "고른 링크의 해당 유형 사고 합 ÷ 길이 합",
            "rule": "(a) 선택 단계 곱−M1 단독 CI 하한>0 (두 유형 모두) and (b) 곱−과거 유형 건수 CI 상한>0 (두 유형 모두) → 후보. "
                    "test에서 두 유형 모두 곱−M1 단독 점추정>0이면 엔진 반영",
            "pi": "M2·M3를 정답 연도 이전 4년으로 학습, 참조 컨텍스트 12개 평균"},
        "decision": decision, "nboot": NBOOT,
        "notes": ["생성 경로(실제 GPS 아님)", "사망은 건수가 적어 검정력이 낮다 — 불채택은 '효과 없음'이 아니다",
                  "곱 채널은 M1 선정을 대체하지 않고 유형별 주의 구간을 추가하는 용도다"]}
(OUT / "m1_product_channel.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"\n저장: {OUT / 'm1_product_channel.csv'}, {OUT / 'm1_product_channel.json'}")
