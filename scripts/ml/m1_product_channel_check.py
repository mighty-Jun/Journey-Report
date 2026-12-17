"""보행자 곱 채널(25절) 엔진 반영 전 확인 2건 — 사후 확인(25절 결과를 본 뒤 추가한 분석. 25절의 채택 판정을 바꾸지 않는다).

25절은 "경로당 상위 5개를 곱 M1×π로 고르면 M1 단독보다 보행자 사고를 더 포착한다"를 사전 등록 규칙으로 채택했다.
엔진에 넣기 전에 그 근거가 얇은 곳 두 군데를 확인한다(12/3 "부족한 데이터로 빈약한 수치" 점검).

A. 참조 컨텍스트 민감도
   π는 학습 기간 사고에서 뽑은 참조 컨텍스트 12개(seed 0)의 평균이었다. 12개·seed 1개가 결과를 좌우하는지 본다.
   - seed 1, seed 2로 12개씩 새로 뽑아 π를 다시 계산하고, 세 묶음 평균(36개)도 만든다.
   - 본다: 링크 순위의 seed 간 상관, 경로당 고른 5개의 일치율, 25절 지표(km당 보행자 사고)와 곱 − M1 단독 차이의 CI.
   - 읽는 기준(실행 전에 적음): 네 가지 π(seed 0·1·2·36개 평균) 모두에서 두 단계·두 경로 유형의 곱 − M1 단독 CI 하한 > 0이면
     "컨텍스트 표본에 좌우되지 않는다". 하나라도 0을 포함하면 엔진 반영을 보류하고 사용자에게 알린다.

B. 엔진이 실제로 화면에 보탤 링크
   엔진 반영 방식(사용자 결정 ①)은 M1이 고른 구간은 그대로 두고, 곱이 높지만 M1이 고르지 않은 구간을 1~2곳 보태는 것이다.
   25절은 "곱이 고른 5개" 전체를 쟀고, 그중 M1이 고르지 않은 약 40%만 따로 재지는 않았다. 여기서 그 부분만 잰다.
   - 경로마다 M1 단독 상위 5개를 뺀 나머지 링크(100m 이상, 고속국도·도시고속 제외)에서 2개를 보탠다:
       곱 보탬     곱의 도로유형 내 백분위가 FLOOR 이상인 링크 중 상위 2개(없으면 보태지 않음)
       M1 다음 순위 M1 단독 6·7위(곱 보탬과 같은 개수)
       과거 보행자  직전 4년 보행자 사고 건수(km당) 상위(같은 개수)
       무작위       나머지 링크 평균(같은 개수)
   - 지표: 보탠 링크의 km당 보행자 사고, 경로 부트스트랩 1,000회로 곱 보탬 − 비교 대상 차이의 CI. π는 25절과 같은 seed 0.
   - 읽는 기준(실행 전에 적음): 두 단계·두 경로 유형 모두에서 곱 보탬 − M1 다음 순위의 CI 하한 > 0이면
     "M1 목록에 한 곳을 더 보탤 때 M1의 다음 순위보다 곱이 고른 곳이 보행자 사고가 더 많다" = 보탬 방식의 근거.
     고속국도·도시고속을 뺀 이유: 보행자 사고가 연 159건·201건(2025)뿐이라 그 안의 분위는 근거가 얇다.

입력: m1_history_horizon_pred.npz, m1_product_channel_pi.npz(seed 0의 π). 새 π는 m1_product_channel_check_pi.npz에 저장.
실행: 약 25분, 메모리 5GB 안팎. 로그 logs/m1_product_channel_check_log.txt, 요약 data/model_outputs/m1_product_channel_check.json
"""
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingClassifier

from risk_core import (OUT, TYPES, Net, _counts, accident_features_loo, attach_link_index, context_frame,
                       link_history_features, load_accidents)

t0 = time.time()
NROUTE, K = 600, 5
NBOOT_A, NBOOT_B = 500, 1000
K_CTX, NEW_SEEDS = 12, (1, 2)
N_ADD, FLOORS = 2, (0.90, 0.0)      # 보태는 링크 수, 곱 백분위 하한(0.90 = 엔진에 넣을 값, 0.0 = 하한 없음 참고)
VARIANTS = ("일반도로", "고속포함")
STAGES = {"선택 2024": dict(T=2024, m1="sel_D0", train=[2020, 2021, 2022, 2023]),
          "test 2025": dict(T=2025, m1="test_D0", train=[2021, 2022, 2023, 2024])}
PI0_FILE, PI_FILE = OUT / "m1_product_channel_pi.npz", OUT / "m1_product_channel_check_pi.npz"


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


log(f"스크립트 sha256 {hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}  (실행 시각 {time.strftime('%Y-%m-%d %H:%M:%S')})")
acc, _ = load_accidents()
net = Net()
acc = attach_link_index(acc, net)
n = net.n
length, rank = net.L.LENGTH.values.astype(float), net.L.ROAD_RANK.values
net.geometry = None
PED = [TYPES.index("보행자_횡단중"), TYPES.index("보행자_기타")]
is_ped = np.isin(acc.ty.values, PED)
Y_ALL = {yr: _counts(acc, net, [yr]) for yr in range(2020, 2026)}
log(f"사고 {len(acc):,}건, 링크 {n:,}개")


# ---------------- A용 π: seed만 바꿔 다시 계산 (m1_product_channel.py compute_pi와 같은 절차, M2만)
def compute_pi_seeds(train_years, seeds):
    tr = acc.year.isin(train_years).values
    FA = accident_features_loo(acc, net, train_years)
    linkf = list(FA.columns)
    X = pd.concat([context_frame(acc), FA], axis=1)
    cols = list(X.columns)
    m2 = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.08, max_depth=8, min_samples_leaf=100,
                                        l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                                        n_iter_no_change=20, random_state=0).fit(X[tr], acc.ty.values[tr])
    log(f"  M2(반복 {m2.n_iter_}) 학습 완료: {train_years[0]}~{train_years[-1]}, 사고 {tr.sum():,}건")
    del X, FA
    Fi = link_history_features(acc, net, train_years)
    d, i = cKDTree(acc.loc[tr, ["x_crdnt", "y_crdnt"]].values).query(np.c_[net.cx, net.cy], k=1, distance_upper_bound=20000)
    sido_tr = acc.sido.values[tr]
    link_sido = np.where(np.isfinite(d), sido_tr[np.minimum(i, len(sido_tr) - 1)], -1)
    mode = int(pd.Series(link_sido[link_sido >= 0]).mode().iloc[0])
    wcols = ["hour", "dow", "month", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
    XL = pd.DataFrame(np.zeros((n, len(cols)), dtype=np.float32), columns=cols)
    XL[linkf] = Fi[linkf].values
    XL["sido"] = np.where(link_sido >= 0, link_sido, mode).astype(np.float32)
    del Fi
    out = {}
    for seed in seeds:
        draws = acc.loc[tr, wcols].dropna().sample(K_CTX, random_state=seed)
        pped = np.zeros(n)
        for _, row in draws.iterrows():
            for c in wcols:
                XL[c] = np.float32(row[c])
            pped += m2.predict_proba(XL[cols])[:, PED].sum(1)
        out[seed] = pped / K_CTX
        log(f"    seed {seed}: 참조 컨텍스트 {K_CTX}개 완료")
    return out


PI0 = dict(np.load(PI0_FILE))
PIN = dict(np.load(PI_FILE)) if PI_FILE.exists() else {}
for stage, cfg in STAGES.items():
    need = [s for s in NEW_SEEDS if f"ped_{cfg['T']}_s{s}" not in PIN]
    if not need:
        log(f"π 재사용: {stage}")
        continue
    log(f"π 계산: {stage} (seed {need})")
    for s, v in compute_pi_seeds(cfg["train"], need).items():
        PIN[f"ped_{cfg['T']}_s{s}"] = v
    np.savez_compressed(PI_FILE, **PIN)
P = dict(np.load(OUT / "m1_history_horizon_pred.npz"))

# ---------------- 경로: 22·25절과 같은 그래프·seed → 같은 경로
valid = length >= 100
len_km = np.maximum(length / 1000, 0.1)
tie = np.random.default_rng(5).random(n) * 1e-6
expressway = np.isin(rank, [101, 102])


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
    w = np.where(expressway, w0 * 60, w0) if variant == "일반도로" else w0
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
    log(f"경로 {v}: {len(ROUTES[v])}개, 평균 {np.mean([length[r].sum() for r in ROUTES[v]]) / 1000:.1f}km (25절: 27.6 / 32.7km)")


def ratio_ci(a_acc, a_km, b_acc, b_km, nboot, seed):
    """km당 사고(합 ÷ 합)의 차이 a − b와 경로 부트스트랩 CI."""
    N = len(a_acc)
    bi = np.random.default_rng(seed).integers(0, N, (nboot, N))
    d = a_acc[bi].sum(1) / a_km[bi].sum(1) - b_acc[bi].sum(1) / b_km[bi].sum(1)
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(a_acc.sum() / a_km.sum() - b_acc.sum() / b_km.sum()), float(lo), float(hi)


SUMMARY = {"A": {}, "B": {}}

# ================================================================ A. 참조 컨텍스트 민감도
log("\n================ A. 참조 컨텍스트 민감도 (π를 seed 0·1·2와 36개 평균으로) ================")
a_all_pass = True
for stage, cfg in STAGES.items():
    T = cfg["T"]
    m1 = P[cfg["m1"]]
    y = _counts(acc, net, [T], is_ped)
    pis = {"seed 0(25절)": PI0[f"ped_{T}"], "seed 1": PIN[f"ped_{T}_s1"], "seed 2": PIN[f"ped_{T}_s2"]}
    pis["36개 평균"] = (pis["seed 0(25절)"] + pis["seed 1"] + pis["seed 2"]) / 3
    pct_m1 = class_pct(m1 / len_km)
    pct_prod = {k: class_pct(m1 * v / len_km) for k, v in pis.items()}
    base = pct_prod["seed 0(25절)"]
    print(f"\n---- [{stage}] 링크 순위의 일치 (100m 이상 링크 {valid.sum():,}개)")
    for k in list(pis)[1:]:
        rho_pi = spearmanr(pis[k][valid], pis["seed 0(25절)"][valid]).statistic
        rho_pr = spearmanr(pct_prod[k][valid], base[valid]).statistic
        top = (base >= 0.9) & valid
        keep = ((pct_prod[k] >= 0.9) & top).sum() / top.sum()
        print(f"  {k:10s} 대 seed 0: π 순위상관 {rho_pi:.4f}, 곱 순위상관 {rho_pr:.4f}, 곱 상위 10% 링크 중 그대로 상위 10%인 비율 {keep * 100:.1f}%")
    for vi, variant in enumerate(VARIANTS):
        res = {k: {"acc": [], "km": []} for k in list(pis) + ["M1 단독"]}
        same = {k: [] for k in pis}
        for ls in ROUTES[variant]:
            el = ls[valid[ls]]
            if len(el) < K:
                continue
            sel_m1 = el[np.argsort(-pct_m1[el])[:K]]
            res["M1 단독"]["acc"].append(y[sel_m1].sum())
            res["M1 단독"]["km"].append(length[sel_m1].sum() / 1000)
            sel0 = set(el[np.argsort(-base[el])[:K]])
            for k, p in pct_prod.items():
                sel = el[np.argsort(-p[el])[:K]]
                res[k]["acc"].append(y[sel].sum())
                res[k]["km"].append(length[sel].sum() / 1000)
                same[k].append(len(sel0 & set(sel)) / K)
        R = {k: {kk: np.asarray(vv, float) for kk, vv in d.items()} for k, d in res.items()}
        print(f"\n---- [{stage}] {variant} / 경로당 상위 {K}개 (경로 {len(R['M1 단독']['acc'])}개) — km당 보행자 사고")
        print(f"  {'π':14s}{'곱':>8s}{'M1 단독':>9s}{'곱 − M1 단독 [95% CI]':>30s}{'seed 0과 같은 링크':>16s}{'고른 링크 사고 합':>14s}")
        for ki, k in enumerate(pis):
            pt, lo, hi = ratio_ci(R[k]["acc"], R[k]["km"], R["M1 단독"]["acc"], R["M1 단독"]["km"], NBOOT_A, 51000 + T + vi * 10 + ki)
            ok = lo > 0
            a_all_pass &= ok
            print(f"  {k:14s}{R[k]['acc'].sum() / R[k]['km'].sum():8.3f}{R['M1 단독']['acc'].sum() / R['M1 단독']['km'].sum():9.3f}"
                  f"{f'{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]':>30s}{np.mean(same[k]) * 100:15.1f}%{R[k]['acc'].sum():14.0f}{'' if ok else '   <= CI가 0 포함'}")
            SUMMARY["A"][f"{stage}/{variant}/{k}"] = dict(prod=R[k]["acc"].sum() / R[k]["km"].sum(), diff=pt, lo=lo, hi=hi,
                                                          same_as_seed0=float(np.mean(same[k])), acc_sum=float(R[k]["acc"].sum()))
log(f"\n  >>> A 판정: {'네 가지 π 모두 곱 − M1 단독 CI 하한 > 0 (컨텍스트 표본에 좌우되지 않음)' if a_all_pass else 'CI가 0을 포함하는 경우가 있음 → 엔진 반영 보류'}")
SUMMARY["A_pass"] = bool(a_all_pass)

# ================================================================ B. 엔진이 보탤 링크
log("\n================ B. M1 상위 5개에 보태는 링크 (고속국도·도시고속 제외, π = seed 0) ================")
PROD, NEXT, PASTP, RAND = "곱 보탬", "M1 다음 순위", "과거 보행자 건수", "무작위(기댓값)"
b_all_pass = True
for stage, cfg in STAGES.items():
    T = cfg["T"]
    m1 = P[cfg["m1"]]
    y_ped, y_all = _counts(acc, net, [T], is_ped), Y_ALL[T]
    past_ped = _counts(acc, net, list(range(T - 4, T)), is_ped)
    pct_m1 = class_pct(m1 / len_km)
    pct_prod = class_pct(m1 * PI0[f"ped_{T}"] / len_km)
    pct_past = class_pct(past_ped / len_km + tie)
    for vi, variant in enumerate(VARIANTS):
        for floor in FLOORS:
            S = {m: {"acc": [], "km": [], "all": []} for m in (PROD, NEXT, PASTP, RAND)}
            n_add, n_route = [], 0
            for ls in ROUTES[variant]:
                el = ls[valid[ls]]
                if len(el) < K:
                    continue
                n_route += 1
                top = el[np.argsort(-pct_m1[el])[:K]]
                rest = np.setdiff1d(el, top)
                rest = rest[~expressway[rest]]
                cand = rest[pct_prod[rest] >= floor]
                add = cand[np.argsort(-pct_prod[cand])[:N_ADD]]
                k_ = len(add)
                n_add.append(k_)
                picks = {PROD: add, NEXT: rest[np.argsort(-pct_m1[rest])[:k_]], PASTP: rest[np.argsort(-pct_past[rest])[:k_]]}
                for m, sel in picks.items():
                    S[m]["acc"].append(y_ped[sel].sum())
                    S[m]["km"].append(length[sel].sum() / 1000)
                    S[m]["all"].append(y_all[sel].sum())
                S[RAND]["acc"].append(y_ped[rest].mean() * k_ if len(rest) else 0.0)
                S[RAND]["km"].append(length[rest].mean() / 1000 * k_ if len(rest) else 0.0)
                S[RAND]["all"].append(y_all[rest].mean() * k_ if len(rest) else 0.0)
            A = {m: {kk: np.asarray(vv, float) for kk, vv in d.items()} for m, d in S.items()}
            n_add = np.asarray(n_add)
            tag = f"백분위 하한 {floor:g}" if floor > 0 else "하한 없음(참고)"
            print(f"\n---- [{stage}] {variant} / {tag} — 경로 {n_route}개 중 보탬 0곳 {int((n_add == 0).sum())} / 1곳 {int((n_add == 1).sum())} / 2곳 {int((n_add == 2).sum())}")
            print(f"  {'방식':16s}{'km당 보행자 사고':>12s}{'km당 전체 사고':>12s}{'보탠 링크 보행자 사고 합':>18s}{'곱 보탬 − 이 방식 [95% CI]':>32s}")
            for mi, m in enumerate((PROD, NEXT, PASTP, RAND)):
                a = A[m]
                line = f"  {m:16s}{a['acc'].sum() / a['km'].sum():12.3f}{a['all'].sum() / a['km'].sum():12.2f}{a['acc'].sum():18.1f}"
                if m != PROD:
                    pt, lo, hi = ratio_ci(A[PROD]["acc"], A[PROD]["km"], a["acc"], a["km"], NBOOT_B, 61000 + T + vi * 10 + mi)
                    line += f"{f'{pt:+.3f} [{lo:+.3f}, {hi:+.3f}]':>32s}"
                    if m == NEXT and floor > 0:
                        b_all_pass &= lo > 0
                    SUMMARY["B"][f"{stage}/{variant}/{tag}/곱 보탬−{m}"] = dict(diff=pt, lo=lo, hi=hi)
                print(line)
            SUMMARY["B"][f"{stage}/{variant}/{tag}/요약"] = dict(
                n_route=n_route, add0=int((n_add == 0).sum()), add1=int((n_add == 1).sum()), add2=int((n_add == 2).sum()),
                prod_ped_per_km=float(A[PROD]["acc"].sum() / A[PROD]["km"].sum()), prod_ped_sum=float(A[PROD]["acc"].sum()),
                next_ped_per_km=float(A[NEXT]["acc"].sum() / A[NEXT]["km"].sum()))
log(f"\n  >>> B 판정(하한 0.90): {'두 단계·두 경로 유형 모두 곱 보탬 − M1 다음 순위 CI 하한 > 0 (보탬 방식의 근거 있음)' if b_all_pass else 'CI가 0을 포함하는 경우가 있음 → 보탬 방식 재검토'}")
SUMMARY["B_pass"] = bool(b_all_pass)

meta = {"experiment": "m1_product_channel_check (보행자 곱 채널 엔진 반영 전 사후 확인)", "date": time.strftime("%Y-%m-%d"),
        "post_hoc": True, "k_ctx": K_CTX, "seeds": [0, *NEW_SEEDS], "n_add": N_ADD, "floors": list(FLOORS),
        "nboot": {"A": NBOOT_A, "B": NBOOT_B}, "summary": SUMMARY}
(OUT / "m1_product_channel_check.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"\n저장: {OUT / 'm1_product_channel_check.json'}")
