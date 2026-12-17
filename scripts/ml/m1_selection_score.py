"""주의 구간 선정 점수 확정 (전면 재검토 실험 ④, 계획서 7.4 미결 사항): 결합 가중 w를 선택 구간에서 고정하고 test 1회.

배경: 주의 구간 선정이 M1 단독(v10 7.4 현재 규칙)인지 결합 점수(16절, M1 50%+과거 4년 건수 50%)인지
  미확정이었다. 18절 진단으로 "정규화를 먼저 고정해야 한다"는 교훈을 얻었고, 중간보고 지적 3(여러 모델
  결합)은 결합 방향을 지지한다. 이 실험은 w를 데이터로 정하되, 규칙 전체를 실행 전에 고정한다.

실행 전 고정 사항:
  - 정규화: 모든 점수를 km당(÷길이)으로 바꾼 뒤 도로유형(ROAD_RANK) 내 백분위. (18.3절: 운전자에게는
    "짧은 구간에 사고가 몰린 곳"이 목적이므로 km당이 목적에 맞다)
  - 선정 점수: S(w) = w·pct(M1 km당) + (1−w)·pct(과거 4년 건수 km당), w ∈ {0, 0.25, 0.5, 0.75, 1}
    (w=0 = 사고다발식, w=0.5 = 16절 결합 점수, w=1 = M1 단독)
  - 평가 지표(주): km당 사고(고른 링크의 사고 합 ÷ 길이 합). 보조로 사고 난 링크 비율도 출력만 한다.
  - 채택 규칙: K=5(경로당 상위 5개) 기준,
      w* = argmax_w [두 경로 유형 평균의 사각 구간(직전 2년 0건) km당 사고]
      제약: 두 경로 유형 모두에서 (전체 구간 km당 사고(w) − w=0)의 95% CI 상한 > 0 (명확한 열세 금지)
      동률 처리: 1위와 2위의 사각 km당 사고 차이 CI가 두 경로 유형 모두 0을 포함하면 |w−0.5|가 작은 쪽
    근거: 결합의 목적은 우위 주장이 아니라 ① 전체에서 사고다발식과 비슷한 수준 유지 ② 사각 구간 보완
    (계획서 11.1 원칙 유지 — "낫다"고 주장하지 않는다).
  - 선택 단계 = 정답 2024(sel_D0), test = 정답 2025(test_D0) 1회. 경로·seed는 18절과 동일(재현 가능).
  - 참고 행: 주변 300m 4년 밀도(백분위), 무작위 기댓값. 채택 후보가 아니다.

입력: m1_history_horizon_pred.npz (m1_history_horizon.py 산출: sel_D0·test_D0·dens_2024·dens_2025)
실행: 약 5~10분. 로그 logs/m1_selection_score_log.txt,
  표 data/model_outputs/m1_selection_score.csv, 결정 manifest data/model_outputs/m1_selection_score.json
"""
import json
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from risk_core import OUT, Net, _counts, attach_link_index, load_accidents

t0 = time.time()
NROUTE, NBOOT, KS = 600, 500, (3, 5)
WS = (0.0, 0.25, 0.5, 0.75, 1.0)
K_RULE = 5
VARIANTS = ("일반도로", "고속포함")
DENS = "밀도300(4년) 참고"


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
net = Net(with_geometry=False)
acc = attach_link_index(acc[["year", "link_id"]], net)
n = net.n
length, rank = net.L.LENGTH.values.astype(float), net.L.ROAD_RANK.values
Y1 = {yr: _counts(acc, net, [yr]) for yr in range(2020, 2026)}
del acc
P = dict(np.load(OUT / "m1_history_horizon_pred.npz"))


def past(T, k):
    return sum(Y1[yr] for yr in range(T - k, T))


valid = length >= 100
len_km = np.maximum(length / 1000, 0.1)
tie = np.random.default_rng(5).random(n) * 1e-6


def class_pct(v):
    out = np.zeros(n)
    out[valid] = pd.DataFrame({"r": rank[valid], "v": v[valid]}).groupby("r").v.rank(pct=True, method="first").values
    return out


# ---------------- 경로: m1_history_horizon / m1_route_normalization 과 같은 그래프·seed → 같은 경로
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


active = np.where(past(2024, 4) > 0)[0]
rng_route = np.random.default_rng(11)
ROUTES = {}
for v in VARIANTS:
    ROUTES[v] = sample_routes(v, rng_route, active)
    log(f"경로 {v}: {len(ROUTES[v])}개, 평균 {np.mean([length[r].sum() for r in ROUTES[v]]) / 1000:.1f}km (18절과 동일해야 함)")

# ---------------- 평가
ROWS = []


def eval_stage(stage, T, pred_key):
    y, c2 = Y1[T], past(T, 2)
    pct_m1 = class_pct(P[pred_key] / len_km)
    pct_cnt = class_pct(past(T, 4) / len_km + tie)
    scores = {f"w={w:g}": w * pct_m1 + (1 - w) * pct_cnt for w in WS}
    scores[DENS] = class_pct(P[f"dens_{T}"] + tie)
    R = {}  # (variant, scope, K) -> {method: {"hit","acc","km"}}
    for variant in VARIANTS:
        for scope in ("전체", "사각(2년0건)"):
            for K in KS:
                S = {m: {"hit": [], "acc": [], "km": []} for m in list(scores) + ["무작위(기댓값)"]}
                for ls in ROUTES[variant]:
                    el = ls[valid[ls]]
                    if scope != "전체":
                        el = el[c2[el] == 0]
                    if len(el) < K:
                        continue
                    for m, p in scores.items():
                        sel = el[np.argsort(-p[el])[:K]]
                        S[m]["hit"].append((y[sel] > 0).sum())
                        S[m]["acc"].append(y[sel].sum())
                        S[m]["km"].append(length[sel].sum() / 1000)
                    r = S["무작위(기댓값)"]
                    r["hit"].append((y[el] > 0).mean() * K)
                    r["acc"].append(y[el].mean() * K)
                    r["km"].append(length[el].mean() / 1000 * K)
                A = {m: {k2: np.asarray(v, float) for k2, v in d.items()} for m, d in S.items()}
                R[(variant, scope, K)] = A
                N = len(A["무작위(기댓값)"]["hit"])
                print(f"\n---- [{stage}] {variant} / {scope} / 상위 {K}개 (경로 {N}개) ----")
                print(f"  {'방식':18s}{'km당 사고':>10s}{'사고 난 링크 비율':>14s}{'평균 길이(m)':>12s}")
                for m, a in A.items():
                    apk = a["acc"].sum() / a["km"].sum()
                    hit = a["hit"].sum() / (N * K) * 100
                    mlen = a["km"].sum() / (N * K) * 1000
                    print(f"  {m:18s}{apk:10.3f}{hit:14.1f}{mlen:12.0f}")
                    ROWS.append(dict(stage=stage, variant=variant, scope=scope, K=K, method=m,
                                     acc_per_km=apk, hit_pct=hit, mean_len_m=mlen))
    return R


def diff_ci(A, m_a, m_b, key, seed):
    """km당 사고 차이와 부트스트랩 CI (같은 재표본)."""
    a, b = A[key][m_a], A[key][m_b]
    N = len(a["acc"])
    bi = np.random.default_rng(seed).integers(0, N, (NBOOT, N))
    d = a["acc"][bi].sum(1) / a["km"][bi].sum(1) - b["acc"][bi].sum(1) / b["km"][bi].sum(1)
    pt = a["acc"].sum() / a["km"].sum() - b["acc"].sum() / b["km"].sum()
    lo, hi = np.percentile(d, [2.5, 97.5])
    return float(pt), float(lo), float(hi)


log("\n================ 선택 단계 (정답 2024, sel_D0) ================")
SEL = eval_stage("선택 2024", 2024, "sel_D0")

# ---------------- 채택 규칙 적용 (실행 전 고정, 모듈 docstring)
cand_names = [f"w={w:g}" for w in WS]
passing = []
log("\n================ 채택 규칙 적용 (K=5, km당 사고) ================")
for w, name in zip(WS, cand_names):
    oks = []
    for variant in VARIANTS:
        pt, lo, hi = diff_ci(SEL, name, "w=0", (variant, "전체", K_RULE), seed=202400 + int(w * 100))
        oks.append(hi > 0 or w == 0)
        log(f"  제약 확인 [{variant}] {name} − w=0 (전체): {pt:+.3f} [{lo:+.3f}, {hi:+.3f}] {'통과' if (hi > 0 or w == 0) else '탈락'}")
    if all(oks):
        passing.append((w, name))
blind = {name: np.mean([SEL[(v, "사각(2년0건)", K_RULE)][name]["acc"].sum() / SEL[(v, "사각(2년0건)", K_RULE)][name]["km"].sum()
                        for v in VARIANTS]) for _, name in passing}
order = sorted(passing, key=lambda x: -blind[x[1]])
w_star, name_star = order[0]
tie_note = ""
if len(order) > 1:
    w2, name2 = order[1]
    cis = [diff_ci(SEL, name_star, name2, (v, "사각(2년0건)", K_RULE), seed=202499 + i) for i, v in enumerate(VARIANTS)]
    if all(lo <= 0 <= hi for _, lo, hi in cis):
        both = sorted([order[0], order[1]], key=lambda x: abs(x[0] - 0.5))
        if both[0] != order[0]:
            tie_note = f"1·2위({name_star}, {name2}) 사각 차이 CI가 모두 0 포함 → |w−0.5| 작은 {both[0][1]} 채택"
            w_star, name_star = both[0]
        else:
            tie_note = f"1·2위 사각 차이 CI가 0 포함이나 1위({name_star})가 이미 0.5에 더 가까움 → 유지"
log(f"  사각 km당 사고(두 유형 평균): " + ", ".join(f"{nm} {blind[nm]:.3f}" for _, nm in order))
log(f"  >>> 채택: {name_star}" + (f" ({tie_note})" if tie_note else ""))

log("\n================ test (정답 2025, test_D0) — 1회 ================")
TEST = eval_stage("test 2025", 2025, "test_D0")
test_diffs = {}
for ref in ("w=0", "w=1"):
    if name_star == ref:
        continue
    for variant in VARIANTS:
        for scope in ("전체", "사각(2년0건)"):
            pt, lo, hi = diff_ci(TEST, name_star, ref, (variant, scope, K_RULE), seed=202500 + hash((ref, variant, scope)) % 1000)
            test_diffs[f"{variant}|{scope}|{name_star}−{ref}"] = [round(pt, 3), round(lo, 3), round(hi, 3)]
            log(f"  [test] {variant} / {scope}: {name_star} − {ref} km당 사고 {pt:+.3f} [{lo:+.3f}, {hi:+.3f}]")

pd.DataFrame(ROWS).to_csv(OUT / "m1_selection_score.csv", index=False, encoding="utf-8-sig")
meta = {"experiment": "m1_selection_score (전면 재검토 실험 ④: 주의 구간 선정 점수 확정)", "date": "2026-11-16",
        "fixed_before_run": {"normalization": "km당 → 도로유형 내 백분위", "score": "w·pct(M1/km) + (1−w)·pct(4년 건수/km)",
                             "metric": "km당 사고", "K_rule": K_RULE, "w_grid": list(WS),
                             "rule": "사각 km당 사고(두 유형 평균) 최대, 제약 = 전체에서 w=0 대비 CI 상한>0, 동률이면 |w−0.5| 최소"},
        "selected_w": w_star, "tie_note": tie_note,
        "selection_blind_acc_per_km": {k: round(v, 4) for k, v in blind.items()},
        "test_diffs_acc_per_km": test_diffs,
        "routes": {"n_per_variant": {v: len(ROUTES[v]) for v in VARIANTS}, "seed": 11, "nboot": NBOOT},
        "notes": ["생성 경로(실제 GPS 아님, 15.7절 한계)", "w*는 현행 M1(D0) 기준 — 엔진 재학습 시 같은 절차로 재고정",
                  "11.1 원칙 유지: 사고다발식보다 낫다고 주장하지 않음(결합 목적은 사각 보완)"]}
(OUT / "m1_selection_score.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"\n저장: {OUT / 'm1_selection_score.csv'}, {OUT / 'm1_selection_score.json'}")
