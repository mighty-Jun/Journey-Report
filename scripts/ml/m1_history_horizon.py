"""M1 이력 길이·정답 기간 비교 — 11/1 하이퍼파라미터 검토의 실험 1.

질문: 경로당 주의 구간 선택에서 M1이 과거 4년 건수(사고다발식)보다 낮았던 것(구간위험_검증결과 15·16절)이
      '직전 2년 이력만 쓰는 설계' 때문인가? 이력을 늘리거나 정답 기간을 1년으로 바꾸면 나아지는가?

설계 (특징은 모두 risk_core.link_history_features, GBM 설정은 현재 M1과 같고 반복 수만 10km 격자 블록 검증으로 정한다)
  D0 현재   이력 2년 → 다음 2년 사고
  D3        이력 2년 → 다음 1년 사고   (정답 기간의 효과만 분리)
  D1        이력 3년 → 다음 1년 사고
  D2(참고)  이력 4년 → 다음 1년 사고   (6년 자료로는 학습 전이 1개 + test뿐이라 선택 단계가 없다)

단계 (선택 → 고정 → test 1회, 계획서 8.1)
  선택(정답 2024)  정답이 2023 이하인 전이로 학습. D0 20~21→22~23 / D3 20~21→22, 21~22→23 / D1 20~22→23.
                   점수는 D0·D3 22~23 이력, D1 21~23 이력. 반복 수와 채택 설계를 여기서 고정한다.
  test(정답 2025)  정답이 2024 이하인 전이를 모두 써서 선택 단계의 반복 수로 다시 학습.
                   D0 +21~22→23~24 / D3 +22~23→24 / D1 +21~23→24 / D2 20~23→24(반복 수는 블록 검증).
                   점수는 D0·D3 23~24, D1 22~24, D2 21~24 이력.
  채택 규칙(실행 전 고정): 선택 단계에서 '경로당 상위 5개 링크 중 사고가 난 비율(전체 구간)'이 두 경로 유형 모두
    D0보다 높고 경로 부트스트랩 95% CI 하한이 0보다 크며, 링크 단위 '최근 2년 0건 링크 상위 20% 포착률'이
    D0보다 유의하게 낮지 않은(차이 CI 상한 ≥ 0) 설계 중 평균 차이가 가장 큰 것. 없으면 D0 유지.
    test 지표는 채택 판정을 출력한 뒤에 계산한다.

평가
  링크(전국)  전체 / 최근 2년 0건 / 최근 4년 0건 링크에서 위험 상위 20%(개수 기준, 총연장 기준)가 포착한 정답 연도 사고 비율, AUC.
              기준선: 과거 2·4년 건수(test는 5년도), 반경 300m 4년 밀도. CI는 10km 셀 부트스트랩, 차이는 같은 재표본.
  경로        m6_route_validation.py와 같은 방식의 최단 시간 경로 600개 × 2유형(출발 링크는 2020~23 사고 기록 기준, 두 단계 공통).
              경로당 상위 3·5·10개 링크(도로등급 내 km당 백분위, 100m 이상) 중 정답 연도에 사고가 난 비율.
              범위: 전체 구간 / 사각 구간(최근 2년 0건). 비교: 사고다발식(과거 4년 건수), 결합(설계 50% + 건수 50%), 무작위.
메모리: 특징 창은 그룹(2·3·4년)별로만 메모리에 두고, 학습 행렬은 float64로 한 번만 만든다(최대 약 5GB).
        그룹마다 예측을 저장하므로 중간에 멈추면 다시 실행할 때 끝난 그룹은 건너뛴다(--fresh: 처음부터, --quick: 축소 동작 확인).
실행: python -X utf8 scripts/ml/m1_history_horizon.py   (약 1시간)
산출: data/model_outputs/m1_history_horizon{.csv, _manifest.json, _pred.npz, _iter.json}
"""
import gc
import json
import sys
import time

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_poisson_deviance, roc_auc_score

from risk_core import OUT, Net, _counts, attach_link_index, link_history_features, load_accidents

QUICK = "--quick" in sys.argv
TAG = "_quick" if QUICK else ""
t0 = time.time()
CELL = 10_000.0
MAXIT = 30 if QUICK else 1000
NBOOT_LINK = 20 if QUICK else 100
NROUTE = 40 if QUICK else 600
NBOOT_ROUTE = 50 if QUICK else 500
KS = (3, 5, 10)
VARIANTS = ("일반도로", "고속포함")
DESIGNS = {"D0": "이력 2년→2년(현재)", "D3": "이력 2년→1년", "D1": "이력 3년→1년", "D2": "이력 4년→1년(참고)"}
GBM = dict(loss="poisson", learning_rate=0.06, max_depth=8, min_samples_leaf=200, l2_regularization=1.0,
           early_stopping=False, random_state=0)
REF = "사고다발식(과거 4년 건수)"
REF5 = "사고다발식(과거 5년 건수)"
DENS_NAME = "주변 300m 4년 밀도"
PRED_FILE, ITER_FILE = OUT / f"m1_history_horizon_pred{TAG}.npz", OUT / f"m1_history_horizon_iter{TAG}.json"
if "--fresh" in sys.argv:
    PRED_FILE.unlink(missing_ok=True)
    ITER_FILE.unlink(missing_ok=True)


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


acc, _ = load_accidents()
acc = acc[["year", "link_id", "x_crdnt", "y_crdnt", "type", "ty", "severe"]]
net = Net(with_geometry=False)
base = np.load(OUT / "link_base.npz")
assert (base["link_id"] == net.L.LINK_ID.values).all(), "link_base.npz와 링크 순서가 다르다"
net.cx, net.cy = base["cx"], base["cy"]
acc = attach_link_index(acc, net)
gc.collect()
n = net.n
length, rank = net.L.LENGTH.values.astype(float), net.L.ROAD_RANK.values
cell = pd.factorize(np.floor(net.cx / CELL).astype(np.int64) * 100000 + np.floor(net.cy / CELL).astype(np.int64))[0]
ncell = cell.max() + 1
is_val = np.isin(cell, np.random.default_rng(0).choice(ncell, size=int(ncell * 0.1), replace=False))  # m1_robustness.py와 같은 셀
Y1 = {yr: _counts(acc, net, [yr]) for yr in range(2020, 2026)}
log(f"사고 {len(acc):,}건, 링크 {n:,}개, 10km 셀 {ncell:,}개(블록 검증 링크 {is_val.sum():,})")


def past(T, k):
    """정답 연도 T 직전 k년의 링크별 사고 건수."""
    return sum(Y1[yr] for yr in range(T - k, T))


# ---------------- 학습·점수 (그룹마다 저장, 이미 있으면 건너뜀)
P = dict(np.load(PRED_FILE)) if PRED_FILE.exists() else {}
META = json.loads(ITER_FILE.read_text(encoding="utf-8")) if ITER_FILE.exists() else {"iter": {}, "dev": {}}
CACHE = {}


def save():
    np.savez(PRED_FILE, **P)
    ITER_FILE.write_text(json.dumps(META, ensure_ascii=False, indent=1), encoding="utf-8")


def feat(years):
    if years not in CACHE:
        CACHE[years] = link_history_features(acc, net, list(years))
        log(f"  특징 창 {years[0]}~{years[-1]} 생성")
    return CACHE[years]


def drop_cache():
    CACHE.clear()
    gc.collect()


def stack(windows):
    """특징 창들을 float64 학습 행렬 하나로 쌓는다(HGB가 내부에서 float64로 바꾸므로 미리 바꿔 복사를 한 번으로 줄인다)."""
    X = np.empty((n * len(windows), feat(windows[0]).shape[1]), dtype=np.float64)
    for i, w in enumerate(windows):
        X[i * n:(i + 1) * n] = feat(w).to_numpy()
    return X


def fit(name, windows, ys, n_iter=None):
    """windows[i] 특징 → ys[i] 정답 전이를 쌓아 학습한다. n_iter가 없으면 셀 블록 검증(상한 MAXIT)으로 정해 META에 남긴다.
    쌓은 전이마다 같은 셀을 검증으로 빼므로 같은 링크가 학습과 검증에 함께 들어가지 않는다."""
    X, y = stack(windows), np.concatenate(ys)
    if n_iter is None:
        val = np.tile(is_val, len(windows))
        m = HistGradientBoostingRegressor(max_iter=MAXIT, **GBM).fit(X[~val], y[~val])
        devs = [mean_poisson_deviance(y[val], np.clip(p, 1e-9, None)) for p in m.staged_predict(X[val])]
        n_iter = int(np.argmin(devs)) + 1
        META["iter"][name], META["dev"][name] = n_iter, float(devs[n_iter - 1])
        del m
        gc.collect()
        log(f"  {name}: 블록 검증 반복 수 {n_iter}{' (상한 도달)' if n_iter > MAXIT * 0.98 else ''}, 검증 deviance {devs[n_iter - 1]:.4f}")
    model = HistGradientBoostingRegressor(max_iter=n_iter, **GBM).fit(X, y)
    del X
    gc.collect()
    log(f"  {name}: 학습 완료 (행 {len(y):,}, 반복 {n_iter})")
    return model


def score(model, years):
    return model.predict(feat(years).to_numpy(np.float64))


if not {"sel_D0", "sel_D3", "test_D0", "test_D3"} <= P.keys():
    log("그룹 A: 2년 이력 창 (D0, D3)")
    y2 = {2022: Y1[2022] + Y1[2023], 2023: Y1[2023] + Y1[2024]}
    P["sel_D0"] = score(fit("D0", [(2020, 2021)], [y2[2022]]), (2022, 2023))
    P["sel_D3"] = score(fit("D3", [(2020, 2021), (2021, 2022)], [Y1[2022], Y1[2023]]), (2022, 2023))
    t_d0 = fit("test D0", [(2020, 2021), (2021, 2022)], [y2[2022], y2[2023]], META["iter"]["D0"])
    t_d3 = fit("test D3", [(2020, 2021), (2021, 2022), (2022, 2023)], [Y1[2022], Y1[2023], Y1[2024]], META["iter"]["D3"])
    drop_cache()
    P["test_D0"], P["test_D3"] = score(t_d0, (2023, 2024)), score(t_d3, (2023, 2024))
    del t_d0, t_d3
    drop_cache()
    save()
if not {"sel_D1", "test_D1"} <= P.keys():
    log("그룹 B: 3년 이력 창 (D1)")
    P["sel_D1"] = score(fit("D1", [(2020, 2021, 2022)], [Y1[2023]]), (2021, 2022, 2023))
    t_d1 = fit("test D1", [(2020, 2021, 2022), (2021, 2022, 2023)], [Y1[2023], Y1[2024]], META["iter"]["D1"])
    drop_cache()
    P["test_D1"] = score(t_d1, (2022, 2023, 2024))
    del t_d1
    drop_cache()
    save()
if not {"test_D2", "dens_2024", "dens_2025"} <= P.keys():
    log("그룹 C: 4년 이력 창 (D2 참고, 밀도 기준선)")
    P["dens_2024"] = feat((2020, 2021, 2022, 2023))["d300_all"].to_numpy(np.float64)
    t_d2 = fit("D2", [(2020, 2021, 2022, 2023)], [Y1[2024]])
    drop_cache()
    P["dens_2025"] = feat((2021, 2022, 2023, 2024))["d300_all"].to_numpy(np.float64)
    P["test_D2"] = score(t_d2, (2021, 2022, 2023, 2024))
    META["cols"] = list(CACHE[(2021, 2022, 2023, 2024)].columns)
    del t_d2
    drop_cache()
    save()
del acc
gc.collect()

# ---------------- 평가 공통
valid = length >= 100
len_km = np.maximum(length / 1000, 0.1)
tie = np.random.default_rng(5).random(n) * 1e-6
ROWS = []


def class_pct(v):
    """도로등급 안에서의 백분위(길이 100m 이상 링크만, 나머지는 0)."""
    out = np.zeros(n)
    out[valid] = pd.DataFrame({"r": rank[valid], "v": v[valid]}).groupby("r").v.rank(pct=True, method="first").values
    return out


def capture_parts(s, y, mask, by_len, per_km):
    """마스크 안에서 위험 상위 20%(링크 개수 또는 총연장)를 고를 때 셀별 (선택 사고 합, 전체 사고 합).
    총연장 기준은 km당 점수 순으로 고른다(밀도 기준선은 이미 면적당 값이라 그대로)."""
    idx = np.where(mask)[0]
    v = s[idx] + np.random.default_rng(1).random(len(idx)) * 1e-9
    if by_len:
        L = length[idx]
        o = np.argsort(-(v / np.maximum(L / 1000, 0.1) if per_km else v))
        top = idx[o[: np.searchsorted(np.cumsum(L[o]), L.sum() * 0.2) + 1]]
    else:
        top = idx[np.argsort(-v)[: int(np.ceil(len(idx) * 0.2))]]
    return np.bincount(cell[top], weights=y[top], minlength=ncell), np.bincount(cell[idx], weights=y[idx], minlength=ncell)


def eval_links(stage, T, scores, designs):
    """링크 단위 포착률·AUC. 반환: {(그룹, 설계): (설계 − D0 개수 기준 포착률 차이, CI 하한, CI 상한)}."""
    y = Y1[T]
    groups = {"전체": np.ones(n, bool), "최근 2년 0건": past(T, 2) == 0, "최근 4년 0건": past(T, 4) == 0}
    refs = [r for r in (REF, REF5) if r in scores]
    wb = np.random.default_rng(T).multinomial(ncell, np.full(ncell, 1 / ncell), size=NBOOT_LINK).astype(np.float64)
    out = {}
    for g, mask in groups.items():
        print(f"\n==== [{stage}] 링크 / {g}: 링크 {mask.sum():,}, {T}년 사고 {y[mask].sum():,.0f} — 위험 상위 20%가 포착한 사고 비율(%) [셀 부트스트랩 {NBOOT_LINK}회 95% CI] ====")
        print(f"  {'방식':26s}{'개수 기준':>9s}{'95% CI':>16s}{'총연장 기준':>10s}{'95% CI':>16s}{'AUC':>8s}")
        B = {}
        for mth, s in scores.items():
            for by_len in (False, True):
                sel, tot = capture_parts(s, y, mask, by_len, mth != DENS_NAME)
                B[(mth, by_len)] = (sel.sum() / tot.sum() * 100, (wb @ sel) / (wb @ tot) * 100)
            auc = roc_auc_score(y[mask] > 0, s[mask] + np.random.default_rng(2).random(mask.sum()) * 1e-9)
            (pc, bc), (pl, bl) = B[(mth, False)], B[(mth, True)]
            (lc, hc), (ll, hl) = np.percentile(bc, [2.5, 97.5]), np.percentile(bl, [2.5, 97.5])
            print(f"  {mth:26s}{pc:9.1f}{f'[{lc:.1f}, {hc:.1f}]':>16s}{pl:10.1f}{f'[{ll:.1f}, {hl:.1f}]':>16s}{auc:8.3f}")
            ROWS.append(dict(stage=stage, level="링크", scope=g, method=mth, metric="상위20% 포착률(개수)", value=pc, lo=lc, hi=hc))
            ROWS.append(dict(stage=stage, level="링크", scope=g, method=mth, metric="상위20% 포착률(총연장)", value=pl, lo=ll, hi=hl))
            ROWS.append(dict(stage=stage, level="링크", scope=g, method=mth, metric="AUC", value=auc))
        for d in designs:
            for ref in (["D0"] if d != "D0" else []) + refs:
                for by_len, lab in ((False, "개수"), (True, "총연장")):
                    pt = B[(d, by_len)][0] - B[(ref, by_len)][0]
                    lo, hi = np.percentile(B[(d, by_len)][1] - B[(ref, by_len)][1], [2.5, 97.5])
                    print(f"    {d} − {ref} ({lab}): {pt:+.1f}%p [{lo:+.1f}, {hi:+.1f}]")
                    ROWS.append(dict(stage=stage, level="링크", scope=g, method=f"{d} − {ref}", metric=f"상위20% 포착률({lab}) 차이", value=pt, lo=lo, hi=hi))
                    if ref == "D0" and not by_len:
                        out[(g, d)] = (pt, lo, hi)
    return out


# ---------------- 경로 (m6_route_validation.py와 같은 생성 방식)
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


def make_pct(T, preds):
    """방식별 도로등급 내 백분위: 설계(km당 점수), 사고다발식(과거 건수, 동점 무작위), 결합(설계 50% + 4년 건수 50%)."""
    pct = {d: class_pct(s / len_km) for d, s in preds.items()}
    pct[REF] = class_pct(past(T, 4) + tie)
    if T >= 2025:
        pct[REF5] = class_pct(past(T, 5) + tie)
    for d in preds:
        pct[f"결합({d})"] = 0.5 * pct[d] + 0.5 * pct[REF]
    return pct


def comparisons(designs, refs):
    c = [(d, "D0") for d in designs if d != "D0"]
    for ref in refs:
        c += [(d, ref) for d in designs] + [(f"결합({d})", ref) for d in designs]
    return c


def eval_routes(stage, T, pct, compare):
    """경로당 상위 K개 링크 중 정답 연도에 사고가 난 비율. 반환: {(유형, 범위, K, 방식, 기준): (차이, CI 하한, CI 상한)}."""
    hit, c2 = Y1[T] > 0, past(T, 2)
    res = {}
    for variant in VARIANTS:
        for scope in ("전체 구간", "사각 구간(최근 2년 0건)"):
            for K in KS:
                H = {m: [] for m in list(pct) + ["무작위(기댓값)"]}
                blind = {m: [] for m in pct}
                for ls in ROUTES[variant]:
                    el = ls[valid[ls]]
                    if scope != "전체 구간":
                        el = el[c2[el] == 0]
                    if len(el) < K:
                        continue
                    for m, p in pct.items():
                        sel = el[np.argsort(-p[el])[:K]]
                        H[m].append(hit[sel].sum())
                        blind[m].append((c2[sel] == 0).mean())
                    H["무작위(기댓값)"].append(hit[el].mean() * K)
                A = {m: np.asarray(v, float) for m, v in H.items()}
                N = len(A["무작위(기댓값)"])
                if N == 0:
                    continue
                bi = np.random.default_rng(T * 100 + K).integers(0, N, (NBOOT_ROUTE, N))
                print(f"\n---- [{stage}] 경로 / {variant} / {scope} / 경로당 상위 {K}개 (경로 {N}개): {T}년에 사고가 난 링크 비율(%) ----")
                for m, a in A.items():
                    lo, hi = np.percentile(a[bi].mean(1) / K * 100, [2.5, 97.5])
                    extra = f"   (고른 링크 중 최근 2년 0건 {np.mean(blind[m]) * 100:.1f}%)" if scope == "전체 구간" and m in blind else ""
                    print(f"  {m:28s}{a.mean() / K * 100:6.1f}  [{lo:.1f}, {hi:.1f}]{extra}")
                    ROWS.append(dict(stage=stage, level="경로", variant=variant, scope=scope, K=K, method=m, metric="사고 난 링크 비율",
                                     value=a.mean() / K * 100, lo=lo, hi=hi))
                for m, ref in compare:
                    d = A[m] - A[ref]
                    lo, hi = np.percentile(d[bi].mean(1) / K * 100, [2.5, 97.5])
                    print(f"    {m} − {ref}: {d.mean() / K * 100:+.1f}%p [{lo:+.1f}, {hi:+.1f}]")
                    ROWS.append(dict(stage=stage, level="경로", variant=variant, scope=scope, K=K, method=f"{m} − {ref}",
                                     metric="사고 난 링크 비율 차이", value=d.mean() / K * 100, lo=lo, hi=hi))
                    res[(variant, scope, K, m, ref)] = (d.mean() / K * 100, lo, hi)
    return res


active = np.where(past(2024, 4) > 0)[0]  # 2020~23 사고 기록이 있는 링크에서 출발(두 단계 공통, 정답 연도는 쓰지 않는다)
rng_route = np.random.default_rng(11)
ROUTES = {}
for v in VARIANTS:
    ROUTES[v] = sample_routes(v, rng_route, active)
    hw = np.mean([length[r][np.isin(rank[r], [101, 102])].sum() / length[r].sum() for r in ROUTES[v]])
    log(f"경로 {v}: {len(ROUTES[v])}개, 평균 {np.mean([length[r].sum() for r in ROUTES[v]]) / 1000:.1f}km, 고속·도시고속 비율 {hw * 100:.0f}%")

print("\n방식: D0~D2 = 설계별 M1 점수, 결합(Dx) = Dx 백분위 50% + 과거 4년 건수 백분위 50%")
for d, desc in DESIGNS.items():
    print(f"  {d}: {desc}, 블록 검증 반복 수 {META['iter'].get(d)}, 검증 deviance {META['dev'].get(d)}")

# ---------------- 선택 단계
log("==================== 선택 단계 (정답 2024) ====================")
SEL_D = ("D0", "D3", "D1")
sel_preds = {d: P[f"sel_{d}"] for d in SEL_D}
for d in SEL_D:
    print(f"  {d} 예측 합 {sel_preds[d].sum():,.0f} / 2024년 실제 {Y1[2024].sum():,.0f}" + ("  (D0는 2년 기대값)" if d == "D0" else ""))
link_sel = eval_links("선택 2024", 2024, {**sel_preds, "과거 2년 건수": past(2024, 2), REF: past(2024, 4), DENS_NAME: P["dens_2024"]}, SEL_D)
route_sel = eval_routes("선택 2024", 2024, make_pct(2024, sel_preds), comparisons(SEL_D, [REF]))

print("\n==== 채택 판정 (실행 전에 고정한 규칙) ====")
cands = []
for d in ("D3", "D1"):
    r = [route_sel[(v, "전체 구간", 5, d, "D0")] for v in VARIANTS]
    lk = link_sel[("최근 2년 0건", d)]
    ok = all(x[1] > 0 for x in r) and lk[2] >= 0
    print(f"  {d}: 경로 상위 5개 D0 대비 " + ", ".join(f"{v} {x[0]:+.1f}%p [{x[1]:+.1f}, {x[2]:+.1f}]" for v, x in zip(VARIANTS, r))
          + f" / 링크 최근 2년 0건 포착률 D0 대비 {lk[0]:+.1f}%p [{lk[1]:+.1f}, {lk[2]:+.1f}] → {'충족' if ok else '미충족'}")
    if ok:
        cands.append((float(np.mean([x[0] for x in r])), d))
CHOSEN = max(cands)[1] if cands else "D0"
print(f"  채택: {CHOSEN} ({DESIGNS[CHOSEN]})")

# ---------------- test 단계 (판정 출력 뒤 한 번)
log("==================== test 단계 (정답 2025) ====================")
TD = tuple(DESIGNS)
test_preds = {d: P[f"test_{d}"] for d in TD}
for d in TD:
    print(f"  {d} 예측 합 {test_preds[d].sum():,.0f} / 2025년 실제 {Y1[2025].sum():,.0f}" + ("  (D0는 2년 기대값)" if d == "D0" else ""))
eval_links("test 2025", 2025, {**test_preds, "과거 2년 건수": past(2025, 2), REF: past(2025, 4), REF5: past(2025, 5), DENS_NAME: P["dens_2025"]}, TD)
eval_routes("test 2025", 2025, make_pct(2025, test_preds), comparisons(TD, [REF, REF5]))

# ---------------- 요약·저장
R = pd.DataFrame(ROWS)
R.to_csv(OUT / f"m1_history_horizon{TAG}.csv", index=False, encoding="utf-8-sig")
for stage in ("선택 2024", "test 2025"):
    lk = R[(R.stage == stage) & (R.level == "링크") & (R.scope == "최근 2년 0건")]
    cols = [lk[lk.metric == "상위20% 포착률(개수)"].set_index("method").value.rename("링크 2년0건 포착(개수)"),
            lk[lk.metric == "상위20% 포착률(총연장)"].set_index("method").value.rename("링크 2년0건 포착(총연장)"),
            lk[lk.metric == "AUC"].set_index("method").value.rename("링크 2년0건 AUC")]
    rt = R[(R.stage == stage) & (R.level == "경로") & (R.K == 5) & (R.metric == "사고 난 링크 비율")]
    for sc in ("전체 구간", "사각 구간(최근 2년 0건)"):
        for v in VARIANTS:
            cols.append(rt[(rt.scope == sc) & (rt.variant == v)].set_index("method").value.rename(f"경로 상위5 {sc[:2]} {v}"))
    print(f"\n==== 요약 [{stage}] ====")
    print(pd.concat(cols, axis=1).round(3).to_string())

manifest = {"실행": time.strftime("%Y-%m-%d %H:%M"), "quick": QUICK, "GBM": GBM, "반복수_상한": MAXIT, "블록검증": "10km 격자 셀 10%, seed 0",
            "설계": DESIGNS, "반복수": META["iter"], "블록검증_deviance": META["dev"], "특징": META.get("cols"),
            "채택규칙": "선택 단계(정답 2024) 경로당 상위 5개 사고 비율(전체 구간)이 두 유형 모두 D0 대비 CI 하한>0, "
                       "링크 최근 2년 0건 상위 20% 포착률 D0 대비 차이 CI 상한≥0, 그중 평균 차이 최대. 없으면 D0",
            "채택": CHOSEN, "경로": {"유형당 개수": NROUTE, "seed": 11, "출발": "2020~23 사고 기록 링크", "소요시간": "8~40분"},
            "부트스트랩": {"링크_셀": NBOOT_LINK, "경로": NBOOT_ROUTE}}
(OUT / f"m1_history_horizon_manifest{TAG}.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
log("완료")
