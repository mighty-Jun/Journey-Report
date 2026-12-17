"""맵매칭 대량 시뮬레이션: 경로 수백 개 × 잡음 6조건으로 HMM 맵매칭(엔진 v1)과 최근접 매칭을 잰다 (12/3).

왜: 지금까지 맵매칭 수치의 근거는 시뮬레이션 경로 2개(데모, HMM 94.9~98.1%)와 시험용 GPX 12개였다. 실제 주행 GPS는
없다(12/3 결정). "경로 2개·12개"라는 표본 크기라도 메우기 위해, 전국에서 뽑은 경로 수백 개에 여러 잡음 조건을 걸어
분포로 보고한다. 시뮬레이션이라는 한계는 그대로다(건물 반사·터널 직후 튐 같은 실제 오차 모양은 없다).

  python -m tests.tools.mapmatch_scale --data-dir <ENGINE_DATA_DIR> [--n 300] [--json data/model_outputs/mapmatch_scale.json]

- 경로: 사고 이력이 있는 링크에서 출발지를 뽑고, 최단 시간 8~40분 거리의 도착지까지의 최단 시간 경로(22·25절과 같은
  방식, seed는 따로). 일반도로 우선 n개 + 고속 포함 n개.
- 궤적: 경로 위 15m 간격(≈1초) 점에 잡음을 더한다.
    독립 8m      점마다 독립인 정규 잡음 σ=8m (시험용 GPX 세트의 기준 조건)
    독립 15m     σ=15m
    독립 25m     σ=25m (GPX 08번 '큰 잡음'과 같은 조건)
    상관 8m      σ=8m, 연속한 점 사이 상관 0.95(오차가 한쪽으로 천천히 쏠리는 실제 GPS에 가까운 모양)
    상관 15m     σ=15m, 상관 0.95
    5초 간격 8m  독립 8m를 5점에 1점만 남김(듬성한 수신)
- 지표(경로마다): 길이 재현율(정답 링크 길이 중 맞춘 비율), 길이 정밀도(맞춘 링크 길이 중 정답 비율),
  잘못 매칭 km, 거리 비(매칭한 링크 길이 합 ÷ 정답 길이).
- 비교: 최근접 매칭(솎아낸 점마다 가장 가까운 링크) — 중간보고에서 기준선으로 쓴 방식.
- 요약: 조건 × 방식별 평균과 경로 부트스트랩 95% CI(1,000회), 중앙값, 5~95 백분위, 재현율 0.95 이상인 경로 비율.
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString
from shapely.strtree import STRtree

CONDITIONS = [("독립 8m", dict(sigma=8.0, rho=0.0, every=1)), ("독립 15m", dict(sigma=15.0, rho=0.0, every=1)),
              ("독립 25m", dict(sigma=25.0, rho=0.0, every=1)), ("상관 8m", dict(sigma=8.0, rho=0.95, every=1)),
              ("상관 15m", dict(sigma=15.0, rho=0.95, every=1)),
              ("5초 간격 8m", dict(sigma=8.0, rho=0.0, every=5))]
VARIANTS = ("일반도로", "고속포함")
STEP_M, THIN_M, NBOOT = 15.0, 30.0, 1000


def sample_routes(engine, data_dir: Path, variant: str, n_routes: int, rng) -> list[list[int]]:
    spd = np.load(Path(data_dir) / "data/model_outputs/link_base.npz")["spd"]
    f_node, t_node, length, rank = engine.f_node, engine.t_node, engine.length, engine.rank
    n = len(length)
    nodes = np.unique(np.r_[f_node, t_node])
    fi, ti = np.searchsorted(nodes, f_node), np.searchsorted(nodes, t_node)
    w = length / (np.where(spd > 0, spd, 30) * 1000 / 3600)
    if variant == "일반도로":
        w = np.where(np.isin(rank, [101, 102]), w * 60, w)
    E = pd.DataFrame({"u": np.r_[fi, ti], "v": np.r_[ti, fi], "w": np.r_[w, w], "li": np.r_[np.arange(n), np.arange(n)]})
    E = E.sort_values("w").drop_duplicates(["u", "v"])
    G = csr_matrix((E.w.values, (E.u.values, E.v.values)), shape=(len(nodes), len(nodes)))
    edge_link = pd.Series(E.li.values, index=E.u.values.astype(np.int64) * len(nodes) + E.v.values)
    active = np.where(engine.past4_all > 0)[0]
    routes, tries = [], 0
    while len(routes) < n_routes and tries < n_routes * 4:
        tries += 1
        s = int(fi[int(rng.choice(active))])
        dist, pred = dijkstra(G, directed=False, indices=s, return_predecessors=True, limit=40 * 60)
        ok = np.where((dist > 8 * 60) & (dist < 40 * 60))[0]
        if len(ok) == 0:
            continue
        seq, cur = [int(rng.choice(ok))], None
        cur = seq[0]
        while cur != s:
            cur = int(pred[cur])
            if cur < 0:
                break
            seq.append(cur)
        if cur != s:
            continue
        seq = seq[::-1]
        rows = list(dict.fromkeys(int(edge_link[a * len(nodes) + b]) for a, b in zip(seq[:-1], seq[1:])))
        if len(rows) < 5 or length[rows].sum() < 4000:
            continue
        routes.append(rows)
    return routes


def route_xy(engine, rows) -> np.ndarray:
    """경로 위 STEP_M 간격 점(링크 형상 좌표계, 잡음 없음)."""
    pts, prev_end = [], None
    for li in rows:
        g = engine.geoms[li]
        c = np.asarray(g.coords)
        if prev_end is not None and np.hypot(*(c[0] - prev_end)) > np.hypot(*(c[-1] - prev_end)):
            g = LineString(c[::-1])
        for s in np.arange(min(STEP_M / 2, g.length / 2), g.length, STEP_M):
            p = g.interpolate(s)
            pts.append((p.x, p.y))
        prev_end = np.asarray(g.coords)[-1]
    return np.array(pts)


def add_noise(xy, sigma, rho, rng) -> np.ndarray:
    e = rng.normal(0, sigma, xy.shape)
    if rho > 0:   # AR(1): 분산은 sigma² 그대로, 연속한 점 사이 상관 rho
        for i in range(1, len(e)):
            e[i] = rho * e[i - 1] + np.sqrt(1 - rho * rho) * e[i]
    return xy + e


def thin(xy, dist_m) -> np.ndarray:
    keep, last = [0], xy[0]
    for i in range(1, len(xy)):
        if np.hypot(*(xy[i] - last)) >= dist_m:
            keep.append(i)
            last = xy[i]
    return xy[keep]


def score(engine, truth_rows, got_rows) -> dict:
    L = engine.length
    ts, gs = set(truth_rows), set(got_rows)
    t_len, g_len = float(L[list(ts)].sum()), float(L[list(gs)].sum()) if gs else 0.0
    hit = float(L[list(ts & gs)].sum()) if ts & gs else 0.0
    return dict(recall=hit / t_len, precision=hit / g_len if g_len else 0.0, wrong_km=(g_len - hit) / 1000,
                km_ratio=g_len / t_len, truth_km=t_len / 1000)


def summarize(vals, rng) -> dict:
    v = np.asarray(vals, float)
    bi = rng.integers(0, len(v), (NBOOT, len(v)))
    lo, hi = np.percentile(v[bi].mean(1), [2.5, 97.5])
    p5, p50, p95 = np.percentile(v, [5, 50, 95])
    return dict(mean=float(v.mean()), lo=float(lo), hi=float(hi), p5=float(p5), p50=float(p50), p95=float(p95))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=300, help="경로 유형별 경로 수")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from engine.v1.engine import EngineV1
    t0 = time.time()
    data_dir = Path(a.data_dir)
    engine = EngineV1(data_dir)
    rid = pd.Series(np.arange(len(engine.link_id)), index=engine.link_id)
    all_tree = STRtree(engine.geoms)
    print(f"엔진 {engine.version} 로드, 전체 링크 공간 색인 완료 {time.time() - t0:.0f}s", flush=True)

    rng = np.random.default_rng(a.seed)
    rows_out = []
    for variant in VARIANTS:
        routes = sample_routes(engine, data_dir, variant, a.n, rng)
        km = [engine.length[r].sum() / 1000 for r in routes]
        print(f"\n[{variant}] 경로 {len(routes)}개, 평균 {np.mean(km):.1f}km (최소 {np.min(km):.1f} ~ 최대 {np.max(km):.1f}), "
              f"고속국도·도시고속 비중 {sum(engine.length[r][np.isin(engine.rank[r], [101, 102])].sum() for r in routes) / 1000 / sum(km) * 100:.0f}%",
              flush=True)
        for ri, truth in enumerate(routes):
            clean = route_xy(engine, truth)
            for cname, c in CONDITIONS:
                xy = add_noise(clean, c["sigma"], c["rho"], rng)[::c["every"]]
                lon, lat = engine.to4326.transform(xy[:, 0], xy[:, 1])
                step_ms = 1000 * c["every"]
                pts = [{"t": 1_800_000_000_000 + i * step_ms, "lat": float(la), "lon": float(lo), "acc": c["sigma"]}
                       for i, (la, lo) in enumerate(zip(lat, lon))]
                try:
                    got = rid.reindex(engine.match(pts)).values.astype(int).tolist()
                    err = None
                except Exception as e:   # noqa: BLE001 — 실패도 결과로 센다
                    got, err = [], type(e).__name__
                rows_out.append(dict(variant=variant, route=ri, cond=cname, method="HMM(엔진 v1)", error=err, **score(engine, truth, got)))
                tx = thin(xy, THIN_M)
                near = np.unique(all_tree.nearest(shapely.points(tx))).tolist()
                rows_out.append(dict(variant=variant, route=ri, cond=cname, method="최근접", error=None, **score(engine, truth, near)))
            if (ri + 1) % 50 == 0:
                print(f"  {ri + 1}/{len(routes)} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows_out)
    srng = np.random.default_rng(1)
    summary = []
    print("\n| 경로 유형 | 잡음 조건 | 방식 | 경로 | 길이 재현율 평균 [95% CI] | 중앙값 (5~95%) | 재현율≥0.95 경로 | 길이 정밀도 평균 [95% CI] | 거리 비 중앙값 (5~95%) | 실패 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for variant in list(VARIANTS) + ["전체"]:
        for cname, _ in CONDITIONS:
            for method in ("HMM(엔진 v1)", "최근접"):
                d = df[(df.cond == cname) & (df.method == method)]
                if variant != "전체":
                    d = d[d.variant == variant]
                r, p, k = summarize(d.recall, srng), summarize(d.precision, srng), summarize(d.km_ratio, srng)
                ok95 = float((d.recall >= 0.95).mean())
                summary.append(dict(variant=variant, cond=cname, method=method, n=len(d), recall=r, precision=p, km_ratio=k,
                                    share_recall_ge_095=ok95, wrong_km_mean=float(d.wrong_km.mean()), failures=int(d.error.notna().sum())))
                print(f"| {variant} | {cname} | {method} | {len(d)} | {r['mean']:.3f} [{r['lo']:.3f}, {r['hi']:.3f}] | "
                      f"{r['p50']:.3f} ({r['p5']:.3f}~{r['p95']:.3f}) | {ok95 * 100:.0f}% | {p['mean']:.3f} [{p['lo']:.3f}, {p['hi']:.3f}] | "
                      f"{k['p50']:.2f} ({k['p5']:.2f}~{k['p95']:.2f}) | {int(d.error.notna().sum())} |")
    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "engine": engine.version, "n_per_variant": a.n, "seed": a.seed,
                                   "step_m": STEP_M, "conditions": [dict(name=n_, **c) for n_, c in CONDITIONS], "nboot": NBOOT,
                                   "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
        df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        print(f"\n저장: {out}, {out.with_suffix('.csv')}")
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
