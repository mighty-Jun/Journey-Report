"""맵매칭: 한쪽으로 쏠린 오차에서 재현율이 떨어지는 원인 나누기 + 리포트에 미치는 영향 (12/3, 검증결과 28절 후속).

28절에서 오차가 한쪽으로 쏠리면(연속 점 상관 0.95) 길이 재현율이 0.984 → 0.907(8m)·0.768(15m)로 떨어졌다.
정답은 방향을 가진 링크열이고 엔진은 방향을 구분하지 않으므로, "틀렸다"에는 두 가지가 섞여 있다:
같은 도로의 반대 방향 링크에 붙은 것(리포트에는 같은 도로)과 다른 도로에 붙은 것. 이 도구는 그 둘을 나눈다.

  python -m tests.tools.mapmatch_skew_cause --data-dir <ENGINE_DATA_DIR> [--n 200] [--n-report 100] [--json ...]

1부. 원인 나누기 (경로 유형별 n개, 조건: 독립 8m / 상관 8m / 상관 15m. 28절과 같은 경로 생성·잡음 방식, 표본은 따로)
  놓친 정답 링크(정답인데 매칭에 없음)를 길이 기준으로 나눈다:
    A 상·하행 쌍     그 링크의 상·하행 쌍(11/1 점검의 정의: 중심점 25m 이내, 진행 방향 차이 150° 이상, 길이 비 0.7~1.43,
                    서로 최근접. 전국 링크의 68.1%)이 매칭에 있다 = 같은 도로의 반대 방향 링크에 붙었다
    B 나란한 링크    A는 아니지만, 매칭에만 있는 링크가 30m 안에서 나란히(방향 차 30° 이내, 방향 무시) 달린다.
                    B1 = 도로 등급이 같다(쌍 정의에 못 든 반대 차로·같은 도로의 나란한 링크), B2 = 등급이 다르다(측도·이면도로)
    C 그 밖          대신 붙은 나란한 링크가 없다(건너뜀)
  그리고 "도로 단위 재현율" = (맞춘 길이 + A + B1) ÷ 정답 길이를 낸다.
  잘못 붙은 링크(매칭에만 있음)도 같은 식으로 나눈다: 정답의 상·하행 쌍 / 정답과 나란한 링크 / 그 밖(옆길 등).

2부. 리포트 영향 (경로 유형별 n-report개): 정답 링크열로 만든 리포트와 매칭 결과로 만든 리포트의 주의 구간을 비교한다.
    재현 = 정답 리포트의 구간 중, 매칭 리포트에 중심이 200m 안인 구간이 있는 비율
    없던 구간 = 매칭 리포트의 구간 중, 정답 리포트의 어느 구간과도 200m 넘게 떨어진 비율
  시각·날씨는 주지 않는다(기본 시나리오) — 선정은 조건과 무관하다.

한계: 시뮬레이션. B의 기준(30m, 30°, 표본점의 절반 이상)은 이 도구에서 정한 값이다. 링크 방향은 양 끝점을 이은 방향으로 본다.
"""
from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import pandas as pd
import shapely
from shapely.strtree import STRtree

from tests.tools.mapmatch_scale import NBOOT, add_noise, route_xy, sample_routes

CONDITIONS = [("독립 8m", dict(sigma=8.0, rho=0.0)), ("상관 8m", dict(sigma=8.0, rho=0.95)), ("상관 15m", dict(sigma=15.0, rho=0.95))]
VARIANTS = ("일반도로", "고속포함")
NEAR_M, ANGLE_DEG, SAMPLE_M, SECTION_M, PAIR_M = 30.0, 30.0, 15.0, 200.0, 25.0


def bearing(g) -> float:
    c = shapely.get_coordinates(g)
    return math.degrees(math.atan2(c[-1][1] - c[0][1], c[-1][0] - c[0][0])) % 180.0


def parallel(a: float, b: float) -> bool:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d) <= ANGLE_DEG


def direction_pairs(engine) -> np.ndarray:
    """상·하행 쌍의 상대 링크 행 번호(없으면 -1). 11/1 점검과 같은 정의: 중심점 25m 이내, 진행 방향 차이 150° 이상,
    길이 비 0.7~1.43, 서로 최근접. (이 도로망에서 상·하행 링크는 끝 노드를 공유하지 않는다 — 노드를 하나라도 공유하는 쌍은 0.2%.)"""
    from scipy.spatial import cKDTree
    geoms = engine.geoms
    xy = np.c_[engine.cx, engine.cy]
    n = len(xy)
    coords, index = shapely.get_coordinates(geoms, return_index=True)   # 형상이 빈 링크는 index에 없다 → 방향 NaN
    first = np.r_[0, np.flatnonzero(np.diff(index)) + 1]
    last = np.r_[first[1:] - 1, len(index) - 1]
    ang = np.full(n, np.nan)
    ang[index[first]] = np.degrees(np.arctan2(coords[last, 1] - coords[first, 1], coords[last, 0] - coords[first, 0]))
    d, idx = cKDTree(xy).query(xy, k=6, distance_upper_bound=PAIR_M)
    pair = np.full(n, -1, dtype=np.int64)
    L = engine.length
    for k in range(1, 6):   # 0번째는 자기 자신
        j = idx[:, k]
        ok = np.isfinite(d[:, k]) & (pair < 0)
        jj = np.where(ok, j, 0)
        diff = np.abs((ang - ang[jj] + 180.0) % 360.0 - 180.0)
        ratio = L / np.maximum(L[jj], 1e-9)
        ok &= (diff >= 150.0) & (ratio >= 0.7) & (ratio <= 1.43)
        pair[ok] = j[ok]
    has = pair >= 0
    mutual = has & (pair[np.where(has, pair, 0)] == np.arange(n))
    return np.where(mutual, pair, -1)


def split_by_cause(engine, rev_row, base_rows, other_rows, other_set):
    """base_rows 각각을 A(상·하행 쌍이 other_set에 있음) / B1·B2(other_rows 중 나란한 링크가 30m 안) / C로. 길이(m) 합을 돌려준다."""
    out = dict(A=0.0, B1=0.0, B2=0.0, C=0.0)
    if not base_rows:
        return out
    tree = STRtree(engine.geoms[other_rows]) if other_rows else None
    for r in base_rows:
        L = float(engine.length[r])
        if rev_row[r] >= 0 and int(rev_row[r]) in other_set:
            out["A"] += L
            continue
        if tree is None:
            out["C"] += L
            continue
        g = engine.geoms[r]
        pts = shapely.line_interpolate_point(g, np.arange(min(SAMPLE_M / 2, g.length / 2), g.length, SAMPLE_M))
        br = bearing(g)
        same, diff = 0, 0
        for p in np.atleast_1d(pts):
            hit = [other_rows[i] for i in tree.query(p, predicate="dwithin", distance=NEAR_M)]
            hit = [h for h in hit if parallel(br, bearing(engine.geoms[h]))]
            if any(engine.rank[h] == engine.rank[r] for h in hit):
                same += 1
            elif hit:
                diff += 1
        n = len(np.atleast_1d(pts))
        if (same + diff) * 2 >= n:
            out["B1" if same >= diff else "B2"] += L
        else:
            out["C"] += L
    return out


def ci(v, rng):
    v = np.asarray(v, float)
    bi = rng.integers(0, len(v), (NBOOT, len(v)))
    lo, hi = np.percentile(v[bi].mean(1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def centers(rep):
    return [(s["center"][1], s["center"][0]) for s in rep["sections"]]


def dist_m(a, b):
    c = math.cos(math.radians((a[0] + b[0]) / 2))
    return math.hypot((a[0] - b[0]) * 110540, (a[1] - b[1]) * 111320 * c)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--n-report", type=int, default=100)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from engine.v1.engine import EngineV1
    t0 = time.time()
    data_dir = Path(a.data_dir)
    engine = EngineV1(data_dir)
    rid = pd.Series(np.arange(len(engine.link_id)), index=engine.link_id)

    rev_row = direction_pairs(engine)
    print(f"엔진 {engine.version} 로드 {time.time() - t0:.0f}s. 상·하행 쌍이 있는 링크 {(rev_row >= 0).mean() * 100:.1f}% (11/1 점검: 68.1%)", flush=True)

    rng = np.random.default_rng(a.seed)
    rows1, rows2 = [], []
    for variant in VARIANTS:
        routes = sample_routes(engine, data_dir, variant, a.n, rng)
        print(f"\n[{variant}] 경로 {len(routes)}개, 평균 {np.mean([engine.length[r].sum() for r in routes]) / 1000:.1f}km, "
              f"정답 링크 중 상·하행 쌍이 있는 길이 비율 {sum(engine.length[r][rev_row[r] >= 0].sum() for r in routes) / sum(engine.length[r].sum() for r in routes) * 100:.0f}%",
              flush=True)
        for ri, truth in enumerate(routes):
            clean = route_xy(engine, truth)
            ts = set(truth)
            t_len = float(engine.length[truth].sum())
            rep_truth = engine.report([int(x) for x in engine.link_id[truth]]) if ri < a.n_report else None
            for cname, c in CONDITIONS:
                xy = add_noise(clean, c["sigma"], c["rho"], rng)
                lon, lat = engine.to4326.transform(xy[:, 0], xy[:, 1])
                pts = [{"t": 1_800_000_000_000 + i * 1000, "lat": float(la), "lon": float(lo), "acc": c["sigma"]}
                       for i, (la, lo) in enumerate(zip(lat, lon))]
                got_ids = engine.match(pts)
                got = rid.reindex(got_ids).values.astype(int).tolist()
                gs = set(got)
                missed, wrong = [r for r in truth if r not in gs], [r for r in got if r not in ts]
                hit = float(engine.length[[r for r in truth if r in gs]].sum())
                mc = split_by_cause(engine, rev_row, missed, wrong, set(wrong))
                wc = split_by_cause(engine, rev_row, wrong, truth, ts)
                w_len = float(engine.length[wrong].sum()) if wrong else 0.0
                rows1.append(dict(variant=variant, route=ri, cond=cname, truth_m=t_len, recall=hit / t_len,
                                  miss_A=mc["A"] / t_len, miss_B1=mc["B1"] / t_len, miss_B2=mc["B2"] / t_len, miss_C=mc["C"] / t_len,
                                  road_recall=(hit + mc["A"] + mc["B1"]) / t_len,
                                  wrong_m=w_len, wrong_A=wc["A"], wrong_B1=wc["B1"], wrong_B2=wc["B2"], wrong_C=wc["C"]))
                if rep_truth is not None:
                    rep = engine.report(got_ids)
                    ct, cm = centers(rep_truth), centers(rep)
                    found = [any(dist_m(x, y) <= SECTION_M for y in cm) for x in ct]
                    extra = [not any(dist_m(y, x) <= SECTION_M for x in ct) for y in cm]
                    ped_t = [s["id"].startswith("p") for s in rep_truth["sections"]]
                    rows2.append(dict(variant=variant, route=ri, cond=cname, n_truth=len(ct), n_match=len(cm),
                                      found=sum(found), extra=sum(extra),
                                      found_m1=sum(x for x, p in zip(found, ped_t) if not p), n_truth_m1=sum(not p for p in ped_t),
                                      found_ped=sum(x for x, p in zip(found, ped_t) if p), n_truth_ped=sum(ped_t)))
            if (ri + 1) % 50 == 0:
                print(f"  {ri + 1}/{len(routes)} ({time.time() - t0:.0f}s)", flush=True)

    d1, d2 = pd.DataFrame(rows1), pd.DataFrame(rows2)
    srng = np.random.default_rng(1)
    summary = {"part1": [], "part2": []}
    print("\n=== 1부. 놓친 정답 링크의 원인 (정답 길이 대비 %, 경로 평균) ===")
    print("| 경로 유형 | 조건 | 경로 | 링크 단위 재현율 | 놓침: A 상·하행 쌍 | B1 나란함(같은 등급) | B2 나란함(다른 등급) | C 그 밖 | 도로 단위 재현율 [95% CI] |")
    print("|---|---|---|---|---|---|---|---|---|")
    for variant in list(VARIANTS) + ["전체"]:
        for cname, _ in CONDITIONS:
            d = d1[d1.cond == cname] if variant == "전체" else d1[(d1.cond == cname) & (d1.variant == variant)]
            rr = ci(d.road_recall, srng)
            row = dict(variant=variant, cond=cname, n=len(d), recall=float(d.recall.mean()), miss_A=float(d.miss_A.mean()),
                       miss_B1=float(d.miss_B1.mean()), miss_B2=float(d.miss_B2.mean()), miss_C=float(d.miss_C.mean()),
                       road_recall=rr, road_recall_p5=float(np.percentile(d.road_recall, 5)),
                       share_road_recall_ge_095=float((d.road_recall >= 0.95).mean()))
            summary["part1"].append(row)
            print(f"| {variant} | {cname} | {len(d)} | {row['recall']:.3f} | {row['miss_A'] * 100:.1f} | {row['miss_B1'] * 100:.1f} | "
                  f"{row['miss_B2'] * 100:.1f} | {row['miss_C'] * 100:.1f} | {rr[0]:.3f} [{rr[1]:.3f}, {rr[2]:.3f}] (≥0.95인 경로 {row['share_road_recall_ge_095'] * 100:.0f}%) |")
    print("\n=== 1부(계속). 잘못 붙은 링크의 구성 (잘못 붙은 길이 합 대비 %, 전체 경로) ===")
    print("| 조건 | 경로당 잘못 붙은 km | 정답의 상·하행 쌍 | 정답과 나란함(같은 등급) | 나란함(다른 등급) | 그 밖(옆길 등) |")
    print("|---|---|---|---|---|---|")
    for cname, _ in CONDITIONS:
        d = d1[d1.cond == cname]
        tot = d.wrong_m.sum()
        row = dict(cond=cname, wrong_km_per_route=float(d.wrong_m.mean() / 1000),
                   **{k: float(d[f"wrong_{k}"].sum() / tot) for k in ("A", "B1", "B2", "C")})
        summary["part1"].append(dict(kind="wrong", **row))
        print(f"| {cname} | {row['wrong_km_per_route']:.2f} | {row['A'] * 100:.1f} | {row['B1'] * 100:.1f} | {row['B2'] * 100:.1f} | {row['C'] * 100:.1f} |")

    if len(d2):
        print(f"\n=== 2부. 리포트 영향: 정답 링크열 리포트 대 매칭 결과 리포트 (구간 중심 {SECTION_M:.0f}m 기준) ===")
        print("| 경로 유형 | 조건 | 경로 | 정답 리포트 구간 수 | 재현된 구간 비율 [95% CI] | 그중 M1 구간 | 그중 보행자 구간 | 매칭 리포트의 없던 구간 비율 | 구간이 전부 같은 경로 |")
        print("|---|---|---|---|---|---|---|---|---|")
        for variant in list(VARIANTS) + ["전체"]:
            for cname, _ in CONDITIONS:
                d = d2[d2.cond == cname] if variant == "전체" else d2[(d2.cond == cname) & (d2.variant == variant)]
                d = d[d.n_truth > 0]
                bi = srng.integers(0, len(d), (NBOOT, len(d)))
                fa, na = d.found.values, d.n_truth.values
                lo, hi = np.percentile(fa[bi].sum(1) / na[bi].sum(1), [2.5, 97.5])
                row = dict(variant=variant, cond=cname, n=len(d), n_truth_sections=int(na.sum()), found=float(fa.sum() / na.sum()),
                           found_lo=float(lo), found_hi=float(hi),
                           found_m1=float(d.found_m1.sum() / max(d.n_truth_m1.sum(), 1)), found_ped=float(d.found_ped.sum() / max(d.n_truth_ped.sum(), 1)),
                           extra=float(d.extra.sum() / max(d.n_match.sum(), 1)),
                           all_same=float(((d.found == d.n_truth) & (d.extra == 0)).mean()))
                summary["part2"].append(row)
                print(f"| {variant} | {cname} | {len(d)} | {row['n_truth_sections']} | {row['found']:.3f} [{lo:.3f}, {hi:.3f}] | {row['found_m1']:.3f} | "
                      f"{row['found_ped']:.3f} | {row['extra']:.3f} | {row['all_same'] * 100:.0f}% |")
    if a.json:
        out = Path(a.json)
        out.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "engine": engine.version, "n": a.n, "n_report": a.n_report, "seed": a.seed,
                                   "near_m": NEAR_M, "angle_deg": ANGLE_DEG, "section_m": SECTION_M, "summary": summary},
                                  ensure_ascii=False, indent=1), encoding="utf-8")
        d1.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        print(f"\n저장: {out}")
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
