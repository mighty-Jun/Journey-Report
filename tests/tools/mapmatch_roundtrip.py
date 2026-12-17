"""맵매칭 링크열 정리 규칙 비교: 전역 중복 제거(v1.2) 대 이어진 되짚기만 남김(v1.3), 편도·왕복 (12/6).

왜: v1.2까지는 한 번 나온 링크를 다시 넣지 않아, 같은 길로 돌아온 왕복의 리포트 거리가 절반이 됐다(GPX 05번
7.8/15.7km). v1.3은 갈 때의 순서를 거꾸로 이어서 2km 이상 되짚은 재방문만 남기고 나머지 재방문은 예전처럼 지운다
(engine/v1/track.collapse_route). 고친 규칙이 왕복 거리를 바로잡는지, 그리고 편도에서 손해(가짜 재방문이 남아 거리가
부풀거나 정답 링크를 잃음)가 없는지를 잰다. 28절 도구(mapmatch_scale)는 링크 '집합'으로 재서 같은 링크가 두 번
들어간 것을 못 본다. 여기서는 리포트 거리와 같은 '링크열 길이 합'도 잰다.
경위: 처음 안(깊이 300m 이하 되돌이만 지움)은 seed 1206 경로 2개 시험 실행에서 큰 잡음 편도의 손해가 보여 버렸고
(track.py 설명). 새 규칙의 값은 seed 777 선택용 경로 100개에서 정했다: 가짜 재방문 간격 분포, 사슬 버그 2개 수정,
사슬 길이 기준 1km → 2km(편도 가짜 사슬 분포), 허용치 링크 개수 → 길이 300m. 판정 실행은 아직 보지 않은 seed 1207로
한 번 한다. 채택 기준은 처음 적은 그대로다.

  python -m tests.tools.mapmatch_roundtrip --data-dir <ENGINE_DATA_DIR> [--n 300] [--json data/model_outputs/mapmatch_roundtrip.json]

- 경로: 28절과 같은 방식(사고 이력 링크에서 출발, 최단 시간 8~40분, 일반도로 우선 n개 + 고속 포함 n개), seed는 따로.
- 궤적: 편도 = 경로 위 15m 간격 점 + 잡음. 왕복 = 같은 경로를 끝까지 갔다가 같은 링크로 되돌아온 궤적 + 잡음.
  잡음 조건은 28절의 6개 그대로.
- 같은 HMM 결과(EngineV1.match_points)에 두 규칙을 각각 적용해 짝지어 비교한다.
- 지표(경로마다): 길이 재현율·길이 정밀도(링크 집합, 28절과 같음), 거리 비 = 링크열 길이 합 ÷ 정답 링크열 길이 합
  (리포트·저장 거리와 같은 계산), 두 번 이상 나온 링크 수.

채택 기준 (실행 전 고정 — 이 설명문과 로그 첫 줄의 sha256으로 확인)
  1. 왕복(목표): v1.3 규칙의 거리 비 중앙값이 '독립 8m'에서 두 경로 유형 모두 0.97~1.03.
  2. 편도(손해 없음): 6조건 × 2경로 유형 모두에서
     (a) 길이 재현율 차이(v1.3 − v1.2) 평균의 95% CI 하한 ≥ −0.005
     (b) 길이 정밀도 차이 평균의 95% CI 하한 ≥ −0.005
     (c) 거리 비 중앙값 ≤ v1.2 중앙값 + 0.02
  판정: 1과 2를 모두 통과하면 엔진 v1.3 채택. 2의 하나라도 불통과면 채택 보류하고 어느 조건에서 왜 졌는지 보고.
  CI는 경로 부트스트랩 1,000회. 왕복의 다른 잡음 조건과 정밀도는 기술 통계로만 적는다(기준 아님).

한계: 시뮬레이션의 왕복은 '같은 링크로 되돌아옴'이다. 실제 왕복은 상·하행이 나뉜 도로에서 반대 방향 링크로 돌아오며,
그 경우 v1.2도 대부분의 복귀 구간을 남겼다(다른 LINK_ID라서). 실제 GPS의 오차 모양은 없다(28절과 같음).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from engine.v1.track import collapse_route
from tests.tools.mapmatch_scale import CONDITIONS, NBOOT, VARIANTS, add_noise, route_xy, sample_routes

METHODS = ("전역 중복 제거(v1.2)", "이어진 되짚기만 남김(v1.3)")
TRIPS = ("편도", "왕복")


def old_rule(matched) -> list[int]:
    """v1.2 engine.match의 링크열 정리 그대로."""
    seq_m = [int(x) for i, x in enumerate(matched) if x >= 0 and (i == 0 or x != matched[i - 1])]
    return list(dict.fromkeys(seq_m))


def score(L, truth_seq, got_seq) -> dict:
    ts, gs = set(truth_seq), set(got_seq)
    t_len = float(L[list(ts)].sum())
    g_len = float(L[list(gs)].sum()) if gs else 0.0
    hit = float(L[list(ts & gs)].sum()) if ts & gs else 0.0
    seq_t, seq_g = float(L[truth_seq].sum()), float(L[got_seq].sum()) if got_seq else 0.0
    return dict(recall=hit / t_len, precision=hit / g_len if g_len else 0.0, km_ratio=seq_g / seq_t,
                truth_km=seq_t / 1000, got_km=seq_g / 1000, n_revisit=int((pd.Series(got_seq).value_counts() > 1).sum()) if got_seq else 0)


def boot_ci(v, rng) -> tuple[float, float, float]:
    v = np.asarray(v, float)
    bi = rng.integers(0, len(v), (NBOOT, len(v)))
    lo, hi = np.percentile(v[bi].mean(1), [2.5, 97.5])
    return float(v.mean()), float(lo), float(hi)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=300, help="경로 유형별 경로 수")
    ap.add_argument("--seed", type=int, default=1207, help="판정 실행 1207, 선택용 777")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    print(f"스크립트 sha256 {sha}  (실행 시각 {time.strftime('%Y-%m-%d %H:%M:%S')})", flush=True)

    from engine.v1.engine import EngineV1
    t0 = time.time()
    data_dir = Path(a.data_dir)
    engine = EngineV1(data_dir)
    L = engine.length
    print(f"엔진 {engine.version} 로드 {time.time() - t0:.0f}s", flush=True)

    route_rng, noise_rng = np.random.default_rng(a.seed), np.random.default_rng(a.seed + 1)
    rows_out = []
    for variant in VARIANTS:
        routes = sample_routes(engine, data_dir, variant, a.n, route_rng)
        km = [L[r].sum() / 1000 for r in routes]
        print(f"\n[{variant}] 경로 {len(routes)}개, 편도 평균 {np.mean(km):.1f}km (최소 {np.min(km):.1f} ~ 최대 {np.max(km):.1f})", flush=True)
        for ri, route in enumerate(routes):
            for trip in TRIPS:
                truth = route if trip == "편도" else route + route[::-1]
                clean = route_xy(engine, truth)
                for cname, c in CONDITIONS:
                    xy = add_noise(clean, c["sigma"], c["rho"], noise_rng)[::c["every"]]
                    lon, lat = engine.to4326.transform(xy[:, 0], xy[:, 1])
                    step_ms = 1000 * c["every"]
                    pts = [{"t": 1_800_000_000_000 + i * step_ms, "lat": float(la), "lon": float(lo), "acc": c["sigma"]}
                           for i, (la, lo) in enumerate(zip(lat, lon))]
                    try:
                        matched = engine.match_points(pts)
                        err = None
                    except Exception as e:   # noqa: BLE001 — 실패도 결과로 센다
                        matched, err = np.array([], dtype=int), type(e).__name__
                    for method, got in zip(METHODS, (old_rule(matched), collapse_route(matched, L))):
                        rows_out.append(dict(variant=variant, route=ri, trip=trip, cond=cname, method=method, error=err,
                                             **score(L, truth, got)))
            if (ri + 1) % 50 == 0:
                print(f"  {ri + 1}/{len(routes)} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows_out)
    srng = np.random.default_rng(1)
    old, new = METHODS
    summary = []
    print("\n| 경로 유형 | 궤적 | 잡음 조건 | 경로 | 거리 비 중앙값 v1.2 → v1.3 (5~95%, v1.3) | 길이 재현율 v1.2 / v1.3 | 재현율 차이 [95% CI] | "
          "길이 정밀도 v1.2 / v1.3 | 정밀도 차이 [95% CI] | 재방문 링크 v1.3 평균 | 실패 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for variant in VARIANTS:
        for trip in TRIPS:
            for cname, _ in CONDITIONS:
                d = df[(df.variant == variant) & (df.trip == trip) & (df.cond == cname)]
                o = d[d.method == old].set_index("route").sort_index()
                n_ = d[d.method == new].set_index("route").sort_index()
                dr, dp = boot_ci(n_.recall - o.recall, srng), boot_ci(n_.precision - o.precision, srng)
                km_o, km_n = float(o.km_ratio.median()), float(n_.km_ratio.median())
                p5, p95 = np.percentile(n_.km_ratio, [5, 95])
                rec = dict(variant=variant, trip=trip, cond=cname, n=len(o), km_ratio_median_old=km_o, km_ratio_median_new=km_n,
                           km_ratio_p5_new=float(p5), km_ratio_p95_new=float(p95),
                           km_ratio_p95_old=float(np.percentile(o.km_ratio, 95)),
                           recall_old=float(o.recall.mean()), recall_new=float(n_.recall.mean()), recall_diff=dr,
                           precision_old=float(o.precision.mean()), precision_new=float(n_.precision.mean()), precision_diff=dp,
                           revisit_new=float(n_.n_revisit.mean()), revisit_old=float(o.n_revisit.mean()),
                           failures=int(o.error.notna().sum()))
                summary.append(rec)
                print(f"| {variant} | {trip} | {cname} | {len(o)} | {km_o:.3f} → {km_n:.3f} ({p5:.2f}~{p95:.2f}) | "
                      f"{rec['recall_old']:.4f} / {rec['recall_new']:.4f} | {dr[0]:+.4f} [{dr[1]:+.4f}, {dr[2]:+.4f}] | "
                      f"{rec['precision_old']:.4f} / {rec['precision_new']:.4f} | {dp[0]:+.4f} [{dp[1]:+.4f}, {dp[2]:+.4f}] | "
                      f"{rec['revisit_new']:.2f} | {rec['failures']} |")

    # ---- 채택 기준 (실행 전 고정)
    print("\n================ 채택 기준 적용 (실행 전 고정) ================")
    ok1, ok2, fails = True, True, []
    for r in summary:
        if r["trip"] == "왕복" and r["cond"] == "독립 8m":
            hit = 0.97 <= r["km_ratio_median_new"] <= 1.03
            ok1 &= hit
            print(f"  [1] 왕복 / {r['variant']} / 독립 8m: 거리 비 중앙값 {r['km_ratio_median_new']:.3f} "
                  f"(v1.2 {r['km_ratio_median_old']:.3f}) → {'통과' if hit else '불통과'}")
    for r in summary:
        if r["trip"] != "편도":
            continue
        a_ = r["recall_diff"][1] >= -0.005
        b_ = r["precision_diff"][1] >= -0.005
        c_ = r["km_ratio_median_new"] <= r["km_ratio_median_old"] + 0.02
        ok2 &= a_ and b_ and c_
        tag = "" if (a_ and b_ and c_) else "   <= 불통과: " + ", ".join(x for x, f in (("(a) 재현율", a_), ("(b) 정밀도", b_), ("(c) 거리 비", c_)) if not f)
        if tag:
            fails.append(f"{r['variant']} / {r['cond']}")
        print(f"  [2] 편도 / {r['variant']} / {r['cond']}: 재현율 차이 CI 하한 {r['recall_diff'][1]:+.4f}, "
              f"정밀도 차이 CI 하한 {r['precision_diff'][1]:+.4f}, 거리 비 중앙값 {r['km_ratio_median_old']:.3f} → {r['km_ratio_median_new']:.3f}{tag}")
    verdict = "채택(엔진 v1.3)" if ok1 and ok2 else ("채택 보류 — 편도 손해: " + "; ".join(fails) if not ok2 else "채택 보류 — 왕복 거리 미달")
    print(f"  >>> 판정: {verdict}")

    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "script_sha256": sha, "engine": engine.version,
                                   "n_per_variant": a.n, "seed": a.seed, "conditions": [dict(name=n_, **c) for n_, c in CONDITIONS],
                                   "nboot": NBOOT, "verdict": verdict, "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
        df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        print(f"\n저장: {out}, {out.with_suffix('.csv')}")
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
