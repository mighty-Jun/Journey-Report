"""맵매칭 측위 오차 σ 비교: 고정 σ 12m(v1.3) 대 궤적에서 추정한 σ(v1.4), 편도·왕복 (12/6).

왜: 큰 잡음(독립 25m)에서 HMM이 옆길을 매칭해 정밀도 0.54~0.56, 리포트 거리 1.66~1.71배였다(28·32절, GPX 08번
12.9/7.75km). HMM은 측위 오차를 σ=12m로 고정해, 오차가 그보다 크면 점이 조금만 옆길에 가까워져도 그쪽 링크의 점수가
크게 유리해지고 인접 링크로 옮기는 비용(1.0)이 이를 막지 못한다. v1.4는 첫 매칭 결과에서 σ를 추정하고(1.4826 × 관측점과
매칭 링크 사이 거리의 중앙값, Newson & Krumm 2009의 방법), 추정값이 15m를 넘을 때만 그 σ로 다시 매칭한다
(engine/v1/engine.py match_points). 15m 이하(보통의 GPS)에서는 v1.3과 결과가 같다.

  python -m tests.tools.mapmatch_noise --data-dir <ENGINE_DATA_DIR> [--n 300] [--json data/model_outputs/mapmatch_noise.json]

- 경로·궤적·잡음 조건: 32절 도구(mapmatch_roundtrip)와 같다(편도 + 같은 링크로 되짚는 왕복, 6조건).
- v1.4 설정: 첫 매칭(= v1.3)에서 σ̂ = 1.4826 × 중앙값(관측점-매칭 링크 거리). σ̂ > 15m이면 σ = min(σ̂, 50m),
  후보 반경 max(50m, 3σ), 점마다 후보 10개로 다시 매칭. 솎아내기 30m·전이 비용·후보 링크 범위는 그대로.
- 같은 궤적에 match_points(detail=True)를 한 번 돌려, 첫 매칭(v1.3)과 최종 매칭(v1.4)을 짝지어 비교한다. 첫 매칭은
  adapt=False 호출과 같은 계산이다. 링크열 정리는 둘 다 v1.3 규칙(collapse_route). 시간은 v1.3 = 첫 매칭까지,
  v1.4 = 다시 매칭까지 포함한 전체.
- 지표: 길이 재현율·길이 정밀도(링크 집합), 거리 비(링크열 길이 합 ÷ 정답), 매칭 처리 시간, σ 추정값, 다시 매칭 비율.
- 경위: 선택용 경로 100개(seed 777, 편도, 독립 8·15·25m·상관 15m)에서 σ를 실제 잡음에 맞춘 상한과 추정 방식,
  솎아내기·후보 반경·후보 수 변형을 비교해 위 설정을 정했다(검증결과 33절). 선택용에서 독립 25m 재현율/정밀도/거리 비
  v1.3 0.915/0.568/1.661 → v1.4 0.920/0.825/1.112, 독립 15m 0.964/0.834/1.155 → 0.966/0.923/1.041, 독립 8m 동일
  (σ̂ 8.8m, 다시 매칭 0%). 솎아내기를 2σ로 넓힌 변형은 25m 재현율이 0.880으로 떨어져 버렸다.
  판정은 아직 보지 않은 seed 1208로 한 번 한다.

채택 기준 (실행 전 고정 — 이 설명문과 로그 첫 줄의 sha256으로 확인). 차이 = v1.4 − v1.3, CI는 경로 부트스트랩 1,000회.
  1. 목표(독립 25m 편도, 두 경로 유형 모두): 길이 정밀도 차이 평균의 95% CI 하한 > 0, 그리고 거리 비 중앙값이 v1.3보다 작다.
  2. 손해 없음:
     (a) 보통 조건(독립 8m·상관 8m·5초 간격 8m)과 상관 15m — 편도·왕복, 두 경로 유형 모두: 재현율·정밀도 차이 평균의
         CI 하한 ≥ −0.005, 거리 비 중앙값 ≤ v1.3 + 0.02.
     (b) 독립 15m — 편도·왕복, 두 경로 유형: 재현율 차이 평균의 CI 하한 ≥ −0.01.
     (c) 독립 25m — 편도·왕복, 두 경로 유형: 재현율 차이 평균의 CI 하한 ≥ −0.02 (선택용 편도에서 +0.005. 큰 잡음은
         경로마다 편차가 커서 15m보다 넓게 잡는다).
     (d) 왕복 독립 8m 거리 비 중앙값 0.97~1.03 유지(32절 기준).
     (e) 처리 시간: 조건별 평균 매칭 시간이 v1.3의 2.5배 이하.
  판정: 1과 2를 모두 통과하면 엔진 v1.4 채택. 하나라도 불통과면 채택 보류하고 어느 조건에서 왜 졌는지 보고.

한계: 시뮬레이션 잡음은 점마다 독립이거나 한쪽으로 쏠린 정규분포다. 실제 GPS(건물 반사, 터널 직후 튐)의 오차 모양은 없다.
쏠린 오차(상관)에서는 매칭이 쏠린 궤적을 따라가 거리가 작게 재지므로 σ 추정이 작게 나와 이 방법이 거의 작동하지 않는다.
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
from tests.tools.mapmatch_roundtrip import TRIPS, boot_ci, score
from tests.tools.mapmatch_scale import CONDITIONS, VARIANTS, add_noise, route_xy, sample_routes

METHODS = ("고정 σ 12m(v1.3)", "σ 추정(v1.4)")
NORMAL = ("독립 8m", "상관 8m", "5초 간격 8m", "상관 15m")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--n", type=int, default=300, help="경로 유형별 경로 수")
    ap.add_argument("--seed", type=int, default=1208, help="판정 실행 1208, 선택용 777")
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
                    pts = [{"t": 1_800_000_000_000 + i * step_ms, "lat": float(la), "lon": float(lo)}
                           for i, (la, lo) in enumerate(zip(lat, lon))]
                    ts = time.perf_counter()
                    try:
                        r = engine.match_points(pts, detail=True)
                        res, err = r, None
                    except Exception as e:   # noqa: BLE001 — 실패도 결과로 센다(첫 매칭에서 실패하면 둘 다 실패)
                        res, err = None, type(e).__name__
                    t_fail = time.perf_counter() - ts
                    for method, key, tkey in zip(METHODS, ("rows_fixed", "rows"), ("t_fixed", "t_total")):
                        got = collapse_route(res[key], L) if res else []
                        rows_out.append(dict(variant=variant, route=ri, trip=trip, cond=cname, method=method, error=err,
                                             seconds=res[tkey] if res else t_fail,
                                             sigma_est=res["sigma"] if res else np.nan,
                                             rematched=bool(res["rematched"]) if res else False,
                                             **score(L, truth, got)))
            if (ri + 1) % 50 == 0:
                print(f"  {ri + 1}/{len(routes)} ({time.time() - t0:.0f}s)", flush=True)

    df = pd.DataFrame(rows_out)
    srng = np.random.default_rng(1)
    old, new = METHODS
    summary = []
    print("\n| 경로 유형 | 궤적 | 잡음 조건 | 경로 | 거리 비 중앙값 v1.3 → v1.4 (5~95%, v1.4) | 길이 재현율 v1.3 / v1.4 | 재현율 차이 [95% CI] | "
          "길이 정밀도 v1.3 / v1.4 | 정밀도 차이 [95% CI] | σ 추정 중앙값 | 다시 매칭 | 시간 v1.3 / v1.4 (s) | 실패 |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for variant in VARIANTS:
        for trip in TRIPS:
            for cname, _ in CONDITIONS:
                d = df[(df.variant == variant) & (df.trip == trip) & (df.cond == cname)]
                o = d[d.method == old].set_index("route").sort_index()
                n_ = d[d.method == new].set_index("route").sort_index()
                dr, dp = boot_ci(n_.recall - o.recall, srng), boot_ci(n_.precision - o.precision, srng)
                km_o, km_n = float(o.km_ratio.median()), float(n_.km_ratio.median())
                p5, p95 = np.percentile(n_.km_ratio, [5, 95])
                sig = n_.sigma_est.astype(float)
                rec = dict(variant=variant, trip=trip, cond=cname, n=len(o), km_ratio_median_old=km_o, km_ratio_median_new=km_n,
                           km_ratio_p5_new=float(p5), km_ratio_p95_new=float(p95),
                           recall_old=float(o.recall.mean()), recall_new=float(n_.recall.mean()), recall_diff=dr,
                           precision_old=float(o.precision.mean()), precision_new=float(n_.precision.mean()), precision_diff=dp,
                           sigma_est_median=float(sig.median()), rematch_share=float(n_.rematched.mean()),
                           seconds_old=float(o.seconds.mean()), seconds_new=float(n_.seconds.mean()),
                           failures_old=int(o.error.notna().sum()), failures_new=int(n_.error.notna().sum()))
                summary.append(rec)
                print(f"| {variant} | {trip} | {cname} | {len(o)} | {km_o:.3f} → {km_n:.3f} ({p5:.2f}~{p95:.2f}) | "
                      f"{rec['recall_old']:.4f} / {rec['recall_new']:.4f} | {dr[0]:+.4f} [{dr[1]:+.4f}, {dr[2]:+.4f}] | "
                      f"{rec['precision_old']:.4f} / {rec['precision_new']:.4f} | {dp[0]:+.4f} [{dp[1]:+.4f}, {dp[2]:+.4f}] | "
                      f"{rec['sigma_est_median']:.1f} | {rec['rematch_share'] * 100:.0f}% | {rec['seconds_old']:.2f} / {rec['seconds_new']:.2f} | "
                      f"{rec['failures_old']}/{rec['failures_new']} |")

    # ---- 채택 기준 (실행 전 고정)
    print("\n================ 채택 기준 적용 (실행 전 고정) ================")
    fails = []

    def check(ok: bool, label: str, detail: str) -> None:
        print(f"  {label}: {detail} → {'통과' if ok else '불통과'}")
        if not ok:
            fails.append(label)

    for r in summary:
        tag = f"{r['trip']} / {r['variant']} / {r['cond']}"
        if r["trip"] == "편도" and r["cond"] == "독립 25m":
            check(r["precision_diff"][1] > 0 and r["km_ratio_median_new"] < r["km_ratio_median_old"], f"[1] {tag}",
                  f"정밀도 차이 CI 하한 {r['precision_diff'][1]:+.4f}, 거리 비 {r['km_ratio_median_old']:.3f} → {r['km_ratio_median_new']:.3f}")
        if r["cond"] in NORMAL:
            check(r["recall_diff"][1] >= -0.005 and r["precision_diff"][1] >= -0.005
                  and r["km_ratio_median_new"] <= r["km_ratio_median_old"] + 0.02, f"[2a] {tag}",
                  f"재현율 CI 하한 {r['recall_diff'][1]:+.4f}, 정밀도 CI 하한 {r['precision_diff'][1]:+.4f}, "
                  f"거리 비 {r['km_ratio_median_old']:.3f} → {r['km_ratio_median_new']:.3f}")
        if r["cond"] == "독립 15m":
            check(r["recall_diff"][1] >= -0.01, f"[2b] {tag}", f"재현율 차이 CI 하한 {r['recall_diff'][1]:+.4f}")
        if r["cond"] == "독립 25m":
            check(r["recall_diff"][1] >= -0.02, f"[2c] {tag}", f"재현율 차이 CI 하한 {r['recall_diff'][1]:+.4f}")
        if r["trip"] == "왕복" and r["cond"] == "독립 8m":
            check(0.97 <= r["km_ratio_median_new"] <= 1.03, f"[2d] {tag}", f"거리 비 중앙값 {r['km_ratio_median_new']:.3f}")
        check(r["seconds_new"] <= 2.5 * r["seconds_old"], f"[2e] {tag}", f"시간 {r['seconds_old']:.2f} → {r['seconds_new']:.2f}s")
    verdict = "채택(엔진 v1.4)" if not fails else "채택 보류 — 불통과: " + "; ".join(fails)
    print(f"  >>> 판정: {verdict}")

    if a.json:
        out = Path(a.json)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"date": time.strftime("%Y-%m-%d"), "script_sha256": sha, "engine": engine.version,
                                   "n_per_variant": a.n, "seed": a.seed, "conditions": [dict(name=n_, **c) for n_, c in CONDITIONS],
                                   "verdict": verdict, "summary": summary}, ensure_ascii=False, indent=1), encoding="utf-8")
        df.to_csv(out.with_suffix(".csv"), index=False, encoding="utf-8-sig")
        print(f"\n저장: {out}, {out.with_suffix('.csv')}")
    print(f"총 {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
