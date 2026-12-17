"""시험용 주행 궤적 만들기 (데모 route_report.py 84~136행을 엔진 밖으로 옮긴 것, 분담계획서 5절 2항).

도로망에서 최단 시간 경로를 만들고, 그 위를 달린 것처럼 1초 간격 GPS 점(잡음 포함)을 만든다.
엔진 v0의 match로 다시 맞춰 정답 링크열과 비교(재현율·정밀도)하고, 업로드 형식 JSON을 저장한다.
엔진 교체 전 회귀 시험(분담계획서 8절)의 고정 시험 궤적으로도 쓴다.

실행 (저장소 루트에서, 메모리 16GB 이상 PC):
  python -m tests.tools.simulate_trip --data-dir <ENGINE_DATA_DIR> --out tests/fixtures_private/chungju_uiwang.json
  python -m tests.tools.simulate_trip --data-dir <...> --origin 37.2751,127.0092 --dest 37.3145,126.9540 --variant 일반도로

만든 궤적 파일은 시뮬레이션이라 개인 위치가 아니지만, 팀원 GPX는 저장소에 올리지 않는다(분담계획서 7.3).
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from shapely.geometry import LineString

KST = timezone(timedelta(hours=9))
CHUNGJU = (36.96976, 127.87133)   # 한국교통대 충주캠퍼스 (데모 ORIGIN)
UIWANG = (37.314533, 126.953987)  # 한국교통대 의왕캠퍼스 (데모 DEST)


def shortest_route(engine, data_dir: Path, origin, dest, variant="고속포함") -> list[int]:
    """링크 행 번호 열 (데모 84~118행)."""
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

    def nearest(lat, lon):
        x, y = engine.from4326_5179.transform(lon, lat)
        return int(np.argmin((engine.cx - x) ** 2 + (engine.cy - y) ** 2))

    src, dst = int(fi[nearest(*origin)]), int(ti[nearest(*dest)])
    _, pred = dijkstra(G, directed=False, indices=src, return_predecessors=True)
    seq, cur = [dst], dst
    while cur != src:
        cur = pred[cur]
        if cur < 0:
            raise RuntimeError("경로를 찾지 못했습니다")
        seq.append(cur)
    seq = seq[::-1]
    return [int(edge_link[int(a) * len(nodes) + int(b)]) for a, b in zip(seq[:-1], seq[1:])]


def simulate_points(engine, route_rows, step_m=15.0, noise_m=8.0, seed=7, start=None) -> dict:
    """경로 위 step_m 간격(≈1초) GPS 점 → 업로드 형식(분담계획서 4.2). 반환 dict의 'points'는 위경도."""
    rng = np.random.default_rng(seed)
    pts, prev_end = [], None
    for k, li in enumerate(route_rows):
        g = engine.geoms[li]
        c = np.asarray(g.coords)
        if prev_end is not None and np.hypot(*(c[0] - prev_end)) > np.hypot(*(c[-1] - prev_end)):
            g = LineString(c[::-1])
        elif prev_end is None and k + 1 < len(route_rows):
            # 첫 링크는 다음 링크 쪽 끝이 뒤로 가게(12/6). 전에는 형상 방향 그대로라, 반대로 놓인 첫 링크를 거꾸로 달린 뒤
            # 다음 링크로 링크 길이만큼 건너뛰는 궤적이 나올 수 있었다(순간 이동 점 필터가 앞부분을 잘라 냄).
            nxt = np.asarray(engine.geoms[route_rows[k + 1]].coords)
            d_head = min(np.hypot(*(c[0] - nxt[0])), np.hypot(*(c[0] - nxt[-1])))
            d_tail = min(np.hypot(*(c[-1] - nxt[0])), np.hypot(*(c[-1] - nxt[-1])))
            if d_head < d_tail:
                g = LineString(c[::-1])
        for s in np.arange(min(step_m / 2, g.length / 2), g.length, step_m):
            p = g.interpolate(s)
            pts.append((p.x, p.y))
        prev_end = np.asarray(g.coords)[-1]
    xy = np.array(pts) + rng.normal(0, noise_m, (len(pts), 2))
    lon, lat = engine.to4326.transform(xy[:, 0], xy[:, 1])
    start = start or datetime(2026, 11, 20, 8, 0, tzinfo=KST)
    t0 = int(start.timestamp() * 1000)
    points = [{"t": t0 + i * 1000, "lat": round(float(a), 7), "lon": round(float(b), 7), "acc": noise_m, "spd": step_m}
              for i, (a, b) in enumerate(zip(lat, lon))]
    return {"started_at": start.isoformat(), "ended_at": (start + timedelta(seconds=len(points) - 1)).isoformat(),
            "source": "simulated", "points": points}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--origin", default=f"{CHUNGJU[0]},{CHUNGJU[1]}")
    ap.add_argument("--dest", default=f"{UIWANG[0]},{UIWANG[1]}")
    ap.add_argument("--variant", default="고속포함", choices=["고속포함", "일반도로"])
    ap.add_argument("--out", default=None, help="업로드 형식 JSON 저장 경로")
    ap.add_argument("--report", default=None, help="리포트 JSON 저장 경로")
    a = ap.parse_args()

    from engine.v0.engine import EngineV0
    t = time.time()
    eng = EngineV0(Path(a.data_dir))
    print(f"엔진 로드 {time.time() - t:.0f}s")
    o, d = (tuple(map(float, s.split(","))) for s in (a.origin, a.dest))
    truth = shortest_route(eng, Path(a.data_dir), o, d, a.variant)
    trip = simulate_points(eng, truth)
    print(f"경로 링크 {len(truth):,}개, {eng.length[truth].sum() / 1000:.1f}km, GPS {len(trip['points']):,}점")

    t = time.time()
    ids = eng.match(trip["points"])
    tm = time.time() - t
    t = time.time()
    rep = eng.report(ids, started_at=datetime.fromisoformat(trip["started_at"]), ended_at=datetime.fromisoformat(trip["ended_at"]))
    tr = time.time() - t
    true_ids = set(int(x) for x in eng.link_id[truth])
    got = set(ids)
    print(f"맵매칭 {tm:.1f}s, 리포트 {tr:.1f}s | 링크 재현율 {len(got & true_ids) / len(true_ids) * 100:.1f}% "
          f"정밀도 {len(got & true_ids) / max(len(got), 1) * 100:.1f}% | 주의 구간 {len(rep['sections'])}곳")
    if a.out:
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        Path(a.out).write_text(json.dumps(trip, ensure_ascii=False), encoding="utf-8")
    if a.report:
        Path(a.report).parent.mkdir(parents=True, exist_ok=True)
        Path(a.report).write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()
