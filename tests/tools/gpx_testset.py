"""시험용 GPX 세트 만들기·돌리기 (실제 주행 대신 쓰는 고정 시험 궤적, 12/3 결정).

실제 차량 주행을 할 수 없어, 도로망 위의 최단경로를 달린 것처럼 만든 GPX로 맵매칭·리포트를 시험한다.
경로마다 정답 링크열을 알고 있으므로 재현율·거리 오차를 잴 수 있다. 출발·도착은 모두 공개 장소다.

  python -m tests.tools.gpx_testset make --data-dir <ENGINE_DATA_DIR> [--out tests/fixtures_private/gpx]
  python -m tests.tools.gpx_testset run  --data-dir <ENGINE_DATA_DIR> [--dir tests/fixtures_private/gpx] [--json 결과.json]
  python -m tests.tools.gpx_testset all  --data-dir <ENGINE_DATA_DIR>      만들고 바로 돌림(엔진을 한 번만 올림)

- run은 서버와 같은 처리 흐름(server/gpx.py → TripService.analyze_trip → 엔진 v1)을 HTTP·로그인 없이 그대로 탄다.
  secrets/kma_authkey.txt가 있으면 날씨 조회도 켠다(전날까지의 시각만 조회됨).
- 만든 GPX는 앱의 "GPX 파일로 올리기"로도 쓸 수 있다(시연용). 폴더는 저장소에 올리지 않는다.
- 한계: 시뮬레이션이라 실제 GPS의 오차 모양(건물 반사, 터널 직후 튐)과 다르다. 실제 주행 검증을 대신하지는 못한다.
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np

KST = timezone(timedelta(hours=9))
ROOT = Path(__file__).resolve().parents[2]

CAMPUS_CJ = (36.96976, 127.87133)     # 한국교통대 충주캠퍼스
CAMPUS_UW = (37.314533, 126.953987)   # 한국교통대 의왕캠퍼스
SUWON_ST = (37.26600, 127.00000)      # 수원역 부근
CJ_HALL = (36.99100, 127.92600)       # 충주시청
POHANG_HALL = (36.01900, 129.34350)   # 포항시청
JEUNGPYEONG = (36.78560, 127.58280)   # 교통대 증평캠퍼스 부근
DAY = datetime(2026, 11, 20, 8, 0, tzinfo=KST)        # 맑은 평일 아침(전날 이전 → 날씨 조회됨)
RAINY_NIGHT = datetime(2025, 6, 20, 21, 15, tzinfo=KST)  # 이천 ASOS 22시 강수 5.7mm/h (12/2 확인)

# (파일 이름, 설명, 경로 [(출발, 도착, 고속포함|일반도로)], 변형 옵션)
SCENARIOS = [
    ("01_도심_단거리", "수원역→의왕 8km, 기준 궤적", [(SUWON_ST, CAMPUS_UW, "일반도로")], {}),
    ("02_고속_장거리", "충주→의왕 109km, 고속도로 포함", [(CAMPUS_CJ, CAMPUS_UW, "고속포함")], {}),
    ("03_초장거리", "충주시청→포항시청 212km", [(CJ_HALL, POHANG_HALL, "고속포함")], {}),
    ("04_일반국도", "충주→증평 39km, 고속도로 제외", [(CAMPUS_CJ, JEUNGPYEONG, "일반도로")], {}),
    ("05_왕복", "수원역→의왕→수원역 (같은 길로 돌아옴)", [(SUWON_ST, CAMPUS_UW, "일반도로"), (CAMPUS_UW, SUWON_ST, "일반도로")], {}),
    ("06_GPS_공백", "충주→증평, 가운데 1.5km 구간 수신 끊김(터널)", [(CAMPUS_CJ, JEUNGPYEONG, "일반도로")], {"gap_m": 1500}),
    ("07_듬성한_수신", "수원역→의왕, 5초에 한 점", [(SUWON_ST, CAMPUS_UW, "일반도로")], {"every": 5}),
    ("08_큰_잡음", "수원역→의왕, 오차 25m(고층 건물 사이)", [(SUWON_ST, CAMPUS_UW, "일반도로")], {"noise_m": 25.0}),
    ("09_튄_점", "수원역→의왕, 처음·가운데·끝에 먼 위치가 섞임", [(SUWON_ST, CAMPUS_UW, "일반도로")], {"spikes": True}),
    ("10_비_오는_밤", "충주→의왕, 2025-06-20 21:15 출발(실제 강한 비)", [(CAMPUS_CJ, CAMPUS_UW, "고속포함")], {"start": RAINY_NIGHT}),
    ("11_정차_포함", "수원역→의왕, 신호 대기 3번(각 60초 제자리)", [(SUWON_ST, CAMPUS_UW, "일반도로")], {"stops": 3}),
    ("12_너무_짧음", "수원역 부근 200m (too_short가 나와야 함)", [(SUWON_ST, CAMPUS_UW, "일반도로")], {"cut_m": 200, "expect": "too_short"}),
]


def _dist_m(a, b):
    c = math.cos(math.radians((a[0] + b[0]) / 2))
    return math.hypot((a[0] - b[0]) * 110540, (a[1] - b[1]) * 111320 * c)


def build_points(engine, data_dir, legs, opt, cache):
    """정답 링크 행 번호 열과 GPS 점 [(시각, 위도, 경도)]."""
    from tests.tools.simulate_trip import shortest_route, simulate_points
    start = opt.get("start", DAY)
    rows_all, pts = [], []
    prev_rows = None
    for k, (o, d, variant) in enumerate(legs):
        key = (o, d, variant)
        if k > 0 and legs[k - 1] == (d, o, variant):
            # 직전 구간을 거꾸로 되짚어 돌아옴(05번 '같은 길로 돌아옴'). 12/6 전에는 최단경로를 새로 구해, 갈 때 마지막 링크의
            # 끝과 올 때 첫 링크의 시작이 그 링크 길이(377m)만큼 떨어진 '순간 이동'이 생겼고(복귀 링크도 12.5%가 달랐다),
            # 엔진의 순간 이동 점 필터가 갈 때 구간을 통째로 버려 리포트 거리가 절반이 됐다.
            rows = prev_rows[::-1]
        else:
            if key not in cache:
                cache[key] = shortest_route(engine, data_dir, o, d, variant)
            rows = cache[key]
        prev_rows = rows
        rows_all += rows
        t0 = start if not pts else pts[-1][0] + timedelta(seconds=1)
        trip = simulate_points(engine, rows, noise_m=opt.get("noise_m", 8.0), seed=7 + k, start=t0)
        pts += [(t0 + timedelta(milliseconds=p["t"] - trip["points"][0]["t"]), p["lat"], p["lon"]) for p in trip["points"]]

    if "cut_m" in opt:       # 앞부분만 남김
        keep, acc = [pts[0]], 0.0
        for a, b in zip(pts, pts[1:]):
            acc += _dist_m(a[1:], b[1:])
            if acc > opt["cut_m"]:
                break
            keep.append(b)
        pts = keep
    if "gap_m" in opt:       # 가운데 gap_m 구간의 점을 뺀다(시각은 그대로 → 그동안 수신이 끊긴 것)
        cum = np.r_[0, np.cumsum([_dist_m(a[1:], b[1:]) for a, b in zip(pts, pts[1:])])]
        mid = cum[-1] / 2
        pts = [p for p, c in zip(pts, cum) if not (mid - opt["gap_m"] / 2 <= c <= mid + opt["gap_m"] / 2)]
    if "every" in opt:
        pts = pts[::opt["every"]]
    if opt.get("stops"):     # 제자리 60초(1초마다 같은 자리 + 작은 흔들림)를 n번 끼운다
        rng = np.random.default_rng(3)
        out, n = [], opt["stops"]
        at = {int(len(pts) * (i + 1) / (n + 1)) for i in range(n)}
        shift = timedelta(0)
        for i, (t, la, lo) in enumerate(pts):
            out.append((t + shift, la, lo))
            if i in at:
                for s in range(1, 61):
                    out.append((t + shift + timedelta(seconds=s), la + rng.normal(0, 3e-5), lo + rng.normal(0, 3e-5)))
                shift += timedelta(seconds=60)
        pts = out
    if opt.get("spikes"):    # 먼 위치(충주캠퍼스)를 처음 1점, 가운데 2점, 끝 3점
        far = CAMPUS_CJ
        m = len(pts) // 2
        head = [(pts[0][0] - timedelta(seconds=1), *far)]
        mid = [(pts[m][0] + timedelta(milliseconds=300 * (j + 1)), *far) for j in range(2)]
        tail = [(pts[-1][0] + timedelta(seconds=j + 1), *far) for j in range(3)]
        pts = head + pts[:m + 1] + mid + pts[m + 1:] + tail
    return rows_all, pts


def write_gpx(path: Path, name: str, pts) -> None:
    lines = ['<?xml version="1.0" encoding="UTF-8"?>',
             '<gpx version="1.1" creator="journey gpx_testset (simulated)" xmlns="http://www.topografix.com/GPX/1/1">',
             f"  <trk><name>{name}</name><trkseg>"]
    for t, la, lo in pts:
        z = t.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"
        lines.append(f'    <trkpt lat="{la:.7f}" lon="{lo:.7f}"><time>{z}</time></trkpt>')
    lines += ["  </trkseg></trk>", "</gpx>"]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def make(engine, data_dir: Path, out: Path) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    cache, manifest = {}, {}
    for name, desc, legs, opt in SCENARIOS:
        rows, pts = build_points(engine, data_dir, legs, opt, cache)
        write_gpx(out / f"{name}.gpx", name, pts)
        truth_m = float(engine.length[rows].sum())
        if "cut_m" in opt:
            truth_m = float(opt["cut_m"])
        manifest[name] = {"desc": desc, "n_points": len(pts), "truth_km": round(truth_m / 1000, 2),
                          "truth_links": [int(x) for x in engine.link_id[rows]], "expect": opt.get("expect", "ok"),
                          "unique_truth_km": round(float(engine.length[list(dict.fromkeys(rows))].sum()) / 1000, 2)}
        print(f"  {name}: 점 {len(pts)}개, 정답 {truth_m / 1000:.1f}km", flush=True)
    (out / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
    return manifest


def _weather(data_dir: Path):
    key_file = ROOT / "secrets" / "kma_authkey.txt"
    stn = data_dir / "data" / "kma_stations.csv"
    if not (key_file.exists() and stn.exists()):
        return None
    from server.weather import KmaAsosWeather, load_stations
    return KmaAsosWeather(key_file.read_text(encoding="utf-8").strip(), load_stations(stn))


def run(engine, data_dir: Path, folder: Path, json_out: Path | None) -> list[dict]:
    from server.errors import ApiError
    from server.gpx import parse_gpx
    from server.service import TripService
    from server.storage import MemoryStorage

    manifest = json.loads((folder / "manifest.json").read_text(encoding="utf-8"))
    svc = TripService(engine, MemoryStorage(), weather=_weather(data_dir))
    user = svc.storage.get_or_create_user("gpx-testset")
    L = dict(zip(engine.link_id.tolist(), engine.length.tolist()))
    results = []
    for name, m in manifest.items():
        points, started, ended = parse_gpx((folder / f"{name}.gpx").read_bytes())
        row = {"name": name, "desc": m["desc"], "n_points": len(points), "truth_km": m["truth_km"], "expect": m["expect"]}
        t0 = time.perf_counter()
        try:
            res = svc.analyze_trip(user, points=points, started_at=started, ended_at=ended, kind="gpx")
        except ApiError as e:
            row.update(outcome=e.code, ok=(e.code == m["expect"]))
            results.append(row)
            continue
        rep = res["report"]
        got = svc.storage.get_trip(user, res["trip_id"])["link_ids"]
        truth = m["truth_links"]
        ts, gs = set(truth), set(got)
        truth_len = sum(L[i] for i in ts)
        got_len = sum(L[i] for i in gs)
        hit_len = sum(L[i] for i in ts & gs)
        secs = rep["sections"]
        # 주의 구간이 경로의 어디쯤인가(출발 0% ~ 도착 100%): 구간 중심에서 가장 가까운 GPS 점의 순번
        lat = np.array([p["lat"] for p in points])
        lon = np.array([p["lon"] for p in points])
        pos = []
        for s in secs:
            cx, cy = s["center"]
            pos.append(int(round(100 * int(np.argmin((lat - cy) ** 2 + ((lon - cx) * math.cos(math.radians(cy))) ** 2)) / max(len(points) - 1, 1))))
        kinds = [x["kind"] for s in secs for x in s["sentences"]]
        cond = rep.get("conditions") or {}
        row.update(
            outcome="ok", ok=(m["expect"] == "ok"), seconds=round(time.perf_counter() - t0, 2), n_links=len(got),
            len_recall=round(hit_len / truth_len, 3), len_precision=round(hit_len / max(got_len, 1e-9), 3),
            wrong_km=round((got_len - hit_len) / 1000, 2), report_km=rep["summary"]["distance_km"],
            km_ratio=round(rep["summary"]["distance_km"] / m["truth_km"], 2) if m["truth_km"] else None,
            unique_truth_km=m["unique_truth_km"], n_sections=len(secs), section_pos_pct=sorted(pos),
            risk_text=next((x["text"] for s in secs for x in s["sentences"] if x["kind"] == "risk"), None),
            section_pct=[int(mm.group(1)) for s in secs for x in s["sentences"] if x["kind"] == "risk"
                         for mm in [re.search(r"상위 (\d+)%", x["text"])] if mm],
            n_near=sum("곳 더 있어요" in x["text"] for s in secs for x in s["sentences"]),
            n_ped=sum(any(b["code"] == "pedestrian" for b in s["badges"]) for s in secs),
            severity_texts=sorted({x["text"] for s in secs for x in s["sentences"] if x["kind"] == "severity"}),
            engine=rep["engine_version"],
            badges=sorted({b["label"] for s in secs for b in s["badges"]}),
            n_type=kinds.count("type"), n_severity=kinds.count("severity"), n_condition=kinds.count("condition"),
            weather=cond.get("weather"), active=cond.get("active_conditions"), headline=rep["summary"]["headline"],
            hidden_with_counts=[(s["title"], next((x["text"] for x in s["sentences"] if x["kind"] == "info"), ""))
                                for s in secs if any(b["code"] == "not_designated" for b in s["badges"])])
        results.append(row)
    print("\n| 궤적 | 점 | 결과 | 길이 재현율 | 잘못 매칭 km | 거리(리포트/정답) | 주의 구간(그중 보행자) | 위치(%) | 분위(상위 %) | 배지 | 처리 s |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in results:
        if r["outcome"] != "ok":
            print(f"| {r['name']} | {r['n_points']} | {r['outcome']} ({'예상대로' if r['ok'] else '예상과 다름'}) | | | | | | | | |")
            continue
        print(f"| {r['name']} | {r['n_points']} | ok | {r['len_recall']:.3f} | {r['wrong_km']} | {r['report_km']}/{r['truth_km']} "
              f"({r['km_ratio']}) | {r['n_sections']}({r['n_ped']}) | {r['section_pos_pct']} | {r['section_pct']} | "
              f"{', '.join(r['badges']) or '-'} | {r['seconds']} |")
    if json_out:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["make", "run", "all"])
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", "--dir", dest="folder", default=str(ROOT / "tests" / "fixtures_private" / "gpx"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    from engine.v1.engine import EngineV1
    data_dir, folder = Path(a.data_dir), Path(a.folder)
    engine = EngineV1(data_dir)
    if a.cmd in ("make", "all"):
        make(engine, data_dir, folder)
    if a.cmd in ("run", "all"):
        run(engine, data_dir, folder, Path(a.json) if a.json else None)


if __name__ == "__main__":
    main()
