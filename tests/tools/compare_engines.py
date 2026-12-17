"""엔진 v0 ↔ v1 비교 (분담계획서 8절 2항 교체 전 시험 + 발표의 '개선 전후' 자료).

고정 시뮬레이션 경로마다 두 엔진의 맵매칭(길이 재현율·정밀도, 처리 시간)과 리포트 문장을 나란히 출력하고,
v1은 조건 시나리오(중립 / 비 오는 밤 / 강한 비 오는 밤)별 리포트도 만든다. 결과 JSON은 --out 폴더에 저장한다.

실행 (저장소 루트, 메모리 8GB 이상 여유 — 엔진 두 개를 동시에 올린다):
  python -m tests.tools.compare_engines --data-dir <ENGINE_DATA_DIR> --out <저장 폴더>

시뮬레이션 궤적이라 개인 위치는 없지만, 결과 폴더는 저장소 밖(scratchpad 등)에 두는 것을 권한다.
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

from tests.tools.simulate_trip import CHUNGJU, UIWANG, shortest_route, simulate_points

KST = timezone(timedelta(hours=9))
ROUTES = {   # 이름: (출발, 도착) — 11/30 실기 검증에 쓴 경로 + 도심 짧은 경로
    "교통대충주_의왕": (CHUNGJU, UIWANG),
    "충주시청_포항시청": ((36.99100, 127.92600), (36.01900, 129.34350)),
    "교통대충주_증평": (CHUNGJU, (36.78560, 127.58280)),
    "증평_의왕": ((36.78560, 127.58280), UIWANG),
    "수원역_의왕": ((37.26600, 127.00000), UIWANG),
}
NIGHT = datetime(2026, 12, 3, 22, 0, tzinfo=KST)
SCENARIOS = {"중립(주행 시각만)": None,
             "비 오는 밤": {"time": NIGHT.isoformat(), "weather": {"rain_mm": 2.0}},
             "강한 비 오는 밤": {"time": NIGHT.isoformat(), "weather": {"rain_mm": 7.0}}}


def recall_precision(eng, truth_rows, ids):
    L = eng.length
    truth = {int(eng.link_id[r]): float(L[r]) for r in truth_rows}
    rows = eng.id_index.get_indexer(ids)
    got = {int(i): float(L[r]) for i, r in zip(ids, rows)}
    hit = set(truth) & set(got)
    return (sum(truth[i] for i in hit) / sum(truth.values()),
            len(hit) / len(truth),
            sum(got[i] for i in hit) / max(sum(got.values()), 1e-9),
            sum(got[i] for i in set(got) - hit) / 1000)


def brief(rep):
    out = {"headline": rep["summary"]["headline"], "sections": []}
    for s in rep["sections"]:
        out["sections"].append({"title": s["title"], "road": s["road"], "badges": [b["label"] for b in s["badges"]],
                                "sentences": [f"[{x['kind']}] {x['text']}" for x in s["sentences"]]})
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--routes", default=",".join(ROUTES))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    from engine.v0.engine import EngineV0
    from engine.v1.engine import EngineV1
    t = time.time()
    e0 = EngineV0(Path(a.data_dir))
    print(f"v0 로드 {time.time() - t:.0f}s", flush=True)
    t = time.time()
    e1 = EngineV1(Path(a.data_dir))
    print(f"v1 로드 {time.time() - t:.0f}s", flush=True)

    summary = []
    for name in a.routes.split(","):
        o, d = ROUTES[name]
        truth = shortest_route(e0, Path(a.data_dir), o, d)
        trip = simulate_points(e0, truth)
        st, en = datetime.fromisoformat(trip["started_at"]), datetime.fromisoformat(trip["ended_at"])
        km = e0.length[truth].sum() / 1000
        print(f"\n{'=' * 100}\n{name}: {km:.1f}km, 링크 {len(truth):,}개, GPS {len(trip['points']):,}점", flush=True)
        row = {"route": name, "km": round(km, 1), "n_points": len(trip["points"])}
        res = {}
        for tag, eng in (("v0", e0), ("v1", e1)):
            t = time.time()
            ids = eng.match(trip["points"])
            tm = time.time() - t
            lr, cr, lp, wrong_km = recall_precision(eng, truth, ids)
            t = time.time()
            rep = eng.report(ids, started_at=st, ended_at=en)
            tr = time.time() - t
            res[tag] = {"ids": ids, "rep": rep}
            row[tag] = {"match_s": round(tm, 2), "report_s": round(tr, 2), "len_recall": round(lr, 4),
                        "count_recall": round(cr, 4), "len_precision": round(lp, 4), "wrong_km": round(wrong_km, 2),
                        "n_sections": len(rep["sections"]), "distance_km": rep["summary"]["distance_km"]}
            print(f"[{tag}] 맵매칭 {tm:.2f}s 리포트 {tr:.2f}s | 길이 재현율 {lr:.3f} 개수 재현율 {cr:.3f} "
                  f"길이 정밀도 {lp:.3f} 잘못 매칭 {wrong_km:.2f}km | 거리 {rep['summary']['distance_km']}km", flush=True)
            (out / f"{name}_{tag}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")

        for tag in ("v0", "v1"):
            b = brief(res[tag]["rep"])
            print(f"\n--- {tag} 리포트: {b['headline']}")
            for s in b["sections"]:
                print(f"  ■ {s['title']} ({s['road']}) {s['badges']}")
                for x in s["sentences"]:
                    print(f"     {x}")

        # v1 조건 시나리오: 같은 링크열, context만 바꿈
        ids1 = res["v1"]["ids"]
        row["v1_scenarios"] = {}
        for sc, ctx in SCENARIOS.items():
            rep = e1.report(ids1, started_at=st, ended_at=en, context=ctx)
            (out / f"{name}_v1_{sc}.json").write_text(json.dumps(rep, ensure_ascii=False, indent=1), encoding="utf-8")
            n_now = sum(any(b["code"] == "condition_now" for b in s["badges"]) for s in rep["sections"])
            n_type = sum(x["kind"] == "type" for s in rep["sections"] for x in s["sentences"])
            n_sev = sum(x["kind"] == "severity" for s in rep["sections"] for x in s["sentences"])
            row["v1_scenarios"][sc] = {"condition_now_sections": n_now, "type_sentences": n_type, "severity_sentences": n_sev}
            print(f"\n--- v1 [{sc}] {rep['notices'][0]}\n    {rep['summary']['headline']}")
            if sc != "중립(주행 시각만)":
                for s in rep["sections"]:
                    for x in s["sentences"]:
                        if x["kind"] in ("type", "severity", "condition"):
                            print(f"     {s['id']} [{x['kind']}] {x['text']}")
        summary.append(row)

    (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n저장: {out}")


if __name__ == "__main__":
    main()
