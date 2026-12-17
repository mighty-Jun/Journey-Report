"""엔진 교체 전 회귀 시험 (분담계획서 8절 2항).

고정 시험 궤적을 이전 엔진과 새 엔진에 각각 넣어 ① 스키마 통과 ② 오류 없음 ③ 처리 시간·메모리를 비교한다.
엔진 두 개를 한 프로세스에 올리면 메모리가 배로 들기 때문에, 엔진마다 따로 `run`으로 결과 파일을 만들고
`diff`로 비교한다. 주의 구간이 어떻게 달라졌는지(좋아졌는지)는 모델 담당이 판단한다. 이 도구는 표만 만든다.

  # 1) 엔진마다 실행 (궤적: 업로드 형식 *.json 또는 *.gpx, 폴더를 주면 안의 파일 전부)
  python -m tests.tools.engine_regression run --engine v0 --data-dir D:\\journey_data --trips tests\\fixtures_private\\regress --out run\\regress\\v0.json
  python -m tests.tools.engine_regression run --engine v1 --data-dir D:\\journey_data_v1 --trips tests\\fixtures_private\\regress --out run\\regress\\v1.json
  # 2) 비교 (문제가 있으면 종료 코드 1)
  python -m tests.tools.engine_regression diff run\\regress\\v0.json run\\regress\\v1.json

결과 파일에는 좌표·링크 ID 열을 넣지 않는다. 맵매칭 결과가 바뀌었는지는 링크열의 해시로만 비교한다.
궤적 파일 이름은 그대로 기록되므로 집·학교 같은 장소 이름을 파일 이름에 쓰지 않는다(예: trip01.gpx).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SCHEMA = ROOT / "contracts" / "report.schema.json"
DEFAULT_MAX_SLOWDOWN = 2.0   # 새 엔진 처리 시간이 이전의 몇 배까지 허용되는가
DEFAULT_MAX_SECONDS = 10.0   # 궤적 1개 처리 시간 상한(참고 목표: 1시간 주행 10초 이내, 분담계획 4.4)


# ---------------------------------------------------------------- 궤적 읽기
def load_trips(paths: list[Path]) -> list[tuple[str, dict]]:
    """[(이름, {"points", "started_at", "ended_at"})]. 이름은 파일 이름(확장자 제외)."""
    from server.gpx import parse_gpx

    files = []
    for p in paths:
        p = Path(p)
        files += sorted(x for x in p.iterdir() if x.suffix.lower() in (".json", ".gpx")) if p.is_dir() else [p]
    trips = []
    for f in files:
        if f.suffix.lower() == ".gpx":
            pts, s, e = parse_gpx(f.read_bytes())
        else:
            d = json.loads(f.read_text(encoding="utf-8"))
            pts = d["points"]
            s = datetime.fromisoformat(d["started_at"]) if d.get("started_at") else None
            e = datetime.fromisoformat(d["ended_at"]) if d.get("ended_at") else None
        trips.append((f.stem, {"points": pts, "started_at": s, "ended_at": e}))
    return trips


def _rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 2**20, 1)
    except ImportError:
        return None


def _validator():
    import jsonschema
    return jsonschema.Draft202012Validator(json.loads(SCHEMA.read_text(encoding="utf-8")),
                                           format_checker=jsonschema.FormatChecker())


# ---------------------------------------------------------------- 1) 실행
def run_engine(engine, trips: list[tuple[str, dict]], *, load_s: float | None = None) -> dict:
    """엔진 하나로 궤적 전부를 처리한 결과(좌표 없음)."""
    from engine.interface import EngineError

    v = _validator()
    out = {"engine_version": engine.version, "network_version": engine.network_version, "load_s": load_s,
           "created_at": datetime.now().astimezone().isoformat(timespec="seconds"), "trips": {}}
    for name, t in trips:
        rec = {"n_points": len(t["points"])}
        try:
            t0 = time.perf_counter()
            ids = engine.match(t["points"])
            t1 = time.perf_counter()
            rep = engine.report(ids, started_at=t["started_at"], ended_at=t["ended_at"])
            t2 = time.perf_counter()
        except EngineError as e:
            rec.update(ok=False, error=e.code)
        except Exception as e:  # noqa: BLE001  메시지에 좌표가 섞일 수 있어 종류만 남긴다
            rec.update(ok=False, error=f"exception:{type(e).__name__}")
        else:
            errs = [f"{list(x.path)}: {x.message}" for x in v.iter_errors(rep)][:5]
            rec.update(ok=not errs, schema_errors=errs, match_s=round(t1 - t0, 3), report_s=round(t2 - t1, 3),
                       n_links=len(ids), match_hash=hashlib.sha256(",".join(map(str, ids)).encode()).hexdigest()[:12],
                       distance_km=rep.get("summary", {}).get("distance_km"),
                       headline=rep.get("summary", {}).get("headline"),
                       sections=[{"rank": s.get("rank"), "title": s.get("title"), "length_m": s.get("length_m"),
                                  "badges": [b.get("code") for b in s.get("badges", [])]}
                                 for s in rep.get("sections", [])])
            if errs:
                rec["error"] = "schema"
        out["trips"][name] = rec
    out["rss_mb"] = _rss_mb()
    return out


# ---------------------------------------------------------------- 2) 비교
def diff(a: dict, b: dict, *, max_slowdown: float = DEFAULT_MAX_SLOWDOWN,
         max_seconds: float = DEFAULT_MAX_SECONDS) -> tuple[list[dict], list[str]]:
    """반환: (궤적별 비교 행, 교체를 막는 문제 목록). 문제가 없으면 교체해도 된다(내용 판단은 모델 담당)."""
    rows, problems = [], []
    for name in sorted(set(a["trips"]) | set(b["trips"])):
        ra, rb = a["trips"].get(name), b["trips"].get(name)
        if ra is None or rb is None:
            problems.append(f"{name}: 한쪽 결과에만 있음 (같은 궤적 묶음으로 실행했는지 확인)")
            continue
        ta = (ra.get("match_s") or 0) + (ra.get("report_s") or 0)
        tb = (rb.get("match_s") or 0) + (rb.get("report_s") or 0)
        ttl_a = [s["title"] for s in ra.get("sections", [])]
        ttl_b = [s["title"] for s in rb.get("sections", [])]
        rows.append({"trip": name, "ok_a": ra["ok"], "ok_b": rb["ok"], "err_a": ra.get("error"), "err_b": rb.get("error"),
                     "time_a": round(ta, 2), "time_b": round(tb, 2), "sec_a": len(ttl_a), "sec_b": len(ttl_b),
                     "match_changed": ra.get("match_hash") != rb.get("match_hash"),
                     "added": [x for x in ttl_b if x not in ttl_a], "removed": [x for x in ttl_a if x not in ttl_b]})
        if rb.get("schema_errors"):
            problems.append(f"{name}: 새 엔진 리포트가 스키마를 어김 → {rb['schema_errors'][0]}")
        elif not rb["ok"] and ra["ok"]:
            problems.append(f"{name}: 이전 엔진은 처리했는데 새 엔진은 실패({rb.get('error')})")
        elif not rb["ok"] and rb.get("error", "").startswith("exception:"):
            problems.append(f"{name}: 새 엔진에서 예상 못 한 예외({rb['error']})")
        if rb["ok"] and ra["ok"] and tb > max(ta * max_slowdown, 0.5):   # 0.5s 미만은 측정 잡음으로 보고 넘긴다
            problems.append(f"{name}: 처리 시간 {ta:.2f}s → {tb:.2f}s (허용 {max_slowdown}배 초과)")
        if rb["ok"] and tb > max_seconds:
            problems.append(f"{name}: 처리 시간 {tb:.2f}s가 상한 {max_seconds}s를 넘음")
    return rows, problems


def format_diff(a: dict, b: dict, rows: list[dict], problems: list[str]) -> str:
    L = [f"이전 {a['engine_version']} (도로망 {a['network_version']}, 로드 {a.get('load_s')}s, 메모리 {a.get('rss_mb')}MB)",
         f"새   {b['engine_version']} (도로망 {b['network_version']}, 로드 {b.get('load_s')}s, 메모리 {b.get('rss_mb')}MB)", ""]
    if a["network_version"] != b["network_version"]:
        L.append("※ 도로망 배포본이 달라요. 저장된 주행의 재분석에서 LINK_ID가 없을 수 있습니다.\n")
    L.append(f"{'궤적':<16} {'성공':<7} {'시간(s)':<13} {'주의구간':<8} {'매칭':<5} 구간 변화")
    for r in rows:
        ok = f"{'O' if r['ok_a'] else 'X'}→{'O' if r['ok_b'] else 'X'}"
        if not r["ok_b"]:
            ok += f"({r['err_b']})"
        chg = ("+" + ",".join(r["added"]) if r["added"] else "") + (" -" + ",".join(r["removed"]) if r["removed"] else "")
        L.append(f"{r['trip']:<16} {ok:<7} {r['time_a']:>5}→{r['time_b']:<6} {r['sec_a']}→{r['sec_b']:<5} "
                 f"{'바뀜' if r['match_changed'] else '같음':<5} {chg or '-'}")
    L.append("")
    if problems:
        L.append(f"교체 전 확인 필요 {len(problems)}건:")
        L += [f"  - {p}" for p in problems]
    else:
        L.append("문제 없음: 스키마·오류·처리 시간 기준 통과. 주의 구간 변화는 모델 담당이 검토하세요.")
    return "\n".join(L)


# ---------------------------------------------------------------- 명령
def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--engine", required=True)
    r.add_argument("--data-dir", default=os.environ.get("ENGINE_DATA_DIR"))
    r.add_argument("--trips", nargs="+", required=True, type=Path)
    r.add_argument("--out", required=True, type=Path)
    d = sub.add_parser("diff")
    d.add_argument("before", type=Path)
    d.add_argument("after", type=Path)
    d.add_argument("--max-slowdown", type=float, default=DEFAULT_MAX_SLOWDOWN)
    d.add_argument("--max-seconds", type=float, default=DEFAULT_MAX_SECONDS)
    a = ap.parse_args(argv)

    if a.cmd == "run":
        sys.path.insert(0, str(ROOT))
        from engine.interface import load_engine
        trips = load_trips(a.trips)
        if not trips:
            print("궤적 파일이 없습니다(*.json 업로드 형식 또는 *.gpx)")
            return 2
        t0 = time.perf_counter()
        eng = load_engine(a.engine, a.data_dir)
        res = run_engine(eng, trips, load_s=round(time.perf_counter() - t0, 1))
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
        bad = [n for n, x in res["trips"].items() if not x["ok"]]
        print(f"{res['engine_version']}: 궤적 {len(trips)}개, 실패 {len(bad)}개 {bad or ''} → {a.out}")
        return 0

    A = json.loads(a.before.read_text(encoding="utf-8"))
    B = json.loads(a.after.read_text(encoding="utf-8"))
    rows, problems = diff(A, B, max_slowdown=a.max_slowdown, max_seconds=a.max_seconds)
    print(format_diff(A, B, rows, problems))
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
