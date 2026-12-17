"""모델 교체 재분석 시연 (분담계획서 4.4 /reanalyze, 8절 4항 "모델 개선 전후" 비교).

저장소가 PostgreSQL이어야 의미가 있다. 엔진을 바꾸려면 서버를 재시작해야 하는데, 메모리 저장소는 재시작하면 기록이 사라진다.

  # 1) 이전 엔진으로 서버를 띄우고 주행을 올린다(앱, smoke_test --keep, 또는 아래 --upload)
  .\\run\\run_server.ps1 -Engine v0 -DataDir D:\\journey_data -Storage postgres
  python run\\demo_reanalyze.py --upload tests\\fixtures_private\\trip01.json
  # 2) 서버를 끄고 새 엔진으로 다시 띄운다(ENGINE=v1, ENGINE_DATA_DIR만 바꿈)
  # 3) 같은 주행을 새 엔진으로 재분석하고 전후를 비교한다
  python run\\demo_reanalyze.py                       # 가장 최근 주행
  python run\\demo_reanalyze.py --trip-id 12          # 특정 주행

- 이전 리포트는 서버에서 받아 메모리에서만 비교한다. 리포트에는 경로 형상이 들어 있으므로 파일로 남기지 않는다.
- dev 서버는 --dev-user(기본 smoke-test와 다른 demo-user)로, 로그인 서버는 환경 변수 JOURNEY_TOKEN(Firebase ID 토큰)으로 부른다.
  토큰은 명령줄 인자로 받지 않는다(셸 기록에 남지 않게).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Callable

Call = Callable[..., tuple[int, object]]


class Fail(Exception):
    pass


def http_caller(base: str, *, dev_user: str | None, token: str | None, timeout: float = 600) -> Call:
    base = base.rstrip("/")

    def call(method: str, path: str, body: dict | None = None) -> tuple[int, object]:
        headers = {}
        if token:
            headers["Authorization"] = f"Bearer {token}"
        elif dev_user:
            headers["X-Dev-User"] = dev_user
        data = None
        if body is not None:
            data, headers["Content-Type"] = json.dumps(body).encode("utf-8"), "application/json"
        req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                raw, status = r.read(), r.status
        except urllib.error.HTTPError as e:
            raw, status = e.read(), e.code
        except urllib.error.URLError as e:
            raise Fail(f"서버에 연결할 수 없어요 ({base}): {e.reason}") from None
        try:
            return status, json.loads(raw.decode("utf-8")) if raw else None
        except ValueError:
            return status, raw.decode("utf-8", errors="replace")

    return call


def _err(res) -> str:
    e = res.get("error", {}) if isinstance(res, dict) else {}
    return f"{e.get('code')} — {e.get('message')}"


# ---------------------------------------------------------------- 비교 (순수 함수, 시험 대상)
def _sections(rep: dict) -> list[dict]:
    return rep.get("sections") or []


def compare_reports(before: dict, after: dict) -> dict:
    """두 리포트의 차이(좌표 없음). 구간은 제목으로 짝짓는다(엔진이 바뀌면 id·순위가 달라질 수 있다)."""
    b = {s.get("title"): s for s in _sections(before)}
    a = {s.get("title"): s for s in _sections(after)}
    kept = [t for t in a if t in b]
    changed = []
    for t in kept:
        sb = [x.get("text") for x in b[t].get("sentences", [])]
        sa = [x.get("text") for x in a[t].get("sentences", [])]
        if sb != sa or b[t].get("rank") != a[t].get("rank"):
            changed.append({"title": t, "rank": (b[t].get("rank"), a[t].get("rank")),
                            "removed": [x for x in sb if x not in sa], "added": [x for x in sa if x not in sb]})
    return {"engine": (before.get("engine_version"), after.get("engine_version")),
            "headline": (before.get("summary", {}).get("headline"), after.get("summary", {}).get("headline")),
            "n_sections": (len(b), len(a)),
            "added": [t for t in a if t not in b], "removed": [t for t in b if t not in a],
            "kept": kept, "changed": changed,
            "new_notices": [n for n in after.get("notices", []) if n not in before.get("notices", [])]}


def format_comparison(c: dict) -> str:
    L = [f"엔진      {c['engine'][0]}  →  {c['engine'][1]}",
         f"요약      {c['headline'][0]}",
         f"       →  {c['headline'][1]}",
         f"주의 구간 {c['n_sections'][0]}곳 → {c['n_sections'][1]}곳", ""]
    if c["added"]:
        L += ["새로 생긴 주의 구간:"] + [f"  + {t}" for t in c["added"]]
    if c["removed"]:
        L += ["없어진 주의 구간:"] + [f"  - {t}" for t in c["removed"]]
    if c["changed"]:
        L.append("유지됐지만 설명이 바뀐 구간:")
        for x in c["changed"]:
            L.append(f"  * {x['title']} (순위 {x['rank'][0]} → {x['rank'][1]})")
            L += [f"      - {s}" for s in x["removed"]] + [f"      + {s}" for s in x["added"]]
    unchanged = [t for t in c["kept"] if t not in {x["title"] for x in c["changed"]}]
    if unchanged:
        L.append("그대로인 구간: " + ", ".join(unchanged))
    if not (c["added"] or c["removed"] or c["changed"]):
        L.append("주의 구간과 문장이 이전과 같아요.")
    if c["new_notices"]:
        L += ["", "새 안내:"] + [f"  ※ {n}" for n in c["new_notices"]]
    return "\n".join(L)


# ---------------------------------------------------------------- 흐름
def upload(call: Call, trip_path: Path) -> str:
    trip = json.loads(Path(trip_path).read_text(encoding="utf-8"))
    st, res = call("POST", "/v1/trips", trip)
    if st != 200:
        raise Fail(f"업로드 실패 {st}: {_err(res)}")
    return res["trip_id"]


def latest_trip_id(call: Call) -> str:
    st, res = call("GET", "/v1/trips")
    if st != 200:
        raise Fail(f"주행 목록을 받지 못했어요 {st}: {_err(res)}")
    if not res["trips"]:
        raise Fail("저장된 주행이 없어요. 먼저 --upload로 올리거나 앱으로 기록하세요.")
    return res["trips"][0]["trip_id"]


def reanalyze(call: Call, trip_id: str) -> dict:
    st, h = call("GET", "/v1/health")
    if st != 200:
        raise Fail(f"서버 상태 확인 실패 {st}")
    if h.get("storage") == "memory":
        print("※ 서버 저장소가 memory예요. 엔진을 바꾸려고 재시작하면 기록이 사라지므로 시연은 -Storage postgres로 하세요.\n")
    st, before = call("GET", f"/v1/trips/{trip_id}")
    if st != 200:
        raise Fail(f"주행 {trip_id}을(를) 찾지 못했어요 {st}: {_err(before)}")
    if before.get("report") is None:
        raise Fail("이 주행에는 아직 리포트가 없어요.")
    st, res = call("POST", f"/v1/trips/{trip_id}/reanalyze")
    if st != 200:
        raise Fail(f"재분석 실패 {st}: {_err(res)}")
    st, after_trip = call("GET", f"/v1/trips/{trip_id}")
    versions = [r.get("engine_version") for r in after_trip.get("reports", [])] if st == 200 else []
    return {"trip_id": trip_id, "comparison": compare_reports(before["report"], res["report"]),
            "server_engine": h.get("engine_version"), "history": versions}


def main(argv=None, call: Call | None = None) -> int:
    ap = argparse.ArgumentParser(description="모델 교체 재분석 시연")
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--trip-id")
    ap.add_argument("--upload", type=Path, help="업로드 형식 JSON을 올리고 끝낸다(1단계)")
    ap.add_argument("--dev-user", default="demo-user", help="AUTH_MODE=dev 서버에서 쓸 사용자")
    a = ap.parse_args(argv)
    call = call or http_caller(a.base, dev_user=a.dev_user, token=os.environ.get("JOURNEY_TOKEN") or None)
    try:
        if a.upload:
            tid = upload(call, a.upload)
            print(f"주행 {tid}을(를) 올렸어요. 서버를 새 엔진으로 다시 띄운 뒤 `python run\\demo_reanalyze.py --trip-id {tid}`")
            return 0
        r = reanalyze(call, a.trip_id or latest_trip_id(call))
    except Fail as e:
        print(f"✗ {e}")
        return 1
    print(f"주행 {r['trip_id']} 재분석 (현재 서버 엔진 {r['server_engine']})\n")
    print(format_comparison(r["comparison"]))
    if r["history"]:
        print(f"\n보관된 리포트: {' → '.join(map(str, r['history']))}")
    print(f"지도(최신 리포트): {a.base.rstrip('/')}/v1/map?trip_id={r['trip_id']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
