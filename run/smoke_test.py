"""3·5단계: 떠 있는 서버를 처음부터 끝까지 호출해 보는 점검 스크립트 (표준 라이브러리만 사용).

  python run\\smoke_test.py                                   가짜 엔진: 예시 궤적으로 전체 흐름
  python run\\smoke_test.py --trip tests\\fixtures_private\\chungju_uiwang.json --keep   엔진 v0
  python run\\smoke_test.py --gpx C:\\경로\\내주행.gpx --keep                              실제 주행
  python run\\smoke_test.py --base https://○○○.trycloudflare.com                      터널 주소로

--keep: 올린 주행을 지우지 않고 지도 주소를 알려 준다.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
USER = "smoke-test"   # dev 모드에서 다른 사용자와 기록이 섞이지 않게


class Fail(Exception):
    pass


def call(base, method, path, *, body=None, data=None, ctype=None, timeout=600):
    headers = {"X-Dev-User": USER}
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        ctype = "application/json"
    if ctype:
        headers["Content-Type"] = ctype
    req = urllib.request.Request(base + path, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            raw, status, rtype = r.read(), r.status, r.headers.get("Content-Type", "")
    except urllib.error.HTTPError as e:
        raw, status, rtype = e.read(), e.code, e.headers.get("Content-Type", "")
    except urllib.error.URLError as e:
        raise Fail(f"서버에 연결할 수 없어요 ({base}): {e.reason}. 서버 창이 켜져 있고 '엔진 v0 준비 완료'가 나왔는지 확인하세요.") from None
    if "json" in rtype and raw:
        return status, json.loads(raw.decode("utf-8"))
    return status, raw.decode("utf-8", errors="replace")


def ok(cond, msg):
    if not cond:
        raise Fail(msg)
    print(f"  ✓ {msg}")


def validate(report):
    try:
        import jsonschema
    except ImportError:
        print("  △ jsonschema가 없어 리포트 스키마 검사는 건너뜀")
        return
    schema = json.loads((ROOT / "contracts/report.schema.json").read_text(encoding="utf-8"))
    errs = list(jsonschema.Draft202012Validator(schema).iter_errors(report))
    ok(not errs, "리포트가 계약 스키마(contracts/report.schema.json)를 통과" + (f" — {errs[0].message}" if errs else ""))


def multipart(field, filename, content: bytes):
    b = uuid.uuid4().hex
    head = (f"--{b}\r\nContent-Disposition: form-data; name=\"{field}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: application/gpx+xml\r\n\r\n").encode("utf-8")
    return head + content + f"\r\n--{b}--\r\n".encode("utf-8"), f"multipart/form-data; boundary={b}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://localhost:8000")
    ap.add_argument("--trip", help="업로드 형식 JSON 파일(4.2절)")
    ap.add_argument("--gpx", help="GPX 파일")
    ap.add_argument("--keep", action="store_true", help="올린 주행을 지우지 않음")
    a = ap.parse_args()
    base = a.base.rstrip("/")

    print("[1] 서버 상태")
    st, h = call(base, "GET", "/v1/health", timeout=15)
    ok(st == 200, f"GET /v1/health → {st}")
    engine = h["engine_version"]
    print(f"     엔진 {engine}, 도로망 {h['network_version']}, 인증 {h['auth_mode']}, 저장소 {h['storage']}")

    print("[2] 주행 업로드")
    t0 = time.time()
    if a.gpx:
        data, ctype = multipart("file", Path(a.gpx).name, Path(a.gpx).read_bytes())
        st, res = call(base, "POST", "/v1/trips/gpx", data=data, ctype=ctype)
        what = f"GPX {Path(a.gpx).name}"
    else:
        if a.trip:
            trip = json.loads(Path(a.trip).read_text(encoding="utf-8"))
            what = f"궤적 {Path(a.trip).name}"
        elif engine == "fake":
            trip = json.loads((ROOT / "contracts/trip_upload.example.json").read_text(encoding="utf-8"))
            what = "예시 궤적(contracts/trip_upload.example.json)"
        else:
            raise Fail("엔진 v0에서는 실제 도로 위 궤적이 필요해요: --trip <json> 또는 --gpx <파일>")
        st, res = call(base, "POST", "/v1/trips", body=trip)
        what += f", GPS {len(trip['points'])}점"
    took = time.time() - t0
    if st != 200:
        err = res.get("error", {}) if isinstance(res, dict) else {}
        raise Fail(f"업로드 실패 {st}: {err.get('code')} — {err.get('message')}")
    ok(True, f"{what} → 200 ({took:.1f}초)")
    rep, tid = res["report"], res["trip_id"]
    print(f"     {rep['summary']['headline']}  (거리 {rep['summary']['distance_km']}km, 링크 {rep['summary']['n_links']}개, 주의 구간 {len(rep['sections'])}곳)")
    for s in rep["sections"]:
        print(f"     - {s['rank']}. {s['title']} ({s['road']})")
        for x in s["sentences"]:
            print(f"         [{x['kind']}] {x['text']}")
    validate(rep)

    print("[3] 이력")
    st, lst = call(base, "GET", "/v1/trips")
    ok(st == 200 and any(t["trip_id"] == tid for t in lst["trips"]), "GET /v1/trips 목록에 방금 올린 주행이 있음")
    st, one = call(base, "GET", f"/v1/trips/{tid}")
    ok(st == 200 and one.get("report") is not None, "GET /v1/trips/{id} 최신 리포트 있음")
    ok("link_ids" not in one, "조회 응답에 링크열이 없음(위치정보 최소화)")
    st, re_ = call(base, "POST", f"/v1/trips/{tid}/reanalyze")
    ok(st == 200, f"POST /v1/trips/{{id}}/reanalyze → {st}")
    st, one = call(base, "GET", f"/v1/trips/{tid}")
    ok(len(one["reports"]) == 2, "재분석 후 리포트 2개(엔진 버전별 보관)")

    print("[4] 오류 형식")
    short = {"started_at": "2026-11-20T08:00:00+09:00", "ended_at": "2026-11-20T08:00:01+09:00",
             "points": [{"t": 0, "lat": 37.3, "lon": 127.0}]}
    st, e = call(base, "POST", "/v1/trips", body=short)
    ok(st == 422 and e["error"]["code"] == "too_short", f"점 1개 업로드 → {st} {e['error']['code']}")
    bad = {**short, "points": [{"t": 0, "lat": 137.27512, "lon": 127.0}, {"t": 1, "lat": 37.3, "lon": 127.0}]}
    st, e = call(base, "POST", "/v1/trips", body=bad)
    ok(st == 422 and "137.27512" not in json.dumps(e, ensure_ascii=False), "잘못된 좌표 → 422, 응답에 입력값이 없음")

    print("[5] 지도 페이지")
    st, page = call(base, "GET", "/v1/map")
    ok(st == 200 and "renderReport" in page, "GET /v1/map 페이지 제공")

    if a.keep:
        print(f"\n지도 확인: {base}/v1/map?trip_id={tid}")
    else:
        print("[6] 삭제")
        st, _ = call(base, "DELETE", f"/v1/trips/{tid}")
        ok(st == 204, f"DELETE /v1/trips/{{id}} → {st}")
        st, _ = call(base, "GET", f"/v1/trips/{tid}")
        ok(st == 404, "삭제 후 조회 → 404")

    st, h = call(base, "GET", "/v1/health", timeout=15)
    p = h.get("processing", {})
    print("\n[측정값] 진행기록에 남길 값")
    mem = f"{h['rss_mb']}MB" if h.get("rss_mb") is not None else "알 수 없음(psutil 설치 필요)"
    print(f"  엔진 {h['engine_version']} · 로드 {h.get('engine_load_s')}s · 메모리 {mem}")
    if p.get("last"):
        L = p["last"]
        print(f"  마지막 처리: GPS {L['n_points']}점 → 링크 {L['n_links']}개, 맵매칭 {L['match_s']}s + 리포트 {L['report_s']}s")
    print(f"  누적 처리 {p.get('processed')}건(실패 {p.get('failed')}건), 중앙값 {p.get('median_s')}s, 최대 {p.get('max_s')}s")
    print("\n모든 확인 통과")


if __name__ == "__main__":
    try:
        main()
    except Fail as e:
        print(f"\n✗ {e}")
        sys.exit(1)
