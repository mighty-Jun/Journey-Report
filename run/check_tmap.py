"""TMAP 자동차 경로 API를 실제 키로 1번 불러 server/tmap.py의 요청·응답 처리를 확인한다 (README "확인이 남은 것").

  python run\\check_tmap.py                       secrets\\tmap_appkey.txt 또는 TMAP_APPKEY 사용
  python run\\check_tmap.py --dry-run             키 없이 보낼 요청 필드만 확인(호출 안 함)

- 호출은 1건이고, 서버와 같은 하루 호출 수 파일(TMAP_QUOTA_FILE, 기본 run/logs/tmap_quota.json)에 더한다.
- 출발·도착은 공개 장소(한국교통대 의왕캠퍼스 → 의왕역)로 고정한다. 키와 좌표는 화면에 찍지 않는다.
- 확인 기준: 응답 200, LineString 형상이 이어 붙여짐, totalTime·totalDistance가 있음, 보간 점이 엔진 입력 형식.
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

ORIGIN = (37.314533, 126.953987)   # 한국교통대 의왕캠퍼스 (lat, lon)
DEST = (37.3201, 126.9480)         # 의왕역 부근


def main(argv=None, post=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)

    from server.config import Settings, _quota_file
    from server.errors import ApiError
    from server.tmap import DailyQuota, TmapClient, densify

    if not os.environ.get("TMAP_APPKEY") and not os.environ.get("TMAP_APPKEY_FILE"):
        default = ROOT / "secrets" / "tmap_appkey.txt"
        if default.exists():
            os.environ["TMAP_APPKEY_FILE"] = str(default)
    s = Settings.from_env()
    if a.dry_run:
        print("보낼 필드: startX,startY,endX,endY(WGS84, 문자열), reqCoordType=WGS84GEO, resCoordType=WGS84GEO, searchOption=0")
        print(f"주소: {s.tmap_route_url}")
        print(f"키: {'있음' if s.tmap_appkey else '없음 (secrets/tmap_appkey.txt 또는 TMAP_APPKEY)'}")
        return 0
    if not s.tmap_appkey:
        print("TMAP 키가 없습니다. secrets/tmap_appkey.txt에 두거나 TMAP_APPKEY를 설정하세요.")
        return 2

    quota = DailyQuota(s.tmap_daily_limit, state_file=s.tmap_quota_file if s.tmap_quota_file else _quota_file())
    client = TmapClient(s.tmap_appkey, quota, s.tmap_route_url, **({"post": post} if post else {}))
    try:
        coords, t_s, d_m = client.car_route(ORIGIN, DEST)
    except ApiError as e:
        print(f"실패: {e.code} — {e.message}")
        if e.code == "tmap_failed":
            print("  401·403이면 키 또는 콘솔의 '자동차 경로안내' 사용 신청을, 400이면 요청 필드를 확인하세요.")
        return 1
    pts = densify(coords)
    ok = len(coords) >= 2 and t_s is not None and d_m is not None
    print(f"응답 형상 꼭짓점 {len(coords)}개, totalTime {t_s}s, totalDistance {d_m}m → 보간 점 {len(pts)}개")
    print(f"오늘 TMAP 호출 {quota.status()['used']}/{quota.limit}건")
    print("확인 통과" if ok else "확인 필요: totalTime·totalDistance 필드를 찾지 못했습니다(server/tmap.py parse_route)")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
