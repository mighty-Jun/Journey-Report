"""TMAP 자동차 경로 API (미리보기 전용, 분담계획서 7.4).

- 서버에서만 부른다. AppKey는 서버만 가진다.
- 하루 호출 수를 세고 상한(TMAP_DAILY_LIMIT)을 넘으면 quota_exceeded. 날짜는 한국 시간 기준으로 바꾼다.
  카운터는 TMAP_QUOTA_FILE(기본 run/logs/tmap_quota.json)에 남겨 재시작해도 이어서 센다. 작업자 1개로 띄우는
  전제이고(작업자가 여럿이면 파일을 서로 덮어쓴다), 상한은 무료 한도(1,000)보다 낮게 잡는다.
- 받은 경로는 즉시 분석하고 저장하지 않는다(약관: 저장 후 24시간 이상 사용 금지). 캐시도 두지 않는다.

요청·응답 필드는 TMAP 자동차 경로안내 문서로 한 번 더 확인할 것. 응답은 GeoJSON FeatureCollection이고,
LineString 형상을 이어 붙이고 totalTime(초)·totalDistance(m)를 properties에서 찾는다.
"""
from __future__ import annotations

import json
import logging
import math
import os
import threading
from datetime import date, datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

from server.errors import ApiError

KST = timezone(timedelta(hours=9))
log = logging.getLogger("journey.tmap")


class DailyQuota:
    """하루 호출 수 상한. state_file을 주면 날짜·건수를 파일에 남겨 서버를 재시작해도 이어서 센다.

    파일에는 날짜와 건수만 쓴다(좌표·키 없음). 파일이 깨졌거나 읽을 수 없으면 0건에서 시작하지 않고
    **상한까지 쓴 것으로** 본다. 카운터를 잃었을 때 무료 한도를 넘기는 쪽보다 그날 미리보기를 막는 쪽이 안전하다.
    """

    def __init__(self, limit: int, clock: Callable[[], datetime] = lambda: datetime.now(KST),
                 state_file: Path | str | None = None):
        self.limit = limit
        self._clock = clock
        self._lock = threading.Lock()
        self._file = Path(state_file) if state_file else None
        self._day = None
        self._count = 0
        if self._file is not None:
            self._load()

    def _load(self) -> None:
        if not self._file.exists():
            return
        try:
            d = json.loads(self._file.read_text(encoding="utf-8"))
            self._day, self._count = date.fromisoformat(d["day"]), int(d["count"])
        except (OSError, ValueError, KeyError, TypeError):
            log.warning("TMAP 호출 수 파일을 읽지 못해 오늘은 상한까지 쓴 것으로 봅니다: %s", self._file.name)
            self._day, self._count = self._clock().date(), self.limit

    def _save(self) -> None:
        if self._file is None:
            return
        try:
            self._file.parent.mkdir(parents=True, exist_ok=True)
            tmp = self._file.with_suffix(self._file.suffix + ".tmp")
            tmp.write_text(json.dumps({"day": self._day.isoformat(), "count": self._count}), encoding="utf-8")
            os.replace(tmp, self._file)   # 쓰는 도중 꺼져도 파일이 반쯤 남지 않게
        except OSError:
            log.warning("TMAP 호출 수 파일을 쓰지 못했습니다: %s", self._file.name)

    def acquire(self) -> int:
        """1건 사용. 남은 건수를 돌려준다. 상한이면 quota_exceeded."""
        with self._lock:
            day = self._clock().date()
            if day != self._day:
                self._day, self._count = day, 0
            if self._count >= self.limit:
                raise ApiError("quota_exceeded")
            self._count += 1
            self._save()   # 호출 전에 기록한다(호출이 실패해도 TMAP 쪽에서는 1건으로 셀 수 있다)
            return self.limit - self._count

    def status(self) -> dict:
        with self._lock:
            day = self._clock().date()
            used = self._count if day == self._day else 0
            return {"limit": self.limit, "used": used}


def _httpx_post(url: str, headers: dict, body: dict, timeout: float) -> dict:
    import httpx
    r = httpx.post(url, headers=headers, json=body, timeout=timeout)
    if r.status_code != 200:
        raise ApiError("tmap_failed", f"TMAP 응답 {r.status_code}")
    return r.json()


def parse_route(resp: dict) -> tuple[list[tuple[float, float]], float | None, float | None]:
    """TMAP 응답 → ([(lon, lat), ...], total_time_s, total_distance_m)."""
    coords, t_s, d_m = [], None, None
    for f in resp.get("features") or []:
        props = f.get("properties") or {}
        if t_s is None and "totalTime" in props:
            t_s = float(props["totalTime"])
        if d_m is None and "totalDistance" in props:
            d_m = float(props["totalDistance"])
        geom = f.get("geometry") or {}
        if geom.get("type") == "LineString":
            for lon, lat, *_ in geom.get("coordinates") or []:
                c = (float(lon), float(lat))
                if not coords or coords[-1] != c:
                    coords.append(c)
    if len(coords) < 2:
        raise ApiError("tmap_failed", "TMAP 경로에 형상이 없어요.")
    return coords, t_s, d_m


def _dist_m(a, b) -> float:
    lat = math.radians((a[1] + b[1]) / 2)
    dx = (b[0] - a[0]) * 111_320 * math.cos(lat)
    dy = (b[1] - a[1]) * 110_540
    return math.hypot(dx, dy)


def densify(coords: list[tuple[float, float]], step_m: float = 20.0) -> list[dict]:
    """경로 꼭짓점이 듬성한 직선 구간에도 GPS처럼 점이 이어지게 step_m 간격으로 보간 → 업로드 점 형식."""
    out = [coords[0]]
    for a, b in zip(coords[:-1], coords[1:]):
        d = _dist_m(a, b)
        n = max(1, int(d // step_m))
        for k in range(1, n + 1):
            out.append((a[0] + (b[0] - a[0]) * k / n, a[1] + (b[1] - a[1]) * k / n))
    return [{"t": i * 1000, "lat": lat, "lon": lon} for i, (lon, lat) in enumerate(out)]


class TmapClient:
    def __init__(self, appkey: str, quota: DailyQuota, url: str, post: Callable[..., dict] | None = None,
                 timeout: float = 10.0):
        self._appkey = appkey
        self.quota = quota
        self._url = url
        self._post = post or _httpx_post
        self._timeout = timeout

    def car_route(self, origin: tuple[float, float], dest: tuple[float, float]):
        """origin·dest: (lat, lon). 반환: (coords [(lon,lat)], total_time_s, total_distance_m)."""
        self.quota.acquire()
        body = {"startX": f"{origin[1]}", "startY": f"{origin[0]}", "endX": f"{dest[1]}", "endY": f"{dest[0]}",
                "reqCoordType": "WGS84GEO", "resCoordType": "WGS84GEO", "searchOption": "0"}
        headers = {"appKey": self._appkey, "Accept": "application/json", "Content-Type": "application/json"}
        try:
            resp = self._post(self._url, headers, body, self._timeout)
        except ApiError:
            raise
        except Exception:
            raise ApiError("tmap_failed") from None   # 네트워크 오류 메시지에 요청 좌표가 섞이지 않게
        return parse_route(resp)
