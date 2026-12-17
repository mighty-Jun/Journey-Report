"""처리 흐름 (분담계획서 2.1). FastAPI를 모르는 순수 파이썬이라 API 없이도 시험할 수 있다.

업로드: 점 정리 → (날씨 조회) → engine.match → engine.report → 저장(링크열·리포트만) → 응답
- 원본 GPS 점은 이 모듈 밖으로 나가지 않고 함수가 끝나면 버려진다. 저장소·로그에는 개수만 남긴다.
- 처리 시간은 단계별로 측정해 로그와 /v1/health 통계에 남긴다(참고 목표: 1시간 주행 10초 이내).
- 날씨(server/weather.py, WEATHER=kma_asos): 주행 가운데 시각·가운데 지점의 관측값을 엔진 context["weather"]로 넘긴다.
  날씨는 따로 저장하지 않는다. 엔진 v1이 리포트의 conditions.weather에 적어 두므로 재분석 때는 그것을 다시 쓰고,
  없으면(당일 주행이라 못 받았던 경우 등) 저장된 리포트의 경로 형상 가운데 지점으로 다시 조회한다.
"""
from __future__ import annotations

import logging
import threading
import time
from collections import deque
from datetime import datetime

from engine.interface import Engine, EngineError
from server.errors import ApiError
from server.storage import Storage

log = logging.getLogger("journey.service")


class Stats:
    """최근 처리 시간 기록(좌표 없음)."""

    def __init__(self, keep: int = 200):
        self._lock = threading.Lock()
        self._recent: deque = deque(maxlen=keep)
        self.total = 0
        self.failed = 0

    def add(self, kind: str, n_points: int, n_links: int, match_s: float, report_s: float, ok: bool = True):
        with self._lock:
            self.total += 1
            self.failed += 0 if ok else 1
            if ok:
                self._recent.append({"kind": kind, "n_points": n_points, "n_links": n_links,
                                     "match_s": round(match_s, 3), "report_s": round(report_s, 3)})

    def summary(self) -> dict:
        with self._lock:
            rec = list(self._recent)
            out = {"processed": self.total, "failed": self.failed}
            if rec:
                tot = sorted(r["match_s"] + r["report_s"] for r in rec)
                out.update(recent=len(rec), median_s=round(tot[len(tot) // 2], 3), max_s=round(tot[-1], 3),
                           last=rec[-1])
            return out


def clean_points(points: list[dict]) -> list[dict]:
    """시간순 정렬, 같은 시각 중복 제거. 솎아내기는 엔진이 한다(분담계획서 4.2)."""
    pts = sorted(points, key=lambda p: p["t"])
    out, last_t = [], None
    for p in pts:
        if p["t"] == last_t:
            continue
        out.append(p)
        last_t = p["t"]
    return out


class TripService:
    def __init__(self, engine: Engine, storage: Storage, tmap=None, require_consent: bool = False, weather=None):
        self.engine = engine
        self.storage = storage
        self.tmap = tmap
        self.weather = weather   # server.weather.KmaAsosWeather 또는 None
        self.require_consent = require_consent
        self.stats = Stats()

    # ------------------------------------------------------------- 내부
    def _run_engine(self, kind: str, points: list[dict], started_at, ended_at, context=None):
        n = len(points)
        t0 = time.perf_counter()
        try:
            link_ids = self.engine.match(points)
            t1 = time.perf_counter()
            report = self.engine.report(link_ids, started_at=started_at, ended_at=ended_at, context=context)
            t2 = time.perf_counter()
        except EngineError as e:
            self.stats.add(kind, n, 0, time.perf_counter() - t0, 0, ok=False)
            log.info("%s engine_error=%s n_points=%d", kind, e.code, n)
            raise ApiError(e.code) from None
        self.stats.add(kind, n, len(link_ids), t1 - t0, t2 - t1)
        log.info("%s ok n_points=%d n_links=%d match=%.2fs report=%.2fs engine=%s",
                 kind, n, len(link_ids), t1 - t0, t2 - t1, self.engine.version)
        return link_ids, report

    def _weather_context(self, lat, lon, started_at, ended_at) -> dict | None:
        """주행 가운데 시각·대표 지점의 날씨 → 엔진 context. 조회기가 없거나 못 받으면 None."""
        if self.weather is None or started_at is None or lat is None or lon is None:
            return None
        when = started_at + (ended_at - started_at) / 2 if ended_at and ended_at >= started_at else started_at
        try:
            w = self.weather.lookup(float(lat), float(lon), when)
        except Exception as e:  # noqa: BLE001  날씨 때문에 업로드가 실패하면 안 된다. 메시지는 남기지 않는다
            log.info("weather none reason=error type=%s", type(e).__name__)
            return None
        return {"weather": w} if w else None

    def _stored_weather_context(self, trip: dict) -> dict | None:
        """재분석용 날씨. 이전 리포트에 적힌 날씨를 다시 쓰고, 없으면 리포트 경로 가운데 지점으로 조회한다."""
        prev = trip.get("report") or {}
        w = (prev.get("conditions") or {}).get("weather")
        if isinstance(w, dict) and w:
            return {"weather": w}
        coords = (prev.get("route") or {}).get("coordinates") or []
        if not coords:
            return None
        try:
            lon, lat = coords[len(coords) // 2][:2]   # GeoJSON 순서(경도, 위도)
        except (TypeError, ValueError):
            return None
        return self._weather_context(lat, lon, trip.get("started_at"), trip.get("ended_at"))

    def _check_consent(self, user_id: str):
        if self.require_consent and self.storage.get_consent(user_id)[0] is None:
            raise ApiError("consent_required")

    # ------------------------------------------------------------- 주행 업로드 (POST /v1/trips, /v1/trips/gpx)
    def analyze_trip(self, user_id: str, *, points: list[dict], started_at: datetime | None,
                     ended_at: datetime | None, kind: str = "trip") -> dict:
        self._check_consent(user_id)
        pts = clean_points(points)
        if len(pts) < 2:
            raise ApiError("too_short")
        if started_at and ended_at and ended_at < started_at:
            raise ApiError("invalid_request", "ended_at이 started_at보다 앞서요.")
        mid = pts[len(pts) // 2]
        context = self._weather_context(mid.get("lat"), mid.get("lon"), started_at, ended_at)
        link_ids, report = self._run_engine(kind, pts, started_at, ended_at, context)
        del pts, points, mid   # 원본 좌표는 여기서 끝

        s = report.get("summary", {})
        start = started_at or datetime.fromisoformat(report["generated_at"])
        trip_id = self.storage.save_trip(user_id, started_at=start, ended_at=ended_at or start,
                                         distance_m=float(s.get("distance_km", 0)) * 1000,
                                         link_ids=link_ids, network_version=self.engine.network_version)
        self.storage.save_report(trip_id, engine_version=report.get("engine_version", self.engine.version),
                                 schema_version=report.get("schema_version", 1), body=report)
        # started_at: 저장된 주행 시작 시각(12/6 추가, 앱이 리포트 제목으로 쓴다. GPX에 시각이 없으면 리포트 생성 시각)
        return {"trip_id": trip_id, "started_at": start.isoformat(timespec="seconds"), "report": report}

    # ------------------------------------------------------------- 재분석 (POST /v1/trips/{id}/reanalyze)
    def reanalyze(self, user_id: str, trip_id: str) -> dict:
        trip = self.storage.get_trip(user_id, trip_id)
        if trip is None:
            raise ApiError("not_found")
        context = self._stored_weather_context(trip)
        t0 = time.perf_counter()
        try:
            report = self.engine.report(trip["link_ids"], started_at=trip["started_at"], ended_at=trip["ended_at"],
                                        context=context)
        except EngineError as e:
            raise ApiError(e.code) from None
        log.info("reanalyze ok n_links=%d report=%.2fs engine=%s", len(trip["link_ids"]), time.perf_counter() - t0,
                 self.engine.version)
        if trip["network_version"] != self.engine.network_version:
            # 도로망 배포본이 다르면 LINK_ID가 사라졌을 수 있다. 엔진이 처리했으면 결과를 쓰되 알린다.
            report.setdefault("notices", []).append(
                f"주행 당시 도로망({trip['network_version']})과 현재 엔진 도로망({self.engine.network_version})이 달라요.")
        self.storage.save_report(trip_id, engine_version=report.get("engine_version", self.engine.version),
                                 schema_version=report.get("schema_version", 1), body=report)
        return {"trip_id": trip_id, "report": report}

    # ------------------------------------------------------------- 미리보기 (POST /v1/preview), 저장하지 않음
    def preview(self, origin: tuple[float, float], dest: tuple[float, float]) -> dict:
        if self.tmap is None:
            raise ApiError("preview_unavailable")
        from server.tmap import densify
        coords, t_s, d_m = self.tmap.car_route(origin, dest)
        points = densify(coords)
        del coords
        _, report = self._run_engine("preview", points, None, None)
        del points
        report.setdefault("summary", {})["duration_min"] = None   # 미리보기는 실제 소요 시간이 없다(앱은 숨김)
        # TMAP 값은 리포트 밖에 둔다. 저장되는 리포트에 섞이면 안 된다(분담계획서 4.4).
        tmap = {"eta_min": round(t_s / 60) if t_s is not None else None,
                "distance_km": round(d_m / 1000, 1) if d_m is not None else None}
        return {"report": report, "tmap": tmap}
