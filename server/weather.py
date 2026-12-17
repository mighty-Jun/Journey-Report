"""주행 시각·위치의 관측 날씨 조회 → 엔진 context["weather"] (엔진 v1, engine/v1/context.py).

WEATHER=kma_asos: 기상청 종관기상관측(ASOS) 시간자료 (공공데이터포털 AsosHourlyInfoService).
M2·M3·M4 학습에 쓴 것과 같은 자료·같은 연결 규칙이다(scripts/data_pipeline의 match_nearest_station·merge_weather):
  가장 가까운 ASOS 지점 × 주행 시각을 '시' 단위로 내린 관측값.

- **위치정보(분담계획서 7.3)**: 좌표는 서버 안에서 가장 가까운 관측 지점을 고르는 데만 쓴다. 기상청에는 지점 번호와
  시각만 보낸다. 로그에는 지점·좌표·키를 남기지 않고 결과(받은 항목 수 또는 못 받은 이유)만 남긴다.
- **제공 시점**: 이 서비스는 **전날 자료까지만** 준다. 오늘 주행은 날씨를 받지 못하고(호출하지 않음), 엔진은 날씨 없이
  계산한다. 다음 날 이후 재분석(/reanalyze)하면 그때 날씨가 채워진다(server/service.py).
  실시간 관측(API허브 지상관측 시간자료, 초단기실황)은 따로 활용신청이 필요해 아직 붙이지 않았다.
- **겨울 강수**: ASOS 시간자료는 11~3월에 강수량을 3시간 간격(0·3·6…시)으로만 기록한다(2023~2025 자료로 확인).
  그 사이 시각에 강수량이 비어 있으면 '비 없음'인지 알 수 없으므로 rain_mm를 넘기지 않는다(엔진은 비 없음으로
  계산하되 "비 없음"이라고 쓰지 않는다). 4~10월에 비어 있으면 0(비 없음)이다.
- 실패(시간 초과, 오류 응답, 자료 없음)는 모두 None. 날씨 때문에 업로드가 실패하지 않는다.
"""
from __future__ import annotations

import csv
import logging
import math
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Callable

KST = timezone(timedelta(hours=9))
log = logging.getLogger("journey.weather")

ASOS_URL = "https://apis.data.go.kr/1360000/AsosHourlyInfoService/getWthrDataList"
RAIN_3H_MONTHS = (11, 12, 1, 2, 3)   # 강수량을 3시간 간격으로만 기록하는 달
# ASOS 항목 → context["weather"] 항목 (단위 변환). 엔진 v1 context.py의 WEATHER_RANGE와 이름이 같아야 한다.
_FIELDS = {"ta": ("temp_c", 1.0), "ts": ("ground_temp_c", 1.0), "hm": ("humidity", 1.0), "ws": ("wind_ms", 1.0),
           "vs": ("visibility_m", 10.0),   # ASOS 시정 단위는 10m
           "dsnw": ("snow_cm", 1.0)}


def load_stations(path: Path | str) -> list[tuple[int, float, float]]:
    """data/kma_stations.csv (stn_id, stn_ko, stn_en, lon, lat) → [(지점 번호, 위도, 경도)]."""
    out = []
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out.append((int(row["stn_id"]), float(row["lat"]), float(row["lon"])))
    if not out:
        raise ValueError("관측 지점 목록이 비었습니다")
    return out


def nearest_station(stations: list[tuple[int, float, float]], lat: float, lon: float) -> int:
    c = math.cos(math.radians(lat))
    return min(stations, key=lambda s: (s[1] - lat) ** 2 + ((s[2] - lon) * c) ** 2)[0]


def _num(v) -> float | None:
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def parse_asos_item(item: dict, when: datetime) -> dict:
    """ASOS 시간자료 1건 → context["weather"]. 빈 항목은 넣지 않는다(엔진이 관측 중앙값으로 채운다)."""
    out = {}
    for src, (dst, scale) in _FIELDS.items():
        x = _num(item.get(src))
        if x is not None:
            out[dst] = x * scale
    rn = _num(item.get("rn"))
    if rn is not None:
        out["rain_mm"] = rn
    elif not (when.month in RAIN_3H_MONTHS and when.hour % 3 != 0):
        out["rain_mm"] = 0.0
    return out


def _httpx_get(url: str, params: dict, timeout: float) -> dict:
    import httpx
    r = httpx.get(url, params=params, timeout=timeout)
    r.raise_for_status()
    return r.json()


class KmaAsosWeather:
    kind = "kma_asos"

    def __init__(self, service_key: str, stations: list[tuple[int, float, float]], *,
                 get: Callable[..., dict] | None = None, timeout: float = 5.0,
                 clock: Callable[[], datetime] = lambda: datetime.now(KST), cache_size: int = 256):
        self._key = service_key
        self._stations = stations
        self._get = get or _httpx_get
        self._timeout = timeout
        self._clock = clock
        self._cache: OrderedDict = OrderedDict()
        self._cache_size = cache_size
        self._lock = threading.Lock()

    def lookup(self, lat: float, lon: float, when: datetime) -> dict | None:
        """(위도, 경도, 시각) → 날씨 dict. 받지 못하면 None."""
        when = (when.replace(tzinfo=KST) if when.tzinfo is None else when.astimezone(KST)).replace(
            minute=0, second=0, microsecond=0)
        if when.date() >= self._clock().date():
            log.info("weather none reason=not_yet")   # 전날 자료까지만 제공
            return None
        key = (nearest_station(self._stations, lat, lon), when)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return dict(self._cache[key]) or None
        w = self._fetch(*key)
        if w is None:
            return None   # 실패는 캐시에 넣지 않는다(다음에 다시 시도)
        with self._lock:
            self._cache[key] = w
            while len(self._cache) > self._cache_size:
                self._cache.popitem(last=False)
        return dict(w) or None

    def _fetch(self, stn: int, when: datetime) -> dict | None:
        day, hh = when.strftime("%Y%m%d"), when.strftime("%H")
        params = {"serviceKey": self._key, "pageNo": "1", "numOfRows": "5", "dataType": "JSON", "dataCd": "ASOS",
                  "dateCd": "HR", "startDt": day, "startHh": hh, "endDt": day, "endHh": hh, "stnIds": str(stn)}
        try:
            d = self._get(ASOS_URL, params, self._timeout)
            resp = d["response"]
            code = resp["header"]["resultCode"]
            if code != "00":
                log.info("weather none reason=result_%s", code)
                return None
            items = resp["body"]["items"]["item"]
            if isinstance(items, dict):
                items = [items]
            want = when.strftime("%Y-%m-%d %H:00")
            item = next((it for it in items if it.get("tm") == want), None)
        except Exception as e:  # noqa: BLE001  예외 메시지에 요청 주소(키)가 들어 있을 수 있어 종류만 남긴다
            log.info("weather none reason=error type=%s", type(e).__name__)
            return None
        if item is None:
            log.info("weather none reason=no_data")
            return None
        w = parse_asos_item(item, when)
        log.info("weather ok fields=%d", len(w))
        return w


def make_weather(kind: str, *, service_key: str | None, stations_file: Path | str | None):
    """설정 → 날씨 조회기. off이면 None."""
    if kind == "off":
        return None
    if kind != "kma_asos":
        raise ValueError(f"WEATHER는 off 또는 kma_asos: {kind}")
    if not service_key:
        raise ValueError("WEATHER=kma_asos에는 KMA_ASOS_KEY 또는 KMA_ASOS_KEY_FILE이 필요합니다")
    if not stations_file or not Path(stations_file).exists():
        raise ValueError("WEATHER=kma_asos에는 관측 지점 목록(KMA_STATIONS_FILE, 기본 <ENGINE_DATA_DIR>/data/kma_stations.csv)이 필요합니다")
    return KmaAsosWeather(service_key, load_stations(stations_file))
