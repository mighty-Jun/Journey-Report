"""서버 설정. 모든 값은 환경 변수로 받는다(데이터 경로·비밀값을 코드에 적지 않는다, 분담계획서 7.1·7.2).

| 변수 | 기본값 | 내용 |
|---|---|---|
| ENGINE | fake | fake / v0 / v1 |
| ENGINE_DATA_DIR | (없음) | 엔진 데이터 루트. 아래에 data/model_outputs, models, data/raw/nodelink_2026-09-14, data/taas_accidents_link |
| AUTH_MODE | dev | dev(고정 사용자) / firebase(ID 토큰 검증) |
| DEV_USER | dev-user | dev 모드 사용자 uid. 요청 헤더 X-Dev-User로 바꿀 수 있다(dev 모드에서만) |
| FIREBASE_CREDENTIALS | (없음) | 서비스 계정 키 JSON 경로. 비우면 GOOGLE_APPLICATION_CREDENTIALS 기본 동작 |
| REQUIRE_CONSENT | 0 | 1이면 위치정보 동의 기록이 없는 사용자의 업로드를 403 consent_required로 막는다 |
| STORAGE | memory | memory(프로세스 메모리, 재시작하면 사라짐) / postgres(B가 구현) |
| DATABASE_URL | (없음) | STORAGE=postgres일 때 |
| TMAP_APPKEY / TMAP_APPKEY_FILE | (없음) | 미리보기용. 둘 다 없으면 /v1/preview는 503 |
| TMAP_DAILY_LIMIT | 800 | 서버가 하루에 TMAP 경로 API를 부를 상한(무료 1,000건보다 낮게) |
| TMAP_QUOTA_FILE | run/logs/tmap_quota.json | 하루 호출 수 기록 파일(재시작해도 이어서 셈). 빈 값이면 메모리에만 |
| TMAP_ROUTE_URL | https://apis.openapi.sk.com/tmap/routes?version=1 | 자동차 경로 API 주소 |
| WEATHER | off | off / kma_asos(기상청 ASOS 시간자료로 주행 시각의 날씨를 엔진에 넘김, server/weather.py) |
| KMA_ASOS_KEY / KMA_ASOS_KEY_FILE | (없음) | 공공데이터포털 종관기상관측 시간자료 서비스키. WEATHER=kma_asos일 때 |
| KMA_STATIONS_FILE | <ENGINE_DATA_DIR>/data/kma_stations.csv | ASOS 지점 목록(stn_id, lat, lon) |
| MAX_POINTS | 43200 | 한 번에 받을 GPS 점 수 상한(1초 간격 12시간) |
| MAX_GPX_BYTES | 20000000 | GPX 파일 크기 상한 |
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _flag(name: str, default: str = "0") -> bool:
    return os.environ.get(name, default).strip().lower() in ("1", "true", "yes", "on")


def _read_key(name: str = "TMAP_APPKEY") -> str | None:
    """환경 변수 <name> 또는 <name>_FILE이 가리키는 파일에서 키를 읽는다."""
    key = os.environ.get(name, "").strip()
    if key:
        return key
    path = os.environ.get(name + "_FILE", "").strip()
    if path and Path(path).exists():
        return Path(path).read_text(encoding="utf-8").strip() or None
    return None


def _quota_file() -> Path | None:
    v = os.environ.get("TMAP_QUOTA_FILE")
    if v is None:
        return Path(__file__).resolve().parents[1] / "run" / "logs" / "tmap_quota.json"
    return Path(v.strip()) if v.strip() else None


@dataclass
class Settings:
    engine: str = "fake"
    engine_data_dir: Path | None = None
    auth_mode: str = "dev"
    dev_user: str = "dev-user"
    firebase_credentials: str | None = None
    require_consent: bool = False
    storage: str = "memory"
    database_url: str | None = None
    tmap_appkey: str | None = field(default=None, repr=False)   # repr에 키가 찍히지 않게
    tmap_daily_limit: int = 800
    tmap_quota_file: Path | None = None
    tmap_route_url: str = "https://apis.openapi.sk.com/tmap/routes?version=1"
    max_points: int = 43200
    max_gpx_bytes: int = 20_000_000
    weather: str = "off"
    kma_asos_key: str | None = field(default=None, repr=False)
    kma_stations_file: Path | None = None

    @classmethod
    def from_env(cls) -> "Settings":
        d = os.environ.get("ENGINE_DATA_DIR", "").strip()
        stn = os.environ.get("KMA_STATIONS_FILE", "").strip()
        s = cls(
            engine=os.environ.get("ENGINE", "fake").strip().lower(),
            engine_data_dir=Path(d) if d else None,
            auth_mode=os.environ.get("AUTH_MODE", "dev").strip().lower(),
            dev_user=os.environ.get("DEV_USER", "dev-user").strip(),
            firebase_credentials=os.environ.get("FIREBASE_CREDENTIALS", "").strip() or None,
            require_consent=_flag("REQUIRE_CONSENT"),
            storage=os.environ.get("STORAGE", "memory").strip().lower(),
            database_url=os.environ.get("DATABASE_URL", "").strip() or None,
            tmap_appkey=_read_key(),
            tmap_daily_limit=int(os.environ.get("TMAP_DAILY_LIMIT", "800")),
            tmap_quota_file=_quota_file(),
            tmap_route_url=os.environ.get("TMAP_ROUTE_URL", cls.tmap_route_url),
            max_points=int(os.environ.get("MAX_POINTS", "43200")),
            max_gpx_bytes=int(os.environ.get("MAX_GPX_BYTES", "20000000")),
            weather=os.environ.get("WEATHER", "off").strip().lower(),
            kma_asos_key=_read_key("KMA_ASOS_KEY"),
            kma_stations_file=(Path(stn) if stn else Path(d) / "data" / "kma_stations.csv" if d else None),
        )
        s.validate()
        return s

    def validate(self) -> None:
        if self.auth_mode not in ("dev", "firebase"):
            raise ValueError(f"AUTH_MODE는 dev 또는 firebase: {self.auth_mode}")
        if self.storage not in ("memory", "postgres"):
            raise ValueError(f"STORAGE는 memory 또는 postgres: {self.storage}")
        if self.weather not in ("off", "kma_asos"):
            raise ValueError(f"WEATHER는 off 또는 kma_asos: {self.weather}")
        if self.engine != "fake" and self.engine_data_dir is None:
            raise ValueError(f"ENGINE={self.engine}에는 ENGINE_DATA_DIR이 필요합니다")
