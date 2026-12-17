"""FastAPI 앱. 실행: uvicorn server.main:app --host 0.0.0.0 --port 8000 --workers 1

작업자는 반드시 1개다. 엔진 v0가 전국 링크를 메모리에 올리므로 작업자를 늘리면 메모리가 배로 든다(분담계획서 5절).
엔진은 서버가 시작할 때 한 번만 불러온다. API 설명서는 /docs.
"""
from __future__ import annotations

import logging
import os
import time
from contextlib import asynccontextmanager

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from engine.interface import load_engine
from server.api import router
from server.config import Settings
from server.errors import ApiError, log_unexpected, validation_message
from server.service import TripService
from server.storage import make_storage
from server.tmap import DailyQuota, TmapClient

log = logging.getLogger("journey.server")


def build_state(app: FastAPI, settings: Settings, engine=None, storage=None, tmap=None, weather=None):
    t0 = time.perf_counter()
    if engine is None:
        log.info("엔진 로드 시작: ENGINE=%s", settings.engine)
        engine = load_engine(settings.engine, settings.engine_data_dir)
    load_s = round(time.perf_counter() - t0, 1)
    log.info("엔진 로드 완료: %s (%.1fs)", engine.version, load_s)
    storage = storage or make_storage(settings.storage, settings.database_url)
    if tmap is None and settings.tmap_appkey:
        tmap = TmapClient(settings.tmap_appkey,
                          DailyQuota(settings.tmap_daily_limit, state_file=settings.tmap_quota_file),
                          settings.tmap_route_url)
    if weather is None and settings.weather != "off":
        from server.weather import make_weather
        weather = make_weather(settings.weather, service_key=settings.kma_asos_key,
                               stations_file=settings.kma_stations_file)
    verifier = None
    if settings.auth_mode == "firebase":
        from server.auth import FirebaseVerifier
        verifier = FirebaseVerifier(settings.firebase_credentials)
    app.state.settings = settings
    app.state.storage = storage
    app.state.verifier = verifier
    app.state.engine_load_s = load_s
    app.state.service = TripService(engine, storage, tmap, require_consent=settings.require_consent,
                                    weather=weather)


def create_app(settings: Settings | None = None, *, engine=None, storage=None, tmap=None, weather=None) -> FastAPI:
    """시험에서는 engine·storage·tmap·weather를 직접 넣을 수 있다."""
    settings = settings or Settings.from_env()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        build_state(app, settings, engine, storage, tmap, weather)
        try:
            yield
        finally:
            # 서버가 직접 만든 저장소만 닫는다(PostgresStorage의 연결 풀). 시험에서 넣어 준 저장소는 시험이 닫는다.
            close = getattr(app.state.storage, "close", None)
            if storage is None and callable(close):
                try:
                    close()
                except Exception as exc:  # noqa: BLE001  종료 중 오류로 다른 정리가 막히지 않게
                    log_unexpected(exc, "storage.close")

    app = FastAPI(title="Journey 경로 위험 리포트 API", version="0.1.0", lifespan=lifespan)
    app.include_router(router)

    @app.exception_handler(ApiError)
    async def _api_error(request: Request, exc: ApiError):
        return JSONResponse(status_code=exc.status, content=exc.body())

    @app.exception_handler(RequestValidationError)
    async def _validation(request: Request, exc: RequestValidationError):
        # 기본 응답은 잘못된 입력값(좌표 포함)을 그대로 돌려주므로 위치·종류만 보낸다.
        return JSONResponse(status_code=422, content=ApiError("invalid_request", validation_message(exc.errors())).body())

    @app.exception_handler(StarletteHTTPException)
    async def _http(request: Request, exc: StarletteHTTPException):
        code = {404: "not_found", 401: "unauthorized", 413: "payload_too_large"}.get(exc.status_code, "invalid_request")
        msg = "요청한 주소가 없어요. 경로를 확인하세요(예: /v1/health, API 목록은 /docs)." if exc.status_code == 404 else None
        return JSONResponse(status_code=exc.status_code, content=ApiError(code, msg, status=exc.status_code).body())

    @app.middleware("http")
    async def _unexpected(request: Request, call_next):
        # exception_handler(Exception)로 받으면 Starlette가 응답 뒤 예외를 다시 던져 uvicorn이 메시지째 로그에 남긴다.
        # 예외 메시지에 입력 좌표가 섞일 수 있으므로 여기서 잡아 종류·위치만 남기고 끝낸다.
        try:
            return await call_next(request)
        except Exception as exc:  # noqa: BLE001
            log_unexpected(exc, f"{request.method} {request.url.path}")
            return JSONResponse(status_code=500, content=ApiError("internal_error").body())

    return app


_handlers: list[logging.Handler] = [logging.StreamHandler()]
if os.environ.get("JOURNEY_LOG_FILE"):   # run/run_server.ps1이 run/logs/server.log로 지정(위치정보 점검용, run/check_log.py)
    _handlers.append(logging.FileHandler(os.environ["JOURNEY_LOG_FILE"], encoding="utf-8"))
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s", handlers=_handlers)


def __getattr__(name):
    # `uvicorn server.main:app`이 처음 접근할 때 환경 변수를 읽어 앱을 만든다(시험에서 import만 해도 엔진을 읽지 않게).
    if name == "app":
        global app
        app = create_app()
        return app
    raise AttributeError(name)
