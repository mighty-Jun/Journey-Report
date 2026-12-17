"""API 경로 (분담계획서 4.4). 모든 경로는 /v1 아래.

인증이 필요 없는 것: /v1/health, /v1/map(데이터가 없는 정적 페이지), /v1/map/example.json(가짜 예시).
나머지는 current_user를 거친다.
"""
from __future__ import annotations

import json
import os
import time
from datetime import datetime
from pathlib import Path

from fastapi import APIRouter, Depends, File, Header, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response

from server.auth import User, resolve_user
from server.errors import ApiError
from server.gpx import GpxError, parse_gpx
from server.schemas import ConsentRequest, PreviewRequest, TripUpload

router = APIRouter(prefix="/v1")
STATIC = Path(__file__).resolve().parent / "static"
CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
STARTED = time.time()


def current_user(request: Request, authorization: str | None = Header(default=None),
                 x_dev_user: str | None = Header(default=None)) -> User:
    st = request.app.state
    return resolve_user(auth_mode=st.settings.auth_mode, dev_user=st.settings.dev_user, storage=st.storage,
                        verifier=st.verifier, authorization=authorization, dev_header=x_dev_user)


def _svc(request: Request):
    return request.app.state.service


def _iso(d: dict) -> dict:
    return {k: (v.isoformat() if isinstance(v, datetime) else v) for k, v in d.items()}


def _rss_mb() -> float | None:
    try:
        import psutil
        return round(psutil.Process(os.getpid()).memory_info().rss / 2**20, 1)
    except ImportError:
        pass
    try:
        with open("/proc/self/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


# ---------------------------------------------------------------- 상태
@router.get("/health")
def health(request: Request):
    st = request.app.state
    eng = st.service.engine
    return {"status": "ok", "engine_version": eng.version, "network_version": eng.network_version,
            "auth_mode": st.settings.auth_mode, "storage": st.storage.kind,
            "weather": getattr(st.service.weather, "kind", "off"),
            "uptime_s": round(time.time() - STARTED), "engine_load_s": st.engine_load_s, "rss_mb": _rss_mb(),
            "processing": st.service.stats.summary(),
            "tmap_quota": st.service.tmap.quota.status() if st.service.tmap else None}


# ---------------------------------------------------------------- 주행
@router.post("/trips")
def create_trip(body: TripUpload, request: Request, user: User = Depends(current_user)):
    st = request.app.state
    if len(body.points) > st.settings.max_points:
        raise ApiError("payload_too_large", f"GPS 점은 한 번에 {st.settings.max_points}개까지 받아요.")
    points = [p.model_dump(exclude_none=True) for p in body.points]
    started_at, ended_at = body.started_at, body.ended_at
    del body
    return _svc(request).analyze_trip(user.id, points=points, started_at=started_at, ended_at=ended_at)


@router.post("/trips/gpx")
async def create_trip_gpx(request: Request, file: UploadFile = File(...), user: User = Depends(current_user)):
    st = request.app.state
    data = await file.read(st.settings.max_gpx_bytes + 1)
    if len(data) > st.settings.max_gpx_bytes:
        raise ApiError("payload_too_large")
    try:
        points, started_at, ended_at = parse_gpx(data)
    except GpxError as e:
        raise ApiError("invalid_gpx", f"GPX 파일을 읽지 못했어요: {e}") from None
    del data
    if len(points) > st.settings.max_points:
        raise ApiError("payload_too_large", f"GPS 점은 한 번에 {st.settings.max_points}개까지 받아요.")
    # 엔진 계산은 CPU를 오래 쓰므로 이벤트 루프 밖(스레드풀)에서 돌린다.
    from starlette.concurrency import run_in_threadpool
    return await run_in_threadpool(_svc(request).analyze_trip, user.id, points=points, started_at=started_at,
                                   ended_at=ended_at, kind="gpx")


@router.get("/trips")
def list_trips(request: Request, user: User = Depends(current_user)):
    return {"trips": [_iso(t) for t in request.app.state.storage.list_trips(user.id)]}


@router.get("/trips/{trip_id}")
def get_trip(trip_id: str, request: Request, user: User = Depends(current_user)):
    trip = request.app.state.storage.get_trip(user.id, trip_id)
    if trip is None:
        raise ApiError("not_found")
    trip.pop("link_ids", None)   # 링크열도 경로 정보라 앱에는 보내지 않는다(재분석에만 씀)
    trip["reports"] = [_iso(r) for r in trip["reports"]]
    return _iso(trip)


@router.delete("/trips/{trip_id}", status_code=204)
def delete_trip(trip_id: str, request: Request, user: User = Depends(current_user)):
    if not request.app.state.storage.delete_trip(user.id, trip_id):
        raise ApiError("not_found")
    return Response(status_code=204)


@router.post("/trips/{trip_id}/reanalyze")
def reanalyze(trip_id: str, request: Request, user: User = Depends(current_user)):
    return _svc(request).reanalyze(user.id, trip_id)


# ---------------------------------------------------------------- 미리보기 (저장 안 함)
@router.post("/preview")
def preview(body: PreviewRequest, request: Request, user: User = Depends(current_user)):
    return _svc(request).preview((body.origin.lat, body.origin.lon), (body.dest.lat, body.dest.lon))


# ---------------------------------------------------------------- 계정
@router.post("/me/consent")
def consent(body: ConsentRequest, request: Request, user: User = Depends(current_user)):
    at = request.app.state.storage.set_consent(user.id, body.version)
    return {"consent_version": body.version, "consent_at": at.isoformat()}


@router.delete("/me", status_code=204)
def delete_me(request: Request, user: User = Depends(current_user)):
    request.app.state.storage.delete_user(user.id)
    return Response(status_code=204)


# ---------------------------------------------------------------- 지도 페이지
@router.get("/map", include_in_schema=True)
def map_page():
    return FileResponse(STATIC / "map.html", media_type="text/html; charset=utf-8")


@router.get("/map/example.json", include_in_schema=False)
def map_example():
    return JSONResponse(content=json.loads((CONTRACTS / "report.example.json").read_text(encoding="utf-8")))
