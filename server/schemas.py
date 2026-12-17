"""요청 본문 모델 (분담계획서 4.2). 응답 리포트는 엔진이 만든 dict를 그대로 보낸다(contracts/report.schema.json)."""
from __future__ import annotations

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field


class Point(BaseModel):
    model_config = ConfigDict(extra="ignore")
    t: int = Field(description="측정 시각, Unix 밀리초")
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)
    acc: float | None = Field(default=None, ge=0, description="수평 정확도(m)")
    spd: float | None = Field(default=None, ge=0, description="속도(m/s)")
    hdg: float | None = Field(default=None, ge=0, le=360, description="진행 방향(도)")


class TripUpload(BaseModel):
    model_config = ConfigDict(extra="ignore")
    started_at: datetime
    ended_at: datetime
    source: str = "app"
    points: list[Point]


class LatLon(BaseModel):
    lat: float = Field(ge=-90, le=90)
    lon: float = Field(ge=-180, le=180)


class PreviewRequest(BaseModel):
    origin: LatLon
    dest: LatLon


class ConsentRequest(BaseModel):
    version: str = Field(min_length=1, max_length=40, description="동의 문구 버전, 예: 2026-11-v1")
