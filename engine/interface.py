"""서버 ↔ 엔진 계약 (docs/plan/서버앱_분담계획.md 4.1절).

서버는 이 파일의 세 가지(Engine, EngineError, load_engine)만 쓴다. 엔진 내부 모듈을 직접 import하지 않는다.

엔진이 지킬 것
- DB·네트워크·로그인을 모른다. 입력과 자기 데이터 파일만으로 결과를 낸다.
- 여러 요청이 동시에 불러도 되도록 요청 처리 중에 내부 상태를 바꾸지 않는다.
- 링크는 표준노드링크 LINK_ID(10자리 정수)로 주고받는다. 내부 행 번호는 밖으로 내보내지 않는다.
- 오류 메시지에 좌표를 넣지 않는다(서버가 메시지를 응답·로그에 쓸 수 있다).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from datetime import datetime
from pathlib import Path

ENGINE_ERROR_CODES = ("too_short", "match_failed")


class EngineError(Exception):
    """엔진이 입력을 처리할 수 없을 때. code는 ENGINE_ERROR_CODES 중 하나."""

    def __init__(self, code: str, message: str = ""):
        if code not in ENGINE_ERROR_CODES:
            raise ValueError(f"알 수 없는 엔진 오류 코드: {code}")
        super().__init__(message or code)
        self.code = code
        self.message = message or code


class Engine(ABC):
    version: str = "unknown"          # 예: "fake", "v0-2026.11", "v1-2026.12"
    network_version: str = "unknown"  # 표준노드링크 배포본, 예: "2026-09-14"

    @abstractmethod
    def match(self, points: list[dict]) -> list[int]:
        """GPS 점(분담계획서 4.2 형식: t, lat, lon, acc?, spd?, hdg?) → 지나간 도로 링크의 LINK_ID 열(지나간 순서)."""

    @abstractmethod
    def report(self, link_ids: list[int], *, started_at: datetime | None = None, ended_at: datetime | None = None,
               context: dict | None = None) -> dict:
        """링크열 → 리포트 JSON(4.3 형식, contracts/report.schema.json). context는 날씨 등 추가 정보(v0는 무시)."""


def load_engine(kind: str, data_dir: Path | str | None = None) -> Engine:
    """kind: "fake" | "v0" | "v1". data_dir: 엔진 데이터 루트(ENGINE_DATA_DIR)."""
    kind = (kind or "fake").strip().lower()
    if kind == "fake":
        from engine.fake import FakeEngine
        return FakeEngine()
    if data_dir is None:
        raise ValueError(f"ENGINE={kind}에는 ENGINE_DATA_DIR이 필요합니다")
    data_dir = Path(data_dir)
    if kind == "v0":
        from engine.v0.engine import EngineV0
        return EngineV0(data_dir)
    if kind == "v1":
        from engine.v1.engine import EngineV1  # 모델 담당이 전달(분담계획서 8절)
        return EngineV1(data_dir)
    raise ValueError(f"알 수 없는 ENGINE 값: {kind}")
