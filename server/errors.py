"""오류 형식 {"error": {"code": "...", "message": "..."}} (분담계획서 4.4).

위치정보 원칙(7.3): 응답과 로그 어디에도 입력 좌표가 나가면 안 된다.
- FastAPI 기본 422 응답은 잘못된 입력값을 그대로 돌려주므로, 위치(loc)와 오류 종류만 담은 형식으로 바꾼다.
- 예상하지 못한 예외는 예외 종류와 호출 위치(traceback 프레임)만 남기고, 예외 메시지는 남기지 않는다.
  예외 메시지에 입력값이 섞여 있을 수 있기 때문이다.
"""
from __future__ import annotations

import logging
import traceback

log = logging.getLogger("journey.server")

# code → 기본 HTTP 상태
STATUS = {
    "invalid_request": 422,
    "too_short": 422,
    "match_failed": 422,
    "invalid_gpx": 400,
    "payload_too_large": 413,
    "unauthorized": 401,
    "consent_required": 403,
    "not_found": 404,
    "quota_exceeded": 429,
    "tmap_failed": 502,
    "preview_unavailable": 503,
    "internal_error": 500,
}

MESSAGES = {
    "too_short": "주행이 너무 짧거나 GPS 점이 부족해요.",
    "match_failed": "주행 기록을 도로에 맞추지 못했어요.",
    "invalid_gpx": "GPX 파일을 읽지 못했어요.",
    "payload_too_large": "파일이나 요청이 너무 커요.",
    "unauthorized": "로그인이 필요해요.",
    "consent_required": "위치정보 수집·이용 동의가 필요해요.",
    "not_found": "기록을 찾지 못했어요.",
    "quota_exceeded": "오늘 미리보기 사용량을 모두 썼어요. 내일 다시 시도해 주세요.",
    "tmap_failed": "경로 정보를 받아오지 못했어요.",
    "preview_unavailable": "미리보기를 쓸 수 없는 서버 설정이에요.",
    "internal_error": "서버에서 오류가 났어요.",
}


class ApiError(Exception):
    def __init__(self, code: str, message: str | None = None, status: int | None = None):
        super().__init__(code)
        self.code = code
        self.message = message or MESSAGES.get(code, code)
        self.status = status or STATUS.get(code, 400)

    def body(self) -> dict:
        return {"error": {"code": self.code, "message": self.message}}


def validation_message(errors: list[dict]) -> str:
    """pydantic 오류 목록 → 위치·종류만 담은 문장. 'input'·'ctx' 값은 쓰지 않는다."""
    parts = []
    for e in errors[:5]:
        loc = ".".join(str(x) for x in e.get("loc", ()) if x != "body")
        parts.append(f"{loc or '본문'}: {e.get('type', 'invalid')}")
    more = f" 외 {len(errors) - 5}건" if len(errors) > 5 else ""
    return "요청 형식이 올바르지 않아요 (" + "; ".join(parts) + more + ")"


def log_unexpected(exc: BaseException, where: str) -> None:
    frames = "".join(traceback.format_tb(exc.__traceback__)[-6:])
    log.error("unexpected %s at %s\n%s", type(exc).__name__, where, frames)
