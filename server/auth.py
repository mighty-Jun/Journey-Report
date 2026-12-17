"""인증 (분담계획서 4.4, 토큰 검증 구현은 B 담당).

- AUTH_MODE=dev: 토큰을 보지 않고 고정 사용자(DEV_USER)를 쓴다. 헤더 X-Dev-User로 다른 사용자를 흉내 낼 수 있다.
- AUTH_MODE=firebase: Authorization: Bearer <Firebase ID 토큰>을 firebase-admin으로 검증하고 uid를 쓴다.
서버 내부 사용자 id는 저장소의 users 테이블 id다(firebase_uid와 다르다).
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from server.errors import ApiError


@dataclass(frozen=True)
class User:
    id: str            # 저장소의 사용자 id
    firebase_uid: str


class FirebaseVerifier:
    def __init__(self, credentials_path: str | None = None):
        import firebase_admin
        from firebase_admin import auth, credentials

        if not firebase_admin._apps:
            cred = credentials.Certificate(credentials_path) if credentials_path else credentials.ApplicationDefault()
            firebase_admin.initialize_app(cred)
        self._auth = auth

    def __call__(self, token: str) -> str:
        try:
            return self._auth.verify_id_token(token)["uid"]
        except Exception:   # 만료·위조·형식 오류 모두 401
            raise ApiError("unauthorized", "로그인 정보가 올바르지 않거나 만료됐어요.") from None


def resolve_user(*, auth_mode: str, dev_user: str, storage, verifier: Callable[[str], str] | None,
                 authorization: str | None, dev_header: str | None) -> User:
    if auth_mode == "dev":
        uid = (dev_header or "").strip() or dev_user
    else:
        if not authorization or not authorization.lower().startswith("bearer "):
            raise ApiError("unauthorized")
        uid = verifier(authorization.split(" ", 1)[1].strip())
    return User(id=storage.get_or_create_user(uid), firebase_uid=uid)
