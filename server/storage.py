"""저장 인터페이스 (분담계획서 4.5, B 담당).

업로드 API(A)는 이 인터페이스만 부른다. B는 같은 메서드로 PostgreSQL 구현(PostgresStorage)을 만들어
STORAGE=postgres일 때 make_storage가 그것을 돌려주게 하면 된다. 서버의 다른 코드는 고칠 필요가 없다.

저장하는 것: 사용자, 주행(링크 ID 열·시작·종료 시각·거리·도로망 버전), 리포트(엔진 버전별 여러 개).
저장하지 않는 것: 원본 GPS 점, 미리보기 결과. 이 인터페이스에는 좌표를 받는 메서드가 없다.

MemoryStorage는 DB가 붙기 전 개발용이다. 프로세스 메모리에만 있고 재시작하면 사라진다.
"""
from __future__ import annotations

import copy
import threading
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone
from typing import Protocol

KST = timezone(timedelta(hours=9))


def now() -> datetime:
    return datetime.now(KST)


class Storage(Protocol):
    kind: str

    def get_or_create_user(self, firebase_uid: str) -> str: ...
    def get_consent(self, user_id: str) -> tuple[str | None, datetime | None]: ...
    def set_consent(self, user_id: str, version: str) -> datetime: ...
    def delete_user(self, user_id: str) -> None: ...

    def save_trip(self, user_id: str, *, started_at: datetime, ended_at: datetime, distance_m: float,
                  link_ids: list[int], network_version: str) -> str: ...
    def save_report(self, trip_id: str, *, engine_version: str, schema_version: int, body: dict) -> str: ...
    def list_trips(self, user_id: str) -> list[dict]: ...
    def get_trip(self, user_id: str, trip_id: str) -> dict | None: ...
    def delete_trip(self, user_id: str, trip_id: str) -> bool: ...


@dataclass
class _Trip:
    id: str
    user_id: str
    started_at: datetime
    ended_at: datetime
    distance_m: float
    link_ids: list[int]
    network_version: str
    created_at: datetime
    reports: list[dict] = field(default_factory=list)   # {id, engine_version, schema_version, body, created_at}


class MemoryStorage:
    kind = "memory"

    def __init__(self):
        self._lock = threading.Lock()
        self._users: dict[str, dict] = {}      # user_id → {firebase_uid, created_at, consent_version, consent_at}
        self._uid_index: dict[str, str] = {}   # firebase_uid → user_id
        self._trips: dict[str, _Trip] = {}

    # ---- 사용자
    def get_or_create_user(self, firebase_uid: str) -> str:
        with self._lock:
            uid = self._uid_index.get(firebase_uid)
            if uid is None:
                uid = uuid.uuid4().hex
                self._users[uid] = {"firebase_uid": firebase_uid, "created_at": now(), "consent_version": None, "consent_at": None}
                self._uid_index[firebase_uid] = uid
            return uid

    def get_consent(self, user_id: str):
        u = self._users.get(user_id) or {}
        return u.get("consent_version"), u.get("consent_at")

    def set_consent(self, user_id: str, version: str) -> datetime:
        with self._lock:
            t = now()
            self._users[user_id].update(consent_version=version, consent_at=t)
            return t

    def delete_user(self, user_id: str) -> None:
        with self._lock:
            u = self._users.pop(user_id, None)
            if u:
                self._uid_index.pop(u["firebase_uid"], None)
            for tid in [t.id for t in self._trips.values() if t.user_id == user_id]:
                del self._trips[tid]   # 사용자 삭제 시 주행·리포트 함께 삭제

    # ---- 주행·리포트
    def save_trip(self, user_id, *, started_at, ended_at, distance_m, link_ids, network_version) -> str:
        with self._lock:
            tid = uuid.uuid4().hex
            self._trips[tid] = _Trip(tid, user_id, started_at, ended_at, float(distance_m), [int(x) for x in link_ids],
                                     network_version, now())
            return tid

    def save_report(self, trip_id, *, engine_version, schema_version, body) -> str:
        with self._lock:
            rid = uuid.uuid4().hex
            self._trips[trip_id].reports.append({"id": rid, "engine_version": engine_version, "schema_version": schema_version,
                                                 "body": copy.deepcopy(body), "created_at": now()})
            return rid

    def list_trips(self, user_id: str) -> list[dict]:
        out = []
        for t in sorted((t for t in self._trips.values() if t.user_id == user_id), key=lambda t: t.started_at, reverse=True):
            latest = t.reports[-1] if t.reports else None
            out.append({"trip_id": t.id, "started_at": t.started_at, "ended_at": t.ended_at, "distance_m": t.distance_m,
                        "n_sections": len(latest["body"].get("sections", [])) if latest else 0,
                        "engine_version": latest["engine_version"] if latest else None, "created_at": t.created_at})
        return out

    def get_trip(self, user_id: str, trip_id: str) -> dict | None:
        t = self._trips.get(trip_id)
        if t is None or t.user_id != user_id:
            return None
        return {"trip_id": t.id, "started_at": t.started_at, "ended_at": t.ended_at, "distance_m": t.distance_m,
                "network_version": t.network_version, "created_at": t.created_at, "link_ids": list(t.link_ids),
                "report": copy.deepcopy(t.reports[-1]["body"]) if t.reports else None,
                "reports": [{"engine_version": r["engine_version"], "created_at": r["created_at"]} for r in t.reports]}

    def delete_trip(self, user_id: str, trip_id: str) -> bool:
        with self._lock:
            t = self._trips.get(trip_id)
            if t is None or t.user_id != user_id:
                return False
            del self._trips[trip_id]
            return True


def make_storage(kind: str, database_url: str | None = None) -> Storage:
    if kind == "memory":
        return MemoryStorage()
    if kind == "postgres":
        try:
            from server.storage_pg import PostgresStorage  # B가 작성
        except ImportError as e:
            raise RuntimeError("STORAGE=postgres 구현(server/storage_pg.py)이 아직 없습니다") from e
        return PostgresStorage(database_url)
    raise ValueError(kind)
