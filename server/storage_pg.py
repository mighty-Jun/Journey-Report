"""PostgreSQL 저장소 (분담계획서 4.5, B 담당).

server/storage.py의 Storage 인터페이스를 PostgreSQL로 구현한다. STORAGE=postgres, DATABASE_URL=...로 켜면
make_storage가 이 클래스를 돌려준다. 서버의 다른 코드는 고치지 않는다.

- 테이블은 server/schema.sql (users, trips, reports). 시작할 때 IF NOT EXISTS로 만든다.
- 사용자·주행 id는 DB에서는 BIGSERIAL 정수, API·서버 코드에서는 문자열이다(server/README.md "B와 맞출 것").
  숫자가 아닌 id가 들어오면 '없는 것'으로 처리한다(오류 대신 None/False).
- 원본 GPS 점은 받지 않는다. 이 클래스에는 좌표를 받는 메서드가 없다(7.3).
- 날짜는 KST(+09:00)로 돌려준다. MemoryStorage와 같은 모양이 되게 하기 위해서다.

필요한 패키지: psycopg[binary,pool] (requirements.txt에 추가)
"""
from __future__ import annotations

from datetime import datetime
from pathlib import Path

from server.storage import KST

SCHEMA_SQL = Path(__file__).resolve().parent / "schema.sql"
_BIGINT_MAX = 9_223_372_036_854_775_807


def _id(value: str | int | None) -> int | None:
    """API에서 온 문자열 id → DB 정수 id. 형식이 틀리면 None."""
    if value is None:
        return None
    s = str(value).strip()
    if not s.isdigit() or len(s) > 19:
        return None
    n = int(s)
    return n if 0 < n <= _BIGINT_MAX else None


def _kst(d: datetime | None) -> datetime | None:
    return d.astimezone(KST) if d is not None else None


class PostgresStorage:
    kind = "postgres"

    def __init__(self, database_url: str | None, *, create_schema: bool = True, min_size: int = 1, max_size: int = 5):
        if not database_url:
            raise RuntimeError("STORAGE=postgres에는 DATABASE_URL이 필요합니다 (예: postgresql://journey:비밀번호@localhost:5432/journey)")
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool

        # FastAPI의 동기 경로는 스레드풀에서 돌므로 연결을 풀로 나눠 쓴다. 작업자 프로세스는 1개(서버 README).
        self._pool = ConnectionPool(database_url, min_size=min_size, max_size=max_size,
                                    kwargs={"row_factory": dict_row}, open=True)
        if create_schema:
            self.create_schema()

    # ------------------------------------------------------------------ 관리
    def create_schema(self) -> None:
        with self._pool.connection() as conn:
            conn.execute(SCHEMA_SQL.read_text(encoding="utf-8"))

    def close(self) -> None:
        self._pool.close()

    # ------------------------------------------------------------------ 사용자
    def get_or_create_user(self, firebase_uid: str) -> str:
        with self._pool.connection() as conn:
            # DO NOTHING이면 이미 있을 때 RETURNING이 비므로, 같은 값으로 갱신해 id를 받는다.
            row = conn.execute(
                "INSERT INTO users (firebase_uid) VALUES (%s) "
                "ON CONFLICT (firebase_uid) DO UPDATE SET firebase_uid = EXCLUDED.firebase_uid RETURNING id",
                (firebase_uid,)).fetchone()
        return str(row["id"])

    def get_consent(self, user_id: str) -> tuple[str | None, datetime | None]:
        uid = _id(user_id)
        if uid is None:
            return None, None
        with self._pool.connection() as conn:
            row = conn.execute("SELECT consent_version, consent_at FROM users WHERE id = %s", (uid,)).fetchone()
        if row is None:
            return None, None
        return row["consent_version"], _kst(row["consent_at"])

    def set_consent(self, user_id: str, version: str) -> datetime:
        uid = _id(user_id)
        with self._pool.connection() as conn:
            row = conn.execute(
                "UPDATE users SET consent_version = %s, consent_at = now() WHERE id = %s RETURNING consent_at",
                (version, uid)).fetchone()
        if row is None:   # MemoryStorage도 없는 사용자면 KeyError
            raise KeyError(user_id)
        return _kst(row["consent_at"])

    def delete_user(self, user_id: str) -> None:
        uid = _id(user_id)
        if uid is None:
            return
        with self._pool.connection() as conn:
            conn.execute("DELETE FROM users WHERE id = %s", (uid,))   # trips·reports는 ON DELETE CASCADE

    # ------------------------------------------------------------------ 주행·리포트
    def save_trip(self, user_id: str, *, started_at: datetime, ended_at: datetime, distance_m: float,
                  link_ids: list[int], network_version: str) -> str:
        with self._pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO trips (user_id, started_at, ended_at, distance_m, link_ids, network_version) "
                "VALUES (%s, %s, %s, %s, %s::bigint[], %s) RETURNING id",
                (_id(user_id), started_at, ended_at, float(distance_m), [int(x) for x in link_ids],
                 network_version)).fetchone()
        return str(row["id"])

    def save_report(self, trip_id: str, *, engine_version: str, schema_version: int, body: dict) -> str:
        from psycopg.types.json import Jsonb

        with self._pool.connection() as conn:
            row = conn.execute(
                "INSERT INTO reports (trip_id, engine_version, schema_version, body) VALUES (%s, %s, %s, %s) RETURNING id",
                (_id(trip_id), engine_version, int(schema_version), Jsonb(body))).fetchone()
        return str(row["id"])

    def list_trips(self, user_id: str) -> list[dict]:
        uid = _id(user_id)
        if uid is None:
            return []
        with self._pool.connection() as conn:
            rows = conn.execute(
                """
                SELECT t.id, t.started_at, t.ended_at, t.distance_m, t.created_at,
                       r.engine_version,
                       CASE WHEN jsonb_typeof(r.body -> 'sections') = 'array'
                            THEN jsonb_array_length(r.body -> 'sections') ELSE 0 END AS n_sections
                FROM trips t
                LEFT JOIN LATERAL (
                    SELECT engine_version, body FROM reports WHERE trip_id = t.id ORDER BY id DESC LIMIT 1
                ) r ON true
                WHERE t.user_id = %s
                ORDER BY t.started_at DESC, t.id DESC
                """, (uid,)).fetchall()
        return [{"trip_id": str(r["id"]), "started_at": _kst(r["started_at"]), "ended_at": _kst(r["ended_at"]),
                 "distance_m": r["distance_m"], "n_sections": r["n_sections"],
                 "engine_version": r["engine_version"], "created_at": _kst(r["created_at"])} for r in rows]

    def get_trip(self, user_id: str, trip_id: str) -> dict | None:
        uid, tid = _id(user_id), _id(trip_id)
        if uid is None or tid is None:
            return None
        with self._pool.connection() as conn:
            t = conn.execute(
                "SELECT id, started_at, ended_at, distance_m, network_version, created_at, link_ids "
                "FROM trips WHERE id = %s AND user_id = %s", (tid, uid)).fetchone()
            if t is None:   # 없거나 남의 주행
                return None
            reports = conn.execute(
                "SELECT engine_version, body, created_at FROM reports WHERE trip_id = %s ORDER BY id", (tid,)).fetchall()
        return {"trip_id": str(t["id"]), "started_at": _kst(t["started_at"]), "ended_at": _kst(t["ended_at"]),
                "distance_m": t["distance_m"], "network_version": t["network_version"],
                "created_at": _kst(t["created_at"]), "link_ids": [int(x) for x in t["link_ids"]],
                "report": reports[-1]["body"] if reports else None,
                "reports": [{"engine_version": r["engine_version"], "created_at": _kst(r["created_at"])} for r in reports]}

    def delete_trip(self, user_id: str, trip_id: str) -> bool:
        uid, tid = _id(user_id), _id(trip_id)
        if uid is None or tid is None:
            return False
        with self._pool.connection() as conn:
            row = conn.execute("DELETE FROM trips WHERE id = %s AND user_id = %s RETURNING id", (tid, uid)).fetchone()
        return row is not None   # reports는 ON DELETE CASCADE
