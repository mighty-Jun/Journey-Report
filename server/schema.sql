-- Journey 서비스 DB 스키마 (분담계획서 4.5, B 담당)
-- PostgresStorage가 시작할 때 이 파일을 실행한다. 모두 IF NOT EXISTS라 여러 번 실행해도 안전하다.
--
-- 저장하지 않는 것: 원본 GPS 점, 미리보기 결과 (분담계획서 7.3·7.4).
-- 이 스키마에는 위도·경도를 담는 열이 없다.

CREATE TABLE IF NOT EXISTS users (
    id              BIGSERIAL PRIMARY KEY,
    firebase_uid    TEXT        NOT NULL UNIQUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    consent_version TEXT,
    consent_at      TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS trips (
    id              BIGSERIAL PRIMARY KEY,
    user_id         BIGINT      NOT NULL REFERENCES users(id) ON DELETE CASCADE,   -- 사용자 삭제 시 함께 삭제
    started_at      TIMESTAMPTZ NOT NULL,
    ended_at        TIMESTAMPTZ NOT NULL,
    distance_m      DOUBLE PRECISION NOT NULL,
    link_ids        BIGINT[]    NOT NULL,   -- 표준노드링크 LINK_ID(10자리)라 int4를 넘을 수 있다
    network_version TEXT        NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS reports (
    id              BIGSERIAL PRIMARY KEY,
    trip_id         BIGINT      NOT NULL REFERENCES trips(id) ON DELETE CASCADE,   -- 주행 삭제 시 함께 삭제
    engine_version  TEXT        NOT NULL,
    schema_version  INTEGER     NOT NULL,
    body            JSONB       NOT NULL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- 내 주행 목록(최근순), 주행별 최신 리포트
CREATE INDEX IF NOT EXISTS trips_user_started_idx ON trips (user_id, started_at DESC);
CREATE INDEX IF NOT EXISTS reports_trip_id_idx    ON reports (trip_id, id DESC);
