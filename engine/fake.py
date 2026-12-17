"""가짜 엔진. 데이터 파일 없이 첫날부터 서버·앱 개발에 쓴다(분담계획서 4.1).

- match: 입력 내용과 상관없이 고정 링크열. 단, 점이 2개 미만이면 too_short를 내서 앱이 오류 화면을 시험할 수 있게 한다.
- report: contracts/report.example.json을 그대로 돌려준다(engine_version, generated_at, duration_min만 채움).
  context={"fake_empty": True}이면 주의 구간 0개 리포트를 돌려준다("주의 구간 없음" 화면 시험용).
"""
from __future__ import annotations

import copy
import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from engine.interface import Engine, EngineError

KST = timezone(timedelta(hours=9))
CONTRACTS = Path(__file__).resolve().parents[1] / "contracts"
FIXED_LINK_IDS = [1820003301, 1820003302, 1820003401, 1820003502, 1820003503, 1820003601]


class FakeEngine(Engine):
    version = "fake"
    network_version = "2026-09-14"

    def __init__(self, example_path: Path | None = None):
        self._example = json.loads((example_path or CONTRACTS / "report.example.json").read_text(encoding="utf-8"))

    def match(self, points: list[dict]) -> list[int]:
        if len(points) < 2:
            raise EngineError("too_short", "GPS 점이 2개 미만입니다")
        return list(FIXED_LINK_IDS)

    def report(self, link_ids, *, started_at=None, ended_at=None, context=None) -> dict:
        if not link_ids:
            raise EngineError("too_short", "링크열이 비었습니다")
        rep = copy.deepcopy(self._example)
        rep["engine_version"] = self.version
        rep["generated_at"] = datetime.now(KST).isoformat(timespec="seconds")
        rep["summary"]["n_links"] = len(link_ids)
        if started_at and ended_at:
            rep["summary"]["duration_min"] = round((ended_at - started_at).total_seconds() / 60)
        else:
            rep["summary"]["duration_min"] = None
        if context and context.get("fake_empty"):
            rep["sections"] = []
            rep["summary"]["headline"] = "이번 경로에는 주의 구간이 없어요."
        return rep
