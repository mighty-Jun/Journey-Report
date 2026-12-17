"""모델 교체 재분석 시연(run/demo_reanalyze.py)과 서버 종료 처리 시험.

"서버 재시작 + 엔진 교체"는 같은 저장소 객체를 두 앱에 차례로 넣어 흉내 낸다(PostgreSQL 실제 재시작은
tests/test_persistence_pg.py). 가짜 엔진만 쓴다.
"""
import copy
import importlib.util
from pathlib import Path

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient  # noqa: E402

from engine.fake import FakeEngine  # noqa: E402
from server.config import Settings  # noqa: E402
from server.main import create_app  # noqa: E402
from server.storage import MemoryStorage  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("demo_reanalyze", ROOT / "run" / "demo_reanalyze.py")
demo = importlib.util.module_from_spec(spec)
spec.loader.exec_module(demo)


class FakeEngineV1(FakeEngine):
    """'개선된 모델' 흉내: 1번 구간 문장 변경, 2번 구간 제외, 새 구간 추가, 도로망 배포본도 바뀜."""
    version = "fake-v1"
    network_version = "2027-01-01"

    def report(self, link_ids, **kw):
        rep = super().report(link_ids, **kw)
        s1, s2 = rep["sections"]
        s1["sentences"][0] = {"kind": "risk", "text": "같은 도로 유형 중 km당 사고 위험이 상위 1% 안에 드는 구간이에요."}
        new = copy.deepcopy(s2)
        new.update(id="s2", rank=2, title="□□동 부근")
        rep["sections"] = [s1, new]
        rep["summary"]["headline"] = "주의 구간이 2곳 있어요. (개선 모델)"
        return rep


def client_call(c: TestClient, user="demo-user"):
    def call(method, path, body=None):
        r = c.request(method, path, json=body, headers={"X-Dev-User": user})
        try:
            return r.status_code, r.json()
        except ValueError:
            return r.status_code, r.text
    return call


def test_compare_reports_pure():
    a = FakeEngine().report([1])
    b = FakeEngineV1().report([1])
    c = demo.compare_reports(a, b)
    assert c["engine"] == ("fake", "fake-v1")
    assert c["added"] == ["□□동 부근"] and c["removed"] == ["△△동 부근"] and c["kept"] == ["○○동 부근"]
    assert c["changed"][0]["added"] == ["같은 도로 유형 중 km당 사고 위험이 상위 1% 안에 드는 구간이에요."]
    assert "주의 구간과 문장이 이전과 같아요." in demo.format_comparison(demo.compare_reports(a, a))


def test_demo_flow_across_engine_swap(trip_upload, tmp_path, capsys):
    storage = MemoryStorage()   # 재시작해도 남는 DB 역할
    trip_file = tmp_path / "trip01.json"
    import json
    trip_file.write_text(json.dumps(trip_upload), encoding="utf-8")

    with TestClient(create_app(Settings(), engine=FakeEngine(), storage=storage)) as c:   # 이전 엔진 서버
        assert demo.main(["--upload", str(trip_file)], call=client_call(c)) == 0
    tid = storage.list_trips(storage.get_or_create_user("demo-user"))[0]["trip_id"]

    with TestClient(create_app(Settings(), engine=FakeEngineV1(), storage=storage)) as c:   # 새 엔진으로 재시작
        assert demo.main([], call=client_call(c)) == 0   # --trip-id 없으면 가장 최근 주행
        out = capsys.readouterr().out
        assert "fake  →  fake-v1" in out and "+ □□동 부근" in out and "- △△동 부근" in out
        assert "상위 1%" in out and "보관된 리포트: fake → fake-v1" in out
        assert "도로망(2026-09-14)" in out              # 도로망이 바뀌면 서버가 붙이는 안내
        assert "저장소가 memory" in out                 # 시연은 postgres로 하라는 경고
        assert "37.27" not in out and "127.00" not in out   # 좌표는 출력하지 않는다

        trip = c.get(f"/v1/trips/{tid}", headers={"X-Dev-User": "demo-user"}).json()
        assert [r["engine_version"] for r in trip["reports"]] == ["fake", "fake-v1"]


def test_demo_errors(capsys):
    with TestClient(create_app(Settings(), engine=FakeEngine(), storage=MemoryStorage())) as c:
        assert demo.main([], call=client_call(c)) == 1
        assert "저장된 주행이 없어요" in capsys.readouterr().out
        assert demo.main(["--trip-id", "nope"], call=client_call(c)) == 1
        assert "찾지 못했어요" in capsys.readouterr().out


def test_demo_does_not_leak_other_users_trip(trip_upload, capsys):
    storage = MemoryStorage()
    with TestClient(create_app(Settings(), engine=FakeEngine(), storage=storage)) as c:
        tid = c.post("/v1/trips", json=trip_upload, headers={"X-Dev-User": "owner"}).json()["trip_id"]
        assert demo.main(["--trip-id", tid], call=client_call(c, user="someone-else")) == 1
    assert len(storage.get_trip(storage.get_or_create_user("owner"), tid)["reports"]) == 1   # 재분석되지 않음


# ---------------------------------------------------------------- 서버 종료 시 저장소 닫기
class ClosableStorage(MemoryStorage):
    kind = "closable"

    def __init__(self):
        super().__init__()
        self.closed = 0

    def close(self):
        self.closed += 1


def test_server_closes_storage_it_created(monkeypatch):
    made = ClosableStorage()
    import server.main as m
    monkeypatch.setattr(m, "make_storage", lambda kind, url=None: made)
    with TestClient(create_app(Settings(), engine=FakeEngine())) as c:
        assert c.get("/v1/health").json()["storage"] == "closable"
        assert made.closed == 0
    assert made.closed == 1


def test_server_leaves_injected_storage_open():
    s = ClosableStorage()
    with TestClient(create_app(Settings(), engine=FakeEngine(), storage=s)):
        pass
    assert s.closed == 0   # 넣어 준 쪽(시험)이 닫는다
