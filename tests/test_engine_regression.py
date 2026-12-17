"""엔진 교체 회귀 시험 도구(tests/tools/engine_regression.py) 시험. 가짜 엔진만 쓴다."""
import json
import time

import pytest

pytest.importorskip("jsonschema")

from engine.fake import FakeEngine  # noqa: E402
from tests.tools import engine_regression as er  # noqa: E402

GPX = b"""<?xml version="1.0"?><gpx version="1.1" xmlns="http://www.topografix.com/GPX/1/1"><trk><trkseg>
<trkpt lat="37.275123" lon="127.009211"><time>2026-11-20T23:10:01Z</time></trkpt>
<trkpt lat="37.276123" lon="127.010211"><time>2026-11-20T23:10:02Z</time></trkpt>
</trkseg></trk></gpx>"""


@pytest.fixture
def trip_dir(tmp_path, trip_upload):
    d = tmp_path / "trips"
    d.mkdir()
    (d / "trip01.json").write_text(json.dumps(trip_upload), encoding="utf-8")
    (d / "trip02.gpx").write_bytes(GPX)
    (d / "memo.txt").write_text("무시", encoding="utf-8")
    return d


class BrokenSchemaEngine(FakeEngine):
    version = "broken"

    def report(self, link_ids, **kw):
        r = super().report(link_ids, **kw)
        del r["summary"]
        return r


class CrashEngine(FakeEngine):
    version = "crash"

    def match(self, points):
        raise ValueError(f"좌표 {points[0]['lat']},{points[0]['lon']}에서 실패")   # 메시지에 좌표가 섞인 예외


class SlowEngine(FakeEngine):
    version = "slow"

    def report(self, link_ids, **kw):
        time.sleep(0.6)
        return super().report(link_ids, **kw)


def test_load_trips_reads_json_and_gpx(trip_dir):
    trips = er.load_trips([trip_dir])
    assert [n for n, _ in trips] == ["trip01", "trip02"]
    assert len(trips[1][1]["points"]) == 2 and trips[1][1]["started_at"] is not None


def test_run_and_same_engine_has_no_problems(trip_dir):
    res = er.run_engine(FakeEngine(), er.load_trips([trip_dir]), load_s=0.0)
    assert all(x["ok"] for x in res["trips"].values()), res
    rows, problems = er.diff(res, res)
    assert problems == [] and len(rows) == 2 and not any(r["match_changed"] for r in rows)
    assert "문제 없음" in er.format_diff(res, res, rows, problems)


def test_result_has_no_coordinates_or_link_ids(trip_dir, trip_upload):
    res = er.run_engine(FakeEngine(), er.load_trips([trip_dir]))
    text = json.dumps(res, ensure_ascii=False)
    for p in trip_upload["points"]:
        assert str(p["lat"]) not in text and str(p["lon"]) not in text
    assert "37.275123" not in text
    from engine.fake import FIXED_LINK_IDS
    assert not any(str(x) in text for x in FIXED_LINK_IDS)   # 링크 ID 열도 남기지 않는다(해시만)


def test_schema_break_is_a_problem(trip_dir):
    trips = er.load_trips([trip_dir])
    a, b = er.run_engine(FakeEngine(), trips), er.run_engine(BrokenSchemaEngine(), trips)
    _, problems = er.diff(a, b)
    assert len(problems) == 2 and all("스키마" in p for p in problems)


def test_crash_recorded_without_message(trip_dir):
    trips = er.load_trips([trip_dir])
    b = er.run_engine(CrashEngine(), trips)
    assert {x["error"] for x in b["trips"].values()} == {"exception:ValueError"}
    assert "37.27" not in json.dumps(b)
    _, problems = er.diff(er.run_engine(FakeEngine(), trips), b)
    assert len(problems) == 2


def test_slowdown_is_a_problem(trip_dir):
    trips = er.load_trips([trip_dir])[:1]
    a, b = er.run_engine(FakeEngine(), trips), er.run_engine(SlowEngine(), trips)
    _, problems = er.diff(a, b, max_slowdown=2.0)
    assert any("배 초과" in p for p in problems)
    _, problems = er.diff(a, b, max_slowdown=1e9, max_seconds=0.1)
    assert any("상한" in p for p in problems)


def test_missing_trip_is_a_problem():
    a = {"engine_version": "a", "network_version": "n", "trips": {"t1": {"ok": True}}}
    b = {"engine_version": "b", "network_version": "n", "trips": {}}
    _, problems = er.diff(a, b)
    assert problems and "한쪽" in problems[0]


def test_cli_run_and_diff(trip_dir, tmp_path, capsys):
    out = tmp_path / "regress" / "fake.json"
    assert er.main(["run", "--engine", "fake", "--trips", str(trip_dir), "--out", str(out)]) == 0
    assert json.loads(out.read_text(encoding="utf-8"))["engine_version"] == "fake"
    assert er.main(["diff", str(out), str(out)]) == 0
    assert "문제 없음" in capsys.readouterr().out
