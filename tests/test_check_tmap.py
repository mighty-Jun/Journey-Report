"""run/check_tmap.py 시험 (실제 TMAP은 부르지 않는다)."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("check_tmap", ROOT / "run" / "check_tmap.py")
check_tmap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(check_tmap)

RESP = {"features": [
    {"geometry": {"type": "Point", "coordinates": [126.95, 37.31]}, "properties": {"totalTime": 240, "totalDistance": 1500}},
    {"geometry": {"type": "LineString", "coordinates": [[126.953987, 37.314533], [126.951, 37.317], [126.948, 37.3201]]},
     "properties": {}}]}


@pytest.fixture
def env(monkeypatch, tmp_path):
    monkeypatch.setenv("TMAP_APPKEY", "TEST-KEY-123")
    monkeypatch.setenv("TMAP_QUOTA_FILE", str(tmp_path / "quota.json"))
    return tmp_path


def test_check_tmap_ok(env, capsys):
    sent = {}

    def post(url, headers, body, timeout):
        sent.update(headers=headers, body=body)
        return RESP

    assert check_tmap.main([], post=post) == 0
    out = capsys.readouterr().out
    assert "확인 통과" in out and "1/800" in out
    assert "TEST-KEY-123" not in out and "37.31" not in out and "126.95" not in out   # 키·좌표를 찍지 않는다
    assert sent["headers"]["appKey"] == "TEST-KEY-123" and sent["body"]["reqCoordType"] == "WGS84GEO"
    assert json.loads((env / "quota.json").read_text(encoding="utf-8"))["count"] == 1   # 서버와 같은 카운터에 더함


def test_check_tmap_missing_fields(env, capsys):
    resp = {"features": [RESP["features"][1]]}
    assert check_tmap.main([], post=lambda *a: resp) == 1
    assert "확인 필요" in capsys.readouterr().out


def test_check_tmap_http_error(env, capsys):
    from server.errors import ApiError

    def post(*a):
        raise ApiError("tmap_failed", "TMAP 응답 401")
    assert check_tmap.main([], post=post) == 1
    assert "401" in capsys.readouterr().out


def test_check_tmap_dry_run_without_key(monkeypatch, capsys):
    monkeypatch.delenv("TMAP_APPKEY", raising=False)
    monkeypatch.setenv("TMAP_APPKEY_FILE", "nonexistent.txt")
    assert check_tmap.main(["--dry-run"]) == 0
    assert "키: 없음" in capsys.readouterr().out
