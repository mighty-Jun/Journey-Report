"""engine/v0/constants.py가 scripts/ml/risk_core.py의 상수와 같은지 확인한다.

risk_core.py는 import하면 data/·models/ 폴더를 만들고 pyogrio를 불러오므로 실행하지 않고 원문(AST)만 읽는다.
모델 담당이 risk_core.py의 TYPES·CTX·ROAD_CLASS를 바꾸면 이 시험이 깨져 엔진 사본도 고치게 된다.
"""
import ast
from pathlib import Path

import pytest

from engine.v0 import constants

RISK_CORE = Path(__file__).resolve().parents[1] / "scripts" / "ml" / "risk_core.py"


def _literals(path: Path) -> dict:
    out = {}
    for node in ast.parse(path.read_text(encoding="utf-8")).body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            try:
                out[node.targets[0].id] = ast.literal_eval(node.value)
            except ValueError:
                pass
    return out


@pytest.mark.skipif(not RISK_CORE.exists(), reason="risk_core.py 없음(엔진만 배포한 환경)")
@pytest.mark.parametrize("name", ["TYPES", "CTX", "ROAD_CLASS"])
def test_constants_match_risk_core(name):
    src = _literals(RISK_CORE)
    assert name in src, f"risk_core.py에서 {name}을 찾지 못했습니다"
    assert getattr(constants, name) == src[name]
