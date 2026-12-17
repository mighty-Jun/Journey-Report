"""2단계: 설치 확인. python run\\check_install.py

server/requirements.txt와 engine/requirements-v0.txt를 읽어, 설치된 버전과 요구 버전을 나란히 보여 준다.
엔진 패키지는 shapely가 설치돼 있을 때(= setup.ps1 -WithEngine)만 검사한다.
"""
from __future__ import annotations

import re
import sys
from importlib import metadata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ENGINE_PY = (3, 14)


def parse(req: Path):
    for line in req.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line:
            continue
        m = re.match(r"^([A-Za-z0-9_.\-]+)(\[[^\]]*\])?\s*(==|>=)?\s*([^\s;]*)", line)
        if m:
            yield m.group(1), m.group(3), m.group(4)


def ver_tuple(v: str):
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def check(req: Path, optional: set[str] = frozenset()) -> int:
    bad = 0
    for name, op, want in parse(req):
        try:
            have = metadata.version(name)
        except metadata.PackageNotFoundError:
            have = None
        if have is None:
            ok = name in optional
            mark = "△" if ok else "✗"
            note = "없음(선택)" if ok else "없음"
        elif op == "==":
            ok = have == want
            mark, note = ("✓" if ok else "✗"), have
        elif op == ">=":
            ok = ver_tuple(have) >= ver_tuple(want)
            mark, note = ("✓" if ok else "✗"), have
        else:
            ok, mark, note = True, "✓", have
        want_s = f"{op}{want}" if op else "(버전 무관)"
        print(f"  {mark} {name:<18} 설치 {note:<12} 요구 {want_s}")
        bad += 0 if ok else 1
    return bad


def main():
    print(f"Python {sys.version.split()[0]}  ({sys.executable})")
    print("\n[서버] server/requirements.txt")
    bad = check(ROOT / "server/requirements.txt", optional={"firebase-admin", "psutil"})

    try:
        metadata.version("shapely")
        has_engine = True
    except metadata.PackageNotFoundError:
        has_engine = False
    if has_engine:
        print("\n[엔진 v0] engine/requirements-v0.txt")
        if sys.version_info[:2] != ENGINE_PY:
            print(f"  ✗ Python {ENGINE_PY[0]}.{ENGINE_PY[1]}이 필요합니다(모델 담당 PC와 같은 버전)")
            bad += 1
        bad += check(ROOT / "engine/requirements-v0.txt")
    else:
        print("\n[엔진 v0] 설치 안 됨 → 가짜 엔진만 가능 (엔진까지: .\\run\\setup.ps1 -WithEngine)")

    print()
    if bad:
        print(f"✗ 맞지 않는 항목 {bad}개. 위 ✗ 줄을 고친 뒤 다시 실행하세요.")
        sys.exit(1)
    print("설치 확인 통과")


if __name__ == "__main__":
    main()
