"""5단계: 서버 로그에 원본 좌표가 남지 않았는지 점검 (분담계획서 7.3).

  python run\\check_log.py run\\logs\\server.log

한국 범위의 위도(33~39)·경도(124~132) 모양 숫자(소수점 4자리 이상)를 찾는다. 찾으면 줄 번호와 함께 보여 준다.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

COORD = re.compile(r"(?<![\d.])(3[3-9]\.\d{4,}|1(2[4-9]|3[0-2])\.\d{4,})(?![\d])")


def main():
    if len(sys.argv) != 2:
        sys.exit("사용법: python run\\check_log.py <로그 파일>")
    path = Path(sys.argv[1])
    if not path.exists():
        sys.exit(f"✗ 로그 파일이 없습니다: {path} (run\\run_server.ps1로 서버를 띄웠는지 확인)")
    hits = []
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    for no, line in enumerate(lines, 1):
        if COORD.search(line):
            hits.append((no, line))
    print(f"{path}: {len(lines)}줄 검사")
    if hits:
        print(f"✗ 좌표로 보이는 값이 {len(hits)}줄에 있습니다:")
        for no, line in hits[:20]:
            print(f"  {no}: {COORD.sub('<좌표>', line)[:160]}")
        print("어느 코드가 찍었는지 확인해 지워야 합니다(서버 담당).")
        sys.exit(1)
    print("✓ 좌표로 보이는 값 없음")


if __name__ == "__main__":
    main()
