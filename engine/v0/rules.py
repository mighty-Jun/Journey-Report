"""무거운 라이브러리 없이 시험할 수 있는 순수 규칙 (데모 route_report.py와 같은 계산)."""
from __future__ import annotations


def segments(flag, lengths, max_gap_m: float = 300.0) -> list[tuple[int, int]]:
    """경로 순서의 위험 표시(flag)를 구간으로 묶는다 (데모 283~296행).

    표시된 링크에서 시작해, 다음 표시 링크까지 사이의 비표시 링크 길이 합이 max_gap_m 이하이면 같은 구간으로 잇는다.
    반환: (시작 위치, 끝 위치) 목록. 끝 위치는 마지막 표시 링크.
    """
    segs, i, n = [], 0, len(flag)
    while i < n:
        if flag[i]:
            j, gap, k = i, 0, i + 1
            while k < n and gap <= max_gap_m:
                if flag[k]:
                    j, gap = k, 0
                else:
                    gap += lengths[k]
                k += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    return segs
