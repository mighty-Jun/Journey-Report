"""GPX 파일 → 업로드 점 형식(분담계획서 4.2). 표준 라이브러리만 쓴다.

- 트랙 점(trkpt)을 읽고, 없으면 경로 점(rtept)을 읽는다. 여러 트랙·세그먼트는 시간순으로 이어 붙인다.
- time이 있으면 t(Unix 밀리초)로 바꾼다. time이 하나도 없으면 t를 0, 1000, 2000…으로 채우고 시각은 None으로 둔다.
- GPX 1.0의 <speed>, Garmin 확장의 speed는 spd로 읽는다. 정확도·방향은 GPX에 표준 필드가 없어 비운다.
- 외부 엔티티(DTD)가 들어 있는 파일은 거부한다.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from datetime import datetime, timezone


class GpxError(ValueError):
    pass


def _local(tag: str) -> str:
    return tag.rsplit("}", 1)[-1]


def _parse_time(text: str | None) -> datetime | None:
    if not text:
        return None
    s = text.strip().replace("Z", "+00:00")
    try:
        dt = datetime.fromisoformat(s)
    except ValueError:
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def parse_gpx(data: bytes) -> tuple[list[dict], datetime | None, datetime | None]:
    """반환: (points, started_at, ended_at). 점은 {"t","lat","lon"[, "spd"]}."""
    head = data[:2048].lower()
    if b"<!doctype" in head or b"<!entity" in data.lower():
        raise GpxError("DTD·엔티티가 있는 GPX는 받지 않습니다")
    try:
        root = ET.fromstring(data)
    except ET.ParseError:
        raise GpxError("XML 형식이 아닙니다") from None
    if _local(root.tag) != "gpx":
        raise GpxError("GPX 파일이 아닙니다")

    raw = []
    for kind in ("trkpt", "rtept"):
        for el in root.iter():
            if _local(el.tag) != kind:
                continue
            try:
                lat, lon = float(el.attrib["lat"]), float(el.attrib["lon"])
            except (KeyError, ValueError):
                continue
            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                continue
            t, spd = None, None
            for ch in el.iter():
                name = _local(ch.tag)
                if name == "time" and t is None:
                    t = _parse_time(ch.text)
                elif name == "speed" and spd is None and ch.text:
                    try:
                        spd = float(ch.text)
                    except ValueError:
                        pass
            raw.append((t, lat, lon, spd))
        if raw:
            break
    if not raw:
        raise GpxError("트랙 점이 없습니다")

    has_time = all(r[0] is not None for r in raw)
    if has_time:
        raw.sort(key=lambda r: r[0])
    points = []
    for i, (t, lat, lon, spd) in enumerate(raw):
        p = {"t": int(t.timestamp() * 1000) if has_time else i * 1000, "lat": lat, "lon": lon}
        if spd is not None and spd >= 0:
            p["spd"] = spd
        points.append(p)
    if has_time:
        return points, raw[0][0], raw[-1][0]
    return points, None, None
