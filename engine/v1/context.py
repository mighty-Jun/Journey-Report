"""엔진 v1: report()의 context 해석 (무거운 라이브러리 없음, 데이터 없이 시험 가능).

context 형식 (모든 항목 선택, 모르는 키는 무시):
    {
      "time": "2026-12-03T22:10:00+09:00",   # 조건 기준 시각. 없으면 주행 시작·종료의 가운데 시각, 그것도 없으면 기본 시나리오
      "weather": {
        "rain_mm": 2.0,          # 시간 강수량(mm/h). 0이면 '비 안 옴'을 안다는 뜻
        "visibility_m": 800,     # 시정(m)
        "temp_c": 3.5,           # 기온(℃)
        "ground_temp_c": 1.0,    # 지면 온도(℃)
        "humidity": 90,          # 습도(%)
        "wind_ms": 2.0,          # 풍속(m/s)
        "snow_cm": 0             # 신적설(cm)
      }
    }

쓰임
1. M2(사고 유형)·M3(심각도) 입력 조건: 시각(시·요일·월)과 날씨. 받지 못한 날씨 항목은 ASOS 관측 중앙값
   (월 × 시각 × 강수 유무, data/model_outputs/ctx_defaults.json)으로 채운다. 강수량을 모르면 '비 안 옴'으로 둔다.
2. M4 조건 문장: 받은 날씨가 확정 조건(m4_sentence_rule.json)에 해당하면 "이번 주행 조건" 문장·배지를 낸다.
   M4 학습 때의 정의를 그대로 쓴다(m4_full_refit.py): 야간 = 20~05시, 강수 = rn > 0, 강한 비 = rn > 5, 안개 = 시정 < 1km.
   날씨를 받지 않았으면 해당 조건은 켜지 않는다(모르는 것을 맑다고 단정해 조건 문장을 끄는 것과는 구분).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

KST = timezone(timedelta(hours=9))
DEFAULT_TIME = dict(hour=8, dow=1, month=10)   # v0 SC0와 같은 "10월 평일(화) 아침 8시"
DOW_TXT = ["월", "화", "수", "목", "금", "토", "일"]

# 받은 값의 허용 범위. 벗어나거나 숫자가 아니면 그 항목만 버린다(엔진 오류로 만들지 않는다).
WEATHER_RANGE = {"rain_mm": (0, 300), "visibility_m": (0, 100_000), "temp_c": (-40, 50), "ground_temp_c": (-40, 70),
                 "humidity": (0, 100), "wind_ms": (0, 60), "snow_cm": (0, 300)}

COND_ORDER = ("rain_night", "heavy_rain", "fog")
COND_LABEL = {"rain_night": "비 오는 밤", "heavy_rain": "강한 비", "fog": "짙은 안개"}


@dataclass(frozen=True)
class Scenario:
    ctx: dict                        # 모델 입력: hour, dow, month, ta, ts, rn, hm, vs(10m 단위), ws, dsnw
    when: datetime | None            # 기준 시각(KST). 기본 시나리오면 None
    time_source: str                 # "context" | "trip" | "default"
    weather: dict = field(default_factory=dict)   # 받은 날씨(검증 통과분, 받은 단위 그대로)
    active: tuple = ()               # 켜진 M4 조건 키(COND_ORDER 순)

    def to_json(self) -> dict:
        return {"time": self.when.isoformat(timespec="minutes") if self.when else None,
                "time_source": self.time_source,
                "weather": dict(self.weather),
                "active_conditions": list(self.active)}


def _to_datetime(v) -> datetime | None:
    if isinstance(v, datetime):
        return v
    if isinstance(v, str) and v.strip():
        try:
            return datetime.fromisoformat(v.strip().replace("Z", "+00:00"))
        except ValueError:
            return None
    return None


def _kst(dt: datetime) -> datetime:
    """시각을 한국 시간으로. 오프셋 없는 시각은 한국 시간으로 본다."""
    return dt.replace(tzinfo=KST) if dt.tzinfo is None else dt.astimezone(KST)


def _clean_weather(raw) -> dict:
    out = {}
    if not isinstance(raw, dict):
        return out
    for k, (lo, hi) in WEATHER_RANGE.items():
        v = raw.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and lo <= v <= hi:
            out[k] = float(v)
    return out


def is_night(hour: int) -> bool:
    return hour >= 20 or hour <= 5


def build_scenario(started_at, ended_at, context, defaults: dict) -> Scenario:
    """defaults: ctx_defaults.json의 table ({"<월>-<시>-<wet>": {ta, ts, hm, ws, vs}})."""
    context = context if isinstance(context, dict) else {}
    when, src = None, "default"
    t = _to_datetime(context.get("time"))
    s, e = _to_datetime(started_at), _to_datetime(ended_at)
    if t is not None:
        when, src = _kst(t), "context"
    elif s is not None and e is not None and e >= s:
        when, src = _kst(s) + (_kst(e) - _kst(s)) / 2, "trip"
    elif s is not None:
        when, src = _kst(s), "trip"
    if when is not None:
        hour, dow, month = when.hour, when.weekday(), when.month
    else:
        hour, dow, month = DEFAULT_TIME["hour"], DEFAULT_TIME["dow"], DEFAULT_TIME["month"]

    w = _clean_weather(context.get("weather"))
    rn = w.get("rain_mm", 0.0)
    d = defaults[f"{month}-{hour}-{int(rn > 0)}"]
    ctx = dict(hour=hour, dow=dow, month=month,
               ta=w.get("temp_c", d["ta"]), ts=w.get("ground_temp_c", d["ts"]), rn=rn,
               hm=w.get("humidity", d["hm"]), ws=w.get("wind_ms", d["ws"]),
               vs=w["visibility_m"] / 10 if "visibility_m" in w else d["vs"],   # ASOS 시정 단위 10m
               dsnw=w.get("snow_cm", 0.0))

    active = []
    if "rain_mm" in w and rn > 0 and is_night(hour) and src != "default":
        active.append("rain_night")
    if "rain_mm" in w and rn > 5:
        active.append("heavy_rain")
    if "visibility_m" in w and w["visibility_m"] < 1000:
        active.append("fog")
    return Scenario(ctx=ctx, when=when, time_source=src, weather=w, active=tuple(active))


def scenario_notice(scn: Scenario) -> str:
    """리포트 notices에 넣을 '어떤 조건으로 계산했는가' 한 줄."""
    if scn.time_source == "default":
        when_txt = "시각 정보가 없어 평일 아침 8시"
    else:
        when_txt = f"{DOW_TXT[scn.ctx['dow']]}요일 {scn.ctx['hour']}시"
    w = scn.weather
    parts = []
    if "rain_mm" in w:
        parts.append("비 없음" if w["rain_mm"] == 0 else f"강수 {w['rain_mm']:g}mm/h")
    if "snow_cm" in w and w["snow_cm"] > 0:
        parts.append(f"신적설 {w['snow_cm']:g}cm")
    if "visibility_m" in w:
        parts.append(f"시정 {w['visibility_m'] / 1000:.1f}km")
    if "temp_c" in w:
        parts.append(f"기온 {w['temp_c']:g}℃")
    if parts:
        return f"사고 유형·심각도는 {when_txt}, 날씨({', '.join(parts)}) 조건으로 계산했어요."
    if scn.time_source == "default":
        return f"사고 유형·심각도는 {when_txt}, 비가 오지 않는 날로 가정해 계산했어요."
    return f"사고 유형·심각도는 {when_txt} 기준이고, 날씨 정보가 없어 비가 오지 않는 날로 가정했어요."
