"""엔진 v1 기본 기상값 표: 월 × 시각 × 강수 유무별 ASOS 관측 중앙값.

엔진 v1은 리포트의 사고 유형(M2)·심각도(M3)를 주행 시각과 날씨 조건으로 계산한다. 날씨 정보가 없거나 일부만 있을 때
빈 값(기온·지면온도·습도·풍속·시정)을 임의 상수 대신 이 표의 관측 중앙값으로 채운다.
(엔진 v0는 "10월 평일 아침 8시·맑음, 기온 15℃" 고정값을 썼다.)

입력: data/asos_hourly/*.csv (96개 지점 × 2020~2025, m4_full_refit.py와 같은 원본)
출력: data/model_outputs/ctx_defaults.json
  {"source": ..., "vars": [...], "table": {"<월>-<시>-<wet>": {"ta":..,"ts":..,"hm":..,"ws":..,"vs":..}, ...}}
  wet = 1이면 그 시각 강수(rn>0) 관측만, 0이면 강수 없는 관측만의 중앙값. vs 단위는 ASOS 원본(10m).
"""
import glob
import json
import time
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data/model_outputs/ctx_defaults.json"
VARS = ["ta", "ts", "hm", "ws", "vs"]

t0 = time.time()
files = sorted(glob.glob(str(ROOT / "data/asos_hourly/*.csv")))
wx = pd.concat([pd.read_csv(f, encoding="utf-8-sig", usecols=["tm", "rn"] + VARS) for f in files])
wx["rn"] = wx["rn"].fillna(0)
tm = pd.to_datetime(wx.tm)
wx["month"], wx["hour"], wx["wet"] = tm.dt.month, tm.dt.hour, (wx.rn > 0).astype(int)
print(f"ASOS 파일 {len(files)}개, 행 {len(wx):,} ({time.time() - t0:.0f}s)")

g = wx.groupby(["month", "hour", "wet"])
med = g[VARS].median()
cnt = g.size()
MIN_N = 30
# ASOS는 겨울철 시간 강수량(rn)을 3시간 간격으로만 기록해 그 사이 시각의 wet=1 칸이 비거나 매우 작다.
# 관측 MIN_N개 미만인 칸은 같은 달·같은 wet에서 가장 가까운 시각(원형 거리)의 칸 값으로 채운다.
ok = {k for k, n in cnt.items() if n >= MIN_N}
table, filled = {}, []
for m in range(1, 13):
    for h in range(24):
        for w in (0, 1):
            src = (m, h, w)
            if src not in ok:
                near = sorted((min(abs(h - h2), 24 - abs(h - h2)), h2) for (m2, h2, w2) in ok if m2 == m and w2 == w)
                src = (m, near[0][1], w)
                filled.append(f"{m}-{h}-{w}←{src[1]}시")
            table[f"{m}-{h}-{w}"] = {v: round(float(med.loc[src, v]), 1) for v in VARS}
print(f"칸 {len(table)}개, 직접 {len(table) - len(filled)}개 / 가까운 시각으로 채움 {len(filled)}개 (관측 {MIN_N}개 미만)")
print(f"직접 칸의 관측 수 최소 {min(cnt[k] for k in ok):,} / 중앙 {int(cnt.median()):,}")
for k in ["1-8-0", "1-8-1", "7-14-0", "10-8-0", "12-22-1"]:
    print(k, table.get(k))

OUT.write_text(json.dumps({
    "source": "data/asos_hourly (ASOS 96개 지점, 2020~2025), scripts/ml/ctx_defaults.py",
    "created": time.strftime("%Y-%m-%d"),
    "key": "<월>-<시>-<wet>, wet=1: 강수(rn>0) 관측만",
    "vars": VARS,
    "units": {"ta": "℃", "ts": "℃(지면)", "hm": "%", "ws": "m/s", "vs": "10m (ASOS 원본 단위)"},
    "min_count": MIN_N,
    "filled_from_nearest_hour": filled,
    "table": table,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print(f"저장 {OUT} ({time.time() - t0:.0f}s)")
