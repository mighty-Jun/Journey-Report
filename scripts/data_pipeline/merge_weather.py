"""사고 데이터(data/taas_accidents_latlon/)에 최근접 관측지점의 ASOS 시간자료
(data/asos_hourly/)를 병합해 data/taas_accidents_weather/에 저장한다.

병합 키: (nearest_stn_id, weather_tm) <-> (stnId, tm)
rn(강수량)·dsnw(신적설)은 관측값이 없을 때(강수/신적설 없음) 공란으로 오므로 0으로 채운다.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ACC_DIR = ROOT / "data" / "taas_accidents_latlon"
WEATHER_DIR = ROOT / "data" / "asos_hourly"
OUT_DIR = ROOT / "data" / "taas_accidents_weather"
OUT_DIR.mkdir(exist_ok=True)

WEATHER_COLS = ["ta", "rn", "ws", "wd", "hm", "pa", "ps", "ts", "dsnw", "vs"]
ZERO_FILL_COLS = ["rn", "dsnw"]


def load_year_weather(year: int) -> pd.DataFrame:
    dfs = [pd.read_csv(p) for p in sorted(WEATHER_DIR.glob(f"*_{year}.csv"))]
    weather = pd.concat(dfs, ignore_index=True)
    weather = weather.rename(columns={"stnId": "nearest_stn_id", "tm": "weather_tm"})
    for col in ZERO_FILL_COLS:
        weather[col] = weather[col].fillna(0)
    return weather[["nearest_stn_id", "weather_tm"] + WEATHER_COLS]


def main() -> None:
    for path in sorted(ACC_DIR.glob("accidents_*.csv")):
        year = int(path.stem.split("_")[1])
        acc = pd.read_csv(path, low_memory=False)
        if len(acc) == 0:
            continue

        weather = load_year_weather(year)
        merged = acc.merge(weather, on=["nearest_stn_id", "weather_tm"], how="left")

        n_missing = merged["ta"].isna().sum()
        merged.to_csv(OUT_DIR / path.name, index=False, encoding="utf-8-sig")
        print(f"{path.name}: {len(merged)}건 병합 완료 (기상값 매칭 실패 {n_missing}건, "
              f"{n_missing / len(merged) * 100:.2f}%)")


if __name__ == "__main__":
    main()
