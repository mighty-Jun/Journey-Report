"""딥러닝 시퀀스 모델용 데이터셋 생성: 시도(17개) x 일자(2020~2025) 단위로
사고건수와 기상을 집계해 data/sequence_dataset.csv로 저장한다.

- 사고 집계: data/taas_accidents_weather/에서 시도별·일자별 사고건수·사망자수·중상자수 집계
- 기상 집계: 사고 유무와 무관하게 항상 존재하는 시계열이어야 하므로, 사고 매칭에 쓴
  nearest_stn_id가 아니라 시도별 '대표 관측지점'(그 시도 사고에서 가장 많이 매칭된 지점)의
  data/asos_hourly/ 원자료(연중 모든 시간)를 일별로 집계해서 붙인다.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ACC_DIR = ROOT / "data" / "taas_accidents_weather"
WEATHER_DIR = ROOT / "data" / "asos_hourly"
OUT_PATH = ROOT / "data" / "sequence_dataset.csv"

YEARS = range(2020, 2026)

# 개칭 대응: 강원도->강원특별자치도(2023-06), 전라북도->전북특별자치도(2024-01)
SIDO_ALIAS = {"강원도": "강원특별자치도", "전라북도": "전북특별자치도"}


def load_accidents() -> pd.DataFrame:
    frames = []
    for path in sorted(ACC_DIR.glob("accidents_*.csv")):
        df = pd.read_csv(path, low_memory=False,
                          usecols=["acdnt_no", "legaldong_name", "dprs_cnt", "sep_cnt", "nearest_stn_id"])
        frames.append(df)
    acc = pd.concat(frames, ignore_index=True)
    acc["acdnt_no"] = acc["acdnt_no"].astype(str)
    acc["date"] = pd.to_datetime(acc["acdnt_no"].str.slice(0, 8), format="%Y%m%d")
    acc["sido"] = acc["legaldong_name"].str.split().str[0].replace(SIDO_ALIAS)
    return acc


def representative_station_per_sido(acc: pd.DataFrame) -> pd.Series:
    """시도별로 가장 많이 매칭된 관측지점을 대표 지점으로 삼는다."""
    return acc.groupby("sido")["nearest_stn_id"].agg(lambda s: s.mode().iloc[0])


def daily_accident_counts(acc: pd.DataFrame) -> pd.DataFrame:
    acc["is_fatal"] = (acc["dprs_cnt"] > 0).astype(int)
    acc["is_severe"] = (acc["sep_cnt"] > 0).astype(int)
    daily = acc.groupby(["sido", "date"]).agg(
        acc_count=("acdnt_no", "count"),
        fatal_count=("is_fatal", "sum"),
        severe_count=("is_severe", "sum"),
    ).reset_index()
    return daily


def load_station_daily_weather(stn_id: int) -> pd.DataFrame:
    frames = []
    for year in YEARS:
        path = WEATHER_DIR / f"{stn_id}_{year}.csv"
        if path.exists():
            frames.append(pd.read_csv(path))
    w = pd.concat(frames, ignore_index=True)
    w["date"] = pd.to_datetime(w["tm"]).dt.floor("D")
    for col in ["rn", "dsnw"]:
        w[col] = w[col].fillna(0)
    daily = w.groupby("date").agg(
        ta_mean=("ta", "mean"),
        rn_sum=("rn", "sum"),
        ws_mean=("ws", "mean"),
        hm_mean=("hm", "mean"),
        pa_mean=("pa", "mean"),
        dsnw_sum=("dsnw", "sum"),
    ).reset_index()
    return daily


def main() -> None:
    print("사고 데이터 로드 중...")
    acc = load_accidents()
    rep_stn = representative_station_per_sido(acc)
    print("시도별 대표 관측지점:")
    print(rep_stn)

    daily_acc = daily_accident_counts(acc)

    full_dates = pd.date_range("2020-01-01", "2025-12-31", freq="D")
    sidos = rep_stn.index.tolist()

    rows = []
    n_missing_weather = 0
    for sido in sidos:
        stn_id = int(rep_stn[sido])
        weather = load_station_daily_weather(stn_id)

        grid = pd.DataFrame({"date": full_dates})
        grid["sido"] = sido

        sub_acc = daily_acc[daily_acc["sido"] == sido]
        grid = grid.merge(sub_acc[["date", "acc_count", "fatal_count", "severe_count"]], on="date", how="left")
        grid[["acc_count", "fatal_count", "severe_count"]] = grid[["acc_count", "fatal_count", "severe_count"]].fillna(0)

        grid = grid.merge(weather, on="date", how="left")
        n_missing_weather += grid["ta_mean"].isna().sum()
        grid = grid.ffill().bfill()  # 해당 시도 시계열 내에서만 관측지점 결측일 보간
        rows.append(grid)

    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {OUT_PATH} ({len(result):,}행 = {len(sidos)}개 시도 x {len(full_dates)}일)")
    print(f"기상 결측(보간 전): {n_missing_weather}건")


if __name__ == "__main__":
    main()
