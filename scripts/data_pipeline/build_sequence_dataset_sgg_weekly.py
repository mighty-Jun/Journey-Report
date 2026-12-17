"""시군구 일별 시퀀스 데이터셋(data/sequence_dataset_sgg.csv)을 주간 단위로 집계한다.

시군구 x 일 단위는 하루 평균 1~2건이라 신호 대 잡음비가 나빠 LSTM이 "어제 값" 기준선에
졌다. 주 단위로 묶으면 지역당 주간 평균이 7~20건 수준으로 올라가 카운트가 덜 희소해지고,
요일별 변동(주말 효과 등) 노이즈도 합산 과정에서 평균화된다.
"""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DAILY_PATH = ROOT / "data" / "sequence_dataset_sgg.csv"
OUT_PATH = ROOT / "data" / "sequence_dataset_sgg_weekly.csv"

SUM_COLS = ["acc_count", "fatal_count", "severe_count", "rn_sum", "dsnw_sum"]
MEAN_COLS = ["ta_mean", "ws_mean", "hm_mean", "pa_mean"]


def main() -> None:
    df = pd.read_csv(DAILY_PATH, parse_dates=["date"])
    df["week"] = df["date"].dt.to_period("W-SUN").dt.start_time  # 그 주의 월요일 날짜로 대표

    agg = {c: "sum" for c in SUM_COLS}
    agg.update({c: "mean" for c in MEAN_COLS})

    weekly = df.groupby(["sgg_code", "sgg_name", "week"]).agg(agg).reset_index()
    weekly = weekly.rename(columns={"week": "date"})

    # 첫/마지막 주는 7일이 안 채워질 수 있어 제거(2020-01-01이 수요일이라 첫 주가 불완전)
    full_weeks = weekly.groupby("date").size()
    valid_weeks = full_weeks[full_weeks == weekly["sgg_code"].nunique()].index
    weekly = weekly[weekly["date"].isin(valid_weeks)].sort_values(["sgg_code", "date"]).reset_index(drop=True)

    weekly.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"저장 완료: {OUT_PATH} ({len(weekly):,}행, {weekly['date'].nunique()}주 x {weekly['sgg_code'].nunique()}개 시군구)")
    print(weekly["acc_count"].describe())


if __name__ == "__main__":
    main()
