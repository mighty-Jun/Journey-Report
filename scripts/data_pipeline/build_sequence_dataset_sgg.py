"""시군구(약 250개) x 일자 단위로 세분화한 시퀀스 데이터셋을 만든다.
build_sequence_dataset.py(시도 17개 단위)의 세분화 버전.

- 시군구 식별: legaldong_code 앞 5자리(법정동코드의 시도+시군구 부분). 개칭·행정구역 변경으로
  코드가 바뀐 지역은 canonical_sgg_code의 대응표로 하나로 잇는다.
- 이름(legaldong_name)으로 묶지 않는다. TAAS 2025년 자료는 법정동명이 시군구까지만 있어
  ("서울특별시 강남구", 동 없음) 이전의 이름 기준 병합이 2025년 사고를 시도별 코드 하나로
  몰아넣었다(2026-10-17 확인, 그 전에 만든 데이터셋과 시군구 LSTM 결과는 무효). 코드는 2025년에도
  동·리 단위 10자리가 그대로 있다.
- 나머지 로직(대표 관측지점 선정, 기상 일별 집계, 전체 달력 그리드 생성)은 시도 버전과 동일.
"""
from pathlib import Path

import pandas as pd
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
ACC_DIR = ROOT / "data" / "taas_accidents_weather"
WEATHER_DIR = ROOT / "data" / "asos_hourly"
OUT_PATH = ROOT / "data" / "sequence_dataset_sgg.csv"

YEARS = range(2020, 2026)

# 코드가 바뀐 시군구를 하나로 잇는 대응표(2020~2025 자료의 연도별 코드를 대조해 확인).
# 강원도(42xxx)->강원특별자치도(51xxx, 2023-06)와 전라북도(45xxx)->전북특별자치도(52xxx, 2024-01)는
# 뒤 세 자리가 같아 canonical_sgg_code에서 앞자리만 바꾼다. 2023~2025년 자료에는 옛 코드와 새 코드가 섞여 있다.
CODE_MAP = {
    47720: 27720,                                            # 군위군: 경상북도 -> 대구광역시(2023-07)
    41192: 41190, 41194: 41190, 41196: 41190,                # 부천시: 2024년 일반구 부활 -> 부천시 하나로
    41591: 41590, 41593: 41590, 41595: 41590, 41597: 41590,  # 화성시: 2025년 자료에만 있는 일반구 -> 화성시 하나로
}
YONGIN, YONGIN_GU = 41460, [41461, 41463, 41465]  # 구 없이 용인시 코드로만 적힌 사고(2021년 1건) -> 가장 가까운 용인시 구
SIDO_ALIAS = {"강원도": "강원특별자치도", "전라북도": "전북특별자치도"}  # 표시용 이름 통일


def canonical_sgg_code(code5: pd.Series) -> pd.Series:
    c = code5.where(~code5.between(42000, 42999), code5 + 9000)
    c = c.where(~c.between(45000, 45999), c + 7000)
    return c.replace(CODE_MAP)


def load_accidents() -> pd.DataFrame:
    frames = []
    for path in sorted(ACC_DIR.glob("accidents_*.csv")):
        df = pd.read_csv(path, low_memory=False,
                          usecols=["acdnt_no", "legaldong_code", "legaldong_name", "lon", "lat",
                                   "dprs_cnt", "sep_cnt", "nearest_stn_id"])
        frames.append(df)
    acc = pd.concat(frames, ignore_index=True)
    acc["acdnt_no"] = acc["acdnt_no"].astype(str)
    acc["date"] = pd.to_datetime(acc["acdnt_no"].str.slice(0, 8), format="%Y%m%d")
    acc["sgg_code"] = canonical_sgg_code(acc["legaldong_code"] // 100000)

    q = acc.loc[acc["sgg_code"] == YONGIN, ["lon", "lat"]].dropna()
    if len(q):
        ref = acc[acc["sgg_code"].isin(YONGIN_GU)].dropna(subset=["lon", "lat"])
        _, idx = cKDTree(ref[["lon", "lat"]].to_numpy()).query(q.to_numpy())
        acc.loc[q.index, "sgg_code"] = ref["sgg_code"].to_numpy()[idx]
    print(f"용인시 코드로만 남은 사고(좌표 없음): {(acc['sgg_code'] == YONGIN).sum()}건")

    # 표시용 이름: 2020~2024년 이름은 마지막 단어(동)를 떼고, 2025년 이름은 이미 시군구까지라 그대로 쓴다.
    def sgg_name_of(name: str, has_dong: bool) -> str:
        tokens = name.split()
        if has_dong and len(tokens) > 1:
            tokens = tokens[:-1]
        return " ".join([SIDO_ALIAS.get(tokens[0], tokens[0])] + tokens[1:])

    acc["sgg_name"] = [sgg_name_of(n, d) for n, d in
                       zip(acc["legaldong_name"].astype(str).str.strip(), acc["date"].dt.year <= 2024)]
    return acc


def sgg_names(acc: pd.DataFrame) -> pd.Series:
    return acc.groupby("sgg_code")["sgg_name"].agg(lambda s: s.mode().iloc[0])


def representative_station_per_sgg(acc: pd.DataFrame) -> pd.Series:
    return acc.groupby("sgg_code")["nearest_stn_id"].agg(lambda s: s.mode().iloc[0])


def daily_accident_counts(acc: pd.DataFrame) -> pd.DataFrame:
    acc["is_fatal"] = (acc["dprs_cnt"] > 0).astype(int)
    acc["is_severe"] = (acc["sep_cnt"] > 0).astype(int)
    daily = acc.groupby(["sgg_code", "date"]).agg(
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
    names = sgg_names(acc)
    rep_stn = representative_station_per_sgg(acc)
    print(f"시군구 {len(rep_stn)}개, 대표 관측지점 {rep_stn.nunique()}개 사용")

    daily_acc = daily_accident_counts(acc)
    full_dates = pd.date_range("2020-01-01", "2025-12-31", freq="D")

    weather_cache: dict[int, pd.DataFrame] = {}
    rows = []
    n_missing_weather = 0
    for sgg_code in rep_stn.index:
        stn_id = int(rep_stn[sgg_code])
        if stn_id not in weather_cache:
            weather_cache[stn_id] = load_station_daily_weather(stn_id)
        weather = weather_cache[stn_id]

        grid = pd.DataFrame({"date": full_dates})
        grid["sgg_code"] = sgg_code
        grid["sgg_name"] = names[sgg_code]

        sub_acc = daily_acc[daily_acc["sgg_code"] == sgg_code]
        grid = grid.merge(sub_acc[["date", "acc_count", "fatal_count", "severe_count"]], on="date", how="left")
        grid[["acc_count", "fatal_count", "severe_count"]] = grid[["acc_count", "fatal_count", "severe_count"]].fillna(0)

        grid = grid.merge(weather, on="date", how="left")
        n_missing_weather += grid["ta_mean"].isna().sum()
        grid = grid.ffill().bfill()
        rows.append(grid)

    result = pd.concat(rows, ignore_index=True)
    result.to_csv(OUT_PATH, index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {OUT_PATH} ({len(result):,}행 = {len(rep_stn)}개 시군구 x {len(full_dates)}일)")
    print(f"기상 결측(보간 전): {n_missing_weather}건")
    print(result.groupby("sgg_name")["acc_count"].mean().describe())


if __name__ == "__main__":
    main()
