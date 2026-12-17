"""사고 위경도(data/taas_accidents_latlon/)에 최근접 ASOS 관측지점(data/kma_stations.csv)을
매칭해 nearest_stn_id 컬럼을 추가하고, 같은 폴더에 덮어쓴다.

또한 acdnt_no(예: 2020010100100001 = 연월일 8자리 + 시 2자리 + 순번)에서
사고 발생 일시(연월일시)를 파싱해 weather_tm(예: "2020-01-01 00:00") 컬럼을 추가한다.
이 값이 ASOS 시간자료의 tm 컬럼과 그대로 조인 키가 된다.
"""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
ACC_DIR = ROOT / "data" / "taas_accidents_latlon"
STN_PATH = ROOT / "data" / "kma_stations.csv"

EARTH_RADIUS_KM = 6371.0


def nearest_station_ids(lon: np.ndarray, lat: np.ndarray, stn: pd.DataFrame) -> np.ndarray:
    """하버사인 거리 기준 최근접 지점의 stn_id 배열을 반환한다(결측 좌표는 -1)."""
    valid = ~(np.isnan(lon) | np.isnan(lat))

    lon1 = np.radians(lon[valid])[:, None]
    lat1 = np.radians(lat[valid])[:, None]
    lon2 = np.radians(stn["lon"].to_numpy())[None, :]
    lat2 = np.radians(stn["lat"].to_numpy())[None, :]

    dlon = lon2 - lon1
    dlat = lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))

    nearest_idx = np.argmin(dist, axis=1)
    result = np.full(len(lon), -1, dtype=np.int64)
    result[valid] = stn["stn_id"].to_numpy()[nearest_idx]
    return result


def parse_weather_tm(acdnt_no: pd.Series, occrrnc_time_dc: pd.Series) -> pd.Series:
    """acdnt_no[0:8] = 정확한 사고일자(YYYYMMDD, 요일과 대조해 검증 완료).
    acdnt_no[8:10]은 항상 '00'이라 시각이 아님 — 실제 발생 시간은
    occrrnc_time_dc("00시".."23시") 범주값에서 가져온다."""
    ymd = acdnt_no.astype(str).str.slice(0, 8)
    hh = occrrnc_time_dc.astype(str).str.slice(0, 2)
    return ymd.str.slice(0, 4) + "-" + ymd.str.slice(4, 6) + "-" + ymd.str.slice(6, 8) + " " + hh + ":00"


def main() -> None:
    stn = pd.read_csv(STN_PATH)

    for path in sorted(ACC_DIR.glob("accidents_*.csv")):
        df = pd.read_csv(path, low_memory=False)
        if len(df) == 0:
            continue

        df["nearest_stn_id"] = nearest_station_ids(df["lon"].to_numpy(), df["lat"].to_numpy(), stn)
        df["weather_tm"] = parse_weather_tm(df["acdnt_no"], df["occrrnc_time_dc"])

        df.to_csv(path, index=False, encoding="utf-8-sig")
        n_stations = df.loc[df["nearest_stn_id"] > 0, "nearest_stn_id"].nunique()
        print(f"{path.name}: {len(df)}건, 사용된 관측지점 {n_stations}개")


if __name__ == "__main__":
    main()
