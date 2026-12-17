"""시공간 결합 GNN용 데이터셋: 수원시 도로망 그래프(gnn_suwon)에 연도별 사고건수와
연도별 실측 기상(link 중심점의 최근접 ASOS 지점)을 붙인다.

- 링크 단위 연간 사고건수는 매우 희소(중앙값 0)하므로 회귀 대신 "그 해 사고 발생 여부"
  이진 라벨로 단순화한다.
- 기상은 지점 단위 연간 집계(평균기온·강수량합·평균풍속·평균습도)를 링크 중심점의
  최근접 관측지점 값으로 근사한다(link 단위 실측 기상은 없으므로).
- 목표: 2020~2024년 이력으로 2025년 사고 발생 여부를 예측(시간적 분리 유지).
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "data" / "gnn_suwon"
ACC_LINK_DIR = ROOT / "data" / "taas_accidents_link"
STN_PATH = ROOT / "data" / "kma_stations.csv"
WEATHER_DIR = ROOT / "data" / "asos_hourly"
OUT_DIR = ROOT / "data" / "gnn_suwon_st"
OUT_DIR.mkdir(exist_ok=True)

YEARS = list(range(2020, 2026))
EARTH_RADIUS_KM = 6371.0


def nearest_station(lon: np.ndarray, lat: np.ndarray, stn: pd.DataFrame) -> np.ndarray:
    lon1, lat1 = np.radians(lon)[:, None], np.radians(lat)[:, None]
    lon2, lat2 = np.radians(stn["lon"].to_numpy())[None, :], np.radians(stn["lat"].to_numpy())[None, :]
    dlon, dlat = lon2 - lon1, lat2 - lat1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    dist = 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a))
    return stn["stn_id"].to_numpy()[np.argmin(dist, axis=1)]


def annual_weather(stn_id: int, year: int) -> dict:
    path = WEATHER_DIR / f"{stn_id}_{year}.csv"
    w = pd.read_csv(path)
    return {
        "ta_mean": w["ta"].mean(),
        "rn_sum": w["rn"].fillna(0).sum(),
        "ws_mean": w["ws"].mean(),
        "hm_mean": w["hm"].mean(),
    }


def main() -> None:
    print("그래프/링크 위치 로드 중...")
    links_geo = gpd.read_file(GRAPH_DIR / "links.geojson")
    links_geo["lon"] = links_geo.geometry.centroid.x
    links_geo["lat"] = links_geo.geometry.centroid.y

    stn = pd.read_csv(STN_PATH)
    links_geo["stn_id"] = nearest_station(links_geo["lon"].to_numpy(), links_geo["lat"].to_numpy(), stn)
    print(f"링크 {len(links_geo):,}개, 사용된 관측지점 {links_geo['stn_id'].nunique()}개")

    weather_by_stn_year = {}
    for stn_id in links_geo["stn_id"].unique():
        for year in YEARS:
            weather_by_stn_year[(stn_id, year)] = annual_weather(int(stn_id), year)

    print("연도별 사고 집계 중...")
    link_ids = set(links_geo["LINK_ID"].astype(np.int64))
    year_counts = {}
    for year in YEARS:
        path = ACC_LINK_DIR / f"accidents_{year}.csv"
        df = pd.read_csv(path, low_memory=False, usecols=["link_id"])
        df = df.dropna(subset=["link_id"])
        df["link_id"] = df["link_id"].astype(np.int64)
        df = df[df["link_id"].isin(link_ids)]
        year_counts[year] = df["link_id"].value_counts()

    rows = []
    for _, row in links_geo.iterrows():
        link_id = int(row["LINK_ID"])
        stn_id = int(row["stn_id"])
        for year in YEARS:
            cnt = int(year_counts[year].get(link_id, 0))
            wx = weather_by_stn_year[(stn_id, year)]
            rows.append({"LINK_ID": link_id, "year": year, "acc_count": cnt,
                         "occurred": int(cnt > 0), **wx})

    panel = pd.DataFrame(rows)
    panel.to_csv(OUT_DIR / "panel.csv", index=False, encoding="utf-8-sig")
    print(f"\n저장 완료: {OUT_DIR / 'panel.csv'} ({len(panel):,}행 = {len(links_geo):,}링크 x {len(YEARS)}년)")
    print("연도별 사고발생 링크 비율:")
    print(panel.groupby("year")["occurred"].mean())


if __name__ == "__main__":
    main()
