"""사고 좌표를 전국 표준노드링크(MOCT_LINK.shp)의 최근접 도로 구간(LINK_ID)에 매핑한다.

- 링크 shapefile 좌표계는 EPSG:5181(TM 중부원점). 사고 좌표(EPSG:5179, x_crdnt/y_crdnt)를
  위경도(4326)를 거치지 않고 5181로 직접 재투영해 미터 단위 최근접 거리를 정확히 계산한다.
- geopandas.sjoin_nearest(STRtree 기반)로 156만개 링크 중 최근접 1개를 찾는다.
- 결과: data/taas_accidents_link/accidents_YYYY.csv (원본 컬럼 + link_id, road_rank, dist_to_link_m)
"""
import time
from pathlib import Path

import geopandas as gpd
import pandas as pd
from pyproj import Transformer
from shapely.geometry import Point

ROOT = Path(__file__).resolve().parents[2]
LINK_SHP = ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp"
ACC_DIR = ROOT / "data" / "taas_accidents_latlon"
OUT_DIR = ROOT / "data" / "taas_accidents_link"
OUT_DIR.mkdir(exist_ok=True)


def load_links() -> gpd.GeoDataFrame:
    links = gpd.read_file(LINK_SHP, columns=["LINK_ID", "ROAD_RANK", "ROAD_NAME", "geometry"])
    return links


def match_year(links: gpd.GeoDataFrame, path: Path, transformer: Transformer) -> None:
    df = pd.read_csv(path, low_memory=False)
    if len(df) == 0:
        return

    valid = (df["x_crdnt"] > 0) & (df["y_crdnt"] > 0)
    x5181, y5181 = transformer.transform(df.loc[valid, "x_crdnt"].to_numpy(), df.loc[valid, "y_crdnt"].to_numpy())

    pts = gpd.GeoDataFrame(
        {"__row__": df.index[valid]},
        geometry=[Point(x, y) for x, y in zip(x5181, y5181)],
        crs=links.crs,
    )

    t0 = time.time()
    joined = gpd.sjoin_nearest(pts, links[["LINK_ID", "ROAD_RANK", "geometry"]],
                                distance_col="dist_to_link_m", how="left")
    elapsed = time.time() - t0

    joined = joined.drop_duplicates(subset="__row__")  # 동일 거리 링크가 여러개면 하나만
    df["link_id"] = pd.NA
    df["road_rank"] = pd.NA
    df["dist_to_link_m"] = pd.NA
    df.loc[joined["__row__"], "link_id"] = joined["LINK_ID"].to_numpy()
    df.loc[joined["__row__"], "road_rank"] = joined["ROAD_RANK"].to_numpy()
    df.loc[joined["__row__"], "dist_to_link_m"] = joined["dist_to_link_m"].to_numpy()

    out_path = OUT_DIR / path.name
    df.to_csv(out_path, index=False, encoding="utf-8-sig")
    print(f"{path.name}: {len(df)}건 매칭 완료 ({elapsed:.1f}초), "
          f"거리 중앙값 {df['dist_to_link_m'].median():.1f}m, "
          f"95백분위 {df['dist_to_link_m'].quantile(0.95):.1f}m -> {out_path}")


def main() -> None:
    print("표준노드링크 로드 중...")
    links = load_links()
    print(f"링크 {len(links):,}개, CRS={links.crs.to_epsg()}")

    transformer = Transformer.from_crs("EPSG:5179", links.crs, always_xy=True)

    for path in sorted(ACC_DIR.glob("accidents_*.csv")):
        match_year(links, path, transformer)


if __name__ == "__main__":
    main()
