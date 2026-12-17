"""TAAS 사고 데이터의 x_crdnt/y_crdnt(EPSG:5179, 국가기본도 UTM-K)를
위경도(EPSG:4326)로 변환해 data/taas_accidents_latlon/ 에 저장한다.

좌표계 확인 방법: 알려진 지점(서울 양천구, 천안시, 전남 화순군)의 x_crdnt/y_crdnt를
EPSG:5179/5181/5186으로 각각 변환해보고 실제 지명과 일치하는 좌표계를 채택했다.
EPSG:5181(계획서 v4에서 가정)이 아니라 EPSG:5179였다.
"""
from pathlib import Path

import pandas as pd
from pyproj import Transformer

ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = ROOT / "data" / "taas_accidents"
DST_DIR = ROOT / "data" / "taas_accidents_latlon"
DST_DIR.mkdir(exist_ok=True)

transformer = Transformer.from_crs("EPSG:5179", "EPSG:4326", always_xy=True)


def convert_file(src: Path, dst: Path) -> None:
    df = pd.read_csv(src, low_memory=False)
    valid = (df["x_crdnt"] > 0) & (df["y_crdnt"] > 0)

    lon = pd.Series(float("nan"), index=df.index, dtype="float64")
    lat = pd.Series(float("nan"), index=df.index, dtype="float64")
    lon_vals, lat_vals = transformer.transform(
        df.loc[valid, "x_crdnt"].to_numpy(), df.loc[valid, "y_crdnt"].to_numpy()
    )
    lon.loc[valid] = lon_vals
    lat.loc[valid] = lat_vals

    df["lon"] = lon
    df["lat"] = lat
    df.to_csv(dst, index=False, encoding="utf-8-sig")

    n_invalid = (~valid).sum()
    print(f"{src.name}: {len(df)}건 변환 완료 (좌표 누락 {n_invalid}건) -> {dst}")


def main() -> None:
    for src in sorted(SRC_DIR.glob("accidents_*.csv")):
        dst = DST_DIR / src.name
        convert_file(src, dst)


if __name__ == "__main__":
    main()
