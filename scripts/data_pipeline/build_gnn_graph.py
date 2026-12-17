"""GNN 프로토타입용 그래프 데이터 생성: 수원시 일대 도로망(표준노드링크)을 그래프로
구성하고, 6년치(2020~2025) 누적 사고건수로 링크별 위험등급 라벨을 만든다.

- 범위: 사고 매칭 결과(data/taas_accidents_link/)에서 legaldong_name이 "경기도 수원시"로
  시작하는 사고들의 위경도 1~99 백분위 범위(+버퍼)를 수원시 권역으로 잡는다. 링크 단위
  사고는 연 1~2건 수준으로 극히 희소하므로(이전 단계에서 확인) 단일 연도가 아니라 6년
  누적으로 라벨을 만들어야 클래스가 의미 있게 나뉜다.
- 그래프: 표준노드링크를 '링크가 그래프 노드, 같은 교차점(F_NODE/T_NODE)을 공유하는 두
  링크는 서로 연결'하는 선그래프(line graph) 형태로 구성한다. 도로가 실제로 이어지는
  관계를 그대로 반영한다.
- 라벨: 6년 누적 사고건수로 3단계 위험등급(0=무사고, 1=경미, 2=위험)을 나눈다.
"""
import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LINK_SHP = ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp"
ACC_LINK_DIR = ROOT / "data" / "taas_accidents_link"
OUT_DIR = ROOT / "data" / "gnn_suwon"
OUT_DIR.mkdir(exist_ok=True)

CITY_PREFIX = "경기도 수원시"
BBOX_BUFFER_DEG = 0.01


def load_city_accidents() -> pd.DataFrame:
    frames = []
    for path in sorted(ACC_LINK_DIR.glob("accidents_*.csv")):
        df = pd.read_csv(path, low_memory=False,
                          usecols=["legaldong_name", "lon", "lat", "link_id", "dprs_cnt", "sep_cnt"])
        frames.append(df[df["legaldong_name"].astype(str).str.startswith(CITY_PREFIX)])
    acc = pd.concat(frames, ignore_index=True)
    # link_id는 CSV에서 float64로 읽히고 shapefile의 LINK_ID는 object(문자열)라
    # 타입을 맞추지 않으면 isin/map이 조용히 실패한다.
    acc = acc.dropna(subset=["link_id"])
    acc["link_id"] = acc["link_id"].astype(np.int64)
    return acc


def city_bbox(acc: pd.DataFrame) -> tuple[float, float, float, float]:
    lon_lo, lon_hi = acc["lon"].quantile([0.01, 0.99])
    lat_lo, lat_hi = acc["lat"].quantile([0.01, 0.99])
    return (lon_lo - BBOX_BUFFER_DEG, lat_lo - BBOX_BUFFER_DEG,
            lon_hi + BBOX_BUFFER_DEG, lat_hi + BBOX_BUFFER_DEG)


def main() -> None:
    print("수원시 사고 데이터 로드 중...")
    acc = load_city_accidents()
    print(f"수원시 6년 누적 사고 {len(acc):,}건, 매칭된 링크 {acc['link_id'].nunique():,}개")

    minx, miny, maxx, maxy = city_bbox(acc)
    print(f"권역 bbox(위경도): {minx:.4f},{miny:.4f} ~ {maxx:.4f},{maxy:.4f}")

    print("표준노드링크 로드 및 권역 필터링 중...")
    links = gpd.read_file(LINK_SHP)
    links["LINK_ID"] = links["LINK_ID"].astype(np.int64)
    links["F_NODE"] = links["F_NODE"].astype(np.int64)
    links["T_NODE"] = links["T_NODE"].astype(np.int64)
    links_4326 = links.to_crs(4326)
    in_bbox = links_4326.cx[minx:maxx, miny:maxy].index
    city_links = links.loc[in_bbox].reset_index(drop=True)
    print(f"권역 내 링크 {len(city_links):,}개")

    # 라벨: 6년 누적 사고건수 -> 위험등급(0/1/2)
    acc_in_scope = acc[acc["link_id"].isin(city_links["LINK_ID"])]
    counts = acc_in_scope.groupby("link_id").size()
    fatal = acc_in_scope.groupby("link_id")["dprs_cnt"].apply(lambda s: (s > 0).sum())

    city_links["acc_count_6y"] = city_links["LINK_ID"].map(counts).fillna(0).astype(int)
    city_links["fatal_count_6y"] = city_links["LINK_ID"].map(fatal).fillna(0).astype(int)

    def grade(c):
        if c == 0:
            return 0
        elif c <= 2:
            return 1
        else:
            return 2
    city_links["risk_grade"] = city_links["acc_count_6y"].map(grade)

    print("\n위험등급 분포:")
    print(city_links["risk_grade"].value_counts().sort_index())

    # 그래프(선그래프): 같은 교차점(F_NODE/T_NODE)을 공유하는 두 링크를 연결
    node_to_links: dict[int, list[int]] = {}
    for idx, row in city_links.iterrows():
        for n in (row["F_NODE"], row["T_NODE"]):
            node_to_links.setdefault(n, []).append(idx)

    edges = set()
    for idxs in node_to_links.values():
        for i in range(len(idxs)):
            for j in range(i + 1, len(idxs)):
                a, b = idxs[i], idxs[j]
                edges.add((min(a, b), max(a, b)))

    print(f"엣지(도로 연결) {len(edges):,}개")

    # 노드 피처로 쓸 컬럼 정리 후 저장
    node_df = city_links[["LINK_ID", "ROAD_RANK", "ROAD_TYPE", "LANES", "MAX_SPD", "LENGTH",
                           "acc_count_6y", "fatal_count_6y", "risk_grade"]].copy()
    node_df.to_csv(OUT_DIR / "nodes.csv", index=False, encoding="utf-8-sig")

    edge_df = pd.DataFrame(sorted(edges), columns=["src", "dst"])
    edge_df.to_csv(OUT_DIR / "edges.csv", index=False)

    # 지도 확인용으로 링크 geometry도 GeoJSON으로 남겨둔다
    city_links[["LINK_ID", "risk_grade", "geometry"]].to_crs(4326).to_file(
        OUT_DIR / "links.geojson", driver="GeoJSON")

    print(f"\n저장 완료: {OUT_DIR}/(nodes.csv, edges.csv, links.geojson)")


if __name__ == "__main__":
    main()
