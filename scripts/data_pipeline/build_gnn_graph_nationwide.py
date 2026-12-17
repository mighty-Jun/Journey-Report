"""build_gnn_graph.py의 전국 확장판. 수원시 프로토타입에서 가장 성능이 좋았던
'완화' 경계값(0 / 1-4건 / 5건+)으로 라벨을 만든다. 노드 최대 연결 링크 수가 7개뿐이라
(사전 확인 완료) 선그래프 엣지 생성이 조합적으로 폭발할 위험은 없다.
"""
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
LINK_SHP = ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp"
ACC_LINK_DIR = ROOT / "data" / "taas_accidents_link"
OUT_DIR = ROOT / "data" / "gnn_nationwide"
OUT_DIR.mkdir(exist_ok=True)

RISK_BOUNDARY = 4  # 0건=0등급, 1~4건=1등급, 5건+=2등급 (수원시 실험에서 가장 좋았던 경계값)


def load_all_accidents() -> pd.DataFrame:
    frames = []
    for path in sorted(ACC_LINK_DIR.glob("accidents_*.csv")):
        df = pd.read_csv(path, low_memory=False, usecols=["link_id", "dprs_cnt"])
        frames.append(df)
    acc = pd.concat(frames, ignore_index=True)
    acc = acc.dropna(subset=["link_id"])
    acc["link_id"] = acc["link_id"].astype(np.int64)
    return acc


def grade(c, boundary=RISK_BOUNDARY):
    if c == 0:
        return 0
    elif c <= boundary:
        return 1
    else:
        return 2


def main() -> None:
    print("전국 사고-링크 매핑 데이터 로드 중...")
    acc = load_all_accidents()
    print(f"전체 6년 누적 사고 {len(acc):,}건")

    print("표준노드링크 로드 중...")
    links = gpd.read_file(LINK_SHP)
    links["LINK_ID"] = links["LINK_ID"].astype(np.int64)
    links["F_NODE"] = links["F_NODE"].astype(np.int64)
    links["T_NODE"] = links["T_NODE"].astype(np.int64)
    print(f"전국 링크 {len(links):,}개")

    counts = acc.groupby("link_id").size()
    fatal = acc.groupby("link_id")["dprs_cnt"].apply(lambda s: (s > 0).sum())

    links["acc_count_6y"] = links["LINK_ID"].map(counts).fillna(0).astype(int)
    links["fatal_count_6y"] = links["LINK_ID"].map(fatal).fillna(0).astype(int)
    links["risk_grade"] = links["acc_count_6y"].map(grade)

    print("\n위험등급 분포(전국):")
    print(links["risk_grade"].value_counts(normalize=True).sort_index())

    # 선그래프 엣지 구성
    node_to_links: dict[int, list[int]] = {}
    for idx, (f, t) in enumerate(zip(links["F_NODE"].to_numpy(), links["T_NODE"].to_numpy())):
        node_to_links.setdefault(f, []).append(idx)
        node_to_links.setdefault(t, []).append(idx)

    edges = []
    for idxs in node_to_links.values():
        k = len(idxs)
        if k < 2:
            continue
        for i in range(k):
            for j in range(i + 1, k):
                edges.append((idxs[i], idxs[j]))

    print(f"엣지(도로 연결) {len(edges):,}개")

    node_df = links[["LINK_ID", "ROAD_RANK", "ROAD_TYPE", "LANES", "MAX_SPD", "LENGTH",
                      "acc_count_6y", "fatal_count_6y", "risk_grade"]].copy()
    node_df.to_csv(OUT_DIR / "nodes.csv", index=False, encoding="utf-8-sig")

    edge_df = pd.DataFrame(edges, columns=["src", "dst"])
    edge_df.to_csv(OUT_DIR / "edges.csv", index=False)

    print(f"\n저장 완료: {OUT_DIR}/(nodes.csv, edges.csv)")


if __name__ == "__main__":
    main()
