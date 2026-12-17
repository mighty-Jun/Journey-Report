"""엔진 v0용 소형 가짜 데이터 만들기 (실데이터 1.6GB 없이 엔진 v0 코드를 끝까지 돌려 보기 위한 것).

실제 엔진 데이터와 **파일 이름·열 이름·좌표계·모델 저장 형식**을 맞춘다(scripts/ml/train_final_models.py 기준).
- 도로망: 수원 부근 격자(가로 104 특별·광역시도, 세로 107 시군도), 링크 형상은 EPSG:5186, 중심점 cx·cy는 EPSG:5179
- 모델: 작은 HistGradientBoosting(M1 포아송 회귀, M2 7유형 분류, M3 사망 이진 분류), {"model", "cols"} dict로 joblib 저장
- 사고 좌표(구간 이름용): EPSG:5179, 법정동 이름은 가짜

값은 모두 난수라 리포트 **내용**은 의미가 없다. 확인하는 것은 엔진 코드가 오류 없이 돌고, 맵매칭이 경로를 되찾고,
리포트가 계약(스키마)을 지키는지다. 실데이터에서만 드러나는 문제(pkl 열 차이, joblib 버전 호환, 메모리·속도)는
여기서 확인되지 않는다.

  python -m tests.tools.synthetic_data --out tests/fixtures_private/synthetic_engine_data
"""
from __future__ import annotations

import argparse
import json
from datetime import timedelta, timezone
from pathlib import Path

import numpy as np

KST = timezone(timedelta(hours=9))
CENTER = (37.2700, 127.0100)          # (lat, lon) 수원 부근
N_GRID = 16                           # 16×16 노드 → 가로 240 + 세로 240 = 480 링크
SPACING_M = 250.0
LINK_BASE_ID = 2_000_000_000          # LINK_ID는 10자리 정수
NODE_BASE_ID = 3_000_000_000
TYPES = ["추돌", "측면충돌", "정면충돌", "차대차기타", "보행자_횡단중", "보행자_기타", "차량단독"]
CTX = ["hour", "dow", "month", "sido", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
LINK_COLS = ["link_all", "link_sev", "link_추돌", "link_추돌_share", "nb_all", "nb_추돌", "d300_all", "d300_추돌_share",
             "LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "degree", "node_deg_max"]
M1_COLS = ["link_all", "last_year_all", "nb_all", "nb2_all", "nb_max_all", "d100_all", "d300_all",
           "LANES", "ROAD_RANK", "MAX_SPD", "degree", "nb_lanes_max", "nb_spd_max"]
HOT_ROW = 5                           # 사고가 잦은 가로줄(주의 구간이 생기게)


def _grid(t_4326_5186):
    """노드 좌표(5186)와 링크(행 번호 순서: 가로 먼저, 세로 다음)."""
    x0, y0 = t_4326_5186.transform(CENTER[1], CENTER[0])
    half = (N_GRID - 1) * SPACING_M / 2
    xs = x0 - half + np.arange(N_GRID) * SPACING_M
    ys = y0 - half + np.arange(N_GRID) * SPACING_M
    node = lambda r, c: r * N_GRID + c   # noqa: E731
    nxy = {node(r, c): (xs[c], ys[r]) for r in range(N_GRID) for c in range(N_GRID)}
    links = []   # (f_node, t_node, rank, row, col, horizontal)
    for r in range(N_GRID):
        for c in range(N_GRID - 1):
            links.append((node(r, c), node(r, c + 1), 104, r, c, True))
    for c in range(N_GRID):
        for r in range(N_GRID - 1):
            links.append((node(r, c), node(r + 1, c), 107, r, c, False))
    return nxy, links


def build(out: Path, seed: int = 0) -> dict:
    """가짜 엔진 데이터를 out 아래에 만든다. 반환: 시험에 쓸 정보(가로줄 HOT_ROW 링크 행 번호 등)."""
    import geopandas as gpd
    import joblib
    import pandas as pd
    from pyproj import Transformer
    from shapely.geometry import LineString
    from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

    rng = np.random.default_rng(seed)
    out = Path(out)
    mo, models = out / "data/model_outputs", out / "models"
    shp_dir, acc_dir = out / "data/raw/nodelink_2026-09-14", out / "data/taas_accidents_link"
    for d in (mo, models, shp_dir, acc_dir):
        d.mkdir(parents=True, exist_ok=True)

    t_4326_5186 = Transformer.from_crs(4326, 5186, always_xy=True)
    t_5186_5179 = Transformer.from_crs(5186, 5179, always_xy=True)
    nxy, links = _grid(t_4326_5186)
    n = len(links)
    geoms = [LineString([nxy[f], nxy[t]]) for f, t, *_ in links]
    mid = np.array([[g.centroid.x, g.centroid.y] for g in geoms])
    cx, cy = (np.asarray(a) for a in t_5186_5179.transform(mid[:, 0], mid[:, 1]))
    rank = np.array([l[2] for l in links], dtype=np.int64)
    hot = np.array([l[5] and l[3] == HOT_ROW for l in links])
    length = np.array([g.length for g in geoms])

    # ---- link_base.npz (train_final_models.py 38행과 같은 키)
    link_id = LINK_BASE_ID + np.arange(n, dtype=np.int64)
    np.savez(mo / "link_base.npz", link_id=link_id, cx=cx, cy=cy, sido=np.full(n, 31, dtype=np.int16), rank=rank,
             lanes=np.where(rank == 104, 4, 2), spd=np.where(rank == 104, 60, 30), length=length,
             road_type=np.zeros(n, dtype=np.int64), f_node=NODE_BASE_ID + np.array([l[0] for l in links], dtype=np.int64),
             t_node=NODE_BASE_ID + np.array([l[1] for l in links], dtype=np.int64))

    # ---- 링크 특징(추론용 4년 윈도, M1용 2년 윈도)
    lam = np.where(hot, 6.0, 0.4)
    Fi = pd.DataFrame({c: rng.poisson(lam).astype(float) for c in LINK_COLS})
    Fi["ROAD_RANK"], Fi["LANES"], Fi["MAX_SPD"] = rank, np.where(rank == 104, 4, 2), np.where(rank == 104, 60, 30)
    Fi.to_pickle(mo / "link_feat_2022_25.pkl")
    Fm1 = pd.DataFrame({c: rng.poisson(lam).astype(float) for c in M1_COLS})
    Fm1["ROAD_RANK"], Fm1["LANES"], Fm1["MAX_SPD"] = rank, np.where(rank == 104, 4, 2), np.where(rank == 104, 60, 30)
    Fm1.to_pickle(mo / "link_feat_m1_2024_25.pkl")

    # ---- 모델 (작게 학습, 저장 형식은 실제와 같은 dict)
    m1 = HistGradientBoostingRegressor(loss="poisson", max_iter=30, random_state=0)
    m1.fit(Fm1[M1_COLS], rng.poisson(lam * 0.5))
    np.save(mo / "m1_pred.npy", m1.predict(Fm1[M1_COLS]).astype(np.float32))
    joblib.dump({"model": m1, "cols": M1_COLS}, models / "m1.joblib")

    k = 3000
    X = pd.DataFrame({"hour": rng.integers(0, 24, k), "dow": rng.integers(0, 7, k), "month": rng.integers(1, 13, k),
                      "sido": np.full(k, 31), "ta": rng.normal(13, 8, k), "rn": rng.exponential(0.3, k),
                      "ws": rng.exponential(2, k), "hm": rng.uniform(20, 95, k), "vs": rng.uniform(500, 5000, k),
                      "ts": rng.normal(15, 9, k), "dsnw": np.zeros(k)}).astype(np.float32)
    X = pd.concat([X, Fi.sample(k, replace=True, random_state=0).reset_index(drop=True)[LINK_COLS]], axis=1)
    cols = list(X.columns)
    m2 = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, rng.integers(0, len(TYPES), k))
    m3f = HistGradientBoostingClassifier(max_iter=20, random_state=0).fit(X, rng.random(k) < 0.05)
    joblib.dump({"model": m2, "cols": cols, "types": TYPES}, models / "m2.joblib")
    joblib.dump({"model": m3f, "cols": cols}, models / "m3_fatal.joblib")
    (mo / "meta.json").write_text(json.dumps({"types": TYPES, "ctx_cols": CTX, "link_cols": LINK_COLS, "m1_cols": M1_COLS,
                                              "synthetic": True}, ensure_ascii=False, indent=1), encoding="utf-8")

    # ---- M4 조건 표(조건 문장 1개가 나오게)
    pd.DataFrame([{"도로그룹": "104·105", "조건": "비 오는 밤", "IRR": 1.4, "하한": 1.2, "상한": 1.6, "해당시간수": 900,
                   "해당사고수": 300, "그룹사고수": 5000},
                  {"도로그룹": "107", "조건": "안개", "IRR": 1.05, "하한": 0.9, "상한": 1.2, "해당시간수": 50,
                   "해당사고수": 20, "그룹사고수": 3000}]).to_csv(mo / "m4_irr.csv", index=False, encoding="utf-8-sig")

    # ---- 도로 형상 shp (LINK_ID 순서 = link_base 순서)
    names = np.where(rank == 104, "가상대로", "")
    gpd.GeoDataFrame({"LINK_ID": link_id, "ROAD_NAME": names}, geometry=geoms, crs=5186) \
        .to_file(shp_dir / "MOCT_LINK.shp", engine="pyogrio", encoding="UTF-8")

    # ---- 사고 지점(구간 이름용, 5179)
    for y in (2024, 2025):
        i = rng.integers(0, n, 200)
        pd.DataFrame({"legaldong_name": np.where(cy[i] > np.median(cy), "가상동", "예시동"),
                      "x_crdnt": cx[i] + rng.normal(0, 30, 200), "y_crdnt": cy[i] + rng.normal(0, 30, 200)}) \
            .to_csv(acc_dir / f"accidents_{y}.csv", index=False, encoding="utf-8")

    hot_rows = [i for i, l in enumerate(links) if l[5] and l[3] == HOT_ROW]
    return {"n_links": n, "hot_rows": hot_rows, "links": links}


def l_route(info: dict) -> list[int]:
    """시험 경로(링크 행 번호, 지나간 순서): HOT_ROW 가로줄을 동쪽으로 2→12열, 이어서 12열을 북쪽으로 5→11행."""
    links = info["links"]
    idx = {(l[3], l[4], l[5]): i for i, l in enumerate(links)}
    east = [idx[(HOT_ROW, c, True)] for c in range(2, 12)]
    north = [idx[(r, 12, False)] for r in range(HOT_ROW, 11)]
    return east + north


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="tests/fixtures_private/synthetic_engine_data")
    a = ap.parse_args()
    info = build(Path(a.out))
    print(f"가짜 엔진 데이터: {a.out} (링크 {info['n_links']}개). ENGINE=v0 ENGINE_DATA_DIR={a.out} 로 서버를 띄울 수 있습니다.")


if __name__ == "__main__":
    main()
