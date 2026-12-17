"""구간 위험 모델(M1~M5)과 경로 리포트가 공유하는 데이터·특징 생성 모듈.

- 사고(링크 매칭 + 기상) 로드, 전국 링크 속성·중심점, 선그래프 인접행렬
- 링크 단위 이력 특징(구간·이웃·주변 밀도): 윈도(연도 집합)를 바꿔 학습/평가/추론에 재사용
- 사고 단위 특징(LOO, 자기 제외): M2/M3 학습용
"""
from pathlib import Path

import numpy as np
import pandas as pd
import pyogrio
import scipy.sparse as sp
from pyproj import Transformer
from scipy.spatial import cKDTree

ROOT = Path(__file__).resolve().parents[2]
LINK_SHP = ROOT / "data" / "raw" / "nodelink_2026-09-14" / "MOCT_LINK.shp"
OUT = ROOT / "data" / "model_outputs"
MODELS = ROOT / "models"
OUT.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

TYPES = ["추돌", "측면충돌", "정면충돌", "차대차기타", "보행자_횡단중", "보행자_기타", "차량단독"]
DOW = ["월요일", "화요일", "수요일", "목요일", "금요일", "토요일", "일요일"]
CTX = ["hour", "dow", "month", "sido", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"]
STRUCT = ["LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH", "degree", "node_deg_max"]
ROAD_CLASS = {101: "고속국도", 102: "도시고속도로", 103: "일반국도", 104: "특별·광역시도", 105: "국가지원지방도", 106: "지방도", 107: "시군도"}


def _type_of(h, m):
    if h == "차대차":
        return m if m in ("추돌", "측면충돌", "정면충돌") else "차대차기타"
    if h == "차대사람":
        return "보행자_횡단중" if m == "횡단중" else "보행자_기타"
    if h == "차량단독":
        return "차량단독"
    return None


def load_accidents() -> tuple[pd.DataFrame, list]:
    rows = []
    for y in range(2020, 2026):
        a = pd.read_csv(ROOT / f"data/taas_accidents_link/accidents_{y}.csv", dtype=str, low_memory=False,
                        usecols=["acdnt_no", "link_id", "x_crdnt", "y_crdnt"])
        w = pd.read_csv(ROOT / f"data/taas_accidents_weather/accidents_{y}.csv", dtype=str, low_memory=False,
                        usecols=["acdnt_no", "occrrnc_time_dc", "dfk_dc", "legaldong_name", "acdnt_hdc", "acdnt_mdc",
                                 "acdnt_gae_dc", "rdse_sttus_dc", "ta", "rn", "ws", "hm", "vs", "ts", "dsnw"])
        rows.append(w.merge(a, on="acdnt_no"))
    acc = pd.concat(rows, ignore_index=True)
    for c in ["occrrnc_time_dc", "dfk_dc", "acdnt_hdc", "acdnt_mdc", "acdnt_gae_dc", "legaldong_name", "rdse_sttus_dc"]:
        acc[c] = acc[c].str.strip()
    acc = acc.dropna(subset=["link_id"])
    acc["link_id"] = acc.link_id.astype(float).astype(np.int64)
    acc["year"] = acc.acdnt_no.str[:4].astype(int)
    acc["month"] = acc.acdnt_no.str[4:6].astype(int)
    acc["hour"] = acc.occrrnc_time_dc.str[:2].astype(int)
    acc["dow"] = acc.dfk_dc.map({d: i for i, d in enumerate(DOW)})
    sido_name = acc.legaldong_name.str.split().str[0].replace({"강원특별자치도": "강원도", "전북특별자치도": "전라북도"})
    cats = sorted(sido_name.unique())
    acc["sido"] = sido_name.map({c: i for i, c in enumerate(cats)})
    for c in ["ta", "rn", "ws", "hm", "vs", "ts", "dsnw", "x_crdnt", "y_crdnt"]:
        acc[c] = pd.to_numeric(acc[c], errors="coerce")
    acc["rn"] = acc.rn.fillna(0)
    acc["dsnw"] = acc.dsnw.fillna(0)
    acc["type"] = [_type_of(h, m) for h, m in zip(acc.acdnt_hdc, acc.acdnt_mdc)]
    acc = acc.dropna(subset=["type", "x_crdnt", "y_crdnt"]).reset_index(drop=True)
    acc["ty"] = acc.type.map({t: i for i, t in enumerate(TYPES)})
    acc["severe"] = acc.acdnt_gae_dc.isin(["사망사고", "중상사고"]).astype(int)
    acc["fatal"] = (acc.acdnt_gae_dc == "사망사고").astype(int)
    acc["ice"] = acc.rdse_sttus_dc.isin(["서리/결빙", "해빙"]).astype(int)
    return acc, cats


class Net:
    """전국 링크 속성, 중심점(EPSG:5179), 선그래프 인접행렬."""

    def __init__(self, with_geometry=True):
        gdf = pyogrio.read_dataframe(LINK_SHP, read_geometry=with_geometry,
                                     columns=["LINK_ID", "F_NODE", "T_NODE", "LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH"])
        if with_geometry:
            cen = gdf.geometry.centroid
            tr = Transformer.from_crs(gdf.crs, 5179, always_xy=True)
            cx, cy = tr.transform(cen.x.values, cen.y.values)
            self.crs = gdf.crs
            self.geometry = gdf.geometry
        L = pd.DataFrame(gdf.drop(columns="geometry", errors="ignore"))
        for c in L.columns:
            L[c] = pd.to_numeric(L[c], errors="coerce").fillna(0)
        L["LINK_ID"] = L.LINK_ID.astype(np.int64)
        self.L = L
        self.n = len(L)
        self.pos = pd.Series(np.arange(self.n), index=L.LINK_ID.values)
        if with_geometry:
            self.cx, self.cy = np.asarray(cx), np.asarray(cy)
        nodes = pd.Index(np.unique(np.r_[L.F_NODE.values, L.T_NODE.values]))
        self.nodes = nodes
        fi, ti = nodes.get_indexer(L.F_NODE), nodes.get_indexer(L.T_NODE)
        self.fi, self.ti = fi, ti
        r = np.arange(self.n)
        B = sp.csr_matrix((np.ones(2 * self.n), (np.r_[r, r], np.r_[fi, ti])), shape=(self.n, len(nodes)))
        A = (B @ B.T).tocsr()
        A.setdiag(0)
        A.eliminate_zeros()
        A.data[:] = 1
        self.A = A
        L["degree"] = np.asarray(A.sum(1)).ravel()
        nd = np.asarray(B.sum(0)).ravel()
        L["node_deg_max"] = np.maximum(nd[fi], nd[ti])

    def nb_max(self, v):
        """이웃 중 최댓값."""
        A = self.A
        out = np.zeros(self.n)
        nz = np.diff(A.indptr) > 0
        vals = v[A.indices]
        red = np.maximum.reduceat(vals, A.indptr[:-1][nz])
        out[nz] = red
        return out


def attach_link_index(acc: pd.DataFrame, net: Net) -> pd.DataFrame:
    acc = acc[acc.link_id.isin(net.pos.index)].reset_index(drop=True)
    acc["li"] = net.pos.reindex(acc.link_id.values).values
    return acc


def _counts(acc, net, years, mask=None):
    m = acc.year.isin(years).values
    if mask is not None:
        m &= mask
    return np.bincount(acc.li.values[m], minlength=net.n).astype(float)


def link_history_features(acc, net: Net, years, with_types=True):
    """링크 단위 이력 특징 (사고 단위 LOO 모델 추론 및 M1용)."""
    F = {}
    H = {"all": _counts(acc, net, years), "sev": _counts(acc, net, years, acc.severe.values == 1)}
    if with_types:
        for i, t in enumerate(TYPES):
            H[t] = _counts(acc, net, years, acc.ty.values == i)
    NB = {k: net.A @ v for k, v in H.items()}
    for k in H:
        F[f"link_{k}"] = H[k]
        F[f"nb_{k}"] = NB[k]
    for k in H:
        if k != "all":
            F[f"link_{k}_share"] = (H[k] + 0.5) / (H["all"] + 3.5)
            F[f"nb_{k}_share"] = (NB[k] + 0.5) / (NB["all"] + 3.5)
    ym = acc.year.isin(years).values
    xy = acc[["x_crdnt", "y_crdnt"]].values
    cc = np.c_[net.cx, net.cy]
    groups = {"all": ym, "ped": ym & acc.type.str.startswith("보행자").values,
              "single": ym & (acc.type.values == "차량단독"), "sev": ym & (acc.severe.values == 1)}
    for k, m in groups.items():
        t = cKDTree(xy[m])
        F[f"d300_{k}"] = t.query_ball_point(cc, 300, return_length=True).astype(float)
        if k == "all":
            F["d100_all"] = t.query_ball_point(cc, 100, return_length=True).astype(float)
    for k in ["ped", "single", "sev"]:
        F[f"d300_{k}_share"] = (F[f"d300_{k}"] + 0.5) / (F["d300_all"] + 3.5)
    F["nb2_all"] = net.A @ NB["all"] - net.L.degree.values * H["all"]
    F["nb_max_all"] = net.nb_max(H["all"])
    F["last_year_all"] = _counts(acc, net, years[-1:])
    df = pd.DataFrame(F)
    for c in STRUCT:
        df[c] = net.L[c].values
    nl = net.L.LANES.values
    df["nb_lanes_max"] = net.nb_max(nl)
    df["nb_spd_max"] = net.nb_max(net.L.MAX_SPD.values)
    return df.astype(np.float32)


def accident_features_loo(acc, net: Net, train_years):
    """사고 단위 특징: 학습기간 이력 기준, 학습 행은 자기 자신을 뺀다. (M2/M3 학습용, 사고 xy 기준 밀도)"""
    tr = acc.year.isin(train_years).values
    sev = acc.severe.values == 1
    H = {"all": _counts(acc, net, train_years), "sev": _counts(acc, net, train_years, sev)}
    for i, t in enumerate(TYPES):
        H[t] = _counts(acc, net, train_years, acc.ty.values == i)
    NB = {k: net.A @ v for k, v in H.items()}
    li = acc.li.values
    f = {}
    for k in H:
        own = tr * (1.0 if k == "all" else sev if k == "sev" else (acc.ty.values == TYPES.index(k)))
        f[f"link_{k}"] = H[k][li] - own
        f[f"nb_{k}"] = NB[k][li]
    for k in H:
        if k != "all":
            f[f"link_{k}_share"] = (f[f"link_{k}"] + 0.5) / (f["link_all"] + 3.5)
            f[f"nb_{k}_share"] = (f[f"nb_{k}"] + 0.5) / (f["nb_all"] + 3.5)
    xy = acc[["x_crdnt", "y_crdnt"]].values
    ym = tr
    groups = {"all": ym, "ped": ym & acc.type.str.startswith("보행자").values,
              "single": ym & (acc.type.values == "차량단독"), "sev": ym & sev}
    for k, m in groups.items():
        t = cKDTree(xy[m])
        f[f"d300_{k}"] = t.query_ball_point(xy, 300, return_length=True).astype(float) - m.astype(float)
    for k in ["ped", "single", "sev"]:
        f[f"d300_{k}_share"] = (f[f"d300_{k}"] + 0.5) / (f["d300_all"] + 3.5)
    df = pd.DataFrame(f)
    for c in STRUCT:
        df[c] = net.L[c].values[li]
    return df.astype(np.float32)


def context_frame(acc):
    return acc[CTX].astype(np.float32).reset_index(drop=True)
