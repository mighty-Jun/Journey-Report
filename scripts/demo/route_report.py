"""경로 위험 리포트 데모: 한국교통대 충주캠퍼스 → 의왕캠퍼스.

흐름: ① 표준노드링크 도로망에서 경로 생성(소요시간 최단) → ② 경로 위를 달린 것처럼 GPS 궤적 시뮬레이션(잡음 포함)
      → ③ HMM(비터비) 맵매칭으로 링크열 복원, 정답과 비교 → ④ 링크별 M1(구간 위험)·M2(사고 유형)·M3(사망 위험)·M4(조건)·M5(결빙)
      → ⑤ M6 경로 종합 점수(참조 경로 분포 대비 백분위) → ⑥ M9 기여도(그룹 제거) 문장 → 리포트(md) + 지도(png, html)

사전 조건: train_final_models.py, m4_condition_profile.py, m5_ice_module.py, save_m1_feat.py 실행 완료.
네이버 Maps API 결과를 저장·가공하지 않는다(경로는 자체 도로망에서 생성한 데모 궤적).
실행: python scripts/demo/route_report.py
"""
import json
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.strtree import STRtree

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "scripts" / "ml"))
from risk_core import CTX, ROAD_CLASS, TYPES  # noqa: E402

OUT, MODELS, REPORTS = ROOT / "data/model_outputs", ROOT / "models", ROOT / "reports"
ORIGIN = ("한국교통대학교 충주캠퍼스", 36.96976, 127.87133)
DEST = ("한국교통대학교 의왕캠퍼스", 37.314533, 126.953987)
GPS_STEP_M, GPS_NOISE_M, N_REF, SEED = 60.0, 8.0, 20, 7
VARIANT = sys.argv[1] if len(sys.argv) > 1 else "고속포함"   # "고속포함"(최단시간) | "일반도로"(고속도로 통행 강하게 회피)
TAG = {"고속포함": "", "일반도로": "_일반도로"}[VARIANT]
rng = np.random.default_rng(SEED)
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)


# ------------------------------------------------------------------ 로드
base = np.load(OUT / "link_base.npz")
meta = json.loads((OUT / "meta.json").read_text(encoding="utf-8"))
m1_pred = np.load(OUT / "m1_pred.npy")
Fi = pd.read_pickle(OUT / "link_feat_2022_25.pkl")
Fm1 = pd.read_pickle(OUT / "link_feat_m1_2024_25.pkl") if (OUT / "link_feat_m1_2024_25.pkl").exists() else None
Fice = pd.read_pickle(OUT / "link_ice_feat.pkl")
m4 = pd.read_csv(OUT / "m4_irr.csv") if (OUT / "m4_irr.csv").exists() else pd.DataFrame(columns=["도로그룹", "조건", "IRR", "하한", "상한", "해당시간수", "해당사고수", "그룹사고수"])
m5_report = json.loads((OUT / "m5_report.json").read_text(encoding="utf-8"))
M1, M2 = joblib.load(MODELS / "m1.joblib"), joblib.load(MODELS / "m2.joblib")
M3S, M3F, M5 = (joblib.load(MODELS / f"{n}.joblib") for n in ["m3_severe", "m3_fatal", "m5_ice"])
n = len(base["link_id"])
cx, cy, rank, spd, length = base["cx"], base["cy"], base["rank"], base["spd"], base["length"].astype(float)
f_node, t_node, sido = base["f_node"], base["t_node"], base["sido"]
log(f"링크 {n:,}개, 모델·특징 로드 완료 (M1 특징 {'있음' if Fm1 is not None else '없음 → M1 기여도 생략'})")

log("링크 지오메트리 로드...")
gdf = pyogrio.read_dataframe(ROOT / "data/raw/nodelink_2026-09-14/MOCT_LINK.shp", columns=["LINK_ID", "ROAD_NAME", "ROAD_NO"])
assert (gdf.LINK_ID.astype(np.int64).values == base["link_id"]).all(), "링크 순서 불일치"
geoms, crs = gdf.geometry.values, gdf.crs
road_name = gdf.ROAD_NAME.fillna("").astype(str).values
to5179 = Transformer.from_crs(crs, 5179, always_xy=True)
to4326 = Transformer.from_crs(crs, 4326, always_xy=True)
from_4326 = Transformer.from_crs(4326, 5179, always_xy=True)

# 사고 위치 라벨(가장 가까운 사고의 법정동)
lab = pd.concat([pd.read_csv(ROOT / f"data/taas_accidents_link/accidents_{y}.csv", dtype=str, usecols=["legaldong_name", "x_crdnt", "y_crdnt"], low_memory=False)
                 for y in (2024, 2025)]).dropna()
lab["x"], lab["y"] = lab.x_crdnt.astype(float), lab.y_crdnt.astype(float)
lab_tree = cKDTree(lab[["x", "y"]].values)
lab_name = lab.legaldong_name.str.strip().values


def place(links):
    d, i = lab_tree.query(np.c_[cx[links], cy[links]].mean(0, keepdims=True))
    return lab_name[i[0]] if d[0] < 3000 else "(사고 기록 없는 지역)"


# ------------------------------------------------------------------ ① 경로 (도로망 최단 시간)
nodes = np.unique(np.r_[f_node, t_node])
fi, ti = np.searchsorted(nodes, f_node), np.searchsorted(nodes, t_node)
speed = np.where(spd > 0, spd, 30)
w = length / (speed * 1000 / 3600)
if VARIANT == "일반도로":
    w = np.where(np.isin(rank, [101, 102]), w * 60, w)   # 고속·도시고속도로는 사실상 회피(제거하지는 않음)
E = pd.DataFrame({"u": np.r_[fi, ti], "v": np.r_[ti, fi], "w": np.r_[w, w], "li": np.r_[np.arange(n), np.arange(n)]})
E = E.sort_values("w").drop_duplicates(["u", "v"])
G = csr_matrix((E.w.values, (E.u.values, E.v.values)), shape=(len(nodes), len(nodes)))
edge_link = pd.Series(E.li.values, index=E.u.values.astype(np.int64) * len(nodes) + E.v.values)


def nearest_link(lat, lon):
    x, y = from_4326.transform(lon, lat)
    return int(np.argmin((cx - x) ** 2 + (cy - y) ** 2))


def path_links(src_node, dst_node, dist=None, pred=None):
    if pred is None:
        dist, pred = dijkstra(G, directed=False, indices=src_node, return_predecessors=True)
    seq, cur = [dst_node], dst_node
    while cur != src_node:
        cur = pred[cur]
        if cur < 0:
            return None
        seq.append(cur)
    seq = seq[::-1]
    return [int(edge_link[int(a) * len(nodes) + int(b)]) for a, b in zip(seq[:-1], seq[1:])], dist[dst_node]


a_link, b_link = nearest_link(ORIGIN[1], ORIGIN[2]), nearest_link(DEST[1], DEST[2])
res = path_links(int(fi[a_link]), int(ti[b_link]))
true_links, route_sec = res
log(f"경로 생성: 링크 {len(true_links):,}개, {length[true_links].sum() / 1000:.1f}km, 예상 {route_sec / 60:.0f}분")

# ------------------------------------------------------------------ ② GPS 시뮬레이션
pts, truth = [], []
prev_end = None
for li_ in true_links:
    g = geoms[li_]
    c = np.asarray(g.coords)
    if prev_end is not None and np.hypot(*(c[0] - prev_end)) > np.hypot(*(c[-1] - prev_end)):
        g = LineString(c[::-1])
    L = g.length
    for s in np.arange(min(GPS_STEP_M / 2, L / 2), L, GPS_STEP_M):
        p = g.interpolate(s)
        pts.append((p.x, p.y))
        truth.append(li_)
    prev_end = np.asarray(g.coords)[-1]
pts, truth = np.array(pts), np.array(truth)
obs = pts + rng.normal(0, GPS_NOISE_M, pts.shape)
log(f"GPS 시뮬레이션: {len(obs):,}점, 간격 {GPS_STEP_M:.0f}m, 잡음 σ={GPS_NOISE_M:.0f}m")

# ------------------------------------------------------------------ ③ HMM 맵매칭 (M7)
route_cxy = np.c_[cx[true_links], cy[true_links]]
d, _ = cKDTree(route_cxy).query(np.c_[cx, cy], distance_upper_bound=1500)
cand = np.where(np.isfinite(d))[0]
cg = geoms[cand]
tree = STRtree(cg)
pos_in = {int(l): i for i, l in enumerate(cand)}
log(f"맵매칭 후보 링크 {len(cand):,}개(경로 주변 1.5km)")


def candidates(pt, R):
    idx = tree.query(shapely.points(pt).buffer(R))
    if len(idx) == 0:
        return None
    dist = shapely.distance(cg[idx], shapely.points(pt))
    o = np.argsort(dist)[:6]
    return idx[o], dist[o]


# 인접 관계 (후보 링크끼리: 1-hop = 노드 공유, 2-hop = 중간 링크 하나)
cf, ct = f_node[cand], t_node[cand]
cn = np.unique(np.r_[cf, ct])
B = csr_matrix((np.ones(2 * len(cand)), (np.r_[np.arange(len(cand)), np.arange(len(cand))], np.r_[np.searchsorted(cn, cf), np.searchsorted(cn, ct)])), shape=(len(cand), len(cn)))
A1 = (B @ B.T).tocsr()
A1.data[:] = 1
A2 = (A1 @ A1).tocsr()
A2.data[:] = 1
SIG = 12.0


def viterbi(obs_pts):
    cands = [candidates(p, 50) or candidates(p, 200) for p in obs_pts]
    prev_c, prev_cost, back = None, None, []
    chosen = np.full(len(obs_pts), -1)
    keep = [i for i, c in enumerate(cands) if c is not None]
    path_state = []
    for k, i in enumerate(keep):
        ci, cd = cands[i]
        emis = cd ** 2 / (2 * SIG ** 2)
        if k == 0:
            cost, bp = emis, np.full(len(ci), -1)
        else:
            T = np.full((len(prev_c), len(ci)), 12.0)
            A1s, A2s = A1[prev_c][:, ci].toarray() > 0, A2[prev_c][:, ci].toarray() > 0
            T[A2s] = 2.5
            T[A1s] = 1.0
            T[prev_c[:, None] == ci[None, :]] = 0.0
            tot = prev_cost[:, None] + T
            bp = tot.argmin(0)
            cost = tot[bp, np.arange(len(ci))] + emis
        back.append((ci, bp))
        prev_c, prev_cost = ci, cost
    j = int(prev_cost.argmin())
    seq = []
    for ci, bp in reversed(back):
        seq.append(int(ci[j]))
        j = int(bp[j]) if bp[j] >= 0 else 0
    seq = seq[::-1]
    out = np.full(len(obs_pts), -1)
    out[keep] = cand[seq]
    return out


matched = viterbi(obs)
nearest = np.array([(lambda c: -1 if c is None else int(cand[c[0][0]]))(candidates(p, 50) or candidates(p, 200)) for p in obs])
acc_hmm, acc_near = float((matched == truth).mean() * 100), float((nearest == truth).mean() * 100)
seq_m = [int(x) for i, x in enumerate(matched) if x >= 0 and (i == 0 or x != matched[i - 1])]
rec = len(set(seq_m) & set(true_links)) / len(set(true_links)) * 100
prec = len(set(seq_m) & set(true_links)) / max(len(set(seq_m)), 1) * 100
log(f"맵매칭: 점 단위 정확도 HMM {acc_hmm:.1f}% / 최근접 {acc_near:.1f}%, 링크 재현율 {rec:.1f}% 정밀도 {prec:.1f}%")
route = []  # 매칭 결과 링크열(중복 제거, 순서 유지)
for x in seq_m:
    if x not in route:
        route.append(x)
route = np.array(route)

# ------------------------------------------------------------------ ④ 모델 출력
sido_mode = int(pd.Series(sido[sido >= 0]).mode().iloc[0])


def ctx_frame(rows, hour, dow, month, ta, ts, rn, hm, vs=5000, ws=2, dsnw=0):
    df = pd.DataFrame({"hour": hour, "dow": dow, "month": month, "sido": np.where(sido[rows] >= 0, sido[rows], sido_mode),
                       "ta": ta, "rn": rn, "ws": ws, "hm": hm, "vs": vs, "ts": ts, "dsnw": dsnw}, index=range(len(rows)))
    return df[CTX].astype(np.float32)


SC = {"평일 아침 8시·맑음(10월)": dict(hour=8, dow=1, month=10, ta=15, ts=15, rn=0, hm=60),
      "비 오는 밤 10시(10월)": dict(hour=22, dow=1, month=10, ta=14, ts=14, rn=3, hm=95)}
link_cols = meta["link_cols"]


def type_fatal(rows, sc):
    X = pd.concat([ctx_frame(rows, **sc), Fi.iloc[rows][link_cols].reset_index(drop=True)], axis=1)[M2["cols"]]
    return M2["model"].predict_proba(X), M3F["model"].predict_proba(X)[:, 1], X


R = route
sc0 = SC["평일 아침 8시·맑음(10월)"]
P_type, P_fatal, X0 = type_fatal(R, sc0)
BASE_FATAL = 0.0126
past4 = Fi["link_all"].values[R]          # 2022~25 구간 사고
m1_route = m1_pred[R]
thr99 = np.quantile(m1_pred, 0.99)
dist_km = length[R].sum() / 1000
log(f"경로 {dist_km:.1f}km, 링크 {len(R):,}개, M1 합 {m1_route.sum():.2f} (2년 기대 사고), 전국 상위1% 기준 {thr99:.3f}")

# ------------------------------------------------------------------ ⑤ M6 경로 점수 (참조 경로 분포)
ref_vals = []
cache = OUT / f"m6_reference{TAG}.npy"
if cache.exists():
    ref_vals = list(np.load(cache))
else:
    active = np.where(m1_pred > 0)[0]
    tries = 0
    while len(ref_vals) < N_REF and tries < 60:
        tries += 1
        s_link = int(rng.choice(active))
        dist_arr, pred = dijkstra(G, directed=False, indices=int(fi[s_link]), return_predecessors=True, limit=95 * 60)
        okn = np.where((dist_arr > 55 * 60) & (dist_arr < 90 * 60))[0]
        if len(okn) == 0:
            continue
        r = path_links(int(fi[s_link]), int(rng.choice(okn)), dist_arr, pred)
        if r is None:
            continue
        ls = r[0]
        ref_vals.append(m1_pred[ls].sum() / (length[ls].sum() / 1000))
    np.save(cache, np.array(ref_vals))
log(f"참조 경로 {len(ref_vals)}개 생성")
route_rate = m1_route.sum() / dist_km
percentile = float((np.array(ref_vals) < route_rate).mean() * 100)

# ------------------------------------------------------------------ 구간(세그먼트) 추출
rate_km_all = m1_pred / np.maximum(length / 1000, 0.1)
valid = length >= 100


def class_thr(q):
    return {int(r): float(np.quantile(rate_km_all[valid & (rank == r)], q)) for r in np.unique(rank[valid]) if (valid & (rank == r)).sum() > 200}


rate_route = m1_route / np.maximum(length[R] / 1000, 0.1)
for q in (0.99, 0.97, 0.95, 0.90):
    cls_q = class_thr(q)
    thr_vec = np.array([cls_q.get(int(r), np.inf) for r in rank[R]])
    flag = (rate_route >= thr_vec) & (length[R] >= 100)
    segs, i = [], 0
    while i < len(R):
        if flag[i]:
            j, gap, k = i, 0, i + 1
            while k < len(R) and gap <= 300:
                if flag[k]:
                    j, gap = k, 0
                else:
                    gap += length[R[k]]
                k += 1
            segs.append((i, j))
            i = j + 1
        else:
            i += 1
    if len(segs) >= 3:
        break
seg_info = []
for (i, j) in segs:
    ix = np.arange(i, j + 1)
    L_ = R[ix]
    seg_info.append({"idx": ix, "links": L_, "km": length[L_].sum() / 1000, "m1": m1_route[ix].sum(), "past4": past4[ix].sum(),
                     "n_flag": int(flag[ix].sum()), "hist_links": int((past4[ix] >= 3).sum()), "n_links": len(ix)})
seg_info.sort(key=lambda s: -s["m1"])
for _s in seg_info:
    _s["hidden"] = _s["hist_links"] / _s["n_links"] < 0.34
TOP = [x for x in seg_info if not x["hidden"]][:3] + [x for x in seg_info if x["hidden"]][:3]
log(f"고위험 구간 {len(seg_info)}개 중 상위 {len(TOP)}개 보고 (기준: 같은 도로유형 내 km당 위험 상위 {int(round((1 - q) * 100))}%)")

# ------------------------------------------------------------------ M9 기여도(그룹 제거)와 문장
GROUPS_M2 = {"구간 자체의 최근 사고 이력": [c for c in link_cols if c.startswith("link_")],
             "연결된 주변 도로 구간의 사고 이력": [c for c in link_cols if c.startswith("nb_")],
             "반경 300m 사고 밀도": [c for c in link_cols if c.startswith("d300_")],
             "도로 구조(차로수·제한속도·연결도 등, 길이 제외)": [c for c in link_cols if c in ("LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "degree", "node_deg_max")]}
med_all = Fi[link_cols].median()
GROUPS_M1 = {"구간 자체의 최근 사고 이력": [c for c in Fm1.columns if c.startswith("link_") or c == "last_year_all"] if Fm1 is not None else [],
             "연결된 주변 도로 구간의 사고 이력": [c for c in (Fm1.columns if Fm1 is not None else []) if c.startswith("nb_") and "lanes" not in c and "spd" not in c or c in ("nb2_all", "nb_max_all")],
             "반경 100·300m 사고 밀도": [c for c in (Fm1.columns if Fm1 is not None else []) if c.startswith("d300_") or c.startswith("d100_")],
             "도로 구조(차로수·제한속도·연결도 등, 길이 제외)": [c for c in (Fm1.columns if Fm1 is not None else []) if c in ("LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "degree", "node_deg_max", "nb_lanes_max", "nb_spd_max")]}
med_m1 = Fm1.median() if Fm1 is not None else None


def explain_m1(link):
    """링크 하나에 대해 M1 예측이 그룹을 중립값(전국 중앙값)으로 바꿨을 때 얼마나 줄어드는가."""
    if Fm1 is None:
        return None
    row = Fm1.iloc[[link]][M1["cols"]].copy()
    full = float(M1["model"].predict(row)[0])
    out = {}
    for g, cols in GROUPS_M1.items():
        r2 = row.copy()
        r2[cols] = med_m1[cols].values
        out[g] = full - float(M1["model"].predict(r2)[0])
    return full, out


def explain_type(row_idx, type_idx):
    X = X0.iloc[[row_idx]].copy()
    full = float(M2["model"].predict_proba(X)[0, type_idx])
    out = {}
    for g, cols in GROUPS_M2.items():
        r2 = X.copy()
        r2[cols] = med_all[cols].values
        out[g] = full - float(M2["model"].predict_proba(r2)[0, type_idx])
    return full, out


def road_cls(links):
    r = pd.Series(rank[links]).value_counts().index[0]
    return int(r), ROAD_CLASS.get(int(r), str(r))


STRUCT_COLS = ["LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "LENGTH", "degree", "node_deg_max"]


def ice_prob(links):
    """겨울 아침(1월 07시, 기온 -3℃·지면 -2℃, 무적설) 가정, 추운 날 사고가 난다면 결빙 노면일 확률 (M5)."""
    k = len(links)
    base_ctx = pd.DataFrame({"hour": 7, "dow": 1, "month": 1, "sido": np.where(sido[links] >= 0, sido[links], sido_mode), "ta": -3.0, "rn": 0.0,
                             "ws": 2.0, "hm": 85.0, "vs": 3000.0, "ts": -2.0, "dsnw": 0.0}, index=range(k))[CTX].astype(np.float32)
    X = pd.concat([base_ctx, Fice.iloc[links].reset_index(drop=True), Fi.iloc[links][STRUCT_COLS].reset_index(drop=True)], axis=1)[M5["cols"]]
    return M5["model"].predict_proba(X)[:, 1]


P_ice = ice_prob(R)
ice_med = float(np.median(P_ice))
m4_ok = m4[(m4.하한 > 1.10) & (m4.해당사고수 >= 150)]
rows_out = []
for k, s in enumerate(TOP, 1):
    ix, L_ = s["idx"], s["links"]
    wgt = m1_route[ix] / max(m1_route[ix].sum(), 1e-9)
    pt = (P_type[ix] * wgt[:, None]).sum(0)
    pf = float((P_fatal[ix] * wgt).sum())
    top2 = np.argsort(-pt)[:2]
    best_link = int(np.argmax(m1_route[ix]))
    e1 = explain_m1(L_[best_link])
    e2 = explain_type(int(ix[best_link]), int(top2[0]))
    rcode, rname = road_cls(L_)
    names = [x for x in pd.Series(road_name[L_]).replace("", np.nan).dropna().value_counts().index[:2]]
    cond = m4_ok[m4_ok.도로그룹.str.contains(str(rcode))]
    p_ice = float(P_ice[ix].max())
    rows_out.append(dict(hidden=s["hidden"], rank=k, km=s["km"], m1=s["m1"], past4=s["past4"], types=[(TYPES[t], float(pt[t])) for t in top2], pf=pf,
                         rname=rname, rcode=rcode, names=names, place=place(L_), cond=cond, e1=e1, e2=e2, ice=p_ice,
                         lonlat=to4326.transform(*np.asarray(geoms[L_[best_link]].centroid.coords)[0]), links=L_))

# ------------------------------------------------------------------ 사고다발 방식 대비
all_flag_links = np.concatenate([s["links"] for s in seg_info])
hist_links_share = float(sum(x["hist_links"] for x in seg_info) / max(sum(x["n_links"] for x in seg_info), 1) * 100)
low_hist = Fi["link_all"].values[R] < 3
share_low = float(m1_route[low_hist].sum() / max(m1_route.sum(), 1e-9) * 100)
ref_med = float(np.median(ref_vals)) if len(ref_vals) else float("nan")

# ------------------------------------------------------------------ 리포트 작성
TYPE_TXT = {"추돌": "추돌 사고", "측면충돌": "측면 충돌(교차로 등) 사고", "정면충돌": "정면 충돌 사고", "차대차기타": "차량 간 기타 사고",
            "보행자_횡단중": "보행자 횡단 중 사고", "보행자_기타": "보행자 사고", "차량단독": "차량 단독 사고"}
cls_km = pd.Series(length[R] / 1000).groupby(pd.Series(rank[R]).map(lambda r: ROAD_CLASS.get(int(r), str(r))).values).sum().sort_values(ascending=False)
L = []
L.append(f"# 경로 도로 위험 리포트 (데모)\n")
L.append(f"**경로: {ORIGIN[0]} → {DEST[0]}**  \n거리 약 {dist_km:.1f}km, 예상 {route_sec / 60:.0f}분(도로망 최단시간 경로), 구간(링크) {len(R):,}개  \n"
         f"도로 구성: " + ", ".join(f"{k} {v:.1f}km" for k, v in cls_km.items()) + "\n")
L.append("> 이 리포트는 **시연용**입니다. 경로는 자체 도로망(표준노드링크)에서 생성한 뒤 GPS 궤적을 시뮬레이션해 만들었고, 위험 추정은 2020~2025년 공공 사고 통계 기반 모델의 결과입니다. "
         "운전 행동 변화나 사고 감소 효과를 보장하지 않습니다.\n")
L.append("## 한눈에 보기\n")
L.append(f"- 이 경로의 **km당 기대 사고 건수(향후 2년, 모델 추정)는 {route_rate:.3f}건**으로, 같은 소요시간대(55~90분)의 참조 경로 {len(ref_vals)}개 중 **상위 {100 - percentile:.0f}% 수준**입니다"
         f"({'참조 경로보다 위험이 높은 편' if percentile >= 66 else '참조 경로보다 위험이 낮은 편' if percentile <= 33 else '참조 경로와 비슷한 수준'}).")
L.append(f"- 같은 도로 유형 안에서 km당 위험이 상위 {int(round((1 - q) * 100))}%에 드는 **주의 구간이 {len(seg_info)}곳**({sum(1 for x in seg_info if x["hidden"])}곳은 건수 기준으로 드러나지 않는 곳)이고, 각 유형별로 위험이 큰 구간을 아래에 정리했습니다.")
L.append(f"- 주의 구간을 이루는 링크 중 **{hist_links_share:.0f}%는 최근 4년(2022~25) 구간 자체 사고가 3건 이상**이라 건수 기준으로도 눈에 띄는 곳이고, 나머지 {100 - hist_links_share:.0f}%는 건수 기준으로는 드러나지 않지만 모델이 위험으로 추정한 곳입니다.")
L.append(f"- 이 경로의 모델 위험 합계 중 **{share_low:.0f}%**는 구간 자체 사고가 3건 미만인 링크에서 나옵니다(건수 기준 사고다발 방식으로는 반영되지 않는 부분).")
L.append(f"- 비교 참고: 참조 경로 {len(ref_vals)}개의 km당 기대 사고 중앙값은 {ref_med:.3f}건입니다. 참조 경로는 전국에서 무작위로 뽑은 것이라 도로 유형 구성이 다를 수 있습니다.\n")
for _title, _h in (("건수 기준으로도 눈에 띄는 주의 구간 (최근 사고가 잦은 곳)", False), ("건수 기준으로는 드러나지 않는 주의 구간 (모델이 이력·주변·구조로 추정한 곳)", True)):
    _grp = [r for r in rows_out if r["hidden"] == _h]
    L.append(f"## {_title}\n")
    if not _grp:
        L.append("- 해당하는 구간이 이 경로에는 없습니다.\n")
        continue
    for r in _grp:
            t1, t2 = r["types"]
            lon, lat = r["lonlat"]
            L.append(f"### {r['rank']}. {r['place']} 부근 ({r['rname']}{' · ' + ', '.join(r['names']) if r['names'] else ''}, 약 {r['km'] * 1000:.0f}m)")
            L.append(f"- **위험**: 이 구간의 향후 2년 기대 사고 {r['m1']:.2f}건(구간 합계, 최근 4년 실제 사고 {int(r['past4'])}건). 같은 도로 유형 중 km당 위험 상위 {int(round((1 - q) * 100))}% 이내.")
            L.append(f"- **사고가 난다면**: {TYPE_TXT[t1[0]]}일 가능성이 가장 높아요({t1[1] * 100:.0f}%), 다음은 {TYPE_TXT[t2[0]]}({t2[1] * 100:.0f}%).")
            fr = r["pf"] / BASE_FATAL
            if fr >= 1.5:
                L.append(f"- **심각도**: 사고 시 사망 사고로 이어질 확률이 전국 평균의 약 {fr:.1f}배로 추정돼요({r['pf'] * 100:.1f}%).")
            if len(r["cond"]):
                c = r["cond"].sort_values("IRR", ascending=False).iloc[0]
                L.append(f"- **조건**: {c['조건']} 때 이 도로 유형({c['도로그룹']})의 사고가 평소보다 약 {c['IRR']:.1f}배(95% 신뢰구간 {c['하한']:.2f}~{c['상한']:.2f}) 늘어요.")
            if r["ice"] >= 1.5 * ice_med:
                L.append(f"- **겨울 아침**: 기온이 낮을 때 이 구간에서 사고가 나면 결빙 노면일 확률이 약 {r['ice'] * 100:.1f}%로 추정돼요(이 경로 구간 중앙값 {ice_med * 100:.1f}%의 {r['ice'] / ice_med:.1f}배).")
            why = []
            if r["e1"] is not None:
                full, g = r["e1"]
                top = sorted(g.items(), key=lambda kv: -kv[1])[:2]
                why.append("위험 추정에 가장 크게 기여한 요인: " + ", ".join(f"{a}({b:+.2f}건)" for a, b in top if b > 0.0) if any(b > 0 for _, b in top) else "")
            full2, g2 = r["e2"]
            top2g = sorted(g2.items(), key=lambda kv: -kv[1])[0]
            if top2g[1] >= 0.02:
                why.append(f"{TYPE_TXT[t1[0]]} 가능성의 주된 근거: {top2g[0]}({top2g[1] * 100:+.1f}%p)")
            L.append("- **왜냐하면**: " + " / ".join(x for x in why if x))
            L.append(f"- 위치: 위도 {lat:.5f}, 경도 {lon:.5f}\n")

L.append("## 조건별 안내 (이 경로 전체)\n")
for name, sc in SC.items():
    Pt, Pf, _ = type_fatal(R, sc)
    wg = m1_route / max(m1_route.sum(), 1e-9)
    ped = float((Pt[:, [TYPES.index('보행자_횡단중'), TYPES.index('보행자_기타')]].sum(1) * wg).sum())
    sgl = float((Pt[:, TYPES.index('차량단독')] * wg).sum())
    L.append(f"- **{name}**: 위험 가중 평균 기준, 사고가 난다면 보행자 사고 {ped * 100:.0f}%, 차량 단독 사고 {sgl * 100:.0f}%, 사망 확률 {float((Pf * wg).sum()) * 100:.1f}%.")
L.append("")
L.append("## 데모 검증 정보\n")
L.append(f"- **맵매칭(M7)**: 시뮬레이션 GPS {len(obs):,}점(간격 {GPS_STEP_M:.0f}m, 잡음 σ={GPS_NOISE_M:.0f}m)을 도로 링크열로 복원 — HMM(비터비) 점 단위 정확도 **{acc_hmm:.1f}%**, 단순 최근접 매칭 {acc_near:.1f}%. 링크 재현율 {rec:.1f}%, 정밀도 {prec:.1f}%.")
ev = meta["m1_eval"]["과거2년0건"]
L.append(f"- **구간 위험(M1)**: 전국 평가(2022~23 이력 → 2024~25 사고), 과거 2년 사고 0건 링크에서 위험 상위 20%가 다음 2년 사고의 **{ev['M1']['상위20%']}%** 포착(과거 4년 건수 순위 {ev['B2 과거4년건수']['상위20%']}%), AUC {ev['M1']['AUC']} (기준선 {ev['B2 과거4년건수']['AUC']}).")
m5r = m5_report
L.append(f"- **결빙(M5)**: 추운 날 사고의 결빙 노면 여부 ROC-AUC {m5r['B 언제·날씨만']['ROC-AUC']} → {m5r['M5 + 구조 + 구간·이웃 결빙 이력']['ROC-AUC']} (구간 정보의 추가 기여는 작고, 결빙 여부는 주로 날씨가 결정). 문장은 경로 중앙값의 1.5배 이상일 때만 표시.")
L.append("- **사고 유형(M2)·심각도(M3)**: 2024~25 평가, 보행자 사고 AUC 0.74~0.75, 차량단독 0.73, 사망 AUC 0.77 (`구간위험_검증결과.md` 5절).")
L.append("- **한계**: 교통량 미보정, 위험 상위권(상위 1~5%)의 정밀 식별은 약함, 구간 위치 라벨은 가까운 사고의 법정동으로 근사, 일방통행 등 도로 방향은 고려하지 않음.\n")
(REPORTS / f"demo_충주-의왕_경로위험리포트{TAG}.md").write_text("\n".join(L), encoding="utf-8")
log("리포트 저장")

# ------------------------------------------------------------------ 지도 (png + html)
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

for fn in ("Malgun Gothic", "NanumGothic", "AppleGothic"):
    if any(fn in f.name for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = fn
        break
plt.rcParams["axes.unicode_minus"] = False
lines, vals = [], []
for l_ in R:
    c = np.asarray(geoms[l_].coords)
    lines.append(c)
    vals.append(m1_pred[l_] / max(length[l_] / 1000, 0.02))
vals = np.array(vals)
fig, ax = plt.subplots(figsize=(8, 9))
vmax = np.quantile(vals, 0.97) + 1e-9
cmap = plt.get_cmap("YlOrRd")
for c, v in zip(lines, vals):
    ax.plot(c[:, 0], c[:, 1], color=cmap(min(v / vmax, 1)), lw=1.6)
for r in rows_out:
    l_ = r["links"][int(np.argmax(m1_route[np.isin(R, r["links"])]))]
    c = np.asarray(geoms[l_].centroid.coords)[0]
    ax.scatter(*c, s=80, facecolor="none", edgecolor="blue", lw=2, zorder=5)
    ax.annotate(str(r["rank"]), c, xytext=(5, 5), textcoords="offset points", color="blue", fontsize=11, weight="bold")
ax.set_aspect("equal")
ax.set_title(f"{ORIGIN[0]} → {DEST[0]}  (선 색: km당 기대 사고, 파란 원: 주의 구간)")
ax.set_xticks([]); ax.set_yticks([])
fig.tight_layout()
fig.savefig(REPORTS / f"demo_충주-의왕_지도{TAG}.png", dpi=130)
log("지도 png 저장")

feat = []
for l_, v in zip(R, vals):
    c = np.asarray(geoms[l_].coords)
    lon, lat = to4326.transform(c[:, 0], c[:, 1])
    feat.append({"type": "Feature", "properties": {"v": float(min(v / vmax, 1)), "road": road_name[l_]}, "geometry": {"type": "LineString", "coordinates": [[float(a), float(b)] for a, b in zip(lon, lat)]}})
marks = [{"lat": r["lonlat"][1], "lon": r["lonlat"][0], "txt": f"{r['rank']}. {r['place']} — 기대 사고 {r['m1']:.2f}건, {TYPE_TXT[r['types'][0][0]]} 가능성 {r['types'][0][1] * 100:.0f}%"} for r in rows_out]
html = f"""<!doctype html><html><head><meta charset="utf-8"><title>경로 위험 리포트 지도</title>
<meta name="viewport" content="width=device-width, initial-scale=1">
<link rel="stylesheet" href="https://unpkg.com/leaflet@1.9.4/dist/leaflet.css"><script src="https://unpkg.com/leaflet@1.9.4/dist/leaflet.js"></script>
<style>html,body,#m{{height:100%;margin:0}}</style></head><body><div id="m"></div><script>
var map=L.map('m');L.tileLayer('https://{{s}}.tile.openstreetmap.org/{{z}}/{{x}}/{{y}}.png',{{attribution:'&copy; OpenStreetMap'}}).addTo(map);
var data={json.dumps(feat, ensure_ascii=False)};var marks={json.dumps(marks, ensure_ascii=False)};
function col(v){{var r=255,g=Math.round(220*(1-v)),b=Math.round(80*(1-v));return 'rgb('+r+','+g+','+b+')';}}
var layer=L.geoJSON(data,{{style:function(f){{return {{color:col(f.properties.v),weight:5,opacity:.9}}}}}}).addTo(map);map.fitBounds(layer.getBounds());
marks.forEach(function(m){{L.circleMarker([m.lat,m.lon],{{radius:9,color:'blue',weight:3,fillOpacity:.1}}).addTo(map).bindPopup(m.txt)}});
</script></body></html>"""
(REPORTS / f"demo_충주-의왕_지도{TAG}.html").write_text(html, encoding="utf-8")
log("지도 html 저장 — 완료")
