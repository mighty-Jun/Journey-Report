"""엔진 v0: scripts/demo/route_report.py를 서버에서 부를 수 있게 옮긴 것 (분담계획서 5절).

목적은 파이프라인을 끝까지 연결하는 것이고 모델 품질을 고치는 것이 아니다. 계산 로직은 데모 그대로이고
바꾼 것은 5절의 8개 항목뿐이다.

  1. 데이터 로드(데모 47~76행) → 생성자. 서버 시작 때 한 번만 읽는다. 요청마다 쓰는 분위 기준표도 여기서 미리 계산한다.
  2. 경로 생성·GPS 시뮬레이션(84~136행) → 엔진에서 뺐다. 시험용은 tests/tools/simulate_trip.py.
  3. 맵매칭 후보(139~141행) → 정답 경로가 아니라 **입력 GPS 점 주변 1.5km**의 링크에서 고른다.
     입력 위경도는 EPSG:5179(링크 중심점 cx·cy 좌표계)와 링크 형상 좌표계 둘 다로 바꿔 쓴다.
  4. M6 경로 점수·참조 경로(244~267행, 405~406·410행) → 삭제.
  5. 확률 % 문장 → 삭제. 유형은 "가능성이 가장 높아요", 사망은 "평균의 약 ○배"만 남김.
     경로 전체 조건별 안내(443~449행)와 결빙 문장(430행)은 끈다(결빙용 Fice·M5는 읽지도 않는다).
  6. 사망 배수 분모 BASE_FATAL 0.0126 → 0.0135(모델 평균 예측).
  7. md·png·html 출력 → 리포트 JSON(contracts/report.schema.json). "데모 검증 정보" 절은 뺐다.
  8. 밖으로 내는 링크는 행 번호가 아니라 base["link_id"]의 LINK_ID.

추가로 정한 것(모델 담당 검토 필요)
  - GPS 점 솎아내기: 시간순 정렬 → 수평 정확도 50m 초과 점 제외 → 직전 점과 60m 이상 떨어진 점만 남김.
    60m는 데모에서 맵매칭을 검증한 간격이다. 남은 점이 5개 미만이면 too_short.
  - 향후 2년 기대 사고 건수(절대값) 문장은 넣지 않았다. 대신 "최근 4년 이 구간 사고 N건"(실측 사실)을 info 문장으로 넣었다.
  - 기여도(M9) 문장은 숫자 없이 그룹 이름만 쓴다.

바꾸지 않은 것(알려진 한계, v1에서 다룸): 도로 방향·일방통행 무시, 전이 비용이 링크 칸 수 기준, 주의 구간 선정 규칙,
"평일 아침 맑음" 고정 시나리오, 구간 이름을 가까운 사고 지점의 법정동으로 붙이는 근사.
"""
from __future__ import annotations

import json
import logging
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import pyogrio
import shapely
from pyproj import Transformer
from scipy.sparse import csr_matrix
from scipy.spatial import cKDTree
from shapely.geometry import LineString
from shapely.strtree import STRtree

from engine.interface import Engine, EngineError
from engine.v0.constants import CTX, ROAD_CLASS, TYPES
from engine.v0.rules import segments

KST = timezone(timedelta(hours=9))
log = logging.getLogger("journey.engine.v0")

# ---- 맵매칭 (SIG·후보 반경·전이 비용은 데모 값)
CAND_RADIUS_M = 1500.0
SIG = 12.0
THIN_M = 60.0
MAX_ACC_M = 50.0
MIN_POINTS = 5

# ---- 리포트
BASE_FATAL = 0.0135
SC0 = dict(hour=8, dow=1, month=10, ta=15, ts=15, rn=0, hm=60)   # "평일 아침 8시·맑음(10월)"
SEG_QUANTILES = (0.99, 0.97, 0.95, 0.90)
SIMPLIFY_M = 3.0   # 지도 표시용 형상 단순화 허용 오차(m). 계산에는 영향 없음
STRUCT_M2 = ("LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "degree", "node_deg_max")
STRUCT_M1 = STRUCT_M2 + ("nb_lanes_max", "nb_spd_max")
G_SELF, G_NB, G_STRUCT = "구간 자체의 최근 사고 이력", "연결된 주변 도로 구간의 사고 이력", "도로 구조(차로수·제한속도·연결도 등)"
TYPE_TXT = {"추돌": "추돌 사고", "측면충돌": "측면 충돌(교차로 등) 사고", "정면충돌": "정면 충돌 사고", "차대차기타": "차량 간 기타 사고",
            "보행자_횡단중": "보행자 횡단 중 사고", "보행자_기타": "보행자 사고", "차량단독": "차량 단독 사고"}
NOTICES = ["2020~2025년 공공 사고 통계 기반 추정이며 교통량은 반영하지 않았습니다.",
           "시간·날씨는 평일 아침 맑은 날로 가정한 결과입니다.",
           "도로 방향(상행·하행)은 구분하지 않았습니다.",
           "위험 추정 결과이며 사고 감소를 보장하지 않습니다."]

REQUIRED = ["data/model_outputs/link_base.npz", "data/model_outputs/meta.json", "data/model_outputs/m1_pred.npy",
            "data/model_outputs/link_feat_2022_25.pkl", "models/m1.joblib", "models/m2.joblib", "models/m3_fatal.joblib",
            "data/raw/nodelink_2026-09-14/MOCT_LINK.shp", "data/taas_accidents_link/accidents_2024.csv",
            "data/taas_accidents_link/accidents_2025.csv"]


class EngineV0(Engine):
    version = "v0-2026.11"
    network_version = "2026-09-14"

    # ================================================================== 로드 (데모 47~76행 + 미리 계산)
    def __init__(self, data_dir: Path):
        t0 = time.time()
        root = Path(data_dir)
        missing = [p for p in REQUIRED if not (root / p).exists()]
        if missing:
            raise FileNotFoundError("엔진 v0 데이터가 없습니다: " + ", ".join(missing))
        out, models = root / "data/model_outputs", root / "models"

        base = np.load(out / "link_base.npz")
        self.link_id = base["link_id"].astype(np.int64)
        self.cx, self.cy = base["cx"].astype(float), base["cy"].astype(float)
        self.rank, self.length = base["rank"], base["length"].astype(float)
        self.f_node, self.t_node, self.sido = base["f_node"], base["t_node"], base["sido"]
        meta = json.loads((out / "meta.json").read_text(encoding="utf-8"))
        self.link_cols = meta["link_cols"]
        self.m1_pred = np.load(out / "m1_pred.npy")
        self.Fi = pd.read_pickle(out / "link_feat_2022_25.pkl")
        p_m1 = out / "link_feat_m1_2024_25.pkl"
        self.Fm1 = pd.read_pickle(p_m1) if p_m1.exists() else None
        p_m4 = out / "m4_irr.csv"
        m4 = pd.read_csv(p_m4) if p_m4.exists() else pd.DataFrame(columns=["도로그룹", "조건", "IRR", "하한", "상한", "해당시간수", "해당사고수", "그룹사고수"])
        self.M1 = joblib.load(models / "m1.joblib")
        self.M2 = joblib.load(models / "m2.joblib")
        self.M3F = joblib.load(models / "m3_fatal.joblib")
        log.info("모델·특징 로드 %.0fs (링크 %d개, M1 특징 %s)", time.time() - t0, len(self.link_id),
                 "있음" if self.Fm1 is not None else "없음 → M1 기여도 생략")

        gdf = pyogrio.read_dataframe(root / "data/raw/nodelink_2026-09-14/MOCT_LINK.shp", columns=["LINK_ID", "ROAD_NAME"])
        if not (gdf.LINK_ID.astype(np.int64).values == self.link_id).all():
            raise RuntimeError("링크 형상(shp)과 link_base.npz의 링크 순서가 다릅니다")
        self.geoms = np.asarray(gdf.geometry.values, dtype=object)
        self.road_name = gdf.ROAD_NAME.fillna("").astype(str).values
        crs = gdf.crs
        del gdf
        self.to4326 = Transformer.from_crs(crs, 4326, always_xy=True)
        self.from4326_geom = Transformer.from_crs(4326, crs, always_xy=True)   # GPS → 링크 형상 좌표계
        self.from4326_5179 = Transformer.from_crs(4326, 5179, always_xy=True)  # GPS → cx·cy 좌표계(데모 from_4326)

        lab = pd.concat([pd.read_csv(root / f"data/taas_accidents_link/accidents_{y}.csv", dtype=str,
                                     usecols=["legaldong_name", "x_crdnt", "y_crdnt"], low_memory=False) for y in (2024, 2025)]).dropna()
        self.lab_tree = cKDTree(np.c_[lab.x_crdnt.astype(float).values, lab.y_crdnt.astype(float).values])
        self.lab_name = lab.legaldong_name.str.strip().values
        del lab

        # ---- 요청마다 다시 계산하지 않도록 미리 만들어 두는 것
        self.id_index = pd.Index(self.link_id)
        self.past4_all = self.Fi["link_all"].values
        self.sido_mode = int(pd.Series(self.sido[self.sido >= 0]).mode().iloc[0])
        rate_km_all = self.m1_pred / np.maximum(self.length / 1000, 0.1)
        valid = self.length >= 100
        self.class_thr = {}   # q → {도로 등급: km당 M1 분위값} (데모 class_thr)
        for q in SEG_QUANTILES:
            self.class_thr[q] = {int(r): float(np.quantile(rate_km_all[valid & (self.rank == r)], q))
                                 for r in np.unique(self.rank[valid]) if (valid & (self.rank == r)).sum() > 200}
        lc = self.link_cols
        self.groups_m2 = {G_SELF: [c for c in lc if c.startswith("link_")],
                          G_NB: [c for c in lc if c.startswith("nb_")],
                          "반경 300m 사고 밀도": [c for c in lc if c.startswith("d300_")],
                          G_STRUCT: [c for c in lc if c in STRUCT_M2]}
        self.med_all = self.Fi[lc].median()
        if self.Fm1 is not None:
            fc = list(self.Fm1.columns)
            self.groups_m1 = {G_SELF: [c for c in fc if c.startswith("link_") or c == "last_year_all"],
                              G_NB: [c for c in fc if c.startswith("nb_") and "lanes" not in c and "spd" not in c or c in ("nb2_all", "nb_max_all")],
                              "반경 100·300m 사고 밀도": [c for c in fc if c.startswith("d300_") or c.startswith("d100_")],
                              G_STRUCT: [c for c in fc if c in STRUCT_M1]}
            self.med_m1 = self.Fm1.median()
        self.m4_ok = m4[(m4.하한 > 1.10) & (m4.해당사고수 >= 150)]
        log.info("엔진 v0 준비 완료 %.0fs", time.time() - t0)

    # ================================================================== 맵매칭 (데모 138~212행)
    def match(self, points: list[dict]) -> list[int]:
        if len(points) < 2:
            raise EngineError("too_short", "GPS 점이 2개 미만입니다")
        t = np.array([p["t"] for p in points], dtype=np.int64)
        lat = np.array([p["lat"] for p in points], dtype=float)
        lon = np.array([p["lon"] for p in points], dtype=float)
        acc = np.array([p.get("acc") if p.get("acc") is not None else np.nan for p in points], dtype=float)
        o = np.argsort(t, kind="stable")
        lat, lon, acc = lat[o], lon[o], acc[o]
        ok = np.isfinite(lat) & np.isfinite(lon) & ~(acc > MAX_ACC_M)   # 정확도가 없는(nan) 점은 남긴다
        lat, lon = lat[ok], lon[ok]
        if len(lat) < 2:
            raise EngineError("too_short", "쓸 수 있는 GPS 점이 부족합니다")

        x5, y5 = (np.asarray(a) for a in self.from4326_5179.transform(lon, lat))
        keep, lx, ly = [0], x5[0], y5[0]
        for i in range(1, len(x5)):
            if (x5[i] - lx) ** 2 + (y5[i] - ly) ** 2 >= THIN_M ** 2:
                keep.append(i)
                lx, ly = x5[i], y5[i]
        if len(keep) < MIN_POINTS:
            raise EngineError("too_short", f"주행 거리가 너무 짧습니다(유효 점 {len(keep)}개)")
        keep = np.array(keep)
        obs5 = np.c_[x5[keep], y5[keep]]
        xs, ys = self.from4326_geom.transform(lon[keep], lat[keep])
        obs = np.c_[np.asarray(xs), np.asarray(ys)]

        # 후보: 입력 GPS 점에서 1.5km 안에 중심점이 있는 링크 (데모는 정답 경로 주변이었다 → 5절 3항)
        R = CAND_RADIUS_M
        (x0, y0), (x1, y1) = obs5.min(0) - R, obs5.max(0) + R
        sub = np.where((self.cx >= x0) & (self.cx <= x1) & (self.cy >= y0) & (self.cy <= y1))[0]
        if len(sub) == 0:
            raise EngineError("match_failed", "주변에 도로 링크가 없습니다(도로망 범위 밖)")
        d, _ = cKDTree(obs5).query(np.c_[self.cx[sub], self.cy[sub]], distance_upper_bound=R)
        cand = sub[np.isfinite(d)]
        if len(cand) == 0:
            raise EngineError("match_failed", "주변에 도로 링크가 없습니다(도로망 범위 밖)")

        matched = self._viterbi(obs, cand)
        seq_m = [int(x) for i, x in enumerate(matched) if x >= 0 and (i == 0 or x != matched[i - 1])]
        route = []   # 중복 제거, 순서 유지 (데모 208~212행)
        seen = set()
        for x in seq_m:
            if x not in seen:
                seen.add(x)
                route.append(x)
        if not route:
            raise EngineError("match_failed", "GPS 점을 도로에 맞추지 못했습니다")
        return [int(v) for v in self.link_id[route]]

    def _viterbi(self, obs: np.ndarray, cand: np.ndarray) -> np.ndarray:
        """데모 viterbi 그대로. 반환: 점마다 매칭된 링크 행 번호(-1 = 후보 없음)."""
        cg = self.geoms[cand]
        tree = STRtree(cg)

        def candidates(pt, rad):
            idx = tree.query(shapely.points(pt).buffer(rad))
            if len(idx) == 0:
                return None
            dist = shapely.distance(cg[idx], shapely.points(pt))
            o = np.argsort(dist)[:6]
            return idx[o], dist[o]

        cf, ct = self.f_node[cand], self.t_node[cand]
        cn = np.unique(np.r_[cf, ct])
        k = len(cand)
        B = csr_matrix((np.ones(2 * k), (np.r_[np.arange(k), np.arange(k)], np.r_[np.searchsorted(cn, cf), np.searchsorted(cn, ct)])),
                       shape=(k, len(cn)))
        A1 = (B @ B.T).tocsr()
        A1.data[:] = 1
        A2 = (A1 @ A1).tocsr()
        A2.data[:] = 1

        cands = [candidates(p, 50) or candidates(p, 200) for p in obs]
        keep = [i for i, c in enumerate(cands) if c is not None]
        if not keep:
            raise EngineError("match_failed", "GPS 점 200m 안에 도로가 없습니다")
        prev_c, prev_cost, back = None, None, []
        for n_, i in enumerate(keep):
            ci, cd = cands[i]
            emis = cd ** 2 / (2 * SIG ** 2)
            if n_ == 0:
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
        out = np.full(len(obs), -1)
        out[keep] = cand[seq]
        return out

    # ================================================================== 리포트 (데모 214~441행)
    def report(self, link_ids, *, started_at=None, ended_at=None, context=None) -> dict:
        if not link_ids:
            raise EngineError("too_short", "링크열이 비었습니다")
        rows = self.id_index.get_indexer(np.asarray(link_ids, dtype=np.int64))
        if (rows < 0).any():
            raise EngineError("match_failed", f"도로망({self.network_version})에 없는 LINK_ID가 {int((rows < 0).sum())}개 있습니다")
        R = rows
        length, rank = self.length, self.rank
        P_type, P_fatal, X0 = self._type_fatal(R, SC0)
        past4 = self.past4_all[R]
        m1_route = self.m1_pred[R]
        dist_km = float(length[R].sum() / 1000)

        # ---- 구간 추출 (데모 269~309행)
        rate_route = m1_route / np.maximum(length[R] / 1000, 0.1)
        for q in SEG_QUANTILES:
            thr_vec = np.array([self.class_thr[q].get(int(r), np.inf) for r in rank[R]])
            flag = (rate_route >= thr_vec) & (length[R] >= 100)
            segs = self._segments(flag, R)
            if len(segs) >= 3:
                break
        seg_info = []
        for (i, j) in segs:
            ix = np.arange(i, j + 1)
            L_ = R[ix]
            seg_info.append({"idx": ix, "links": L_, "km": length[L_].sum() / 1000, "m1": m1_route[ix].sum(),
                             "past4": past4[ix].sum(), "hist_links": int((past4[ix] >= 3).sum()), "n_links": len(ix)})
        seg_info.sort(key=lambda s: -s["m1"])
        for s in seg_info:
            s["hidden"] = s["hist_links"] / s["n_links"] < 0.34
        TOP = [x for x in seg_info if not x["hidden"]][:3] + [x for x in seg_info if x["hidden"]][:3]
        pct = int(round((1 - q) * 100))

        # ---- 구간별 문장 (데모 366~441행)
        sections = []
        for k, s in enumerate(TOP, 1):
            ix, L_ = s["idx"], s["links"]
            wgt = m1_route[ix] / max(m1_route[ix].sum(), 1e-9)
            pt = (P_type[ix] * wgt[:, None]).sum(0)
            pf = float((P_fatal[ix] * wgt).sum())
            t1 = TYPES[int(np.argsort(-pt)[0])]
            best = int(np.argmax(m1_route[ix]))
            e1 = self._explain_m1(int(L_[best]))
            e2 = self._explain_type(X0, int(ix[best]), TYPES.index(t1))
            rcode, rname = self._road_cls(L_)
            names = [x for x in pd.Series(self.road_name[L_]).replace("", np.nan).dropna().value_counts().index[:2]]
            place = self._place(L_)

            sent = [{"kind": "risk", "text": f"같은 도로 유형 중 km당 사고 위험이 상위 {pct}% 안에 드는 구간이에요."},
                    {"kind": "info", "text": f"최근 4년(2022~2025) 이 구간에서 기록된 사고는 {int(s['past4'])}건이에요."},
                    {"kind": "type", "text": f"사고가 난다면 {TYPE_TXT[t1]}일 가능성이 가장 높아요."}]
            fr = pf / BASE_FATAL
            if fr >= 1.5:
                sent.append({"kind": "severity", "text": f"사고가 나면 사망 사고로 이어질 위험이 전국 평균의 약 {fr:.1f}배로 추정돼요."})
            cond = self.m4_ok[self.m4_ok.도로그룹.astype(str).str.contains(str(rcode))]
            if len(cond):
                c = cond.sort_values("IRR", ascending=False).iloc[0]
                sent.append({"kind": "condition", "text": f"{c['조건']} 때 이 도로 유형({c['도로그룹']})의 사고가 평소보다 약 {c['IRR']:.1f}배 늘어요."})
            if e1 is not None:
                top = [g for g, v in sorted(e1.items(), key=lambda kv: -kv[1])[:2] if v > 0]
                if top:
                    sent.append({"kind": "reason", "text": "위험이 높게 추정된 주된 이유: " + ", ".join(top)})
            g2, v2 = sorted(e2.items(), key=lambda kv: -kv[1])[0]
            if v2 >= 0.02:
                sent.append({"kind": "reason", "text": f"{TYPE_TXT[t1]} 가능성이 높게 나온 주된 근거: {g2}"})

            lon, lat = self.to4326.transform(*np.asarray(self.geoms[L_[best]].centroid.coords)[0])
            sections.append({
                "id": f"s{k}", "rank": k,
                "title": f"{place} 부근" if place else (names[0] if names else f"주의 구간 {k}"),
                "road": " · ".join([rname] + names),
                "length_m": round(float(s["km"]) * 1000),
                "badges": [{"code": "not_designated", "label": "사고 건수로는 드러나지 않음"}] if s["hidden"]
                          else [{"code": "frequent", "label": "최근 사고 잦음"}],
                "center": [round(float(lon), 6), round(float(lat), 6)],
                "geometry": {"type": "LineString", "coordinates": self._line_coords(L_)},
                "sentences": sent,
            })

        # ---- 요약
        cls_km = pd.Series(length[R] / 1000).groupby(
            pd.Series(rank[R]).map(lambda r: ROAD_CLASS.get(int(r), str(r))).values).sum().sort_values(ascending=False)
        n_hidden = sum(1 for s in TOP if s["hidden"])
        if not TOP:
            headline = "이번 경로에는 주의 구간이 없어요."
        else:
            headline = f"주의 구간이 {len(TOP)}곳 있어요."
            if n_hidden:
                headline += f" 그중 {n_hidden}곳은 사고 건수만으로는 드러나지 않지만 위험이 높게 추정되는 곳이에요."
        duration = round((ended_at - started_at).total_seconds() / 60) if started_at and ended_at else None
        return {
            "schema_version": 1,
            "engine_version": self.version,
            "generated_at": datetime.now(KST).isoformat(timespec="seconds"),
            "summary": {"distance_km": round(dist_km, 1), "duration_min": duration, "n_links": int(len(R)),
                        "road_mix": [{"name": str(n), "km": round(float(v), 1)} for n, v in cls_km.items()],
                        "headline": headline},
            "route": {"type": "LineString", "coordinates": self._line_coords(R)},
            "sections": sections,
            "notices": list(NOTICES),
        }

    # ================================================================== 보조 함수 (데모와 같은 계산)
    def _ctx_frame(self, rows, hour, dow, month, ta, ts, rn, hm, vs=5000, ws=2, dsnw=0):
        df = pd.DataFrame({"hour": hour, "dow": dow, "month": month,
                           "sido": np.where(self.sido[rows] >= 0, self.sido[rows], self.sido_mode),
                           "ta": ta, "rn": rn, "ws": ws, "hm": hm, "vs": vs, "ts": ts, "dsnw": dsnw}, index=range(len(rows)))
        return df[CTX].astype(np.float32)

    def _type_fatal(self, rows, sc):
        X = pd.concat([self._ctx_frame(rows, **sc), self.Fi.iloc[rows][self.link_cols].reset_index(drop=True)], axis=1)[self.M2["cols"]]
        return self.M2["model"].predict_proba(X), self.M3F["model"].predict_proba(X)[:, 1], X

    def _segments(self, flag, R):
        return segments(flag, self.length[R])

    def _explain_m1(self, link):
        """M1 예측이 그룹을 전국 중앙값으로 바꿨을 때 얼마나 줄어드는가 (데모 explain_m1)."""
        if self.Fm1 is None:
            return None
        row = self.Fm1.iloc[[link]][self.M1["cols"]].copy()
        full = float(self.M1["model"].predict(row)[0])
        out = {}
        for g, cols in self.groups_m1.items():
            r2 = row.copy()
            r2[cols] = self.med_m1[cols].values
            out[g] = full - float(self.M1["model"].predict(r2)[0])
        return out

    def _explain_type(self, X0, row_idx, type_idx):
        X = X0.iloc[[row_idx]].copy()
        full = float(self.M2["model"].predict_proba(X)[0, type_idx])
        out = {}
        for g, cols in self.groups_m2.items():
            r2 = X.copy()
            r2[cols] = self.med_all[cols].values
            out[g] = full - float(self.M2["model"].predict_proba(r2)[0, type_idx])
        return out

    def _road_cls(self, links):
        r = pd.Series(self.rank[links]).value_counts().index[0]
        return int(r), ROAD_CLASS.get(int(r), str(r))

    def _place(self, links) -> str | None:
        d, i = self.lab_tree.query(np.c_[self.cx[links], self.cy[links]].mean(0, keepdims=True))
        return str(self.lab_name[i[0]]) if d[0] < 3000 else None

    def _line_coords(self, rows) -> list[list[float]]:
        """링크 형상을 지나간 순서·방향으로 이어 붙여 WGS84 [경도, 위도] 목록으로 (지도 표시용)."""
        parts, prev_end = [], None
        rows = list(rows)
        for n_, r in enumerate(rows):
            c = shapely.get_coordinates(self.geoms[r])
            if len(c) == 0:
                continue
            if prev_end is None and n_ + 1 < len(rows):
                nxt = shapely.get_coordinates(self.geoms[rows[n_ + 1]])
                if len(nxt) and min(np.hypot(*(c[0] - nxt[0])), np.hypot(*(c[0] - nxt[-1]))) < \
                        min(np.hypot(*(c[-1] - nxt[0])), np.hypot(*(c[-1] - nxt[-1]))):
                    c = c[::-1]   # 첫 링크는 다음 링크 쪽 끝이 뒤로 가게
            elif prev_end is not None and np.hypot(*(c[0] - prev_end)) > np.hypot(*(c[-1] - prev_end)):
                c = c[::-1]
            parts.append(c)
            prev_end = c[-1]
        if not parts:
            return []
        xy = np.vstack(parts)
        if len(xy) >= 2:
            xy = np.asarray(LineString(xy).simplify(SIMPLIFY_M).coords)
        lon, lat = self.to4326.transform(xy[:, 0], xy[:, 1])
        return [[round(float(a), 6), round(float(b), 6)] for a, b in zip(np.atleast_1d(lon), np.atleast_1d(lat))]
