"""엔진 v1: v0(데모 이식판) 위에 리포트 문장 품질과 조건 결합(context)을 고친 판 (분담계획서 8절).

v0에서 바꾼 것 (근거: 진행기록 11/16·11/29, 지적사항 재검토 2·3절, 구간위험_검증결과 19·22·24절)
  1. M2 유형 문장: argmax("가능성이 가장 높아요") → 학습 기저율 대비 배수 규칙(m2_sentence_rule.json).
     측면충돌·차대차기타는 어떤 배수로도 기준 미달이라 문장 후보가 아니다. 기준을 넘는 유형이 없으면 문장을 내지 않는다.
  2. M4 조건 문장: 20% 표본 표(m4_irr.csv) + 하한 규칙 → 전체 재적합 확정 7개(m4_sentence_rule.json, 운영 IRR).
     표 원문 대신 자연 문구, 같은 도로 유형은 리포트에서 한 번만(이번 주행 조건에 해당할 때는 구간마다).
  3. context 구현(지적 3 "상황에 따라 들어오는 모델이 달라져야"):
     - M2·M3 입력 조건 = 주행 시각(시·요일·월) + 받은 날씨. 빈 날씨 항목은 ASOS 관측 중앙값(ctx_defaults.json).
       v0의 "10월 평일 아침 맑음" 고정 시나리오는 시각을 모를 때만 쓴다.
     - 받은 날씨가 M4 확정 조건에 해당하면 "이번처럼 …" 문장, condition_now 배지, 헤드라인 한 줄.
     - 리포트에 어떤 조건으로 계산했는지(conditions 필드, notices 한 줄)를 남긴다.
  4. 맵매칭 솎아내기 간격 THIN_M 60m → 30m (11/29 시뮬레이션 비교: 개수 재현율 76~91% → 87~96%).
  5. 맵매칭 전에 순간 이동 점 제거(track.drop_jumps, 12/2 실기 시험에서 먼 위치 1점이 경로에 섞인 문제).
  6. (v1.1, 12/3 시험용 GPX 12개에서 나온 문제 수정. 모델·선정 점수는 그대로이고 표시 규칙만 바꿨다)
     - 주의 구간을 분위 단계별로 고른다(rules.tiered_sections): 상위 1% 구간을 먼저 잡고 모자랄 때만 3%·5%·10%에서
       새 구간을 보탠다. 구간마다 자기 분위를 문장에 쓴다. 이전에는 3곳이 안 되면 전체를 10%로 낮춰 다시 묶어서
       상위 1% 구간도 "상위 10%"로 적히고 주변 링크와 합쳐져 넓어졌다.
     - 쏠림 완화: 이미 고른 구간에서 경로 길이의 2%(500m~5km) 안에 있는 구간은 따로 내지 않고 "근처에 n곳 더"로
       적는다. 긴 경로는 구간을 4~5곳까지 낸다(212km 경로의 3곳이 모두 출발지 1km 안에 몰리던 문제).
     - 건수 배지(rules.count_badge): 3건 이상인 링크가 있으면 '최근 사고 잦음', 구간 합계 2건 이하면 '사고 건수로는
       드러나지 않음', 그 사이는 배지 없음. 이전 기준(3건 이상 링크 비율 34% 미만)은 합계 13건인 구간에도
       '드러나지 않음'을 붙였다.
     - 유형·사망 배수 문장에 계산 조건을 적는다(rules.basis_phrase): M2·M3는 시각·날씨도 입력이라, 밤·비에 문장이
       늘어나는 것이 구간 탓으로만 읽히지 않게 한다. 사망 배수의 분모가 전체 시간대 평균임도 적는다.

  7. (v1.2, 12/3 "부족한 데이터로 빈약한 수치" 점검 후속)
     - M3 사망 문장: 구간별 값("약 3.7배")과 손으로 정한 기준(1.5배) → 보정 구간에서 고정한 기준(m3_sentence_rule.json)과
       검증 집단의 배수. 사망 사고는 드물어 구간별 값은 구간 단위로 확인할 수 없다(검증결과 26절).
     - M4 조건 문장에서 고속도로 안개 제외(6년 313건, test 배수 1.09. rules.COND_EXCLUDED).
     - 보행자 사고 주의 구간(곱 채널): M1 목록에 M1×M2(보행자)가 높은 구간을 2곳까지 보탠다(ped_channel.npz,
       검증결과 25·27절). 화면에 오르는 구간을 여러 모델의 결합으로 정하는 첫 채널이다(중간보고 지적 3).
       고속국도·도시고속은 제외, 선정은 주행 조건과 무관, 구간별 예측값은 적지 않는다.

  8. (v1.3, 12/6 맵매칭 왕복 거리)
     - 링크열 정리: 전역 중복 제거(한 번 나온 링크는 다시 넣지 않음) → 갈 때 순서를 거꾸로 이어서 2km 이상 되짚은
       재방문만 남기고 나머지 재방문은 예전처럼 지움(track.collapse_route). 이어진 되짚기가 없으면 v1.2와 같은 결과.
       같은 길로 돌아온 왕복의 복귀 구간이 사라져 리포트·저장 거리가 절반이 되던 문제(GPX 05번 7.8/15.7km).
     - 같은 링크를 다시 지난 자리에서는 주의 구간·보행자 구간을 고르지 않는다(왕복에서 같은 구간이 두 번 뜨지 않게).
     - 모델·선정 점수·HMM(후보·전이 비용)은 그대로다.
  9. (v1.4, 12/6 맵매칭 큰 잡음의 옆길)
     - 측위 오차를 σ=12m로 고정하던 것을, 첫 매칭 결과에서 추정해(1.4826 × 관측점-링크 거리 중앙값, Newson & Krumm 2009)
       15m를 넘을 때만 그 σ·후보 반경 3σ·후보 10개로 다시 매칭한다. 보통의 GPS에서는 첫 매칭(= v1.3) 그대로.
       오차가 큰데 σ가 작으면, 점이 조금만 옆길에 가까워져도 그 링크의 점수가 크게 유리해져 옆길로 샜다
       (독립 25m 정밀도 0.55, 거리 1.7배, GPX 08번 12.9/7.75km).

그대로 둔 것: HMM 맵매칭(방향 무시·GPS 공백 미보간), 주의 구간 선정 규칙(도로유형 내 km당 M1 분위,
검증결과 22절에서 M1 단독 채택), 기여도 문장, 구간 이름 근사.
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
from engine.v1.context import COND_LABEL, Scenario, build_scenario, scenario_notice
from engine.v1.rules import (PED_EXCLUDED_RANKS, TYPE_CANDIDATES, TYPE_TXT, basis_phrase, condition_sentences, count_badge,
                             load_condition_rule, load_severity_rule, load_type_rule, min_separation_m,
                             pedestrian_sections, pedestrian_sentences, sections_wanted, select_types, severity_hit,
                             severity_sentence, tiered_sections, type_sentence)

from engine.v1.track import collapse_route, drop_jumps

KST = timezone(timedelta(hours=9))
log = logging.getLogger("journey.engine.v1")

# ---- 맵매칭 (SIG·후보 반경·전이 비용은 데모 값)
CAND_RADIUS_M = 1500.0
SIG = 12.0
THIN_M = 30.0
MAX_ACC_M = 50.0
MIN_POINTS = 5
SIG_ADAPT_MIN = 15.0   # v1.4: 추정 측위 오차가 이보다 크면(= SIG × 1.25) 그 σ로 다시 매칭. 보통의 GPS(추정 약 9m)는 그대로
SIG_ADAPT_MAX = 50.0   # 추정값 상한(이보다 크면 정확도 필터 MAX_ACC_M을 넘는 수준이라 의미가 없다)
ADAPT_TOP_K = 10       # 다시 매칭할 때 점마다 후보 수(고정 σ는 6). 선택용 경로에서 8개보다 재현율이 높았다(검증결과 33절)

# ---- 리포트
SEG_QUANTILES = (0.99, 0.97, 0.95, 0.90)
SIMPLIFY_M = 3.0   # 지도 표시용 형상 단순화 허용 오차(m). 계산에는 영향 없음
STRUCT_M2 = ("LANES", "ROAD_RANK", "ROAD_TYPE", "ROAD_USE", "CONNECT", "MAX_SPD", "degree", "node_deg_max")
STRUCT_M1 = STRUCT_M2 + ("nb_lanes_max", "nb_spd_max")
G_SELF, G_NB, G_STRUCT = "구간 자체의 최근 사고 이력", "연결된 주변 도로 구간의 사고 이력", "도로 구조(차로수·제한속도·연결도 등)"
NOTICES = ["2020~2025년 공공 사고 통계 기반 추정이며 교통량은 반영하지 않았습니다.",
           "도로 방향(상행·하행)은 구분하지 않았습니다.",
           "위험 추정 결과이며 사고 감소를 보장하지 않습니다."]

PED_NOTICE = "보행자 사고 주의 구간은 평소의 시각·날씨 분포를 기준으로 골랐어요(이번 주행의 시각·날씨는 반영하지 않았어요)."

OUT = "data/model_outputs"
REQUIRED = [f"{OUT}/link_base.npz", f"{OUT}/meta.json", f"{OUT}/m1_pred.npy", f"{OUT}/link_feat_2022_25.pkl",
            f"{OUT}/m2_sentence_rule.json", f"{OUT}/m3_sentence_rule.json", f"{OUT}/m4_sentence_rule.json",
            f"{OUT}/ctx_defaults.json",
            "models/m1.joblib", "models/m2.joblib", "models/m3_fatal.joblib",
            "data/raw/nodelink_2026-09-14/MOCT_LINK.shp", "data/taas_accidents_link/accidents_2024.csv",
            "data/taas_accidents_link/accidents_2025.csv"]


class EngineV1(Engine):
    version = "v1.4-2026.12"
    network_version = "2026-09-14"

    # ================================================================== 로드
    def __init__(self, data_dir: Path):
        t0 = time.time()
        root = Path(data_dir)
        missing = [p for p in REQUIRED if not (root / p).exists()]
        if missing:
            raise FileNotFoundError("엔진 v1 데이터가 없습니다: " + ", ".join(missing))
        out, models = root / OUT, root / "models"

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
        self.M1 = joblib.load(models / "m1.joblib")
        self.M2 = joblib.load(models / "m2.joblib")
        self.M3F = joblib.load(models / "m3_fatal.joblib")
        if list(self.M2.get("types", TYPES)) != TYPES:
            raise RuntimeError("m2.joblib의 유형 순서가 엔진 상수(TYPES)와 다릅니다")

        # 문장 규칙(사람이 정하고 보정 구간에서 고정한 기준, manifest 그대로)
        self.type_rule = load_type_rule(json.loads((out / "m2_sentence_rule.json").read_text(encoding="utf-8")))
        self.cond_rule = load_condition_rule(json.loads((out / "m4_sentence_rule.json").read_text(encoding="utf-8")))
        self.sev_rule = load_severity_rule(json.loads((out / "m3_sentence_rule.json").read_text(encoding="utf-8")))
        self.ctx_defaults = json.loads((out / "ctx_defaults.json").read_text(encoding="utf-8"))["table"]
        # 보행자 곱 채널 표(scripts/ml/build_ped_channel.py). 없으면 보행자 사고 주의 구간을 내지 않는다.
        self.ped_pct = self.ped_lam = None
        p_ped = out / "ped_channel.npz"
        if p_ped.exists():
            z = np.load(p_ped)
            if len(z["pct"]) != len(self.link_id):
                raise RuntimeError("ped_channel.npz의 링크 수가 link_base.npz와 다릅니다")
            self.ped_pct, self.ped_lam = z["pct"].astype(float), z["lam"].astype(float)
        log.info("모델·특징·규칙 로드 %.0fs (링크 %d개, M1 특징 %s, 유형 후보 %s, 조건 문장 %d개, 사망 문장 %s, 보행자 채널 %s)",
                 time.time() - t0, len(self.link_id), "있음" if self.Fm1 is not None else "없음 → M1 기여도 생략",
                 "·".join(self.type_rule), sum(len(v) for v in self.cond_rule.values()),
                 "있음" if self.sev_rule else "없음", "있음" if self.ped_pct is not None else "없음")

        gdf = pyogrio.read_dataframe(root / "data/raw/nodelink_2026-09-14/MOCT_LINK.shp", columns=["LINK_ID", "ROAD_NAME"])
        if not (gdf.LINK_ID.astype(np.int64).values == self.link_id).all():
            raise RuntimeError("링크 형상(shp)과 link_base.npz의 링크 순서가 다릅니다")
        self.geoms = np.asarray(gdf.geometry.values, dtype=object)
        self.road_name = gdf.ROAD_NAME.fillna("").astype(str).values
        crs = gdf.crs
        del gdf
        self.to4326 = Transformer.from_crs(crs, 4326, always_xy=True)
        self.from4326_geom = Transformer.from_crs(4326, crs, always_xy=True)   # GPS → 링크 형상 좌표계
        self.from4326_5179 = Transformer.from_crs(4326, 5179, always_xy=True)  # GPS → cx·cy 좌표계

        lab = pd.concat([pd.read_csv(root / f"data/taas_accidents_link/accidents_{y}.csv", dtype=str,
                                     usecols=["legaldong_name", "x_crdnt", "y_crdnt"], low_memory=False) for y in (2024, 2025)]).dropna()
        self.lab_tree = cKDTree(np.c_[lab.x_crdnt.astype(float).values, lab.y_crdnt.astype(float).values])
        self.lab_name = lab.legaldong_name.str.strip().values
        del lab

        # ---- 요청마다 다시 계산하지 않도록 미리 만들어 두는 것
        self.id_index = pd.Index(self.link_id)
        self.past4_all = self.Fi["link_all"].values
        self.past4_ped = (self.Fi["link_보행자_횡단중"] + self.Fi["link_보행자_기타"]).values
        self.sido_mode = int(pd.Series(self.sido[self.sido >= 0]).mode().iloc[0])
        rate_km_all = self.m1_pred / np.maximum(self.length / 1000, 0.1)
        valid = self.length >= 100
        self.class_thr = {}   # q → {도로 등급: km당 M1 분위값}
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
        log.info("엔진 v1 준비 완료 %.0fs", time.time() - t0)

    # ================================================================== 맵매칭 (v0 HMM 그대로. 솎아내기 30m, 순간 이동 점 제거,
    #                                                                     v1.3 전역 중복 제거 → 이어진 되짚기만 남김)
    def match_points(self, points: list[dict], adapt: bool = True, detail: bool = False):
        """GPS 점 → 솎아낸 점마다 매칭된 링크 행 번호(-1 = 후보 없음). 링크열로 줄이기 전 단계(시험 도구도 쓴다).

        v1.4: 고정 σ(12m)로 한 번 매칭한 뒤 측위 오차를 추정하고(_estimate_sigma), 추정값이 SIG_ADAPT_MIN을 넘으면 그 σ로
        다시 매칭한다(후보 반경 3σ, 후보 ADAPT_TOP_K개). 넘지 않으면 첫 매칭 = v1.3 결과 그대로.
        adapt=False면 v1.3과 같다. detail=True면 {"rows", "rows_fixed", "sigma", "rematched", "t_fixed", "t_total"}를 돌려준다.
        """
        t0 = time.perf_counter()
        obs, cand = self._observations(points)
        fixed = self._viterbi(obs, cand)
        t_fixed = time.perf_counter() - t0
        sigma = self._estimate_sigma(obs, fixed)
        rows, rematched = fixed, False
        if adapt and sigma > SIG_ADAPT_MIN:
            sig = min(sigma, SIG_ADAPT_MAX)
            rows, rematched = self._viterbi(obs, cand, sig, max(50.0, 3 * sig), ADAPT_TOP_K), True
            log.info("측위 오차 추정 %.1fm → σ %.1fm로 다시 매칭", sigma, sig)
        if detail:
            return {"rows": rows, "rows_fixed": fixed, "sigma": sigma, "rematched": rematched,
                    "t_fixed": t_fixed, "t_total": time.perf_counter() - t0}
        return rows

    def _estimate_sigma(self, obs: np.ndarray, rows: np.ndarray) -> float:
        """측위 오차 σ 추정: 1.4826 × (관측점과 매칭된 링크 사이 거리의 중앙값). Newson & Krumm(2009)이 σ를 정한 방법.
        도로에 수직인 오차가 정규분포면 거리의 중앙값은 0.674σ다. 선택용 경로에서 실제 잡음 8·15·25m → 추정 8.8·17.5·25.3m."""
        v = rows >= 0
        if v.sum() < MIN_POINTS:
            return 0.0
        return float(1.4826 * np.median(shapely.distance(self.geoms[rows[v]], shapely.points(obs[v]))))

    def _observations(self, points: list[dict], thin_m: float = THIN_M) -> tuple[np.ndarray, np.ndarray]:
        """GPS 점 → (솎아낸 관측점 [링크 형상 좌표계], 후보 링크 행 번호). 정렬·정확도 필터·순간 이동 점 제거·솎아내기."""
        if len(points) < 2:
            raise EngineError("too_short", "GPS 점이 2개 미만입니다")
        t = np.array([p["t"] for p in points], dtype=np.int64)
        lat = np.array([p["lat"] for p in points], dtype=float)
        lon = np.array([p["lon"] for p in points], dtype=float)
        acc = np.array([p.get("acc") if p.get("acc") is not None else np.nan for p in points], dtype=float)
        o = np.argsort(t, kind="stable")
        t, lat, lon, acc = t[o], lat[o], lon[o], acc[o]
        ok = np.isfinite(lat) & np.isfinite(lon) & ~(acc > MAX_ACC_M)   # 정확도가 없는(nan) 점은 남긴다
        t, lat, lon = t[ok], lat[ok], lon[ok]
        if len(lat) < 2:
            raise EngineError("too_short", "쓸 수 있는 GPS 점이 부족합니다")

        x5, y5 = (np.asarray(a) for a in self.from4326_5179.transform(lon, lat))
        ok = drop_jumps(t, x5, y5)   # 차로는 불가능한 순간 이동 점 제거(engine/v1/track.py)
        if not ok.all():
            log.info("순간 이동 점 %d개 제외", int((~ok).sum()))
            lat, lon, x5, y5 = lat[ok], lon[ok], x5[ok], y5[ok]
            if len(lat) < 2:
                raise EngineError("too_short", "쓸 수 있는 GPS 점이 부족합니다")
        keep, lx, ly = [0], x5[0], y5[0]
        for i in range(1, len(x5)):
            if (x5[i] - lx) ** 2 + (y5[i] - ly) ** 2 >= thin_m ** 2:
                keep.append(i)
                lx, ly = x5[i], y5[i]
        if len(keep) < MIN_POINTS:
            raise EngineError("too_short", f"주행 거리가 너무 짧습니다(유효 점 {len(keep)}개)")
        keep = np.array(keep)
        obs5 = np.c_[x5[keep], y5[keep]]
        xs, ys = self.from4326_geom.transform(lon[keep], lat[keep])
        obs = np.c_[np.asarray(xs), np.asarray(ys)]

        R = CAND_RADIUS_M
        (x0, y0), (x1, y1) = obs5.min(0) - R, obs5.max(0) + R
        sub = np.where((self.cx >= x0) & (self.cx <= x1) & (self.cy >= y0) & (self.cy <= y1))[0]
        if len(sub) == 0:
            raise EngineError("match_failed", "주변에 도로 링크가 없습니다(도로망 범위 밖)")
        d, _ = cKDTree(obs5).query(np.c_[self.cx[sub], self.cy[sub]], distance_upper_bound=R)
        cand = sub[np.isfinite(d)]
        if len(cand) == 0:
            raise EngineError("match_failed", "주변에 도로 링크가 없습니다(도로망 범위 밖)")
        return obs, cand

    def match(self, points: list[dict]) -> list[int]:
        """GPS 점 → 지나간 순서의 LINK_ID 열. 같은 링크를 다시 지나면(왕복 등) 다시 들어간다(v1.3)."""
        route = collapse_route(self.match_points(points), self.length)
        if not route:
            raise EngineError("match_failed", "GPS 점을 도로에 맞추지 못했습니다")
        return [int(v) for v in self.link_id[route]]

    def _viterbi(self, obs: np.ndarray, cand: np.ndarray, sig: float = SIG, rad: float = 50.0, top_k: int = 6) -> np.ndarray:
        """v0(데모) viterbi. 기본값(σ 12m, 후보 반경 50m·없으면 200m, 점마다 가까운 후보 6개)이 v0~v1.3과 같다.
        반환: 점마다 매칭된 링크 행 번호(-1 = 후보 없음)."""
        cg = self.geoms[cand]
        tree = STRtree(cg)

        def candidates(pt, r):
            idx = tree.query(shapely.points(pt).buffer(r))
            if len(idx) == 0:
                return None
            dist = shapely.distance(cg[idx], shapely.points(pt))
            o = np.argsort(dist)[:top_k]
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

        cands = [candidates(p, rad) or candidates(p, max(200.0, rad)) for p in obs]
        keep = [i for i, c in enumerate(cands) if c is not None]
        if not keep:
            raise EngineError("match_failed", "GPS 점 200m 안에 도로가 없습니다")
        prev_c, prev_cost, back = None, None, []
        for n_, i in enumerate(keep):
            ci, cd = cands[i]
            emis = cd ** 2 / (2 * sig ** 2)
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

    # ================================================================== 리포트
    def report(self, link_ids, *, started_at=None, ended_at=None, context=None) -> dict:
        if not link_ids:
            raise EngineError("too_short", "링크열이 비었습니다")
        rows = self.id_index.get_indexer(np.asarray(link_ids, dtype=np.int64))
        if (rows < 0).any():
            raise EngineError("match_failed", f"도로망({self.network_version})에 없는 LINK_ID가 {int((rows < 0).sum())}개 있습니다")
        R = rows
        length, rank = self.length, self.rank
        scn = build_scenario(started_at, ended_at, context, self.ctx_defaults)
        P_type, P_fatal, X0 = self._type_fatal(R, scn)
        past4 = self.past4_all[R]
        m1_route = self.m1_pred[R]
        dist_km = float(length[R].sum() / 1000)

        # ---- 구간 추출 (선정 점수 = 도로유형 내 km당 M1 분위, 검증결과 22절. 분위 단계별 선정은 rules.tiered_sections)
        rate_route = m1_route / np.maximum(length[R] / 1000, 0.1)
        # 같은 링크를 다시 지난 자리(왕복의 복귀 구간 등)에서는 구간을 고르지 않는다: 같은 구간이 두 번 뜨지 않게(v1.3).
        # 거리·도로 구성은 지난 만큼 센다.
        first_pass = ~pd.Series(R).duplicated().values
        flags = []
        for q in SEG_QUANTILES:
            thr_vec = np.array([self.class_thr[q].get(int(r), np.inf) for r in rank[R]])
            flags.append((rate_route >= thr_vec) & (length[R] >= 100) & first_pass)
        want, min_sep = sections_wanted(dist_km), min_separation_m(dist_km)
        seg_info = []
        for p in tiered_sections(flags, length[R], want, min_sep, lambda i, j: float(m1_route[i:j + 1].sum())):
            ix = np.arange(p["i"], p["j"] + 1)
            L_ = R[ix]
            badge = count_badge(past4[ix])
            seg_info.append({"idx": ix, "links": L_, "km": length[L_].sum() / 1000, "m1": m1_route[ix].sum(),
                             "past4": past4[ix].sum(), "hidden": badge == "hidden", "frequent": badge == "frequent",
                             "pct": int(round((1 - SEG_QUANTILES[p["tier"]]) * 100)), "near": p["near"]})
        # 순서는 tiered_sections가 준 그대로(엄격한 분위 먼저, 같은 분위는 M1 합이 큰 순). 사고 이력이 거의 없는
        # 구간(hidden)은 M1 합이 작아 뒤로 밀리므로 따로 3곳까지 보여 준다(v0부터의 규칙).
        TOP = [x for x in seg_info if not x["hidden"]][:want] + [x for x in seg_info if x["hidden"]][:3]
        basis = basis_phrase(scn.time_source, bool(scn.weather))
        near_txt = f"{min_sep / 1000:.0f}km" if min_sep >= 950 else f"{round(min_sep, -2):.0f}m"

        # ---- 구간별 문장
        sections, shown_groups, now_labels, n_now = [], set(), [], 0
        for k, s in enumerate(TOP, 1):
            ix, L_ = s["idx"], s["links"]
            wgt = m1_route[ix] / max(m1_route[ix].sum(), 1e-9)
            pt = (P_type[ix] * wgt[:, None]).sum(0)
            pf = float((P_fatal[ix] * wgt).sum())
            best = int(np.argmax(m1_route[ix]))
            e1 = self._explain_m1(int(L_[best]))
            rcode, rname = self._road_cls(L_)
            names = [x for x in pd.Series(self.road_name[L_]).replace("", np.nan).dropna().value_counts().index[:2]]
            place = self._place(L_)

            sent = [{"kind": "risk", "text": f"같은 도로 유형 중 km당 사고 위험이 상위 {s['pct']}% 안에 드는 구간이에요."},
                    {"kind": "info", "text": f"최근 4년(2022~2025) 이 구간에서 기록된 사고는 {int(s['past4'])}건이에요."}]
            if s["near"]:
                sent.append({"kind": "info", "text": f"이 구간 앞뒤 약 {near_txt} 안에 위험이 비슷하게 높은 구간이 {s['near']}곳 더 있어요."})
            picked = select_types(pt, self.type_rule)
            sent += [{"kind": "type", "text": type_sentence(name, self.type_rule, basis)} for name, _ in picked]
            if severity_hit(pf, self.sev_rule):
                sent.append({"kind": "severity", "text": severity_sentence(self.sev_rule, basis)})
            cond, labels = condition_sentences(rcode, self.cond_rule, scn.active, shown_groups)
            sent += cond
            badges = [{"code": "not_designated", "label": "사고 건수로는 드러나지 않음"}] if s["hidden"] \
                else [{"code": "frequent", "label": "최근 사고 잦음"}] if s["frequent"] else []
            if labels:
                n_now += 1
                now_labels += [x for x in labels if x not in now_labels]
                badges.append({"code": "condition_now", "label": f"{'·'.join(labels)} 위험 증가"})
            if e1 is not None:
                top = [g for g, v in sorted(e1.items(), key=lambda kv: -kv[1])[:2] if v > 0]
                if top:
                    sent.append({"kind": "reason", "text": "위험이 높게 추정된 주된 이유: " + ", ".join(top)})
            if picked:
                name = picked[0][0]
                e2 = self._explain_type(X0, int(ix[best]), [TYPES.index(t) for t in TYPE_CANDIDATES[name]])
                g2, v2 = sorted(e2.items(), key=lambda kv: -kv[1])[0]
                if v2 >= 0.02:
                    sent.append({"kind": "reason", "text": f"{TYPE_TXT[name]} 가능성이 높게 나온 주된 근거: {g2}"})

            lon, lat = self.to4326.transform(*np.asarray(self.geoms[L_[best]].centroid.coords)[0])
            sections.append({
                "id": f"s{k}", "rank": k,
                "title": f"{place} 부근" if place else (names[0] if names else f"주의 구간 {k}"),
                "road": " · ".join([rname] + names),
                "length_m": round(float(s["km"]) * 1000),
                "badges": badges,
                "center": [round(float(lon), 6), round(float(lat), 6)],
                "geometry": {"type": "LineString", "coordinates": self._line_coords(L_)},
                "sentences": sent,
            })

        # ---- 보행자 사고 주의 구간 (곱 채널, 검증결과 25·27절): M1이 고른 구간과 그 근처를 뺀 곳에서 M1×M2(보행자)의
        #      도로유형 내 분위가 높은 구간을 보탠다. 선정에는 시험과 같은 값(참조 컨텍스트 평균 확률)을 쓰므로
        #      이번 주행의 시각·날씨와 무관하다. 문장에는 구간별 예측값을 적지 않는다.
        n_ped = 0
        if self.ped_pct is not None:
            pp, lam = self.ped_pct[R], self.ped_lam[R]
            ok = (length[R] >= 100) & ~np.isin(rank[R], PED_EXCLUDED_RANKS) & first_pass
            pflags = [((pp >= q) & ok).tolist() for q in SEG_QUANTILES]
            shown = [(int(s["idx"][0]), int(s["idx"][-1])) for s in TOP]
            for p in pedestrian_sections(pflags, length[R].tolist(), shown, min_sep, lambda i, j: float(lam[i:j + 1].sum())):
                ix = np.arange(p["i"], p["j"] + 1)
                L_ = R[ix]
                best = int(np.argmax(lam[ix]))
                _, rname = self._road_cls(L_)
                names = [x for x in pd.Series(self.road_name[L_]).replace("", np.nan).dropna().value_counts().index[:2]]
                place = self._place(L_)
                lon, lat = self.to4326.transform(*np.asarray(self.geoms[L_[best]].centroid.coords)[0])
                n_ped += 1
                sections.append({
                    "id": f"p{n_ped}", "rank": len(sections) + 1,
                    "title": f"{place} 부근" if place else (names[0] if names else f"보행자 주의 구간 {n_ped}"),
                    "road": " · ".join([rname] + names),
                    "length_m": round(float(length[L_].sum())),
                    "badges": [{"code": "pedestrian", "label": "보행자 사고 주의"}],
                    "center": [round(float(lon), 6), round(float(lat), 6)],
                    "geometry": {"type": "LineString", "coordinates": self._line_coords(L_)},
                    "sentences": pedestrian_sentences(int(round((1 - SEG_QUANTILES[p["tier"]]) * 100)),
                                                      int(self.past4_ped[L_].sum()), int(past4[ix].sum()), p["near"], near_txt),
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
            if n_now:
                headline += f" 이번 주행 조건({'·'.join(now_labels)})에서는 그중 {n_now}곳이 평소보다 사고가 많이 나는 도로 유형이에요."
        if n_ped:
            headline = (f"전체 사고 위험이 두드러진 구간은 없지만, 보행자 사고 위험이 높은 구간이 {n_ped}곳 있어요." if not TOP
                        else headline + f" 보행자 사고 위험이 따로 높은 구간도 {n_ped}곳 있어요.")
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
            "notices": [scenario_notice(scn)] + ([PED_NOTICE] if n_ped else []) + list(NOTICES),
            "conditions": scn.to_json(),   # v1 추가 필드(하위 호환, 앱은 모르는 필드를 무시)
        }

    # ================================================================== 보조 함수
    def _ctx_frame(self, rows, scn: Scenario):
        c = scn.ctx
        df = pd.DataFrame({"hour": c["hour"], "dow": c["dow"], "month": c["month"],
                           "sido": np.where(self.sido[rows] >= 0, self.sido[rows], self.sido_mode),
                           "ta": c["ta"], "rn": c["rn"], "ws": c["ws"], "hm": c["hm"], "vs": c["vs"], "ts": c["ts"],
                           "dsnw": c["dsnw"]}, index=range(len(rows)))
        return df[CTX].astype(np.float32)

    def _type_fatal(self, rows, scn: Scenario):
        X = pd.concat([self._ctx_frame(rows, scn), self.Fi.iloc[rows][self.link_cols].reset_index(drop=True)], axis=1)[self.M2["cols"]]
        return self.M2["model"].predict_proba(X), self.M3F["model"].predict_proba(X)[:, 1], X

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

    def _explain_type(self, X0, row_idx, type_idx: list[int]):
        """유형 확률(여러 유형이면 합)이 그룹을 전국 중앙값으로 바꿨을 때 얼마나 줄어드는가."""
        X = X0.iloc[[row_idx]].copy()
        full = float(self.M2["model"].predict_proba(X)[0, type_idx].sum())
        out = {}
        for g, cols in self.groups_m2.items():
            r2 = X.copy()
            r2[cols] = self.med_all[cols].values
            out[g] = full - float(self.M2["model"].predict_proba(r2)[0, type_idx].sum())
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
