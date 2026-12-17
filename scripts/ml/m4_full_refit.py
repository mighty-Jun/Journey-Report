"""M4 전체 데이터 재적합과 조건 문장 목록 고정 (전면 재검토 실험 ⑤).

배경: 기존 M4(m4_condition_profile.py)는 시간 표본 20%(SAMPLE=0.2)로 적합해 신뢰구간이 전체 대비 약
  2.2배 넓고(11/1 점검 ①), 경계 항목(지방도 야간 강수 하한 1.110, 고속 강한 비 1.107)의 '하한>1.10'
  판정이 표본에 따라 달라진다. 10/17 과분산 점검(φ 0.75·0.88, sandwich 하한 차이 0.006 이내)에서 모형
  기반 CI 유지가 확인됐으므로, 전체 데이터로 재적합해 문장 목록을 고정한다.

속도: 설계행렬이 전부 범주·이진이므로 같은 공변량 패턴(지점, 시간대×주말, 월, 연도, 조건 비트)을 묶어
  가중 포아송(평균 건수 y̅, 가중치 = 시간 수)으로 적합한다. 포아송 GLM은 동일 공변량 행의 집계에 대해
  정확히 동치다(점수 방정식 동일). 실행 초반에 5% 표본으로 직접 적합 대 집계 적합의 계수 차이를 검증한다.

사전 고정 기준(코드 상수, 기존 데모 규칙 유지):
  - 문장 목록 확정(보정 적합 2020~2023 전체): 하한 > 1.10 AND 해당사고수 >= 150
  - test 확인(2024~2025 전체, 1회): 보정 통과 항목이 test IRR > 1.0 이면 유지, 아니면 제외(방향 확인)
  - 운영 값: 전기간(2020~2025) 적합의 IRR·CI를 리포트 문장 값으로 사용(목록은 위에서 확정된 것만)
해석 주의(manifest에 기록): '강한 비'는 강수×주간/야간 위에 곱해지는 추가 효과(11/1 ②)라 "평소 대비"로
  쓰지 않는다. 조건 정의 일부 중첩(강한 비 ⊂ 강수)은 기존 정의 유지(기존 결과와 비교 가능성), 한계로 기록.

산출: data/model_outputs/m4_irr_full.csv (기간×도로그룹×조건 전체 표),
      data/model_outputs/m4_sentence_rule.json (확정 목록 manifest)
  기존 m4_irr.csv(20% 표본, 데모가 사용 중)는 덮어쓰지 않는다. 엔진 v1에서 교체한다.
실행: 약 1~2시간 예상(집계 적합 15회 + 검증 적합). 로그 logs/m4_full_refit_log.txt
"""
import glob
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import PoissonRegressor

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "data" / "model_outputs"
H0 = pd.Timestamp("2020-01-01 00:00")
LB_THR, MIN_ACC = 1.10, 150
GROUPS = {"고속·도시고속(101,102)": [101, 102], "일반국도(103)": [103], "특별·광역시도(104)": [104], "지방도(105,106)": [105, 106], "시군도(107)": [107]}
PERIODS = {"보정 2020~23": (2020, 2023), "test 2024~25": (2024, 2025), "전기간 2020~25": (2020, 2025)}
t0 = time.time()


def log(m):
    print(f"[{time.time() - t0:6.0f}s] {m}", flush=True)


# ---------------- 데이터 (m4_condition_profile.py와 동일)
wx = pd.concat([pd.read_csv(f, encoding="utf-8-sig") for f in glob.glob(str(ROOT / "data/asos_hourly/*.csv"))])
wx["h"] = ((pd.to_datetime(wx.tm) - H0) / pd.Timedelta(hours=1)).astype(np.int64)
wx = wx.sort_values(["stnId", "h"]).reset_index(drop=True)
for c in ["rn", "dsnw"]:
    wx[c] = wx[c].fillna(0)
wx = wx.dropna(subset=["ta", "ts", "ws", "hm", "vs"]).reset_index(drop=True)

acc = pd.concat([pd.read_csv(f, dtype=str, low_memory=False, usecols=["acdnt_no", "nearest_stn_id", "weather_tm"]).merge(
    pd.read_csv(ROOT / f"data/taas_accidents_link/{Path(f).name}", dtype=str, low_memory=False, usecols=["acdnt_no", "road_rank"]), on="acdnt_no")
    for f in sorted(glob.glob(str(ROOT / "data/taas_accidents_weather/*.csv")))]).dropna()
acc["stnId"] = acc.nearest_stn_id.astype(float).astype(int)
acc["h"] = ((pd.to_datetime(acc.weather_tm) - H0) / pd.Timedelta(hours=1)).astype(np.int64)
acc["rank"] = acc.road_rank.astype(float).astype(int)
log(f"기상 행 {len(wx):,}, 사고 {len(acc):,}건")

ts = H0 + pd.to_timedelta(wx.h, unit="h")
hour, month, year = ts.dt.hour.values, ts.dt.month.values, ts.dt.year.values
weekend = (ts.dt.dayofweek.values >= 5).astype(int)
night = ((hour >= 20) | (hour <= 5)).astype(float)
rn, ta, ts_, ws, ds, vs = (wx[c].values for c in ["rn", "ta", "ts", "ws", "dsnw", "vs"])
COND = {
    "강수 x 야간(20~05시)": (rn > 0) & (night > 0),
    "강수 x 주간": (rn > 0) & (night == 0),
    "강한 비(5mm/h 이상)": rn > 5,
    "안개(시정 1km 미만)": vs < 100,
    "폭염(30℃ 이상)": ta >= 30,
    "지면 결빙권(지면온도 ≤0℃, 기온 ≤3℃)": (ts_ <= 0) & (ta <= 3),
    "신적설 있음": ds > 0,
    "강풍(8m/s 이상)": ws >= 8,
}
CNAMES = list(COND)
bits = np.zeros(len(wx), dtype=np.int64)
for i, k in enumerate(CNAMES):
    bits |= COND[k].astype(np.int64) << i

# 그룹별 (지점,시간) 사고 건수를 행에 결합
ycols = {}
for gname, ranks in GROUPS.items():
    cnt = acc[acc["rank"].isin(ranks)].groupby(["stnId", "h"]).size().rename("y")
    ycols[gname] = wx[["stnId", "h"]].merge(cnt, left_on=["stnId", "h"], right_index=True, how="left")["y"].fillna(0).values

# ---------------- 동일 패턴 집계
pat = pd.DataFrame({"stn": wx.stnId.values, "hrwk": hour * 2 + weekend, "mon": month, "yr": year, "bits": bits})
for g in GROUPS:
    pat[g] = ycols[g]
agg = pat.groupby(["stn", "hrwk", "mon", "yr", "bits"], sort=False).agg(n=("bits", "size"), **{g: (g, "sum") for g in GROUPS}).reset_index()
log(f"집계: {len(wx):,}행 → 고유 패턴 {len(agg):,}행 (축소율 {len(wx) / len(agg):.1f}배)")


def build_X(df):
    cols = {}
    for pre, vals, drop in (("stn", df.stn.values, df.stn.values.min()), ("hrwk", df.hrwk.values, 6),
                            ("mon", df.mon.values, 5), ("yr", df.yr.values, df.yr.values.min())):
        for v in np.unique(vals):
            if v != drop:
                cols[f"{pre}_{v}"] = (vals == v).astype(np.float64)
    nctrl = len(cols)
    for i, k in enumerate(CNAMES):
        cols[k] = ((df.bits.values >> i) & 1).astype(np.float64)
    return np.column_stack(list(cols.values())), list(cols), nctrl


def fit_irr(df, yname, tol=1e-7, max_iter=600):
    X, names, nctrl = build_X(df)
    w = df.n.values.astype(np.float64)
    ybar = df[yname].values / w
    m = PoissonRegressor(alpha=1e-6, max_iter=max_iter, tol=tol).fit(X, ybar, sample_weight=w)
    mu = m.predict(X)
    Xa = np.column_stack([np.ones(len(X)), X])
    A = np.zeros((Xa.shape[1], Xa.shape[1]))
    for s in range(0, len(X), 400_000):
        B = Xa[s:s + 400_000]
        A += (B * (w[s:s + 400_000] * mu[s:s + 400_000])[:, None]).T @ B
    se = np.sqrt(np.diag(np.linalg.pinv(A)))[1:]
    out = []
    for i, nname in enumerate(names):
        if i >= nctrl:
            mask = X[:, i] > 0
            out.append({"조건": nname, "IRR": float(np.exp(m.coef_[i])),
                        "하한": float(np.exp(m.coef_[i] - 1.96 * se[i])), "상한": float(np.exp(m.coef_[i] + 1.96 * se[i])),
                        "해당시간수": int(w[mask].sum()), "해당사고수": int(df.loc[mask, yname].sum()), "그룹사고수": int(df[yname].sum())})
    return out


# ---------------- 동치성 검증: 5% 표본에서 직접 적합 대 집계 적합
# 포아송 GLM은 동일 공변량 집계에 정확히 동치지만, lbfgs가 tol에서 멈추므로 수렴 잡음이 남는다.
# 검증 적합은 tol을 세게 조이고(1e-10), 임계값은 보고 정밀도(IRR 소수 3자리)보다 한 자릿수 작은 1e-3으로 둔다.
chk = np.random.default_rng(0).random(len(wx)) < 0.05
Xd_src = pat.loc[chk].reset_index(drop=True).assign(n=1)
gname0 = "고속·도시고속(101,102)"
direct = {r["조건"]: r["IRR"] for r in fit_irr(Xd_src, gname0, tol=1e-10, max_iter=3000)}  # n=1이면 직접 적합과 동일
agg_chk = Xd_src.groupby(["stn", "hrwk", "mon", "yr", "bits"], sort=False).agg(n=("bits", "size"), **{gname0: (gname0, "sum")}).reset_index()
aggd = {r["조건"]: r["IRR"] for r in fit_irr(agg_chk, gname0, tol=1e-10, max_iter=3000)}
dmax = max(abs(np.log(direct[k]) - np.log(aggd[k])) for k in direct)
log(f"동치성 검증(5% 표본, {gname0}): max |Δlog IRR| = {dmax:.2e} {'OK' if dmax < 1e-3 else '— 불일치, 중단 필요!'}")
assert dmax < 1e-3, "집계 적합이 직접 적합과 일치하지 않음"

# ---------------- 기간별 전체 적합
rows = []
for pname, (y0, y1) in PERIODS.items():
    sub = agg[(agg.yr >= y0) & (agg.yr <= y1)].reset_index(drop=True)
    for gname in GROUPS:
        for r in fit_irr(sub, gname):
            rows.append({"기간": pname, "도로그룹": gname, **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()}})
        log(f"[{pname}] {gname} 완료")
df = pd.DataFrame(rows)
df.to_csv(OUT / "m4_irr_full.csv", index=False, encoding="utf-8-sig")

for pname in PERIODS:
    d = df[df.기간 == pname]
    piv = d.assign(txt=d.apply(lambda r: f"{r.IRR:.2f}({r.하한:.2f})" + ("*" if (r.하한 > LB_THR and r.해당사고수 >= MIN_ACC) else ""), axis=1)).pivot(index="조건", columns="도로그룹", values="txt")
    print(f"\n=== [{pname}] IRR(하한) — '*' = 하한>{LB_THR} & 사고수>={MIN_ACC} ===")
    print(piv[list(GROUPS)].to_string())

# ---------------- 문장 목록 고정 (사전 등록 규칙)
cal = df[df.기간 == "보정 2020~23"]
tst = df[df.기간 == "test 2024~25"].set_index(["도로그룹", "조건"])
ful = df[df.기간 == "전기간 2020~25"].set_index(["도로그룹", "조건"])
passed, dropped = [], []
for _, r in cal[(cal.하한 > LB_THR) & (cal.해당사고수 >= MIN_ACC)].iterrows():
    key = (r.도로그룹, r.조건)
    t_irr = float(tst.loc[key, "IRR"])
    item = {"도로그룹": r.도로그룹, "조건": r.조건, "보정_IRR": float(r.IRR), "보정_하한": float(r.하한),
            "test_IRR": t_irr, "운영_IRR": float(ful.loc[key, "IRR"]),
            "운영_하한": float(ful.loc[key, "하한"]), "운영_상한": float(ful.loc[key, "상한"]),
            "전기간_사고수": int(ful.loc[key, "해당사고수"])}
    (passed if t_irr > 1.0 else dropped).append(item)
print("\n=== 확정 문장 목록 (보정 통과 → test 방향 확인) ===")
for it in passed:
    print(f"  유지: {it['도로그룹']} × {it['조건']} — 보정 {it['보정_IRR']:.2f}(하한 {it['보정_하한']:.2f}), test {it['test_IRR']:.2f}, 운영 {it['운영_IRR']:.2f} [{it['운영_하한']:.2f}, {it['운영_상한']:.2f}]")
for it in dropped:
    print(f"  제외(test 방향 불일치): {it['도로그룹']} × {it['조건']} — test {it['test_IRR']:.2f}")

meta = {"experiment": "m4_full_refit (전면 재검토 실험 ⑤: M4 전체 재적합·문장 목록 고정)", "date": "2026-11-16",
        "criteria": {"calibration_rule": f"하한>{LB_THR} & 해당사고수>={MIN_ACC} (2020~23 전체 적합)",
                     "test_rule": "test(2024~25) IRR > 1.0 이면 유지", "operating_value": "전기간(2020~25) 적합 IRR"},
        "fit": {"method": "동일 공변량 패턴 집계 가중 포아송(직접 적합과 동치, 5% 표본 검증 포함)",
                "controls": "지점, 시간대×주말, 월, 연도 고정효과", "alpha": 1e-6},
        "sentences": passed, "dropped_at_test": dropped,
        "notes": ["'강한 비'는 강수×주간/야간 위의 추가 효과 — '평소 대비'로 쓰지 않음(11/1 ②)",
                  "조건 정의 일부 중첩(강한 비 ⊂ 강수)은 기존 정의 유지, 한계로 기록",
                  "모형 기반 CI(10/17 과분산 점검에서 sandwich와 차이 0.006 이내)",
                  "기존 m4_irr.csv(20% 표본)는 데모 호환을 위해 보존, 엔진 v1에서 m4_irr_full.csv '전기간'으로 교체"]}
(OUT / "m4_sentence_rule.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
log(f"저장: {OUT / 'm4_irr_full.csv'}, {OUT / 'm4_sentence_rule.json'}")
