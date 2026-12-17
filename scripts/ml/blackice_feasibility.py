"""블랙아이스(결빙) 타당성 체크: TAAS 서리/결빙 사고가 기상 조건·시간대와 얼마나 맞물리는가."""
import glob
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
acc = pd.concat([pd.read_csv(f, dtype=str, low_memory=False) for f in sorted(glob.glob(str(ROOT / "data/taas_accidents_weather/*.csv")))])
for c in ["ta", "ts", "rn", "hm", "dsnw"]:
    acc[c] = pd.to_numeric(acc[c], errors="coerce")
for c in ["rdse_sttus_dc", "acdnt_gae_dc", "occrrnc_time_dc"]:
    acc[c] = acc[c].str.strip()
acc["hour"] = acc["occrrnc_time_dc"].str[:2].astype(int)
acc["month"] = acc["weather_tm"].str[5:7].astype(int)
acc["fatal"] = (acc["acdnt_gae_dc"] == "사망사고").astype(int)
acc["ice"] = acc["rdse_sttus_dc"].isin(["서리/결빙", "해빙"]).astype(int)
acc["snow"] = (acc["rdse_sttus_dc"] == "적설").astype(int)
acc = acc.dropna(subset=["ta"])
print(f"사고 {len(acc):,}건, 결빙(서리/결빙+해빙) {acc.ice.sum():,}건, 적설 {acc.snow.sum():,}건")

ice = acc[acc.ice == 1]
print("\n[1] 결빙 사고 월별 분포(%)"); print((ice.month.value_counts(normalize=True).sort_index() * 100).round(1).to_string())
print("\n[2] 결빙 사고 시간대 분포(%) vs 전체 사고"); 
h = pd.DataFrame({"결빙": ice.hour.value_counts(normalize=True).sort_index() * 100, "전체": acc.hour.value_counts(normalize=True).sort_index() * 100}).round(1)
print(h.T.to_string())
print("\n[3] 결빙 사고 시 기온 분위수:", ice.ta.quantile([.05, .25, .5, .75, .95]).round(1).tolist(), "/ 지면온도:", ice.ts.quantile([.05, .25, .5, .75, .95]).round(1).tolist())
print("    기온 ≤3℃ 비율 %.1f%%, 지면온도 ≤0℃ 비율 %.1f%%" % ((ice.ta <= 3).mean() * 100, (ice.ts <= 0).mean() * 100))

print("\n[4] 심각도 비교 (사망사고 비율 %, 건수)")
for name, m in [("결빙", acc.ice == 1), ("적설", acc.snow == 1), ("건조", acc.rdse_sttus_dc == "건조"), ("젖음", acc.rdse_sttus_dc == "젖음/습기")]:
    s = acc[m]; print(f"  {name}: {s.fatal.mean() * 100:.2f}% (n={len(s):,})")
w = acc[acc.month.isin([12, 1, 2]) & acc.hour.between(6, 9)]
print("  겨울(12~2월) 06~09시 한정: 결빙 %.2f%% (n=%d) / 건조 %.2f%% (n=%d)" % (
    w[w.ice == 1].fatal.mean() * 100, (w.ice == 1).sum(), w[w.rdse_sttus_dc == "건조"].fatal.mean() * 100, (w.rdse_sttus_dc == "건조").sum()))

# [5] 노출 보정: 관측지점-시간 단위 결빙사고 발생률
print("\n[5] 지점-시간 단위 결빙사고 발생률 (겨울 11~3월, 기온 구간별; 노출=관측 시간 수)")
frames = []
for f in glob.glob(str(ROOT / "data/asos_hourly/*.csv")):
    d = pd.read_csv(f, usecols=["tm", "stnId", "ta", "ts", "rn", "hm"], encoding="utf-8-sig")
    frames.append(d)
ob = pd.concat(frames)
ob["month"] = ob.tm.str[5:7].astype(int)
ob = ob[ob.month.isin([11, 12, 1, 2, 3])].dropna(subset=["ta", "ts"]).copy()
ob["rn"] = ob.rn.fillna(0)
ob["key"] = ob.stnId.astype(str) + "_" + ob.tm
cnt = ice.assign(key=ice.nearest_stn_id.astype(float).astype(int).astype(str) + "_" + ice.weather_tm).groupby("key").size()
ob["n_ice"] = ob.key.map(cnt).fillna(0)
ob["has_ice"] = (ob.n_ice > 0).astype(int)
ob["hour"] = ob.tm.str[11:13].astype(int)
bins = [-50, -10, -5, -2, 0, 2, 4, 7, 12, 50]
ob["tbin"] = pd.cut(ob.ta, bins)
g = ob.groupby("tbin", observed=True).agg(hours=("has_ice", "size"), ice_acc=("n_ice", "sum"))
g["건/만시간"] = (g.ice_acc / g.hours * 1e4).round(1)
print(g.to_string())
print(f"  매칭된 결빙사고 {int(ob.n_ice.sum()):,} / 전체 겨울기간 결빙사고 {int(ice[ice.month.isin([11,12,1,2,3])].shape[0]):,}")

# [6] 규칙 기반 결빙위험지수 vs 단순 기준 AUC
from sklearn.metrics import roc_auc_score
y = ob.has_ice.values
rule = ((ob.ta <= 3) & (ob.ts <= 1)).astype(float) + 0.5 * (ob.hm >= 80).astype(float) * (ob.ta <= 3) + 0.5 * ob.hour.between(5, 9).astype(float) * (ob.ta <= 3)
print("\n[6] 지점-시간 결빙사고 유무 분류 AUC (겨울)")
print("  기온만(낮을수록 위험): %.3f" % roc_auc_score(y, -ob.ta))
print("  지면온도만:            %.3f" % roc_auc_score(y, -ob.ts))
print("  규칙 지수(0℃대+습도+새벽): %.3f" % roc_auc_score(y, rule.fillna(0)))
print("  무작위 기준 0.5. 양성 비율 %.4f%%" % (y.mean() * 100))
