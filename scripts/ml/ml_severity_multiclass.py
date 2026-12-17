"""사고 심각도를 사망/중상/경상 3단계로 예측하는 다중분류 확장판.

- 라벨은 TAAS가 이미 매긴 acdnt_gae_dc(사고결과구분)를 그대로 쓴다.
  검증 결과 각 범주가 사상자수 컬럼과 정확히 1:1로 대응함을 확인했다:
    사망사고 <-> dprs_cnt(사망자수) > 0
    중상사고 <-> sep_cnt(중상자수) > 0 (사망 없는 사고 중)
    경상사고 <-> slp_cnt(경상자수) > 0
    부상신고사고 <-> inj_aplcnt_cnt(신고) > 0, 부상 정도가 가장 낮음
  3단계로 좁히기 위해 '부상신고사고'는 '경상'에 합친다(경상보다도 가벼운 등급이라
  포함해도 라벨의 성격이 바뀌지 않는다).
- ml_severity_prototype_v2.py와 동일하게 2020~2023 학습 / 2024 validation(임계값 등 결정
  규칙 선택 전용, 현재는 미사용) / 2025 최종 평가, 범주형 변수 + 시간 변수 + 연속형 실측
  기상(data/taas_accidents_weather/) 사용.
"""
import glob
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "taas_accidents_weather"

CATEGORICAL = ["dfk_dc", "tmzon_div_1_dc", "wether_sttus_dc", "rdse_sttus_dc",
               "road_stle_dc", "acdnt_hdc", "acdnt_mdc", "season", "sido"]
NUMERIC = ["hour", "month", "ta", "rn", "ws", "wd", "hm", "pa", "ps", "ts", "dsnw", "vs"]

SEVERITY_LABEL = {"사망사고": "사망", "중상사고": "중상", "경상사고": "경상", "부상신고사고": "경상"}
CLASS_ORDER = ["경상", "중상", "사망"]


def load_all():
    frames = []
    for path in sorted(glob.glob(f"{DATA_DIR}/accidents_*.csv")):
        df = pd.read_csv(path, low_memory=False)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_features(df):
    df = df.copy()
    df["acdnt_no"] = df["acdnt_no"].astype(str)
    df["acdnt_date"] = pd.to_datetime(df["acdnt_no"].str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df["month"] = df["acdnt_date"].dt.month
    df["season"] = df["month"].map(lambda m: {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                                               6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}.get(m))
    df["hour"] = df["occrrnc_time_dc"].astype(str).str.extract(r"(\d+)").astype(float)
    df["sido"] = df["legaldong_name"].str.split().str[0]
    df["year"] = df["acdnt_date"].dt.year
    df["severity"] = df["acdnt_gae_dc"].map(SEVERITY_LABEL)
    return df


def main():
    print("데이터 로드 중...")
    raw = load_all()
    print(f"전체 {len(raw):,}건")

    df = build_features(raw)
    df = df.dropna(subset=["hour", "sido", "severity"] + NUMERIC)

    # 3-way split: train(모델 학습) / validation(임계값 등 결정 규칙 선택 전용, 아직 미사용) / test(최종 1회 평가)
    train = df[df["year"] <= 2023]
    validation = df[df["year"] == 2024]
    test = df[df["year"] == 2025]
    print(f"학습(2020~2023): {len(train):,}건")
    print(train["severity"].value_counts(normalize=True).reindex(CLASS_ORDER))
    print(f"\n검증용 분할(2024, threshold 선택 전용): {len(validation):,}건")
    print(validation["severity"].value_counts(normalize=True).reindex(CLASS_ORDER))
    print(f"\n최종 평가(2025): {len(test):,}건")
    print(test["severity"].value_counts(normalize=True).reindex(CLASS_ORDER))

    X_train, y_train = train[CATEGORICAL + NUMERIC], train["severity"]
    X_test, y_test = test[CATEGORICAL + NUMERIC], test["severity"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
        ("num", StandardScaler(), NUMERIC),
    ])

    clf = RandomForestClassifier(n_estimators=300, max_depth=14, class_weight="balanced",
                                  n_jobs=-1, random_state=0)
    pipe = Pipeline([("pre", pre), ("clf", clf)])
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)

    print(f"\n=== 랜덤포레스트 3단계 다중분류 (2025년 검증) ===")
    print(f"macro F1: {f1_score(y_test, pred, average='macro'):.4f}")
    print(classification_report(y_test, pred, labels=CLASS_ORDER, digits=3))

    cm = confusion_matrix(y_test, pred, labels=CLASS_ORDER)
    print("혼동행렬 (행=실제, 열=예측):", CLASS_ORDER)
    print(pd.DataFrame(cm, index=CLASS_ORDER, columns=CLASS_ORDER))

    feat_names = pipe.named_steps["pre"].get_feature_names_out()
    importances = pipe.named_steps["clf"].feature_importances_
    top = sorted(zip(feat_names, importances), key=lambda x: -x[1])[:20]
    print("\n상위 중요 변수(RandomForest):")
    for f, v in top:
        print(f"  {f}: {v:.4f}")


if __name__ == "__main__":
    main()
