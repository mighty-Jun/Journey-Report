"""사고 발생 전 알 수 있는 정보(시간·기상·노면·도로형태·사고유형 등)만으로
'이 사고가 사망사고로 이어질지'를 예측하는 이진분류 프로토타입.

- 2020~2023년으로 학습, 2024년은 validation(임계값 등 결정 규칙 선택 전용, 현재는 미사용),
  2025년으로 최종 평가(시간적으로 미래를 맞히는 형태).
- 계획서의 "위험도 산식/모델" 개념을 실제 데이터로 검증하는 축소판.
"""
import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "taas_accidents"


def load_all():
    frames = []
    for path in sorted(glob.glob(f"{DATA_DIR}/accidents_*.csv")):
        df = pd.read_csv(path, encoding="utf-8-sig", dtype=str)
        frames.append(df)
    return pd.concat(frames, ignore_index=True)


def build_features(df):
    df = df.copy()
    # acdnt_no 앞 8자리 = YYYYMMDD (실제 발생일자)
    df["acdnt_date"] = pd.to_datetime(df["acdnt_no"].str.slice(0, 8), format="%Y%m%d", errors="coerce")
    df["month"] = df["acdnt_date"].dt.month
    df["season"] = df["month"].map(lambda m: {12: "겨울", 1: "겨울", 2: "겨울", 3: "봄", 4: "봄", 5: "봄",
                                               6: "여름", 7: "여름", 8: "여름", 9: "가을", 10: "가을", 11: "가을"}.get(m))
    df["hour"] = df["occrrnc_time_dc"].str.extract(r"(\d+)").astype(float)
    df["sido"] = df["legaldong_name"].str.split().str[0]

    for col in ["dprs_cnt", "sep_cnt", "slp_cnt", "inj_aplcnt_cnt"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["is_fatal"] = (df["dprs_cnt"] > 0).astype(int)
    df["year"] = df["acdnt_date"].dt.year
    return df


CATEGORICAL = ["dfk_dc", "tmzon_div_1_dc", "wether_sttus_dc", "rdse_sttus_dc",
               "road_stle_dc", "acdnt_hdc", "acdnt_mdc", "season", "sido"]
NUMERIC = ["hour", "month"]


def main():
    print("데이터 로드 중...")
    raw = load_all()
    print(f"전체 {len(raw):,}건")

    df = build_features(raw)
    df = df.dropna(subset=["hour", "sido"])

    print("\n연도별 사망사고 비율:")
    print((df.groupby("year")["is_fatal"].agg(["count", "mean"])))

    # 3-way split: train(모델 학습) / validation(임계값 등 결정 규칙 선택 전용, 아직 미사용) / test(최종 1회 평가)
    train = df[df["year"] <= 2023]
    validation = df[df["year"] == 2024]
    test = df[df["year"] == 2025]
    print(f"\n학습(2020~2023): {len(train):,}건 (사망사고 비율 {train['is_fatal'].mean():.3%})")
    print(f"검증용 분할(2024, threshold 선택 전용): {len(validation):,}건 "
          f"(사망사고 비율 {validation['is_fatal'].mean():.3%})")
    print(f"최종 평가(2025): {len(test):,}건 (사망사고 비율 {test['is_fatal'].mean():.3%})")

    X_train, y_train = train[CATEGORICAL + NUMERIC], train["is_fatal"]
    X_test, y_test = test[CATEGORICAL + NUMERIC], test["is_fatal"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL),
    ], remainder="passthrough")

    models = {
        "로지스틱회귀": LogisticRegression(max_iter=200, class_weight="balanced"),
        "랜덤포레스트": RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                          n_jobs=-1, random_state=0),
    }

    for name, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        print(f"\n=== {name} (2025년 검증) ===")
        print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
        print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}  (기준선={y_test.mean():.4f})")
        print(classification_report(y_test, pred, target_names=["비사망", "사망사고"], digits=3))

        if name == "랜덤포레스트":
            feat_names = pipe.named_steps["pre"].get_feature_names_out()
            importances = pipe.named_steps["clf"].feature_importances_
            top = sorted(zip(feat_names, importances), key=lambda x: -x[1])[:15]
            print("상위 중요 변수(RandomForest):")
            for f, v in top:
                print(f"  {f}: {v:.4f}")


if __name__ == "__main__":
    main()
