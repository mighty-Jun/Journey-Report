"""ml_severity_prototype.py의 재검증판: 범주형 기상상태(wether_sttus_dc)만 쓰던 원래
버전에 실제 관측 연속형 기상 변수(기온·강수량·풍속·습도·기압·지면온도·신적설·시정)를 추가해
사망사고 예측 성능/변수중요도가 어떻게 달라지는지 비교한다.

데이터는 convert_coords.py -> match_nearest_station.py -> merge_weather.py를 거쳐
만들어진 data/taas_accidents_weather/를 사용한다.
"""
import glob
from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "taas_accidents_weather"

CATEGORICAL = ["dfk_dc", "tmzon_div_1_dc", "wether_sttus_dc", "rdse_sttus_dc",
               "road_stle_dc", "acdnt_hdc", "acdnt_mdc", "season", "sido"]
NUMERIC_BASE = ["hour", "month"]
NUMERIC_WEATHER = ["ta", "rn", "ws", "wd", "hm", "pa", "ps", "ts", "dsnw", "vs"]

FEATURE_SETS = {
    "베이스라인(기존, 범주형 기상만)": (CATEGORICAL, NUMERIC_BASE),
    "+연속형 실측 기상 추가": (CATEGORICAL, NUMERIC_BASE + NUMERIC_WEATHER),
}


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

    for col in ["dprs_cnt", "sep_cnt", "slp_cnt", "inj_aplcnt_cnt"]:
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    df["is_fatal"] = (df["dprs_cnt"] > 0).astype(int)
    df["year"] = df["acdnt_date"].dt.year
    return df


def run_experiment(name, categorical, numeric, train, test):
    X_train, y_train = train[categorical + numeric], train["is_fatal"]
    X_test, y_test = test[categorical + numeric], test["is_fatal"]

    pre = ColumnTransformer([
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ("num", StandardScaler(), numeric),
    ])

    models = {
        "로지스틱회귀": LogisticRegression(max_iter=200, class_weight="balanced"),
        "랜덤포레스트": RandomForestClassifier(n_estimators=200, max_depth=12, class_weight="balanced",
                                          n_jobs=-1, random_state=0),
    }

    print(f"\n{'='*70}\n[{name}] 사용 변수: {categorical + numeric}\n{'='*70}")
    for mname, clf in models.items():
        pipe = Pipeline([("pre", pre), ("clf", clf)])
        pipe.fit(X_train, y_train)
        proba = pipe.predict_proba(X_test)[:, 1]
        pred = (proba >= 0.5).astype(int)

        print(f"\n--- {mname} (2025년 검증) ---")
        print(f"ROC-AUC: {roc_auc_score(y_test, proba):.4f}")
        print(f"PR-AUC : {average_precision_score(y_test, proba):.4f}  (기준선={y_test.mean():.4f})")
        print(classification_report(y_test, pred, target_names=["비사망", "사망사고"], digits=3))

        if mname == "랜덤포레스트":
            feat_names = pipe.named_steps["pre"].get_feature_names_out()
            importances = pipe.named_steps["clf"].feature_importances_
            top = sorted(zip(feat_names, importances), key=lambda x: -x[1])[:20]
            print("상위 중요 변수(RandomForest):")
            for f, v in top:
                print(f"  {f}: {v:.4f}")


def main():
    print("데이터 로드 중...")
    raw = load_all()
    print(f"전체 {len(raw):,}건")

    df = build_features(raw)
    df = df.dropna(subset=["hour", "sido"])

    before = len(df)
    df = df.dropna(subset=NUMERIC_WEATHER)
    print(f"기상값 결측 제거: {before:,} -> {len(df):,}건 ({(before - len(df)) / before:.3%} 제거)")

    # 3-way split: train(모델 학습) / validation(임계값 등 결정 규칙 선택 전용, 아직 미사용) / test(최종 1회 평가)
    train = df[df["year"] <= 2023]
    validation = df[df["year"] == 2024]
    test = df[df["year"] == 2025]
    print(f"학습(2020~2023): {len(train):,}건 (사망사고 비율 {train['is_fatal'].mean():.3%})")
    print(f"검증용 분할(2024, threshold 선택 전용): {len(validation):,}건 "
          f"(사망사고 비율 {validation['is_fatal'].mean():.3%})")
    print(f"최종 평가(2025): {len(test):,}건 (사망사고 비율 {test['is_fatal'].mean():.3%})")

    for name, (categorical, numeric) in FEATURE_SETS.items():
        run_experiment(name, categorical, numeric, train, test)


if __name__ == "__main__":
    main()
