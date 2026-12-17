"""딥러닝 프로토타입: 시도(지역) x 일자 시퀀스로 "다음날 사고건수"를 예측하는 LSTM.

- 트리 기반 모델(랜덤포레스트)은 개별 사고 건 단위 분류만 다뤘다. 이 프로토타입은
  같은 데이터를 지역별 일별 시계열로 재구성해, 과거 14일의 사고건수·기상 흐름으로
  다음날 사고건수를 예측하는 회귀 문제로 바꾼 것 — 계획서의 "동적 위험도" 개념(과거
  패턴 x 기상)을 시계열 모델로 처음 구현해보는 시도다.
- 데이터: build_sequence_dataset.py가 만든 data/sequence_dataset.csv (17개 시도 x 2192일)
- 학습/검증: 목표일(다음날)이 2020~2024년이면 학습, 2025년이면 검증(시간적 분리 유지)
- 비교 기준선: (1) 어제 값을 그대로 예측, (2) 학습 기간 지역별 평균을 예측
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "sequence_dataset.csv"

WINDOW = 14
WEATHER_COLS = ["ta_mean", "rn_sum", "ws_mean", "hm_mean", "pa_mean", "dsnw_sum"]
COUNT_COLS = ["acc_count", "fatal_count", "severe_count"]
TARGET_COL = "acc_count"


def load_dataset():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values(["sido", "date"]).reset_index(drop=True)
    return df


def scale_per_region(df: pd.DataFrame, cols: list[str]) -> dict:
    """지역별 사고건수 스케일이 크게 달라(경기 144 vs 세종 3), 지역별 z-score로 정규화.
    통계는 학습 기간(2024년까지)만으로 계산해 검증 구간 정보 유출을 막는다."""
    stats = {}
    train_mask = df["date"] <= "2024-12-31"
    for sido, g in df[train_mask].groupby("sido"):
        stats[sido] = {c: (g[c].mean(), g[c].std() + 1e-6) for c in cols}
    for c in cols:
        df[f"{c}_z"] = df.apply(lambda r, c=c: (r[c] - stats[r["sido"]][c][0]) / stats[r["sido"]][c][1], axis=1)
    return stats


def scale_global(df: pd.DataFrame, cols: list[str]) -> dict:
    train_mask = df["date"] <= "2024-12-31"
    stats = {c: (df.loc[train_mask, c].mean(), df.loc[train_mask, c].std() + 1e-6) for c in cols}
    for c in cols:
        mean, std = stats[c]
        df[f"{c}_z"] = (df[c] - mean) / std
    return stats


def build_windows(df: pd.DataFrame, feature_cols: list[str], sido_to_idx: dict):
    X, y_scaled, y_raw, region_idx, target_dates, sidos = [], [], [], [], [], []
    for sido, g in df.groupby("sido"):
        g = g.reset_index(drop=True)
        feats = g[feature_cols].to_numpy(dtype=np.float32)
        target_z = g[f"{TARGET_COL}_z"].to_numpy(dtype=np.float32)
        target_raw = g[TARGET_COL].to_numpy(dtype=np.float32)
        dates = g["date"].to_numpy()

        for i in range(WINDOW, len(g)):
            X.append(feats[i - WINDOW:i])
            y_scaled.append(target_z[i])
            y_raw.append(target_raw[i])
            region_idx.append(sido_to_idx[sido])
            target_dates.append(dates[i])
            sidos.append(sido)

    return (np.array(X), np.array(y_scaled), np.array(y_raw),
            np.array(region_idx), np.array(target_dates), np.array(sidos))


class SeqLSTM(nn.Module):
    def __init__(self, n_features, n_regions, hidden=32, emb_dim=8):
        super().__init__()
        self.emb = nn.Embedding(n_regions, emb_dim)
        self.lstm = nn.LSTM(input_size=n_features, hidden_size=hidden, batch_first=True)
        self.fc = nn.Sequential(
            nn.Linear(hidden + emb_dim, 32), nn.ReLU(), nn.Linear(32, 1)
        )

    def forward(self, x, region):
        _, (h_n, _) = self.lstm(x)
        h = h_n[-1]
        r = self.emb(region)
        return self.fc(torch.cat([h, r], dim=1)).squeeze(-1)


def main():
    df = load_dataset()
    region_stats = scale_per_region(df, COUNT_COLS)
    scale_global(df, WEATHER_COLS)

    feature_cols = [f"{c}_z" for c in COUNT_COLS + WEATHER_COLS]
    sidos_sorted = sorted(df["sido"].unique())
    sido_to_idx = {s: i for i, s in enumerate(sidos_sorted)}

    X, y_scaled, y_raw, region_idx, target_dates, sidos = build_windows(df, feature_cols, sido_to_idx)
    years = pd.to_datetime(target_dates).year
    train_mask = years <= 2024
    test_mask = years == 2025

    print(f"전체 시퀀스 {len(X):,}개 (학습 {train_mask.sum():,} / 검증(2025) {test_mask.sum():,})")

    def to_tensor(mask):
        return (torch.tensor(X[mask]), torch.tensor(y_scaled[mask]),
                torch.tensor(region_idx[mask], dtype=torch.long))

    X_train, y_train, r_train = to_tensor(train_mask)
    X_test, y_test, r_test = to_tensor(test_mask)

    train_loader = DataLoader(TensorDataset(X_train, y_train, r_train), batch_size=256, shuffle=True)

    torch.manual_seed(0)
    model = SeqLSTM(n_features=X.shape[-1], n_regions=len(sidos_sorted))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    print("\n학습 시작...")
    for epoch in range(30):
        model.train()
        total_loss = 0.0
        for xb, yb, rb in train_loader:
            opt.zero_grad()
            pred = model(xb, rb)
            loss = loss_fn(pred, yb)
            loss.backward()
            opt.step()
            total_loss += loss.item() * len(xb)
        if (epoch + 1) % 5 == 0:
            print(f"  epoch {epoch+1:2d}: train MSE(scaled) = {total_loss/len(X_train):.4f}")

    model.eval()
    with torch.no_grad():
        pred_scaled = model(X_test, r_test).numpy()

    # 지역별 스케일을 되돌려 원래 단위(건수)로 환산
    pred_raw = np.empty_like(pred_scaled)
    for i, sido in enumerate(sidos[test_mask]):
        mean, std = region_stats[sido][TARGET_COL]
        pred_raw[i] = pred_scaled[i] * std + mean
    y_test_raw = y_raw[test_mask]

    mae_lstm = np.mean(np.abs(pred_raw - y_test_raw))
    rmse_lstm = np.sqrt(np.mean((pred_raw - y_test_raw) ** 2))

    # 기준선 1: 어제 값 그대로 예측
    naive_pred = []
    df_idx = df.set_index(["sido", "date"])[TARGET_COL]
    for sido, date in zip(sidos[test_mask], pd.to_datetime(target_dates[test_mask])):
        naive_pred.append(df_idx.loc[(sido, date - pd.Timedelta(days=1))])
    naive_pred = np.array(naive_pred, dtype=np.float32)
    mae_naive = np.mean(np.abs(naive_pred - y_test_raw))
    rmse_naive = np.sqrt(np.mean((naive_pred - y_test_raw) ** 2))

    # 기준선 2: 학습 기간 지역별 평균
    mean_pred = np.array([region_stats[s][TARGET_COL][0] for s in sidos[test_mask]], dtype=np.float32)
    mae_mean = np.mean(np.abs(mean_pred - y_test_raw))
    rmse_mean = np.sqrt(np.mean((mean_pred - y_test_raw) ** 2))

    print(f"\n=== 2025년 검증 (다음날 시도별 사고건수 예측) ===")
    print(f"{'모델':<20}{'MAE':>10}{'RMSE':>10}")
    print(f"{'LSTM':<20}{mae_lstm:>10.3f}{rmse_lstm:>10.3f}")
    print(f"{'기준선(어제값)':<20}{mae_naive:>10.3f}{rmse_naive:>10.3f}")
    print(f"{'기준선(학습기간 평균)':<20}{mae_mean:>10.3f}{rmse_mean:>10.3f}")


if __name__ == "__main__":
    main()
