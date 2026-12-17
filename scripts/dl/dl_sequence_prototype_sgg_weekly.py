"""dl_sequence_prototype_sgg.py의 주간 집계 버전. 과거 8주로 다음주 사고건수를 예측한다.
구조는 일별 버전과 동일(지역별 z-score + 지역 임베딩 LSTM), COUNT_COLS는 log1p 없이
원본 스케일로 우선 시도(주간 집계만으로 희소성이 얼마나 완화되는지 보기 위해).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

ROOT = Path(__file__).resolve().parents[2]
DATA_PATH = ROOT / "data" / "sequence_dataset_sgg_weekly.csv"

WINDOW = 8  # 주
WEATHER_COLS = ["ta_mean", "rn_sum", "ws_mean", "hm_mean", "pa_mean", "dsnw_sum"]
COUNT_COLS = ["acc_count", "fatal_count", "severe_count"]
TARGET_COL = "acc_count"
REGION_COL = "sgg_code"


def load_dataset():
    df = pd.read_csv(DATA_PATH, parse_dates=["date"])
    df = df.sort_values([REGION_COL, "date"]).reset_index(drop=True)
    return df


def scale_per_region(df: pd.DataFrame, cols: list[str], train_mask: pd.Series) -> dict:
    grp = df.loc[train_mask].groupby(REGION_COL)
    means = grp[cols].mean()
    stds = grp[cols].std() + 1e-6
    stats = {r: {c: (means.loc[r, c], stds.loc[r, c]) for c in cols} for r in means.index}
    for c in cols:
        mean_map = df[REGION_COL].map(means[c])
        std_map = df[REGION_COL].map(stds[c])
        df[f"{c}_z"] = (df[c] - mean_map) / std_map
    return stats


def scale_global(df: pd.DataFrame, cols: list[str], train_mask: pd.Series) -> dict:
    stats = {c: (df.loc[train_mask, c].mean(), df.loc[train_mask, c].std() + 1e-6) for c in cols}
    for c in cols:
        mean, std = stats[c]
        df[f"{c}_z"] = (df[c] - mean) / std
    return stats


def build_windows(df: pd.DataFrame, feature_cols: list[str], region_to_idx: dict):
    X, y_scaled, y_raw, region_idx, target_dates, regions = [], [], [], [], [], []
    for region, g in df.groupby(REGION_COL):
        g = g.reset_index(drop=True)
        feats = g[feature_cols].to_numpy(dtype=np.float32)
        target_z = g[f"{TARGET_COL}_z"].to_numpy(dtype=np.float32)
        target_raw = g[TARGET_COL].to_numpy(dtype=np.float32)
        dates = g["date"].to_numpy()

        for i in range(WINDOW, len(g)):
            X.append(feats[i - WINDOW:i])
            y_scaled.append(target_z[i])
            y_raw.append(target_raw[i])
            region_idx.append(region_to_idx[region])
            target_dates.append(dates[i])
            regions.append(region)

    return (np.array(X), np.array(y_scaled), np.array(y_raw),
            np.array(region_idx), np.array(target_dates), np.array(regions))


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
    train_mask_full = df["date"] <= "2024-12-31"
    region_stats = scale_per_region(df, COUNT_COLS, train_mask_full)
    scale_global(df, WEATHER_COLS, train_mask_full)

    feature_cols = [f"{c}_z" for c in COUNT_COLS + WEATHER_COLS]
    regions_sorted = sorted(df[REGION_COL].unique())
    region_to_idx = {r: i for i, r in enumerate(regions_sorted)}

    print("시퀀스 구성 중...")
    X, y_scaled, y_raw, region_idx, target_dates, regions = build_windows(df, feature_cols, region_to_idx)
    years = pd.to_datetime(target_dates).year
    train_mask = years <= 2024
    test_mask = years == 2025

    print(f"전체 시퀀스 {len(X):,}개 (지역 {len(regions_sorted)}개, 학습 {train_mask.sum():,} / 검증(2025) {test_mask.sum():,})")

    def to_tensor(mask):
        return (torch.tensor(X[mask]), torch.tensor(y_scaled[mask]),
                torch.tensor(region_idx[mask], dtype=torch.long))

    X_train, y_train, r_train = to_tensor(train_mask)
    X_test, y_test, r_test = to_tensor(test_mask)

    train_loader = DataLoader(TensorDataset(X_train, y_train, r_train), batch_size=256, shuffle=True)

    torch.manual_seed(0)
    model = SeqLSTM(n_features=X.shape[-1], n_regions=len(regions_sorted))
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    loss_fn = nn.MSELoss()

    print("\n학습 시작...")
    for epoch in range(40):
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

    pred_raw = np.empty_like(pred_scaled)
    for i, region in enumerate(regions[test_mask]):
        mean, std = region_stats[region][TARGET_COL]
        pred_raw[i] = max(pred_scaled[i] * std + mean, 0.0)
    y_test_raw = y_raw[test_mask]

    mae_lstm = np.mean(np.abs(pred_raw - y_test_raw))
    rmse_lstm = np.sqrt(np.mean((pred_raw - y_test_raw) ** 2))

    naive_pred = []
    df_idx = df.set_index([REGION_COL, "date"])[TARGET_COL]
    for region, date in zip(regions[test_mask], pd.to_datetime(target_dates[test_mask])):
        naive_pred.append(df_idx.loc[(region, date - pd.Timedelta(weeks=1))])
    naive_pred = np.array(naive_pred, dtype=np.float32)
    mae_naive = np.mean(np.abs(naive_pred - y_test_raw))
    rmse_naive = np.sqrt(np.mean((naive_pred - y_test_raw) ** 2))

    raw_train_mean = df.loc[train_mask_full].groupby(REGION_COL)[TARGET_COL].mean()
    mean_pred = np.array([raw_train_mean[r] for r in regions[test_mask]], dtype=np.float32)
    mae_mean = np.mean(np.abs(mean_pred - y_test_raw))
    rmse_mean = np.sqrt(np.mean((mean_pred - y_test_raw) ** 2))

    print(f"\n=== 2025년 검증 (다음주 시군구별 사고건수 예측, 주간 집계) ===")
    print(f"{'모델':<20}{'MAE':>10}{'RMSE':>10}")
    print(f"{'LSTM':<20}{mae_lstm:>10.3f}{rmse_lstm:>10.3f}")
    print(f"{'기준선(지난주값)':<20}{mae_naive:>10.3f}{rmse_naive:>10.3f}")
    print(f"{'기준선(학습기간 평균)':<20}{mae_mean:>10.3f}{rmse_mean:>10.3f}")


if __name__ == "__main__":
    main()
