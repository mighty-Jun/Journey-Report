"""시공간 결합 GNN 프로토타입: 수원시 도로망에서 2020~2024년 이력(사고+기상)으로
2025년 사고 발생 여부를 예측한다.

세 모델을 비교해 공간(그래프)·시간(연도 시퀀스) 각각의 기여를 분리해서 본다.
  A. MLP+GRU        : 그래프 정보 없이 연도별 자기 자신의 피처만 GRU로 시간 처리
  B. GraphSAGE(정적) : 시간 정보 없이 최근 연도(2024) 피처에 그래프 conv 1회만 적용
  C. SAGE+GRU (결합) : 매 연도 그래프 conv로 이웃 정보를 반영한 뒤 그 시퀀스를 GRU로 처리
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import train_test_split

from gnn_risk_prototype import build_neighbor_mean_adj

ROOT = Path(__file__).resolve().parents[2]
GRAPH_DIR = ROOT / "data" / "gnn_suwon"
ST_DIR = ROOT / "data" / "gnn_suwon_st"

HIST_YEARS = list(range(2020, 2025))  # 2020~2024
TARGET_YEAR = 2025
WEATHER_COLS = ["ta_mean", "rn_sum", "ws_mean", "hm_mean"]
STATIC_NUMERIC = ["LANES", "MAX_SPD", "LENGTH"]
STATIC_CATEGORICAL = ["ROAD_RANK", "ROAD_TYPE"]


def load_data():
    nodes = pd.read_csv(GRAPH_DIR / "nodes.csv")
    edges = pd.read_csv(GRAPH_DIR / "edges.csv")
    panel = pd.read_csv(ST_DIR / "panel.csv")

    link_to_idx = {lid: i for i, lid in enumerate(nodes["LINK_ID"])}
    panel["node_idx"] = panel["LINK_ID"].map(link_to_idx)
    return nodes, edges, panel


def build_static_features(nodes: pd.DataFrame) -> torch.Tensor:
    from sklearn.preprocessing import StandardScaler
    num = StandardScaler().fit_transform(nodes[STATIC_NUMERIC].to_numpy(dtype=np.float32))
    cat = pd.get_dummies(nodes[STATIC_CATEGORICAL].astype(str)).to_numpy(dtype=np.float32)
    return torch.tensor(np.concatenate([num, cat], axis=1), dtype=torch.float32)


def build_year_features(panel: pd.DataFrame, n_nodes: int) -> torch.Tensor:
    """(연도수, 노드수, 5) 텐서: [acc_count, ta_mean, rn_sum, ws_mean, hm_mean], 연도별 전역 표준화."""
    cols = ["acc_count"] + WEATHER_COLS
    hist = panel[panel["year"].isin(HIST_YEARS)].sort_values(["year", "node_idx"])
    arr = hist[cols].to_numpy(dtype=np.float32).reshape(len(HIST_YEARS), n_nodes, len(cols))

    mean = arr.reshape(-1, len(cols)).mean(axis=0)
    std = arr.reshape(-1, len(cols)).std(axis=0) + 1e-6
    arr = (arr - mean) / std
    return torch.tensor(arr, dtype=torch.float32)


def build_target(panel: pd.DataFrame, n_nodes: int) -> torch.Tensor:
    t = panel[panel["year"] == TARGET_YEAR].sort_values("node_idx")
    return torch.tensor(t["occurred"].to_numpy(), dtype=torch.long)


class MLPGRU(nn.Module):
    def __init__(self, n_year_feat, n_static_feat, hidden=16):
        super().__init__()
        self.gru = nn.GRU(input_size=n_year_feat, hidden_size=hidden, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden + n_static_feat, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, year_feats, static_feats, adj=None):
        # year_feats: (T, N, F) -> (N, T, F)
        seq = year_feats.permute(1, 0, 2)
        _, h_n = self.gru(seq)
        h = h_n[-1]
        return self.fc(torch.cat([h, static_feats], dim=1))


class SAGEStatic(nn.Module):
    """가장 최근 연도(2024) 피처에 SAGE 1회 적용, 시간 시퀀스는 사용하지 않음."""
    def __init__(self, n_year_feat, n_static_feat, hidden=16):
        super().__init__()
        self.w_self = nn.Linear(n_year_feat + n_static_feat, hidden)
        self.w_neigh = nn.Linear(n_year_feat + n_static_feat, hidden)
        self.fc = nn.Linear(hidden, 2)

    def forward(self, year_feats, static_feats, adj):
        last = year_feats[-1]  # (N, F) 2024년
        x = torch.cat([last, static_feats], dim=1)
        h = torch.relu(self.w_self(x) + self.w_neigh(torch.sparse.mm(adj, x)))
        return self.fc(h)


class SAGEGRU(nn.Module):
    """매 연도 SAGE conv로 이웃 정보를 반영한 임베딩을 만들고, 그 시퀀스를 GRU로 처리."""
    def __init__(self, n_year_feat, n_static_feat, hidden=16):
        super().__init__()
        self.w_self = nn.Linear(n_year_feat, hidden)
        self.w_neigh = nn.Linear(n_year_feat, hidden)
        self.gru = nn.GRU(input_size=hidden, hidden_size=hidden, batch_first=True)
        self.fc = nn.Sequential(nn.Linear(hidden + n_static_feat, 32), nn.ReLU(), nn.Linear(32, 2))

    def forward(self, year_feats, static_feats, adj):
        embs = []
        for t in range(year_feats.shape[0]):
            xt = year_feats[t]
            ht = torch.relu(self.w_self(xt) + self.w_neigh(torch.sparse.mm(adj, xt)))
            embs.append(ht)
        seq = torch.stack(embs, dim=1)  # (N, T, hidden)
        _, h_n = self.gru(seq)
        h = h_n[-1]
        return self.fc(torch.cat([h, static_feats], dim=1))


def train_and_eval(model, year_feats, static_feats, adj, y, train_idx, test_idx, class_weight, name, epochs=150):
    opt = torch.optim.Adam(model.parameters(), lr=1e-2, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)

    for _ in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(year_feats, static_feats, adj)
        loss = loss_fn(out[train_idx], y[train_idx])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out = model(year_feats, static_feats, adj)
        proba = torch.softmax(out, dim=1)[:, 1]
        pred = out.argmax(dim=1)

    y_true = y[test_idx].numpy()
    y_pred = pred[test_idx].numpy()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    auc = roc_auc_score(y_true, proba[test_idx].detach().numpy())
    print(f"\n=== {name} ===")
    print(f"macro F1: {macro_f1:.4f}  ROC-AUC: {auc:.4f}")
    print(classification_report(y_true, y_pred, target_names=["미발생", "발생"], digits=3))
    return macro_f1, auc


def main():
    nodes, edges, panel = load_data()
    n_nodes = len(nodes)
    print(f"노드 {n_nodes:,}개, 이력 {HIST_YEARS} -> {TARGET_YEAR}년 예측")

    static_feats = build_static_features(nodes)
    year_feats = build_year_features(panel, n_nodes)
    y = build_target(panel, n_nodes)
    adj = build_neighbor_mean_adj(n_nodes, edges)

    idx = np.arange(n_nodes)
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=0, stratify=y.numpy())
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    counts = np.bincount(y.numpy())
    class_weight = torch.tensor(len(y) / (2 * counts), dtype=torch.float32)

    n_year_feat = year_feats.shape[-1]
    n_static_feat = static_feats.shape[-1]

    # 콜드스타트 검증용: 2020~2024년 이력 동안 사고가 한 번도 없었던 링크만 따로 표시
    hist_sum = panel[panel["year"].isin(HIST_YEARS)].groupby("node_idx")["acc_count"].sum()
    no_history_mask = (hist_sum.reindex(range(n_nodes)).fillna(0).to_numpy() == 0)
    no_history_test = test_idx[torch.tensor(no_history_mask[test_idx.numpy()])]
    print(f"\n(참고) 검증셋 중 2020~2024 무사고 이력 링크: {len(no_history_test):,} / {len(test_idx):,}")

    results = {}
    models = {}
    for name, cls in [("A. MLP+GRU (그래프 없음)", MLPGRU),
                       ("B. GraphSAGE 정적(시간 없음)", SAGEStatic),
                       ("C. SAGE+GRU (시공간 결합)", SAGEGRU)]:
        torch.manual_seed(0)
        model = cls(n_year_feat, n_static_feat)
        f1, auc = train_and_eval(model, year_feats, static_feats, adj, y, train_idx, test_idx,
                                  class_weight, name)
        results[name] = (f1, auc)
        models[name] = model

    print(f"\n{'='*60}\n=== 요약: 2025년 사고 발생 여부 예측(검증셋 전체) ===")
    print(f"{'모델':<32}{'macro F1':>10}{'ROC-AUC':>10}")
    for name, (f1, auc) in results.items():
        print(f"{name:<32}{f1:>10.4f}{auc:>10.4f}")

    print(f"\n=== 콜드스타트 부분집합(2020~2024 무사고 이력 링크)만 재평가 ===")
    print(f"{'모델':<32}{'macro F1':>10}{'ROC-AUC':>10}")
    for name, model in models.items():
        model.eval()
        with torch.no_grad():
            out = model(year_feats, static_feats, adj)
            proba = torch.softmax(out, dim=1)[:, 1]
            pred = out.argmax(dim=1)
        y_true = y[no_history_test].numpy()
        y_pred = pred[no_history_test].numpy()
        f1_cs = f1_score(y_true, y_pred, average="macro")
        auc_cs = roc_auc_score(y_true, proba[no_history_test].numpy())
        print(f"{name:<32}{f1_cs:>10.4f}{auc_cs:>10.4f}")


if __name__ == "__main__":
    main()
