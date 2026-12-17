"""수원시 도로망 그래프(build_gnn_graph.py 산출물)로 링크별 위험등급(0/1/2)을
예측하는 GCN 프로토타입.

- torch_geometric은 최신 torch(2.14 cpu) 휠과 버전 호환 리스크가 있어, GCN 레이어를
  정규화 인접행렬(D^-1/2 (A+I) D^-1/2)과 희소행렬 곱으로 직접 구현했다(Kipf & Welling 2017
  방식 그대로).
- 핵심 비교: 같은 노드 피처를 (a) 그래프 정보 없이 MLP로만 넣었을 때 vs (b) GCN(그래프
  conv 포함)으로 넣었을 때 — 도로 연결 구조 자체가 예측에 기여하는지가 이 실험의 질문.
- 분할: 링크 그래프 하나를 통째로 두고 노드를 무작위로 train/val/test로 나누는
  transductive 설정(GCN 프로토타입에서 표준적인 방식).
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "gnn_suwon"

NUMERIC_COLS = ["LANES", "MAX_SPD", "LENGTH"]
CATEGORICAL_COLS = ["ROAD_RANK", "ROAD_TYPE"]
TARGET_COL = "risk_grade"
N_CLASSES = 3


def build_features(nodes: pd.DataFrame) -> np.ndarray:
    num = StandardScaler().fit_transform(nodes[NUMERIC_COLS].to_numpy(dtype=np.float32))
    cat = pd.get_dummies(nodes[CATEGORICAL_COLS].astype(str)).to_numpy(dtype=np.float32)
    return np.concatenate([num, cat], axis=1)


def build_normalized_adj(n_nodes: int, edges: pd.DataFrame) -> torch.Tensor:
    src = edges["src"].to_numpy()
    dst = edges["dst"].to_numpy()
    # 양방향 + 자기자신(self-loop)
    rows = np.concatenate([src, dst, np.arange(n_nodes)])
    cols = np.concatenate([dst, src, np.arange(n_nodes)])
    vals = np.ones(len(rows), dtype=np.float32)

    deg = np.zeros(n_nodes, dtype=np.float32)
    np.add.at(deg, rows, vals)
    d_inv_sqrt = 1.0 / np.sqrt(np.maximum(deg, 1e-12))

    norm_vals = vals * d_inv_sqrt[rows] * d_inv_sqrt[cols]
    idx = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
    val = torch.tensor(norm_vals, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, size=(n_nodes, n_nodes)).coalesce()


def build_neighbor_mean_adj(n_nodes: int, edges: pd.DataFrame) -> torch.Tensor:
    """GraphSAGE용: 자기자신 제외, 이웃만 평균(D^-1 A, 양방향)."""
    src = edges["src"].to_numpy()
    dst = edges["dst"].to_numpy()
    rows = np.concatenate([src, dst])
    cols = np.concatenate([dst, src])
    vals = np.ones(len(rows), dtype=np.float32)

    deg = np.zeros(n_nodes, dtype=np.float32)
    np.add.at(deg, rows, vals)
    d_inv = 1.0 / np.maximum(deg, 1e-12)

    norm_vals = vals * d_inv[rows]
    idx = torch.tensor(np.stack([rows, cols]), dtype=torch.long)
    val = torch.tensor(norm_vals, dtype=torch.float32)
    return torch.sparse_coo_tensor(idx, val, size=(n_nodes, n_nodes)).coalesce()


class GCN(nn.Module):
    def __init__(self, n_features, n_classes, hidden=32):
        super().__init__()
        self.w1 = nn.Linear(n_features, hidden)
        self.w2 = nn.Linear(hidden, n_classes)

    def forward(self, x, adj):
        h = torch.sparse.mm(adj, self.w1(x))
        h = torch.relu(h)
        h = torch.sparse.mm(adj, self.w2(h))
        return h


class SAGELayer(nn.Module):
    """자기 자신과 이웃 평균을 별도 가중치로 변환 후 합침(over-smoothing 방지)."""
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.w_self = nn.Linear(in_dim, out_dim)
        self.w_neigh = nn.Linear(in_dim, out_dim)

    def forward(self, x, neigh_adj):
        return self.w_self(x) + self.w_neigh(torch.sparse.mm(neigh_adj, x))


class GraphSAGE(nn.Module):
    def __init__(self, n_features, n_classes, hidden=32):
        super().__init__()
        self.l1 = SAGELayer(n_features, hidden)
        self.l2 = SAGELayer(hidden, n_classes)

    def forward(self, x, adj):
        h = torch.relu(self.l1(x, adj))
        return self.l2(h, adj)


class MLP(nn.Module):
    def __init__(self, n_features, n_classes, hidden=32):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(n_features, hidden), nn.ReLU(), nn.Linear(hidden, n_classes))

    def forward(self, x, adj=None):
        return self.net(x)


def train_and_eval(model, x, adj, y, train_idx, test_idx, class_weight, name, epochs=200, lr=1e-2):
    opt = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)
    loss_fn = nn.CrossEntropyLoss(weight=class_weight)

    for epoch in range(epochs):
        model.train()
        opt.zero_grad()
        out = model(x, adj)
        loss = loss_fn(out[train_idx], y[train_idx])
        loss.backward()
        opt.step()

    model.eval()
    with torch.no_grad():
        out = model(x, adj)
        pred = out.argmax(dim=1)

    y_true = y[test_idx].numpy()
    y_pred = pred[test_idx].numpy()
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    print(f"\n=== {name} ===")
    print(f"macro F1: {macro_f1:.4f}")
    print(classification_report(y_true, y_pred, labels=[0, 1, 2],
                                 target_names=["무사고", "경미(1-2건)", "위험(3건+)"], digits=3))
    return macro_f1


def main():
    nodes = pd.read_csv(DATA_DIR / "nodes.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")
    n_nodes = len(nodes)
    print(f"노드(링크) {n_nodes:,}개, 엣지(도로연결) {len(edges):,}개")

    features = build_features(nodes)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(nodes[TARGET_COL].to_numpy(), dtype=torch.long)
    adj = build_normalized_adj(n_nodes, edges)
    neigh_adj = build_neighbor_mean_adj(n_nodes, edges)

    idx = np.arange(n_nodes)
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=0, stratify=nodes[TARGET_COL])
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    class_counts = nodes[TARGET_COL].value_counts().sort_index().to_numpy()
    class_weight = torch.tensor(len(nodes) / (N_CLASSES * class_counts), dtype=torch.float32)

    torch.manual_seed(0)
    mlp = MLP(x.shape[1], N_CLASSES)
    f1_mlp = train_and_eval(mlp, x, adj, y, train_idx, test_idx, class_weight,
                             "MLP (그래프 정보 없음, 링크 속성만)")

    torch.manual_seed(0)
    gcn = GCN(x.shape[1], N_CLASSES)
    f1_gcn = train_and_eval(gcn, x, adj, y, train_idx, test_idx, class_weight,
                             "GCN (인접 도로 정보 포함, 대칭정규화)")

    torch.manual_seed(0)
    sage = GraphSAGE(x.shape[1], N_CLASSES)
    f1_sage = train_and_eval(sage, x, neigh_adj, y, train_idx, test_idx, class_weight,
                              "GraphSAGE (자기자신/이웃 분리)")

    print(f"\n=== 요약 ===")
    print(f"MLP       macro F1: {f1_mlp:.4f}")
    print(f"GCN       macro F1: {f1_gcn:.4f}  (MLP 대비: {f1_gcn - f1_mlp:+.4f})")
    print(f"GraphSAGE macro F1: {f1_sage:.4f}  (MLP 대비: {f1_sage - f1_mlp:+.4f})")


if __name__ == "__main__":
    main()
