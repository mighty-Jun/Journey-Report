"""gnn_risk_prototype.py의 전국 확장판. build_gnn_graph_nationwide.py 산출물(156만 노드)로
MLP vs GraphSAGE를 비교한다. 대칭정규화 GCN은 수원시 실험에서 이미 열세가 확인되어 생략.
"""
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split

from gnn_risk_prototype import GraphSAGE, MLP, N_CLASSES, build_features, build_neighbor_mean_adj, train_and_eval

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "gnn_nationwide"
EPOCHS = 60  # 전국 규모라 수원시(200epoch)보다 줄임


def main():
    print("전국 그래프 데이터 로드 중...")
    nodes = pd.read_csv(DATA_DIR / "nodes.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")
    n_nodes = len(nodes)
    print(f"노드(링크) {n_nodes:,}개, 엣지(도로연결) {len(edges):,}개")

    t0 = time.time()
    features = build_features(nodes)
    x = torch.tensor(features, dtype=torch.float32)
    y = torch.tensor(nodes["risk_grade"].to_numpy(), dtype=torch.long)
    neigh_adj = build_neighbor_mean_adj(n_nodes, edges)
    print(f"피처/그래프 텐서 구성 {time.time()-t0:.1f}초, 피처 차원 {x.shape[1]}")

    idx = np.arange(n_nodes)
    train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=0, stratify=nodes["risk_grade"])
    train_idx = torch.tensor(train_idx, dtype=torch.long)
    test_idx = torch.tensor(test_idx, dtype=torch.long)

    class_counts = nodes["risk_grade"].value_counts().sort_index().to_numpy()
    class_weight = torch.tensor(len(nodes) / (N_CLASSES * class_counts), dtype=torch.float32)

    torch.manual_seed(0)
    mlp = MLP(x.shape[1], N_CLASSES)
    t0 = time.time()
    f1_mlp = train_and_eval(mlp, x, neigh_adj, y, train_idx, test_idx, class_weight,
                             "MLP (전국, 그래프 정보 없음)", epochs=EPOCHS)
    print(f"MLP 학습+평가 {time.time()-t0:.1f}초")

    torch.manual_seed(0)
    sage = GraphSAGE(x.shape[1], N_CLASSES)
    t0 = time.time()
    f1_sage = train_and_eval(sage, x, neigh_adj, y, train_idx, test_idx, class_weight,
                              "GraphSAGE (전국)", epochs=EPOCHS)
    print(f"GraphSAGE 학습+평가 {time.time()-t0:.1f}초")

    print(f"\n=== 요약(전국) ===")
    print(f"MLP       macro F1: {f1_mlp:.4f}")
    print(f"GraphSAGE macro F1: {f1_sage:.4f}  (차이: {f1_sage - f1_mlp:+.4f})")


if __name__ == "__main__":
    main()
