"""위험등급 경계값(현재: 0/1-2건/3건+)을 바꿔가며 MLP vs GraphSAGE 성능을 비교한다.
그래프·피처는 build_gnn_graph.py 산출물을 그대로 재사용하고, 라벨 경계값만 바꿔 재학습한다.
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

from gnn_risk_prototype import (GraphSAGE, MLP, build_features, build_neighbor_mean_adj,
                                 train_and_eval, N_CLASSES)

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data" / "gnn_suwon"

# (이름, 경계값1, 경계값2): count==0 -> 0등급, 0<count<=b1 -> 1등급, count>b1 -> ...
# 3단계 고정, 등급1/등급2 경계선만 바꿔본다.
SCHEMES = {
    "현재(0 / 1-2건 / 3건+)": 2,
    "민감(0 / 1건 / 2건+)": 1,
    "완화(0 / 1-4건 / 5건+)": 4,
}


def make_grade(acc_count: pd.Series, boundary: int) -> pd.Series:
    def grade(c):
        if c == 0:
            return 0
        elif c <= boundary:
            return 1
        else:
            return 2
    return acc_count.map(grade)


def main():
    nodes = pd.read_csv(DATA_DIR / "nodes.csv")
    edges = pd.read_csv(DATA_DIR / "edges.csv")
    n_nodes = len(nodes)

    features = build_features(nodes)
    x = torch.tensor(features, dtype=torch.float32)
    neigh_adj = build_neighbor_mean_adj(n_nodes, edges)

    results = []
    for name, boundary in SCHEMES.items():
        grade = make_grade(nodes["acc_count_6y"], boundary)
        print(f"\n{'#'*70}\n[{name}] 경계값={boundary}")
        print(grade.value_counts(normalize=True).sort_index().rename("비율"))

        y = torch.tensor(grade.to_numpy(), dtype=torch.long)
        idx = np.arange(n_nodes)
        train_idx, test_idx = train_test_split(idx, test_size=0.2, random_state=0, stratify=grade)
        train_idx_t = torch.tensor(train_idx, dtype=torch.long)
        test_idx_t = torch.tensor(test_idx, dtype=torch.long)

        class_counts = grade.value_counts().sort_index().to_numpy()
        class_weight = torch.tensor(len(nodes) / (N_CLASSES * class_counts), dtype=torch.float32)

        torch.manual_seed(0)
        mlp = MLP(x.shape[1], N_CLASSES)
        f1_mlp = train_and_eval(mlp, x, neigh_adj, y, train_idx_t, test_idx_t, class_weight,
                                 f"[{name}] MLP")

        torch.manual_seed(0)
        sage = GraphSAGE(x.shape[1], N_CLASSES)
        f1_sage = train_and_eval(sage, x, neigh_adj, y, train_idx_t, test_idx_t, class_weight,
                                  f"[{name}] GraphSAGE")

        results.append((name, boundary, f1_mlp, f1_sage))

    print(f"\n{'='*70}\n=== 경계값별 비교 요약 ===")
    print(f"{'스킴':<28}{'MLP F1':>10}{'SAGE F1':>10}{'SAGE-MLP':>12}")
    for name, boundary, f1_mlp, f1_sage in results:
        print(f"{name:<28}{f1_mlp:>10.4f}{f1_sage:>10.4f}{f1_sage - f1_mlp:>+12.4f}")


if __name__ == "__main__":
    main()
