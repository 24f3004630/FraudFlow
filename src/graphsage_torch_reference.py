"""
graphsage_torch_reference.py
------------------------------
REFERENCE ONLY -- this is the "real" trained GraphSAGE, using PyTorch
Geometric. Not run as part of the pipeline in this sandbox (no GPU / PyG
here), but this is what you'd run locally / on Colab if you want a fully
trained inductive GNN instead of the hand-rolled numpy version in
graphsage_embeddings.py.

Install locally:
    pip install torch torch_geometric

The model: 2-layer GraphSAGE encoder -> binary classification head,
trained end-to-end so the embeddings are optimized DIRECTLY for the fraud
label (unlike the numpy version, which uses random/untrained projections).
"""

import torch
import torch.nn.functional as F
from torch_geometric.nn import SAGEConv
from torch_geometric.data import Data


class GraphSAGEFraudDetector(torch.nn.Module):
    def __init__(self, in_channels: int, hidden_channels: int = 32, out_channels: int = 2):
        super().__init__()
        # SAGEConv = one GraphSAGE layer: aggregates neighbour features (default:
        # mean aggregator), concatenates with the node's own features, applies a
        # LEARNED linear transform + nonlinearity. Stacking two of these means each
        # node's final representation depends on its 2-hop neighbourhood.
        self.conv1 = SAGEConv(in_channels, hidden_channels)
        self.conv2 = SAGEConv(hidden_channels, hidden_channels)
        self.classifier = torch.nn.Linear(hidden_channels, out_channels)

    def forward(self, x, edge_index):
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=0.3, training=self.training)
        x = self.conv2(x, edge_index)
        x = F.relu(x)
        return self.classifier(x)


def train_example(data: Data, epochs: int = 100, lr: float = 0.01):
    """
    `data` should be a torch_geometric.data.Data object with:
      - data.x          : [num_nodes, num_features]  node feature matrix
                           (use the same engineered graph features: degree,
                           betweenness, community_size, pass_through_ratio, etc.)
      - data.edge_index  : [2, num_edges] transaction edges (sender -> receiver)
      - data.y           : [num_nodes] account-level fraud/mule label
      - data.train_mask / data.test_mask : boolean masks for the split

    Class imbalance handling: pass class weights into the loss, same
    principle as scale_pos_weight in XGBoost.
    """
    model = GraphSAGEFraudDetector(in_channels=data.x.shape[1])
    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=5e-4)

    n_pos = int(data.y[data.train_mask].sum())
    n_neg = int(data.train_mask.sum()) - n_pos
    class_weights = torch.tensor([1.0, max(n_neg / max(n_pos, 1), 1.0)])

    for epoch in range(epochs):
        model.train()
        optimizer.zero_grad()
        out = model(data.x, data.edge_index)
        loss = F.cross_entropy(out[data.train_mask], data.y[data.train_mask], weight=class_weights)
        loss.backward()
        optimizer.step()

        if epoch % 20 == 0:
            model.eval()
            with torch.no_grad():
                pred = model(data.x, data.edge_index).argmax(dim=1)
                acc = (pred[data.test_mask] == data.y[data.test_mask]).float().mean()
            print(f"epoch {epoch:3d} | loss {loss.item():.4f} | test acc {acc.item():.4f}")

    return model


# To wire this to FraudFlow's data:
#   1. Build node feature matrix from data/graph_features.csv (one row per account)
#   2. Build edge_index from data/transactions.csv (sender_id -> receiver_id,
#      mapped to integer node indices)
#   3. Label accounts as 1 if they appear in ANY ring_id, else 0
#   4. Split accounts into train/test masks, call train_example(data)
