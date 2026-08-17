"""
graphsage_embeddings.py
------------------------
GraphSAGE-INSPIRED account embeddings.

What GraphSAGE actually is (know this cold for interviews):
GraphSAGE ("SAmple and aggreGatE") learns a node embedding by repeatedly
AGGREGATING each node's NEIGHBOURS' features (mean/pool/LSTM aggregator),
concatenating with the node's own features, and passing through a learned
weight matrix + nonlinearity -- for K layers, so a node's final embedding
encodes info from its K-hop neighbourhood. Critically, it's INDUCTIVE: the
same aggregator function generalizes to nodes never seen during training
(e.g. brand-new accounts), unlike transductive methods (plain node2vec /
spectral methods) that only work for nodes present at training time. That
inductive property is exactly why it fits fraud detection: new mule
accounts appear constantly and you need embeddings for them WITHOUT
retraining from scratch.

Why this file doesn't use real PyTorch Geometric GraphSAGE:
this sandbox doesn't have GPU / torch_geometric installed, so training a full
GraphSAGE here isn't practical. Instead, this module implements a
2-layer MEAN-AGGREGATOR embedding by hand in numpy -- same core idea
(neighbourhood feature averaging, concatenation, linear projection) minus
the learned backprop step. This is what you should demo/explain live; the
`graphsage_torch_reference.py` file next to this one has the real
PyTorch Geometric version to run locally if you have GPU access and want
the fully trained version for your portfolio.

Output: a fixed-length embedding vector per account, added as extra
features (emb_0 ... emb_k) to the model alongside the hand-engineered
graph features (degree, betweenness, community, etc).
"""

import numpy as np
import pandas as pd
import networkx as nx


def _mean_aggregate(G: nx.DiGraph, node_features: dict, node: str) -> np.ndarray:
    neighbors = list(G.predecessors(node)) + list(G.successors(node))
    if not neighbors:
        return node_features[node]
    neighbor_feats = np.stack([node_features[n] for n in neighbors if n in node_features])
    return neighbor_feats.mean(axis=0)


def graphsage_style_embeddings(
    txns: pd.DataFrame,
    graph_feats: pd.DataFrame,
    n_layers: int = 2,
    out_dim: int = 8,
    seed: int = 42,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    G = nx.DiGraph()
    for _, row in txns.iterrows():
        G.add_edge(row.sender_id, row.receiver_id)

    feature_cols = [
        "degree_centrality", "in_degree", "out_degree",
        "betweenness_centrality", "community_size",
        "pass_through_ratio",
    ]
    gf = graph_feats.set_index("account_id")[feature_cols].fillna(0)
    # normalize so no single raw-scale feature (e.g. in_degree) dominates the mean
    gf_norm = (gf - gf.mean()) / (gf.std().replace(0, 1))

    node_features = {acc: row.values.astype(float) for acc, row in gf_norm.iterrows()}

    # K rounds of neighbourhood mean-aggregation + self-concat (the SAGE update rule,
    # simplified to a fixed random projection instead of a *trained* weight matrix)
    dim_in = len(feature_cols)
    W = rng.normal(scale=1 / np.sqrt(dim_in), size=(2 * dim_in, out_dim))

    current = dict(node_features)
    for layer in range(n_layers):
        next_repr = {}
        for node in G.nodes():
            self_vec = current.get(node, np.zeros(dim_in))
            neigh_vec = _mean_aggregate(G, current, node)
            concat = np.concatenate([self_vec, neigh_vec])
            if concat.shape[0] != W.shape[0]:
                # after layer 1, representation dim changes to out_dim; rebuild W once
                pass
            next_repr[node] = concat
        if layer == 0:
            projected = {n: np.tanh(v @ W) for n, v in next_repr.items()}
            current = projected
            dim_in = out_dim
            W = rng.normal(scale=1 / np.sqrt(dim_in), size=(2 * dim_in, out_dim))
        else:
            current = {n: np.tanh(v @ W) for n, v in next_repr.items()}

    emb_df = pd.DataFrame.from_dict(current, orient="index")
    emb_df.columns = [f"sage_emb_{i}" for i in range(out_dim)]
    emb_df.index.name = "account_id"
    return emb_df.reset_index()


if __name__ == "__main__":
    txns = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    graph_feats = pd.read_csv("data/graph_features.csv")
    emb = graphsage_style_embeddings(txns, graph_feats)
    emb.to_csv("data/graphsage_embeddings.csv", index=False)
    print(emb.head())
    print("Saved -> data/graphsage_embeddings.csv")
