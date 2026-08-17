"""
graph_features.py
------------------
Builds a directed transaction graph (accounts = nodes, transactions = edges)
and computes per-ACCOUNT graph features that a plain row-level model can
never see, because they depend on the surrounding NETWORK, not a single
transaction:

  - degree_centrality       : how many distinct counterparties an account has
  - in/out degree            : fan-in / fan-out (mule accounts often show a
                                burst of fan-in followed by fast fan-out)
  - betweenness_centrality   : is this account a "bridge" money passes through?
  - community_id (Louvain)   : which cluster of tightly-connected accounts
                                this belongs to -- mule rings show up as small,
                                dense, otherwise-isolated communities
  - community_size           : size of that community
  - pass_through_ratio       : (money out) / (money in) -- mule accounts sit
                                close to 1.0 (money doesn't stay), normal
                                accounts vary a lot more
  - avg_time_to_forward      : median minutes between receiving and next
                                sending -- mules forward money almost
                                immediately

Why NetworkX for this and not just XGBoost on transaction features alone:
individual hops in a mule ring can look like perfectly ordinary transfers.
It's only when you look at the ACCOUNT'S position in the transaction graph
(hub-like behaviour, near-instant forwarding, isolated dense community) that
the pattern becomes visible. This is the single biggest reason a
graph-augmented model beats a plain tabular model on this problem.
"""

import pandas as pd
import networkx as nx
import community as community_louvain  # python-louvain


def build_graph(txns: pd.DataFrame) -> nx.DiGraph:
    G = nx.DiGraph()
    for _, row in txns.iterrows():
        if G.has_edge(row.sender_id, row.receiver_id):
            G[row.sender_id][row.receiver_id]["weight"] += row.amount
            G[row.sender_id][row.receiver_id]["count"] += 1
        else:
            G.add_edge(row.sender_id, row.receiver_id, weight=row.amount, count=1)
    return G


def compute_pass_through_ratio(txns: pd.DataFrame) -> pd.Series:
    money_in = txns.groupby("receiver_id")["amount"].sum()
    money_out = txns.groupby("sender_id")["amount"].sum()
    all_accounts = set(money_in.index) | set(money_out.index)
    ratio = {}
    for acc in all_accounts:
        inflow = money_in.get(acc, 0)
        outflow = money_out.get(acc, 0)
        ratio[acc] = outflow / inflow if inflow > 0 else 0.0
    return pd.Series(ratio, name="pass_through_ratio")


def compute_forward_speed(txns: pd.DataFrame) -> pd.Series:
    """Median minutes between an account RECEIVING money and next SENDING it."""
    received = txns[["receiver_id", "timestamp"]].rename(columns={"receiver_id": "account_id"})
    sent = txns[["sender_id", "timestamp"]].rename(columns={"sender_id": "account_id"})

    speeds = {}
    for acc, recv_times in received.groupby("account_id")["timestamp"]:
        send_times = sent[sent.account_id == acc]["timestamp"].sort_values()
        if send_times.empty:
            continue
        deltas = []
        for rt in recv_times:
            later_sends = send_times[send_times > rt]
            if len(later_sends) > 0:
                deltas.append((later_sends.iloc[0] - rt).total_seconds() / 60)
        if deltas:
            speeds[acc] = sum(deltas) / len(deltas)
    return pd.Series(speeds, name="avg_forward_minutes")


def compute_graph_features(txns: pd.DataFrame) -> pd.DataFrame:
    G = build_graph(txns)
    undirected = G.to_undirected()

    degree_cent = nx.degree_centrality(G)
    in_degree = dict(G.in_degree())
    out_degree = dict(G.out_degree())

    # betweenness on large graphs is expensive -> approximate with a sample of pivots
    k = min(500, G.number_of_nodes())
    betweenness = nx.betweenness_centrality(G, k=k, seed=42)

    partition = community_louvain.best_partition(undirected)
    community_sizes = pd.Series(partition).value_counts().to_dict()

    pass_through = compute_pass_through_ratio(txns)
    forward_speed = compute_forward_speed(txns)

    accounts = list(G.nodes())
    feats = pd.DataFrame({
        "account_id": accounts,
        "degree_centrality": [degree_cent.get(a, 0) for a in accounts],
        "in_degree": [in_degree.get(a, 0) for a in accounts],
        "out_degree": [out_degree.get(a, 0) for a in accounts],
        "betweenness_centrality": [betweenness.get(a, 0) for a in accounts],
        "community_id": [partition.get(a, -1) for a in accounts],
    })
    feats["community_size"] = feats["community_id"].map(community_sizes)
    feats = feats.merge(
        pass_through.rename("pass_through_ratio"), left_on="account_id", right_index=True, how="left"
    )
    feats = feats.merge(
        forward_speed.rename("avg_forward_minutes"), left_on="account_id", right_index=True, how="left"
    )
    feats["pass_through_ratio"] = feats["pass_through_ratio"].fillna(0)
    feats["avg_forward_minutes"] = feats["avg_forward_minutes"].fillna(999999)  # "never forwards fast"

    return feats


if __name__ == "__main__":
    txns = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    feats = compute_graph_features(txns)
    feats.to_csv("data/graph_features.csv", index=False)
    print(feats.describe())
    print("Saved -> data/graph_features.csv")
