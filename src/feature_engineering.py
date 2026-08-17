"""
feature_engineering.py
-----------------------
Row-level (per-transaction) features. These are the features a classic
tabular fraud model relies on -- they capture "does THIS transaction look
weird for THIS sender", independent of network structure.

  - amount_zscore        : how unusual is this amount vs. the sender's own history
  - hour, is_night        : fraud disproportionately happens at odd hours
  - sender_txn_count_24h  : velocity -- sudden burst of activity is a red flag
  - is_new_receiver       : first time sender has ever sent to this receiver
  - sender_account_age    : very new accounts are higher risk (mule accounts
                             are often freshly opened / recently taken over)
  - receiver_account_age  : same logic for the receiving side

Why these are still worth computing even though we ALSO use graph features:
row-level features catch "amount looks weird right now" fraud (card-not-present
style anomalies), while graph features catch "this account's ROLE in the
network looks like a mule" fraud. They complement each other -- ablation
tests later in train_model.py show accuracy drops if you remove either set.
"""

import pandas as pd
import numpy as np


def add_row_level_features(txns: pd.DataFrame, accounts: pd.DataFrame) -> pd.DataFrame:
    txns = txns.copy()
    txns["timestamp"] = pd.to_datetime(txns["timestamp"])
    txns = txns.sort_values("timestamp").reset_index(drop=True)

    txns["hour"] = txns["timestamp"].dt.hour
    txns["is_night"] = txns["hour"].apply(lambda h: 1 if (h < 6 or h >= 23) else 0)
    txns["day_of_week"] = txns["timestamp"].dt.dayofweek

    # sender's historical mean/std amount (expanding window, so no leakage
    # from future transactions into the past)
    txns["sender_running_mean"] = (
        txns.groupby("sender_id")["amount"].transform(lambda s: s.expanding().mean().shift(1))
    )
    txns["sender_running_std"] = (
        txns.groupby("sender_id")["amount"].transform(lambda s: s.expanding().std().shift(1))
    )
    txns["amount_zscore"] = (
        (txns["amount"] - txns["sender_running_mean"]) / txns["sender_running_std"].replace(0, np.nan)
    ).fillna(0)

    # velocity: transactions by this sender in the preceding 24h
    indexed = txns.set_index("timestamp")
    velocity = (
        indexed.groupby("sender_id")["amount"]
        .rolling("24h", closed="left")
        .count()
        .fillna(0)
    )
    velocity.index = velocity.index.get_level_values(-1)
    velocity = velocity[~velocity.index.duplicated(keep="first")] if velocity.index.has_duplicates else velocity
    # align by txn_id instead of timestamp to avoid duplicate-timestamp collisions
    indexed = indexed.reset_index()
    counts = []
    for sender, grp in indexed.groupby("sender_id"):
        grp = grp.sort_values("timestamp")
        roll = grp.set_index("timestamp")["amount"].rolling("24h", closed="left").count().fillna(0)
        counts.append(pd.Series(roll.values, index=grp["txn_id"].values))
    velocity_by_txn = pd.concat(counts)
    txns["sender_txn_count_24h"] = txns["txn_id"].map(velocity_by_txn)

    # is this the first time sender -> receiver has ever transacted?
    txns["pair_key"] = txns["sender_id"] + "->" + txns["receiver_id"]
    first_seen = txns.groupby("pair_key")["timestamp"].transform("min")
    txns["is_new_receiver"] = (txns["timestamp"] == first_seen).astype(int)
    txns = txns.drop(columns=["pair_key"])

    # account age at time of transaction (static approximation using generated age)
    age_lookup = dict(zip(accounts.account_id, accounts.account_age_days))
    txns["sender_account_age"] = txns["sender_id"].map(age_lookup)
    txns["receiver_account_age"] = txns["receiver_id"].map(age_lookup)

    txns[["sender_running_mean", "sender_running_std", "amount_zscore"]] = (
        txns[["sender_running_mean", "sender_running_std", "amount_zscore"]].fillna(0)
    )

    return txns


if __name__ == "__main__":
    txns = pd.read_csv("data/transactions.csv", parse_dates=["timestamp"])
    accounts = pd.read_csv("data/accounts.csv")
    feats = add_row_level_features(txns, accounts)
    feats.to_csv("data/txn_features.csv", index=False)
    print(feats.head())
    print(f"\nShape: {feats.shape}")
    print("Saved -> data/txn_features.csv")
