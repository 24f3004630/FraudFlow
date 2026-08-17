"""
generate_data.py
-----------------
Generates synthetic UPI transaction data with embedded "mule account rings"
(layering patterns: money enters an account and rapidly passes through a
chain of accounts before cashing out) mixed in with normal peer-to-peer
transaction behaviour.

Why synthetic + engineered rings (not just random fraud labels)?
Real fraud isn't random -- it has STRUCTURE (rapid pass-through, fan-in/
fan-out patterns, new accounts, odd hours). If we just randomly flip labels,
no model (or graph) could ever learn anything meaningful. Building rings on
purpose lets us test whether our graph features actually capture that
structure.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

RNG_SEED = 42
np.random.seed(RNG_SEED)
random.seed(RNG_SEED)

N_ACCOUNTS = 2000
N_NORMAL_TXNS = 45000
N_RINGS = 25
RING_SIZE_RANGE = (4, 8)
SIM_DAYS = 60
START_DATE = datetime(2026, 4, 1)


def make_accounts(n_accounts):
    """Create account pool with a persona (drives 'normal' spending behaviour)."""
    personas = np.random.choice(
        ["salaried", "student", "merchant", "senior_citizen", "gig_worker"],
        size=n_accounts,
        p=[0.35, 0.2, 0.15, 0.15, 0.15],
    )
    base_amount = {
        "salaried": 2500, "student": 500, "merchant": 4000,
        "senior_citizen": 1500, "gig_worker": 1200,
    }
    accounts = pd.DataFrame({
        "account_id": [f"ACC{i:05d}" for i in range(n_accounts)],
        "persona": personas,
        "avg_amount": [base_amount[p] * np.random.uniform(0.6, 1.8) for p in personas],
        "account_age_days": np.random.randint(5, 1800, size=n_accounts),
    })
    return accounts


def random_timestamp():
    day_offset = random.randint(0, SIM_DAYS - 1)
    # normal txns cluster around waking hours, skewed toward evening
    hour = int(np.clip(np.random.normal(15, 5), 0, 23))
    minute = random.randint(0, 59)
    return START_DATE + timedelta(days=day_offset, hours=hour, minutes=minute)


def generate_normal_transactions(accounts, n):
    rows = []
    acc_ids = accounts["account_id"].values
    avg_amt_lookup = dict(zip(accounts.account_id, accounts.avg_amount))

    for _ in range(n):
        sender, receiver = np.random.choice(acc_ids, size=2, replace=False)
        base = avg_amt_lookup[sender]
        amount = max(10, np.random.lognormal(mean=np.log(base), sigma=0.6))
        ts = random_timestamp()
        rows.append({
            "sender_id": sender,
            "receiver_id": receiver,
            "amount": round(amount, 2),
            "timestamp": ts,
            "is_fraud": 0,
            "ring_id": None,
        })
    return rows


def generate_mule_rings(accounts, n_rings):
    """
    Simulates a classic 'layering' pattern:
    victim/source -> A -> B -> C -> ... -> cash-out account
    Each hop happens within minutes, and each account passes on ~90-98% of
    what it received (skimming a small cut), which is the signature that
    distinguishes a mule ring from normal spending.
    """
    rows = []
    acc_ids = accounts["account_id"].values
    ring_id_counter = 0

    for _ in range(n_rings):
        ring_id_counter += 1
        ring_size = random.randint(*RING_SIZE_RANGE)
        ring_accounts = np.random.choice(acc_ids, size=ring_size, replace=False)
        injected_amount = np.random.uniform(15000, 150000)  # "dirty money" entering
        current_amount = injected_amount
        start_ts = random_timestamp()

        for hop in range(ring_size - 1):
            sender = ring_accounts[hop]
            receiver = ring_accounts[hop + 1]
            # skim a small cut at each hop, pass on the rest almost immediately
            skim = np.random.uniform(0.02, 0.10)
            transfer_amount = current_amount * (1 - skim)
            hop_ts = start_ts + timedelta(minutes=int(np.random.uniform(2, 25)) * (hop + 1))

            rows.append({
                "sender_id": sender,
                "receiver_id": receiver,
                "amount": round(transfer_amount, 2),
                "timestamp": hop_ts,
                "is_fraud": 1,
                "ring_id": f"RING{ring_id_counter:03d}",
            })
            current_amount = transfer_amount
    return rows


def main():
    accounts = make_accounts(N_ACCOUNTS)
    normal_txns = generate_normal_transactions(accounts, N_NORMAL_TXNS)
    ring_txns = generate_mule_rings(accounts, N_RINGS)

    txns = pd.DataFrame(normal_txns + ring_txns)
    txns = txns.sort_values("timestamp").reset_index(drop=True)
    txns["txn_id"] = [f"TXN{i:07d}" for i in range(len(txns))]
    txns = txns[["txn_id", "sender_id", "receiver_id", "amount", "timestamp", "is_fraud", "ring_id"]]

    accounts.to_csv("data/accounts.csv", index=False)
    txns.to_csv("data/transactions.csv", index=False)

    print(f"Accounts: {len(accounts)}")
    print(f"Transactions: {len(txns)}  |  Fraudulent: {txns.is_fraud.sum()} "
          f"({100*txns.is_fraud.mean():.2f}%)")
    print(f"Mule rings embedded: {N_RINGS}")
    print("Saved -> data/accounts.csv, data/transactions.csv")


if __name__ == "__main__":
    main()
