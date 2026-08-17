"""
train_model.py
----------------
Combines row-level transaction features + graph features + GraphSAGE-style
embeddings, trains an XGBoost classifier, and evaluates it PROPERLY for an
imbalanced fraud problem (not just accuracy).

Class imbalance handling used here: `scale_pos_weight` (ratio of negative to
positive examples). This tells XGBoost's loss function to penalize missing
a fraud case much more heavily than a false alarm, WITHOUT duplicating or
synthesizing rows (contrast with SMOTE, which oversamples the minority
class -- both are valid, scale_pos_weight is cheaper and works well with
tree models specifically).

Evaluation metrics used, and why accuracy is excluded on purpose:
with ~0.3% fraud rate, a model that predicts "not fraud" for everything
gets >99.5% accuracy while catching ZERO fraud. Instead we report:
  - Precision / Recall / F1 at a chosen threshold
  - PR-AUC (precision-recall AUC) -- the right ranking metric for
    heavily imbalanced problems (ROC-AUC is overly optimistic here because
    the negative class is so large)
  - Confusion matrix, so you can see false positive vs false negative
    counts explicitly -- in a real deployment you'd pick your operating
    threshold based on which one costs more (false decline vs. undetected fraud)
"""

import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    precision_recall_curve, auc, precision_score, recall_score,
    f1_score, confusion_matrix, classification_report,
)


FEATURE_COLS = [
    # row-level
    "amount", "hour", "is_night", "day_of_week", "amount_zscore",
    "sender_txn_count_24h", "is_new_receiver",
    "sender_account_age", "receiver_account_age",
    # graph (sender-side, since sender's network role is what matters for
    # "is this account behaving like a mule right now")
    "degree_centrality", "in_degree", "out_degree",
    "betweenness_centrality", "community_size",
    "pass_through_ratio", "avg_forward_minutes",
    # graphsage-style embedding dims
    *[f"sage_emb_{i}" for i in range(8)],
]


def build_training_table():
    txns = pd.read_csv("data/txn_features.csv", parse_dates=["timestamp"])
    graph_feats = pd.read_csv("data/graph_features.csv")
    sage_emb = pd.read_csv("data/graphsage_embeddings.csv")

    graph_and_sage = graph_feats.merge(sage_emb, on="account_id", how="left")

    df = txns.merge(
        graph_and_sage, left_on="sender_id", right_on="account_id", how="left"
    )
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    return df


def train():
    df = build_training_table()
    X = df[FEATURE_COLS]
    y = df["is_fraud"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    n_pos = y_train.sum()
    n_neg = len(y_train) - n_pos
    scale_pos_weight = n_neg / n_pos
    print(f"Train set: {len(y_train)} rows | fraud: {n_pos} ({100*n_pos/len(y_train):.3f}%)")
    print(f"scale_pos_weight = {scale_pos_weight:.1f}")

    model = xgb.XGBClassifier(
        n_estimators=300,
        max_depth=5,
        learning_rate=0.05,
        subsample=0.8,
        colsample_bytree=0.8,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False,
    )

    probs = model.predict_proba(X_test)[:, 1]

    precisions, recalls, thresholds = precision_recall_curve(y_test, probs)
    pr_auc = auc(recalls, precisions)

    # pick an operating threshold: highest F1 on the PR curve (a reasonable
    # default -- in production you'd tune this against real cost-of-error numbers)
    f1_scores = 2 * (precisions * recalls) / (precisions + recalls + 1e-9)
    best_idx = np.argmax(f1_scores[:-1])
    best_threshold = thresholds[best_idx]

    preds = (probs >= best_threshold).astype(int)

    metrics = {
        "pr_auc": float(pr_auc),
        "chosen_threshold": float(best_threshold),
        "precision": float(precision_score(y_test, preds)),
        "recall": float(recall_score(y_test, preds)),
        "f1": float(f1_score(y_test, preds)),
        "confusion_matrix": confusion_matrix(y_test, preds).tolist(),
    }

    print("\n=== Evaluation (imbalance-aware metrics, NOT accuracy) ===")
    print(f"PR-AUC:              {metrics['pr_auc']:.4f}")
    print(f"Chosen threshold:    {metrics['chosen_threshold']:.4f}")
    print(f"Precision:           {metrics['precision']:.4f}")
    print(f"Recall:              {metrics['recall']:.4f}")
    print(f"F1:                  {metrics['f1']:.4f}")
    print(f"Confusion matrix (rows=actual, cols=predicted):\n{np.array(metrics['confusion_matrix'])}")
    print("\n" + classification_report(y_test, preds, target_names=["legit", "fraud"]))

    joblib.dump(model, "models/fraudflow_xgb.joblib")
    with open("models/feature_columns.json", "w") as f:
        json.dump(FEATURE_COLS, f)
    with open("models/metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    X_test.assign(is_fraud=y_test.values, prob=probs).to_csv("models/test_predictions.csv", index=False)

    print("\nSaved -> models/fraudflow_xgb.joblib, models/feature_columns.json, models/metrics.json")
    return model, X_test, y_test, metrics


if __name__ == "__main__":
    train()
