"""
api.py
-------
FastAPI serving layer for FraudFlow.

Design decisions worth explaining in an interview:
  - Model + account graph-features are loaded ONCE at startup (not per
    request) -- graph feature computation (betweenness, Louvain) is
    expensive, so in a real system you'd recompute these on a schedule
    (e.g. hourly batch job) and just look them up per request, not
    recompute the whole graph on every API call.
  - /score returns BOTH a probability and a SHAP-based explanation, because
    "we flagged you" without a reason is not actionable for a fraud analyst
    (and not compliant in regulated fintech contexts).
  - Pydantic models give you request validation for free -- malformed
    requests get a clean 422 instead of crashing the model call.

Run:
    uvicorn src.api:app --reload --port 8000
Docs (auto-generated):
    http://localhost:8000/docs
"""

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field
import pandas as pd
import numpy as np
import joblib
import json
import shap
from datetime import datetime

app = FastAPI(
    title="FraudFlow API",
    description="Real-time UPI mule-account / fraud-ring detection scoring API",
    version="1.0.0",
)

MODEL = None
FEATURE_COLS = None
GRAPH_LOOKUP = None
EXPLAINER = None


class TransactionRequest(BaseModel):
    sender_id: str = Field(..., example="ACC00435")
    receiver_id: str = Field(..., example="ACC01110")
    amount: float = Field(..., gt=0, example=25000.0)
    timestamp: str = Field(default_factory=lambda: datetime.utcnow().isoformat())


class ScoreResponse(BaseModel):
    txn_summary: dict
    fraud_probability: float
    flagged: bool
    threshold_used: float
    top_contributing_features: list


@app.on_event("startup")
def load_artifacts():
    global MODEL, FEATURE_COLS, GRAPH_LOOKUP, EXPLAINER
    MODEL = joblib.load("models/fraudflow_xgb.joblib")
    with open("models/feature_columns.json") as f:
        FEATURE_COLS = json.load(f)

    graph_feats = pd.read_csv("data/graph_features.csv")
    sage_emb = pd.read_csv("data/graphsage_embeddings.csv")
    accounts = pd.read_csv("data/accounts.csv")

    merged = graph_feats.merge(sage_emb, on="account_id", how="left")
    merged = merged.merge(accounts[["account_id", "account_age_days"]], on="account_id", how="left")
    GRAPH_LOOKUP = merged.set_index("account_id")

    with open("models/metrics.json") as f:
        metrics = json.load(f)
    app.state.threshold = metrics["chosen_threshold"]

    EXPLAINER = shap.TreeExplainer(MODEL)
    print("FraudFlow model, graph features, and SHAP explainer loaded.")


def _build_feature_row(txn: TransactionRequest) -> pd.DataFrame:
    ts = pd.to_datetime(txn.timestamp)
    sender_graph = GRAPH_LOOKUP.loc[txn.sender_id] if txn.sender_id in GRAPH_LOOKUP.index else None
    if sender_graph is None:
        raise HTTPException(
            status_code=404,
            detail=f"sender_id '{txn.sender_id}' not found in known account graph "
                    "(new/unseen accounts would need a fallback default-risk profile in production)",
        )

    row = {
        "amount": txn.amount,
        "hour": ts.hour,
        "is_night": 1 if (ts.hour < 6 or ts.hour >= 23) else 0,
        "day_of_week": ts.dayofweek,
        # NOTE: for a brand-new sender/receiver pair in a live system you'd pull
        # running mean/std + velocity from a feature store (Redis) keyed on
        # sender_id; here we approximate with the account's static graph profile
        # since this is a stateless demo endpoint.
        "amount_zscore": 0.0,
        "sender_txn_count_24h": 0.0,
        "is_new_receiver": 1,
        "sender_account_age": sender_graph.get("account_age_days", 0),
        "receiver_account_age": (
            GRAPH_LOOKUP.loc[txn.receiver_id].get("account_age_days", 0)
            if txn.receiver_id in GRAPH_LOOKUP.index else 0
        ),
        "degree_centrality": sender_graph.get("degree_centrality", 0),
        "in_degree": sender_graph.get("in_degree", 0),
        "out_degree": sender_graph.get("out_degree", 0),
        "betweenness_centrality": sender_graph.get("betweenness_centrality", 0),
        "community_size": sender_graph.get("community_size", 0),
        "pass_through_ratio": sender_graph.get("pass_through_ratio", 0),
        "avg_forward_minutes": sender_graph.get("avg_forward_minutes", 999999),
    }
    for i in range(8):
        row[f"sage_emb_{i}"] = sender_graph.get(f"sage_emb_{i}", 0.0)

    return pd.DataFrame([row])[FEATURE_COLS]


@app.get("/")
def root():
    return {
        "service": "FraudFlow API",
        "endpoints": ["/score (POST)", "/health (GET)", "/docs"],
    }


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": MODEL is not None}


@app.post("/score", response_model=ScoreResponse)
def score_transaction(txn: TransactionRequest):
    X = _build_feature_row(txn)
    prob = float(MODEL.predict_proba(X)[:, 1][0])
    threshold = app.state.threshold
    flagged = prob >= threshold

    shap_row = EXPLAINER(X)[0]
    contributions = pd.Series(shap_row.values, index=X.columns).sort_values(key=np.abs, ascending=False)
    top_features = [
        {
            "feature": feat,
            "value": float(X.iloc[0][feat]),
            "shap_contribution": float(val),
            "effect": "increased fraud probability" if val > 0 else "decreased fraud probability",
        }
        for feat, val in contributions.head(5).items()
    ]

    return ScoreResponse(
        txn_summary={
            "sender_id": txn.sender_id,
            "receiver_id": txn.receiver_id,
            "amount": txn.amount,
            "timestamp": txn.timestamp,
        },
        fraud_probability=round(prob, 4),
        flagged=flagged,
        threshold_used=round(threshold, 4),
        top_contributing_features=top_features,
    )
