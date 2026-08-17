"""
explain.py
-----------
SHAP (SHapley Additive exPlanations) for FraudFlow.

Concept, precisely ( not "it shows feature
importance"):
SHAP assigns each feature a value = that feature's average marginal
contribution to pushing the model's prediction away from the BASE RATE
(the average prediction over the training set), computed by considering
all possible orderings in which features could be "added" to the model
(rooted in cooperative game theory / Shapley values). For tree models we
use TreeExplainer, which computes exact Shapley values efficiently by
walking the tree structure instead of the exponential brute-force method.

Two different things SHAP gives you, and why FraudFlow needs BOTH:
  1. GLOBAL importance (mean |SHAP value| per feature across all rows) --
     answers "which features matter most overall" -- useful for model
     debugging / feature selection.
  2. LOCAL explanation (SHAP values for ONE specific transaction) --
     answers "why was THIS transaction flagged" -- this is the one that
     actually matters for a fraud analyst or a regulator, because a
     decision that affects one person needs a person-specific reason,
     not a global statistic.
"""

import pandas as pd
import numpy as np
import shap
import joblib
import json
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from train_model import build_training_table, FEATURE_COLS


def load_artifacts():
    model = joblib.load("models/fraudflow_xgb.joblib")
    with open("models/feature_columns.json") as f:
        feature_cols = json.load(f)
    return model, feature_cols


def compute_shap_values(model, X: pd.DataFrame):
    explainer = shap.TreeExplainer(model)
    shap_values = explainer(X)
    return explainer, shap_values


def global_importance_plot(shap_values, X: pd.DataFrame, out_path="models/shap_global_importance.png"):
    plt.figure()
    shap.summary_plot(shap_values, X, show=False, plot_type="bar")
    plt.tight_layout()
    plt.savefig(out_path, dpi=120)
    plt.close()
    print(f"Saved -> {out_path}")


def local_explanation(explainer, shap_values, X: pd.DataFrame, row_idx: int, top_k: int = 5):
    """
    Returns the top-k features that pushed THIS transaction's prediction
    toward (or away from) fraud, in plain terms -- this is what an API
    response / fraud-analyst dashboard should actually show.
    """
    row_shap = shap_values[row_idx]
    contributions = pd.Series(row_shap.values, index=X.columns).sort_values(key=abs, ascending=False)
    top = contributions.head(top_k)

    explanation = []
    for feat, val in top.items():
        direction = "increased" if val > 0 else "decreased"
        explanation.append({
            "feature": feat,
            "value": float(X.iloc[row_idx][feat]),
            "shap_contribution": float(val),
            "effect": f"{direction} fraud probability",
        })
    return {
        "base_value": float(row_shap.base_values),
        "predicted_logit_sum": float(row_shap.base_values + row_shap.values.sum()),
        "top_contributing_features": explanation,
    }


if __name__ == "__main__":
    model, feature_cols = load_artifacts()
    df = build_training_table()
    X = df[feature_cols]

    print("Computing SHAP values (TreeExplainer)...")
    explainer, shap_values = compute_shap_values(model, X)

    global_importance_plot(shap_values, X)

    # show a local explanation for the highest-risk predicted transaction, as a demo
    probs = model.predict_proba(X)[:, 1]
    top_risk_idx = int(np.argmax(probs))
    explanation = local_explanation(explainer, shap_values, X, top_risk_idx)

    print(f"\n=== Example local explanation (txn row {top_risk_idx}, "
          f"predicted fraud prob = {probs[top_risk_idx]:.4f}) ===")
    for item in explanation["top_contributing_features"]:
        print(f"  {item['feature']:<28} value={item['value']:>10.2f}  "
              f"shap={item['shap_contribution']:+.4f}  ({item['effect']})")

    with open("models/example_local_explanation.json", "w") as f:
        json.dump(explanation, f, indent=2)
    print("\nSaved -> models/example_local_explanation.json")

    # save the explainer's expected_value + a compact summary of global importances
    mean_abs_shap = pd.Series(
        np.abs(shap_values.values).mean(axis=0), index=X.columns
    ).sort_values(ascending=False)
    mean_abs_shap.to_csv("models/shap_global_importance.csv", header=["mean_abs_shap"])
    print("Saved -> models/shap_global_importance.csv")
