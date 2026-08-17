#!/usr/bin/env bash
# Runs the full FraudFlow pipeline end to end, in order.
set -e

echo "== 1/5  Generating synthetic UPI transaction data =="
python3 data/generate_data.py

echo "== 2/5  Computing NetworkX graph features (centrality, Louvain communities) =="
python3 src/graph_features.py

echo "== 3/5  Computing row-level transaction features (velocity, z-score, etc.) =="
python3 src/feature_engineering.py

echo "== 4/5  Computing GraphSAGE-style account embeddings =="
python3 src/graphsage_embeddings.py

echo "== 5/5  Training XGBoost model + evaluating =="
python3 src/train_model.py

echo "== Bonus: SHAP explainability =="
python3 src/explain.py

echo ""
echo "Pipeline complete. To serve the API:"
echo "  uvicorn src.api:app --reload --port 8000"
echo "Then open frontend/index.html in a browser."
