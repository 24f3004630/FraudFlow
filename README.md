# FraudFlow — Real-Time UPI Mule Account Detection

A real-time fraud detection system that flags UPI mule accounts (accounts used to
launder/pass through fraudulent money) by combining transaction-level anomaly
detection with **graph-based network analysis**, served via a FastAPI endpoint
with SHAP-based explainability.

**Stack:** XGBoost · SHAP · NetworkX (+ Louvain community detection) ·
GraphSAGE-style embeddings · FastAPI · pandas/scikit-learn

---

## Why this project exists

 The core insight FraudFlow is built around: **individual
fraudulent transactions often look completely normal in isolation** — it's an
account's *position in the transaction network* (rapid pass-through, hub-like
fan-in/fan-out, membership in a small isolated cluster of accounts) that
reveals a mule ring. So this project layers graph-derived features on top of a
standard tabular model, and evaluates everything with fraud-appropriate
metrics.

---

## Architecture

```
                 ┌─────────────────────┐
                 │ generate_data.py     │  synthetic accounts + transactions
                 │ (data/*.csv)         │  + embedded mule rings
                 └──────────┬───────────┘
                            │
        ┌───────────────────┼───────────────────┐
        ▼                   ▼                   ▼
┌───────────────┐  ┌──────────────────┐  ┌────────────────────────┐
│ feature_       │  │ graph_features.py │  │ graphsage_embeddings.py│
│ engineering.py │  │ (NetworkX +       │  │ (neighbourhood mean-   │
│ (row-level:     │  │  Louvain)         │  │  aggregation embed)    │
│  velocity,      │  │ degree/betweenness│  │                        │
│  z-score, etc.) │  │ community, pass-  │  │                        │
│                 │  │ through ratio     │  │                        │
└───────┬─────────┘  └─────────┬────────┘  └────────────┬────────────┘
        │                       │                          │
        └───────────────────────┼──────────────────────────┘
                                 ▼
                     ┌───────────────────────┐
                     │   train_model.py        │  XGBoost + scale_pos_weight
                     │   (models/*.joblib)      │  PR-AUC / precision / recall
                     └───────────┬─────────────┘
                                 ▼
                     ┌───────────────────────┐
                     │     explain.py           │  SHAP global + local
                     └───────────┬─────────────┘
                                 ▼
                     ┌───────────────────────┐
                     │       api.py              │  FastAPI /score endpoint
                     └───────────┬─────────────┘
                                 ▼
                     ┌───────────────────────┐
                     │  frontend/index.html      │  demo dashboard
                     └───────────────────────┘
```

## Running it

```bash
pip install -r requirements.txt
bash run_pipeline.sh          # runs steps 1-5 end to end, prints metrics

uvicorn src.api:app --reload --port 8000   # start the API
# then open frontend/index.html in a browser (calls localhost:8000/score)
```

Results from the last training run are checked into `models/metrics.json` —
you don't have to retrain to see them, but the pipeline is fully reproducible
(seeded with `RNG_SEED = 42`).

---

## Results (last run)

| Metric | Value |
|---|---|
| PR-AUC | 0.913 |
| Precision @ chosen threshold | 0.79 |
| Recall @ chosen threshold | 0.91 |
| F1 | 0.85 |
| Fraud prevalence | 0.29% |

**Why these numbers:** at <0.3% fraud prevalence,
91% recall means the model catches the overwhelming majority of mule-ring
transactions while only flagging real fraud ~79% of the time it fires an
alert (the rest are false positives an analyst would review). The threshold
was chosen by maximizing F1 on the precision-recall curve — in a real bank
deployment you'd instead set this threshold based on the actual $-cost of a
missed fraud vs. the cost of an unnecessary hold on a legitimate transaction.

---

## Concepts applied

### 1. Why XGBoost
Gradient boosting builds trees **sequentially**, where each new tree is
trained to predict the *residual error* of the ensemble so far. This lets it
capture non-linear feature interactions (e.g. "high amount AND new receiver
AND odd hour" is much riskier than any one of those alone) without manual
feature-crossing. Fast inference matters here because fraud scoring is a
real-time / low-latency use case.

### 2. Class imbalance 
Fraud is ~0.3% of transactions here (realistic — real-world UPI fraud rates
are similarly low). A model predicting "not fraud" always gets >99.7%
accuracy while catching zero fraud — which is why **accuracy is never
reported in this project.** Instead:
- `scale_pos_weight` in XGBoost re-weights the loss function so missing a
  fraud case is penalized proportionally to the imbalance ratio (here, ~337x)
- Metrics used: **precision, recall, F1, and PR-AUC** (not ROC-AUC — with
  such a large majority class, ROC-AUC looks great even for a mediocre model,
  because the false-positive *rate* stays tiny in absolute terms even when
  precision is poor)
- Alternative to `scale_pos_weight`: SMOTE (synthetic oversampling of the
  minority class) — valid, but riskier for graph-derived features since
  synthetic rows can produce nonsensical graph-feature combinations.

### 3. Why NetworkX / graph features?
A single hop in a money-laundering chain (`A → B`) is often a completely
unremarkable-looking transaction. What's abnormal is B's **role in the
network**:
- `degree_centrality` / `in_degree` / `out_degree` — mule accounts often show
  a burst of fan-in followed by rapid fan-out
- `betweenness_centrality` — is this account a "bridge" that lots of money
  flows *through* rather than *to*?
- **Louvain community detection** — greedily optimizes *modularity* (a score
  of how much more densely connected a group of nodes is compared to random
  chance) to find clusters; mule rings show up as small, dense, otherwise-
  isolated communities
- `pass_through_ratio` (money out ÷ money in) and `avg_forward_minutes` —
  mule accounts don't *keep* money; they forward it almost immediately

### 4. GraphSAGE 
lightweight numpy version (see `src/graphsage_embeddings.py` header comment
for the honest explanation of what's simulated vs. real)
GraphSAGE ("SAmple and aggreGatE") learns node embeddings by repeatedly:
1. **Sampling** a node's neighbours
2. **Aggregating** their features (mean / pool / LSTM aggregator)
3. **Concatenating** with the node's own features and passing through a
   learned linear layer + nonlinearity
Stacking K layers means a node's final embedding encodes its K-hop
neighbourhood. The key property: it's **inductive** — the learned aggregator
generalizes to nodes never seen during training, unlike transductive methods
(plain node2vec, spectral embeddings) that can only represent nodes present
at training time. This matters for fraud specifically because **new mule
accounts appear constantly** and you need to score them without retraining.
`src/graphsage_torch_reference.py` has the real PyTorch Geometric version to
run locally with GPU if you want the fully-trained embeddings for further
work.

### 5. SHAP
SHAP assigns each feature a value equal to its **average marginal
contribution** to a prediction, computed over all possible orderings in which
features could be considered (Shapley values, from cooperative game theory).
`TreeExplainer` computes this efficiently for tree ensembles instead of the
naive exponential-time calculation. Two distinct outputs the project uses:
- **Global** (`shap_global_importance.png/csv`): mean |SHAP value| per
  feature across all transactions — which features matter overall
- **Local** (`example_local_explanation.json`, and the `/score` API
  response): SHAP values for ONE transaction — *why this specific
  transaction was flagged*. This is the one that matters in production:
  regulators and fraud analysts need a person-specific reason, not a global
  statistic.

### 6. Precision/recall tradeoff — the "so what would be the actually ship"
question
Be ready to answer: *"you're building this for a bank — do you optimize for
precision or recall?"* There's no universally correct answer — it depends on
the relative cost of a false positive (blocking a legitimate transaction,
customer friction) vs. a false negative (fraud goes through). The right
answer demonstrates you'd pick an operating point on the precision-recall
curve based on business cost inputs, not just default to a 0.5 threshold.

---

## Project structure

```
fraudflow/
├── data/
│   ├── generate_data.py          # synthetic UPI txns + mule rings
│   ├── accounts.csv               # generated
│   ├── transactions.csv           # generated
│   ├── graph_features.csv         # generated
│   ├── txn_features.csv           # generated
│   └── graphsage_embeddings.csv   # generated
├── src/
│   ├── graph_features.py          # NetworkX + Louvain
│   ├── feature_engineering.py     # row-level features
│   ├── graphsage_embeddings.py    # lightweight GraphSAGE-style embedding
│   ├── graphsage_torch_reference.py  # real PyG GraphSAGE (reference, needs GPU)
│   ├── train_model.py             # XGBoost training + evaluation
│   ├── explain.py                 # SHAP global + local explanations
│   └── api.py                     # FastAPI serving layer
├── models/                        # trained model + metrics (generated)
├── frontend/
│   └── index.html                 # demo dashboard
├── requirements.txt
├── run_pipeline.sh
└── README.md
```

## Honest limitations 

- Data is **synthetic**; real UPI transaction data has messier, noisier
  patterns and this project's fraud rings are cleaner than reality
- The GraphSAGE embeddings in the default pipeline use **untrained random
  projections** (numpy), not a backprop-trained model — the real trained
  version is documented in `graphsage_torch_reference.py` but not applied while running of project
  due to no GPU access in the dev environment
- Betweenness centrality is computed on a **sample of pivot nodes** (`k=500`)
  for tractability on larger graphs — an approximation, not exact
- The API's feature-building assumes accounts already exist in the
  precomputed graph; a production system would need a fallback risk profile
  for genuinely new accounts and a way to refresh graph features on a
  schedule (not recompute the whole graph per request)
