# Mini Production ML System - Real-Time Card Fraud Detection

**BITS Pilani WILP - ML Model Engineering - Graded Assignment 1 (Option B: Financial Transaction Fraud Detection)**
Author: Ashish C. (Student ID 2025em1200203)

An end-to-end, reproducible ML system: leak-free temporal split -> train-only preprocessing -> class-weighted gradient boosting vs. logistic baseline -> serialized artifacts -> FastAPI online service + batch CLI -> latency/throughput profiling -> robustness checks -> drift monitoring (PSI/KS) -> fallback chain.

## Results (temporal hold-out test set: 56,746 transactions, 74 frauds)

| Model | PR-AUC | Precision | Recall | F1 (fraud) | F1-macro | Recall@P80 | Cost (FN=100, FP=5) |
|---|---|---|---|---|---|---|---|
| Baseline: class-weighted LogReg | 0.7189 | 0.935 | 0.581 | 0.717 | 0.858 | 0.649 | 3,115 |
| **Primary: class-weighted GBM** | **0.8044** | 0.821 | **0.743** | **0.780** | **0.890** | **0.784** | **1,960** |

Serving (local Windows machine, 1 uvicorn worker): `/predict` p50 6.6 ms / p95 8.0 ms / p99 10.3 ms sequential; ~91 req/s with 8 concurrent clients (p95 104 ms). Batch scoring up to ~301k records/s in-process (~142k rec/s end-to-end CLI incl. CSV I/O).

## Repository layout

```
mini-production-ml-system/
  README.md
  requirements.txt            # pinned dependencies (Python 3.10-3.12)
  data/                       # put creditcard.csv here (not committed)
  artifacts/                  # model.joblib, baseline.joblib, config.json, reference.npz (created by train.py)
  reports/                    # metrics.json, plots, benchmark/drift/robustness outputs
  src/
    data_pipeline.py          # ingestion, de-dup, temporal split, features, preprocessing pipeline
    train.py                  # fit baseline + GBM (grid on val), threshold tuning, export artifacts
    evaluate.py               # test metrics, PR curve, confusion matrix
    drift.py                  # PSI + KS drift report
    serving/
      app.py                  # FastAPI service (/health, /predict, /metrics)
      schemas.py              # Pydantic input/output schemas
      predictor.py            # scoring core with fallback chain (primary -> baseline -> prior)
      predict_batch.py        # batch CLI
      benchmark.py            # latency / throughput profiling
  scripts/                    # robustness_check.py, make_drift_windows.py, make_synthetic.py
  tests/test_inference.py     # 5 unit tests
```

## 1. Setup

```bash
python -m venv .venv
source .venv/bin/activate            # Windows (cmd):  .venv\Scripts\activate
pip install -r requirements.txt
```

## 2. Data

Download **Credit Card Fraud Detection** (ULB / Worldline, `creditcard.csv`) from
https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud and place it at `data/creditcard.csv`.
Columns: `Time, V1..V28, Amount, Class` (284,807 rows; 283,726 after removing exact duplicates; ~0.17% fraud).

(Smoke test without the real data: `python -m scripts.make_synthetic --out data/synthetic.csv` and pass `--data data/synthetic.csv` to the commands below. Synthetic numbers are for testing only.)

## 3. Train, evaluate, test

```bash
python -m src.train    --data data/creditcard.csv    # fits on train, tunes on validation, writes artifacts/
python -m src.evaluate --data data/creditcard.csv    # test metrics + reports/pr_curve_confusion.png + reports/metrics.json
pytest -q                                            # 5 tests: split overlap, no refit on transform, missing/extreme inputs, fallback chain, schema rejection
```

Split: rows sorted by `Time`, first 60% train / next 20% validation / last 20% test (no shuffling).
Preprocessing (winsorise -> median impute -> robust scale) is fitted on train only. The decision threshold is tuned on validation (max recall s.t. precision >= 0.80). The test set is used once, in `evaluate.py`.

## 4. Online path - FastAPI

Start the server (keep this terminal open):

```bash
uvicorn src.serving.app:app --port 8000
```

In a second terminal:

**Linux / macOS / Git-Bash**
```bash
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"txn_id":"t1","Amount":120.5,"V1":-1.2,"V2":0.3}'
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" \
     -d '{"txn_id":"t2","Amount":-5}'                       # -> HTTP 422 (validation error)
curl http://127.0.0.1:8000/metrics
```

**Windows cmd** (single quotes do not work; escape double quotes, keep each command on ONE line)
```bat
curl http://127.0.0.1:8000/health
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"txn_id\":\"t1\",\"Amount\":120.5,\"V1\":-1.2,\"V2\":0.3}"
curl -X POST http://127.0.0.1:8000/predict -H "Content-Type: application/json" -d "{\"txn_id\":\"t2\",\"Amount\":-5}"
curl http://127.0.0.1:8000/metrics
```

Request schema: `txn_id` (string, required), `Amount` (0 <= x <= 1e7, required), `V1..V28` (optional numbers; missing values are median-imputed and counted in `n_missing_features`). Unknown fields, NaN/inf and wrong types are rejected with HTTP 422.
Response: `txn_id, fraud_score, is_fraud, threshold, model_used (primary|baseline|prior), n_missing_features, latency_ms`.

Interactive docs: http://127.0.0.1:8000/docs

## 5. Batch path

`predict_batch` needs an input CSV with the transaction columns. Create one from the temporal test window, then score it:

```bash
python -m scripts.make_drift_windows --data data/creditcard.csv      # writes data/recent_window.csv and data/drift_simulated.csv
python -m src.serving.predict_batch --input data/recent_window.csv --output reports/scored.csv
```

Output columns: `txn_id, fraud_score, is_fraud, threshold, model_used, n_missing_features` (record IDs preserved; if the input has no `txn_id` column the row index is used). The script logs per-chunk status and total throughput, and exits non-zero if artifacts cannot be loaded.

## 6. Profiling, robustness and drift

```bash
# API latency (server from section 4 must be running)
python -m src.serving.benchmark api   --data data/creditcard.csv -n 2000      # -> reports/benchmark_api.json
# Batch throughput
python -m src.serving.benchmark batch --data data/creditcard.csv              # -> reports/benchmark_batch.json
# Robustness: all test-set frauds + 1,000 legit rows under corrupted inputs
python -m scripts.robustness_check --data data/creditcard.csv                 # -> reports/robustness.csv
# Drift: training reference vs. later window, and vs. an injected incident
python -m src.drift --current data/recent_window.csv   --out reports/drift_real.csv
python -m src.drift --current data/drift_simulated.csv --out reports/drift_sim.csv
```

Drift status per feature: PSI < 0.10 ok, 0.10-0.25 WARN, > 0.25 ALERT (KS statistic reported alongside).

## 7. Design decisions

* **Leakage control:** temporal split; all learned preprocessing inside one sklearn `Pipeline` fitted on train only; threshold tuned on validation; test evaluated once.
* **Imbalance:** class-weighted loss (balanced vs. sqrt weights compared on validation PR-AUC) plus probability-threshold tuning - no oversampling.
* **Metrics:** PR-AUC (primary), precision / recall / F1 / F1-macro at the tuned threshold, recall@precision 0.80/0.90, and an expected cost (FN = 100, FP = 5, assumed). Accuracy is not used.
* **Reliability:** fallback chain primary GBM -> baseline LogReg -> constant prior; the response reports which level answered, and `/metrics` counts fallbacks. Treat `model_used = prior` as "unscored".
* **Known limitation:** requests with many missing V-features are still scored (median imputation) and detection quality drops sharply (see report, Table 7). A production deployment should reject or manually review such requests.

## 8. Reproducibility

* Dependencies pinned in `requirements.txt`; the library version used for training is stored in `artifacts/config.json` and checked at serving start-up (warning on mismatch).
* Fixed seed (42) and a deterministic temporal split: re-running `train.py` on the same data reproduces the same split and hyper-parameter selection.
* If `artifacts/` was produced with a different scikit-learn version, simply re-run `python -m src.train`.

## Troubleshooting

* `FileNotFoundError: data/...csv` - download/create the CSV first (sections 2 and 5).
* `ModuleNotFoundError: No module named 'src'` - run commands from the repository root with `python -m ...`.
* Windows cmd `curl` JSON errors - use the double-quoted, escaped form in section 4 and keep it on one line.
