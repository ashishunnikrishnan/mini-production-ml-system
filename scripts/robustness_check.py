"""Edge-case matrix (Phase 4). Uses ALL frauds of the temporal TEST split + 1,000 legit rows,
so that the effect of corrupted inputs on fraud detection is actually visible.
   python -m scripts.robustness_check --data data/creditcard.csv"""
import argparse
import numpy as np
import pandas as pd

from src.data_pipeline import TARGET, V_COLS, load_data, temporal_split
from src.serving.predictor import Predictor

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="data/creditcard.csv")
ap.add_argument("--artifacts", default="artifacts")
a = ap.parse_args()
p = Predictor(a.artifacts)
_, _, test = temporal_split(load_data(a.data))
base = pd.concat([test[test[TARGET] == 1], test[test[TARGET] == 0].sample(1000, random_state=0)]).reset_index(drop=True)
y = base[TARGET].values

cases = {"clean (reference)": base}
d = base.copy(); d.loc[:, V_COLS[:10]] = np.nan; cases["10 of 29 features missing"] = d
d = base.copy(); d[V_COLS] = np.nan; cases["ALL 28 V-features missing"] = d
d = base.copy(); d["Amount"] = 1e7; d[V_COLS[0]] = 1e6; cases["extreme outliers (Amount=1e7, V1=1e6)"] = d
d = base.copy(); d["Amount"] = 0.0; cases["zero amount"] = d

ref = p.predict(base)
rows = []
for k, d in cases.items():
    r = p.predict(d)
    rows.append((k, ",".join(sorted(r.model_used.unique())), int((~np.isfinite(r.fraud_score)).sum()),
                 f"{r.is_fraud[y == 1].mean():.3f}", f"{r.is_fraud[y == 0].mean():.4f}",
                 f"{r.fraud_score[y == 1].mean():.3f}",
                 f"{np.mean(np.abs(r.fraud_score[y == 1] - ref.fraud_score[y == 1])):.3f}"))
cols = ["Case", "Model used", "NaN scores", "Fraud recall", "Legit flag rate", "Mean fraud score", "Mean |score change| (frauds)"]
print("| " + " | ".join(cols) + " |"); print("|" + "---|" * len(cols))
for r in rows:
    print("| " + " | ".join(map(str, r)) + " |")
pd.DataFrame(rows, columns=cols).to_csv("reports/robustness.csv", index=False)
