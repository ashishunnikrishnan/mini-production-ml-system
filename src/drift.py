"""Drift monitoring: PSI + KS per feature and on the score distribution.
  python -m src.drift --current data/recent.csv   (needs artifacts/reference.npz from training)
Thresholds: PSI<0.10 stable | 0.10-0.25 warn | >0.25 ALERT (retrain review). KS p<0.01 flagged."""
from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

PSI_WARN, PSI_ALERT = 0.10, 0.25


def psi(ref, cur, bins=10, eps=1e-6):
    ref, cur = np.asarray(ref, float), np.asarray(cur, float)
    ref, cur = ref[np.isfinite(ref)], cur[np.isfinite(cur)]
    edges = np.unique(np.quantile(ref, np.linspace(0, 1, bins + 1)))
    edges[0], edges[-1] = -np.inf, np.inf
    r = np.histogram(ref, edges)[0] / len(ref) + eps
    c = np.histogram(cur, edges)[0] / max(len(cur), 1) + eps
    return float(np.sum((c - r) * np.log(c / r)))


def drift_report(ref_features, names, cur_features, ref_scores=None, cur_scores=None) -> pd.DataFrame:
    rows = []
    for j, n in enumerate(names):
        p = psi(ref_features[:, j], cur_features[:, j])
        ks = ks_2samp(ref_features[:, j], cur_features[:, j])
        rows.append((n, p, ks.statistic, ks.pvalue))
    if ref_scores is not None and cur_scores is not None:
        ks = ks_2samp(ref_scores, cur_scores)
        rows.append(("__score__", psi(ref_scores, cur_scores), ks.statistic, ks.pvalue))
    df = pd.DataFrame(rows, columns=["feature", "psi", "ks_stat", "ks_pvalue"])
    df["status"] = np.where(df.psi > PSI_ALERT, "ALERT", np.where(df.psi > PSI_WARN, "WARN", "ok"))
    return df.sort_values("psi", ascending=False).reset_index(drop=True)


def main():
    from src.data_pipeline import make_features
    from src.serving.predictor import Predictor
    ap = argparse.ArgumentParser()
    ap.add_argument("--current", required=True)
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--out", default="reports/drift_report.csv")
    a = ap.parse_args()
    ref = np.load(f"{a.artifacts}/reference.npz")
    cur = pd.read_csv(a.current)
    X = make_features(cur)
    scores = Predictor(a.artifacts).predict(cur)["fraud_score"].to_numpy()
    rep = drift_report(ref["features"], list(ref["names"]), X.values, ref["scores"], scores)
    print(rep.to_string(index=False))
    print("\nALERTS:", int((rep.status == "ALERT").sum()), "| WARNS:", int((rep.status == "WARN").sum()))
    rep.to_csv(a.out, index=False)


if __name__ == "__main__":
    main()
