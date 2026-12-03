"""Metrics, confusion matrix and PR curves for baseline vs. primary model."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import (average_precision_score, confusion_matrix, f1_score,
                             precision_recall_curve, roc_auc_score)

from src.data_pipeline import TARGET, load_data, make_features, temporal_split

COST_FN, COST_FP = 100.0, 5.0  # assumed business costs: missed fraud vs. needless manual review


def recall_at_precision(y, s, target):
    p, r, _ = precision_recall_curve(y, s)
    ok = p >= target
    return float(r[ok].max()) if ok.any() else 0.0


def compute_metrics(y, s, thr) -> dict:
    pred = (s >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {
        "pr_auc": float(average_precision_score(y, s)),
        "roc_auc": float(roc_auc_score(y, s)),
        "threshold": float(thr),
        "precision": float(prec), "recall": float(rec),
        "f1_fraud": float(f1_score(y, pred, zero_division=0)),
        "f1_macro": float(f1_score(y, pred, average="macro", zero_division=0)),
        "recall_at_p80": recall_at_precision(y, s, 0.80),
        "recall_at_p90": recall_at_precision(y, s, 0.90),
        "tn": int(tn), "fp": int(fp), "fn": int(fn), "tp": int(tp),
        "expected_cost": float(fn * COST_FN + fp * COST_FP),
        "n": int(len(y)), "n_fraud": int(y.sum()),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--artifacts", default="artifacts")
    ap.add_argument("--reports", default="reports")
    a = ap.parse_args()
    art, rep = Path(a.artifacts), Path(a.reports)
    rep.mkdir(exist_ok=True)
    cfg = json.loads((art / "config.json").read_text())
    models = {"baseline_logreg": (joblib.load(art / "baseline.joblib"), cfg["baseline_threshold"]),
              "primary_hgb": (joblib.load(art / "model.joblib"), cfg["threshold"])}
    _, val, test = temporal_split(load_data(a.data), cfg["train_frac"], cfg["val_frac"])
    results = {}
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for name, (m, thr) in models.items():
        results[name] = {}
        for split, d in (("val", val), ("test", test)):
            y = d[TARGET].values
            s = m.predict_proba(make_features(d))[:, 1]
            results[name][split] = compute_metrics(y, s, thr)
            if split == "test":
                p, r, _ = precision_recall_curve(y, s)
                ax[0].plot(r, p, label=f"{name} (PR-AUC={results[name][split]['pr_auc']:.3f})")
                if name == "primary_hgb":
                    cm = confusion_matrix(y, (s >= thr).astype(int), labels=[0, 1])
                    ax[1].imshow(cm, cmap="Blues")
                    for (i, j), v in np.ndenumerate(cm):
                        ax[1].text(j, i, str(v), ha="center", va="center")
                    ax[1].set_xticks([0, 1]); ax[1].set_yticks([0, 1])
                    ax[1].set_xlabel("Predicted"); ax[1].set_ylabel("Actual")
                    ax[1].set_title("Primary model - test confusion matrix")
    ax[0].set_xlabel("Recall"); ax[0].set_ylabel("Precision")
    ax[0].set_title("Precision-Recall (test, temporal hold-out)"); ax[0].legend()
    plt.tight_layout(); plt.savefig(rep / "pr_curve_confusion.png", dpi=150)
    (rep / "metrics.json").write_text(json.dumps(results, indent=2))
    for name, r in results.items():
        t = r["test"]
        print(f"{name:16s} TEST PR-AUC={t['pr_auc']:.4f} P={t['precision']:.3f} R={t['recall']:.3f} "
              f"F1={t['f1_fraud']:.3f} F1-macro={t['f1_macro']:.3f} R@P80={t['recall_at_p80']:.3f} "
              f"cost={t['expected_cost']:.0f}")


if __name__ == "__main__":
    main()
