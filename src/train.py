"""Fit baseline + primary model on the TRAIN partition, tune on VALIDATION, serialize artifacts."""
from __future__ import annotations

import argparse
import json
import logging
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, precision_recall_curve
from sklearn.pipeline import Pipeline

from src.data_pipeline import (FEATURES, TARGET, TIME_COL, build_preprocessor, load_data,
                               make_features, temporal_split)

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("train")


def pick_threshold(y, s, target_precision):
    """Max recall subject to precision >= target (fallback: max F1)."""
    p, r, t = precision_recall_curve(y, s)
    p, r = p[:-1], r[:-1]
    ok = np.where(p >= target_precision)[0]
    if len(ok):
        return float(t[ok[np.argmax(r[ok])]]), f"max recall s.t. precision>={target_precision}"
    f1 = 2 * p * r / (p + r + 1e-12)
    return float(t[np.argmax(f1)]), "max F1 (target precision unreachable)"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/creditcard.csv")
    ap.add_argument("--out", default="artifacts")
    ap.add_argument("--target-precision", type=float, default=0.80)
    ap.add_argument("--train-frac", type=float, default=0.6)
    ap.add_argument("--val-frac", type=float, default=0.2)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    out = Path(a.out); out.mkdir(exist_ok=True)

    df = load_data(a.data)
    train, val, test = temporal_split(df, a.train_frac, a.val_frac)
    for n, d in (("train", train), ("val", val), ("test", test)):
        log.info("%s: rows=%d fraud=%d (%.3f%%) time=[%.0f, %.0f]", n, len(d), d[TARGET].sum(),
                 100 * d[TARGET].mean(), d[TIME_COL].min(), d[TIME_COL].max())
    Xtr, ytr = make_features(train), train[TARGET].values
    Xva, yva = make_features(val), val[TARGET].values
    neg, pos = (ytr == 0).sum(), (ytr == 1).sum()

    # ---- Baseline: class-weighted logistic regression (interpretable) ----
    baseline = Pipeline([("prep", build_preprocessor()),
                         ("clf", LogisticRegression(class_weight="balanced", max_iter=2000))])
    baseline.fit(Xtr, ytr)
    sb = baseline.predict_proba(Xva)[:, 1]
    thr_b, how_b = pick_threshold(yva, sb, a.target_precision)
    log.info("baseline val PR-AUC=%.4f thr=%.4f (%s)", average_precision_score(yva, sb), thr_b, how_b)

    # ---- Primary: gradient boosting with class-weighted loss; small grid scored on VAL PR-AUC ----
    weights = {"balanced": "balanced", "sqrt": {0: 1.0, 1: float(np.sqrt(neg / pos))}}
    best = None
    for wname, cw in weights.items():
        for leaves in (15, 31):
            for lr in (0.05, 0.1):
                t0 = time.time()
                m = Pipeline([("prep", build_preprocessor()),
                              ("clf", HistGradientBoostingClassifier(
                                  class_weight=cw, max_leaf_nodes=leaves, learning_rate=lr,
                                  max_iter=300, l2_regularization=1.0,
                                  early_stopping=False, random_state=a.seed))])
                m.fit(Xtr, ytr)
                ap_ = average_precision_score(yva, m.predict_proba(Xva)[:, 1])
                log.info("cw=%s leaves=%d lr=%.2f val PR-AUC=%.4f (%.1fs)", wname, leaves, lr, ap_, time.time() - t0)
                if best is None or ap_ > best[0]:
                    best = (ap_, m, dict(class_weight=wname, max_leaf_nodes=leaves, learning_rate=lr))
    _, model, hp = best
    sp = model.predict_proba(Xva)[:, 1]
    thr, how = pick_threshold(yva, sp, a.target_precision)
    log.info("PRIMARY best=%s val PR-AUC=%.4f thr=%.4f (%s)", hp, best[0], thr, how)

    # ---- Serialize ----
    joblib.dump(model, out / "model.joblib", compress=3)
    joblib.dump(baseline, out / "baseline.joblib", compress=3)
    rng = np.random.default_rng(a.seed)
    idx = rng.choice(len(Xtr), size=min(50000, len(Xtr)), replace=False)
    np.savez_compressed(out / "reference.npz", features=Xtr.values[idx], names=np.array(FEATURES),
                        scores=model.predict_proba(Xtr.iloc[idx])[:, 1])
    cfg = dict(threshold=thr, threshold_rule=how, baseline_threshold=thr_b, target_precision=a.target_precision,
               prior=float(ytr.mean()), features=FEATURES, hyperparameters=hp,
               train_frac=a.train_frac, val_frac=a.val_frac,
               train_time_range=[float(train[TIME_COL].min()), float(train[TIME_COL].max())],
               sklearn_version=sklearn.__version__)
    (out / "config.json").write_text(json.dumps(cfg, indent=2))
    log.info("artifacts written to %s", out)


if __name__ == "__main__":
    main()
