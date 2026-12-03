"""Framework-free scoring core with graceful degradation: primary -> baseline -> prior."""
from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.data_pipeline import RAW_FEATURES, make_features

log = logging.getLogger("predictor")


class Predictor:
    def __init__(self, artifacts_dir: str = "artifacts"):
        d = Path(artifacts_dir)
        self.cfg = json.loads((d / "config.json").read_text())
        self.model = joblib.load(d / "model.joblib")
        self.baseline = joblib.load(d / "baseline.joblib")
        self.threshold = self.cfg["threshold"]
        self.baseline_threshold = self.cfg["baseline_threshold"]
        self.prior = self.cfg["prior"]
        if self.cfg.get("sklearn_version") != sklearn.__version__:
            log.warning("sklearn version mismatch: trained=%s runtime=%s",
                        self.cfg.get("sklearn_version"), sklearn.__version__)

    def _prepare(self, df: pd.DataFrame) -> pd.DataFrame:
        df = df.copy()
        for c in RAW_FEATURES:
            if c not in df.columns:
                df[c] = np.nan
        return make_features(df)

    def predict(self, df: pd.DataFrame) -> pd.DataFrame:
        X = self._prepare(df)
        n_missing = X.isna().sum(axis=1).to_numpy()
        stages = (("primary", self.model, self.threshold), ("baseline", self.baseline, self.baseline_threshold))
        for name, model, thr in stages:
            try:
                s = model.predict_proba(X)[:, 1]
                if not np.all(np.isfinite(s)):
                    raise ValueError("non-finite scores")
                return pd.DataFrame({"fraud_score": s, "is_fraud": s >= thr, "threshold": thr,
                                     "model_used": name, "n_missing_features": n_missing}, index=df.index)
            except Exception:  # noqa: BLE001 - any scoring failure triggers fallback
                log.exception("scoring failed with %s model; degrading", name)
        # Last resort: constant prior, never auto-approve silently -> caller sees model_used == 'prior'
        return pd.DataFrame({"fraud_score": self.prior, "is_fraud": False, "threshold": 1.0,
                             "model_used": "prior", "n_missing_features": n_missing}, index=df.index)
