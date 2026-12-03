"""Ingestion, cleaning, leak-free temporal split and the preprocessing pipeline.

Dataset schema (Kaggle "Credit Card Fraud Detection", ULB): Time, V1..V28, Amount, Class.
Time is used ONLY to order/split the data (it is not a model feature, because absolute
elapsed-seconds does not generalise to future transactions).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import RobustScaler

TARGET = "Class"
TIME_COL = "Time"
ID_COL = "txn_id"
V_COLS = [f"V{i}" for i in range(1, 29)]
RAW_FEATURES = V_COLS + ["Amount"]
FEATURES = V_COLS + ["log_amount"]


def load_data(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = [c for c in RAW_FEATURES + [TIME_COL, TARGET] if c not in df.columns]
    if missing:
        raise ValueError(f"Dataset is missing columns: {missing}")
    if ID_COL not in df.columns:
        df[ID_COL] = np.arange(len(df)).astype(str)
    df = df.drop_duplicates(subset=[c for c in df.columns if c != ID_COL]).reset_index(drop=True)
    return df


def temporal_split(df: pd.DataFrame, train_frac: float = 0.6, val_frac: float = 0.2):
    """Strict time-cutoff split: train < val < test in time. No shuffling."""
    df = df.sort_values(TIME_COL, kind="stable").reset_index(drop=True)
    n = len(df)
    i1, i2 = int(n * train_frac), int(n * (train_frac + val_frac))
    return df.iloc[:i1].copy(), df.iloc[i1:i2].copy(), df.iloc[i2:].copy()


def make_features(df: pd.DataFrame) -> pd.DataFrame:
    """Stateless feature construction (safe to apply anywhere - nothing is learned)."""
    X = df[V_COLS].astype(float).copy()
    X["log_amount"] = np.log1p(df["Amount"].astype(float).clip(lower=0))
    return X[FEATURES]


class Winsorizer(BaseEstimator, TransformerMixin):
    """Clips each feature to [q_low, q_high] learned on TRAIN only (outlier robustness)."""

    def __init__(self, q_low: float = 0.001, q_high: float = 0.999):
        self.q_low, self.q_high = q_low, q_high

    def fit(self, X, y=None):
        X = np.asarray(X, dtype=float)
        self.lo_ = np.nanquantile(X, self.q_low, axis=0)
        self.hi_ = np.nanquantile(X, self.q_high, axis=0)
        return self

    def transform(self, X):
        return np.clip(np.asarray(X, dtype=float), self.lo_, self.hi_)


def build_preprocessor() -> Pipeline:
    """winsorize -> median-impute -> robust-scale. Fit on train only, transform elsewhere."""
    return Pipeline(
        [
            ("clip", Winsorizer()),
            ("impute", SimpleImputer(strategy="median")),
            ("scale", RobustScaler()),
        ]
    )
