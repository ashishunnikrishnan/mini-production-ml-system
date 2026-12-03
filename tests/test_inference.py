import numpy as np
import pandas as pd
import pytest

from src.data_pipeline import V_COLS, make_features, temporal_split, build_preprocessor, TIME_COL
from src.serving.predictor import Predictor


@pytest.fixture(scope="module")
def df():
    from scripts.make_synthetic import make
    return make(6000, fraud_rate=0.02)


@pytest.fixture(scope="module")
def predictor(df, tmp_path_factory):
    import json, joblib
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    tr, _, _ = temporal_split(df)
    X, y = make_features(tr), tr["Class"].values
    d = tmp_path_factory.mktemp("art")
    for name, clf in (("model", HistGradientBoostingClassifier(max_iter=30)), ("baseline", LogisticRegression(max_iter=500))):
        joblib.dump(Pipeline([("prep", build_preprocessor()), ("clf", clf)]).fit(X, y), d / f"{name}.joblib")
    import sklearn
    (d / "config.json").write_text(json.dumps(dict(threshold=0.5, baseline_threshold=0.5, prior=float(y.mean()),
                                                   sklearn_version=sklearn.__version__)))
    return Predictor(str(d))


def test_temporal_split_has_no_overlap(df):
    tr, va, te = temporal_split(df)
    assert tr[TIME_COL].max() <= va[TIME_COL].min() and va[TIME_COL].max() <= te[TIME_COL].min()


def test_preprocessor_fit_on_train_only(df):
    tr, va, _ = temporal_split(df)
    prep = build_preprocessor().fit(make_features(tr))
    before = prep.named_steps["scale"].center_.copy()
    prep.transform(make_features(va))
    assert np.allclose(before, prep.named_steps["scale"].center_)  # transform must not refit


def test_missing_and_extreme_inputs_give_finite_scores(predictor, df):
    d = df.tail(50).copy()
    d[V_COLS[:5]] = np.nan
    d["Amount"] = 1e7
    out = predictor.predict(d)
    assert np.isfinite(out.fraud_score).all() and (out.model_used == "primary").all()


def test_fallback_to_baseline_then_prior(predictor, df, monkeypatch):
    d = df.tail(5)
    monkeypatch.setattr(predictor.model, "predict_proba", lambda X: (_ for _ in ()).throw(RuntimeError("boom")))
    assert (predictor.predict(d).model_used == "baseline").all()
    monkeypatch.setattr(predictor.baseline, "predict_proba", lambda X: (_ for _ in ()).throw(RuntimeError("boom")))
    out = predictor.predict(d)
    assert (out.model_used == "prior").all() and not out.is_fraud.any()


def test_schema_rejects_bad_payloads():
    from pydantic import ValidationError
    from src.serving.schemas import Transaction
    Transaction(txn_id="a", Amount=10.0)
    for bad in ({"txn_id": "a", "Amount": -5}, {"txn_id": "a"}, {"txn_id": "a", "Amount": "abc"},
                {"txn_id": "a", "Amount": 1, "foo": 1}, {"txn_id": "a", "Amount": float("nan")}):
        with pytest.raises(ValidationError):
            Transaction(**bad)
