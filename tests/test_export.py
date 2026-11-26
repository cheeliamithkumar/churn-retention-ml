from pathlib import Path

import joblib
import numpy as np
import pytest

MODEL = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="train the model first (`make train`)")


def _score(exported, X):
    """Re-implements the browser scorer in Python from the exported weights."""
    from churn.features import ChurnFeatures

    f = ChurnFeatures().transform(X)
    probs = []
    for fold in exported["folds"]:
        z = fold["intercept"] + sum(w * f[k] for k, w in fold["numeric"].items())
        z = z + sum(f[c].map(ws).fillna(0.0) for c, ws in fold["categorical"].items())
        probs.append(1 / (1 + np.exp(fold["cal_a"] * z + fold["cal_b"])))
    return np.mean(probs, axis=0)


def test_exported_weights_reproduce_model(raw_df):
    from churn.data import clean
    from churn.export_web import export

    bundle = joblib.load(MODEL)
    X = clean(raw_df).drop(columns=["Churn", "customerID"]).head(500)
    expected = bundle["model"].predict_proba(X)[:, 1]
    np.testing.assert_allclose(_score(export(bundle), X), expected, atol=1e-5)
