"""Export the trained model to JSON so the demo page can score customers in the browser.

The final model is a sigmoid-calibrated logistic regression (5 CV folds), which is
linear end to end, so it can be written out exactly as weights per feature.

Usage:  python -m churn.export_web [--model models/churn_model.joblib] [--out docs/model.json]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np

from .features import CATEGORICAL_OUT, NUMERIC_OUT


def _linear_parts(pipeline) -> dict:
    """Fold the StandardScaler into the logistic-regression weights."""
    prep, lr = pipeline.named_steps["prep"], pipeline.named_steps["model"]
    scaler = prep.named_transformers_["num"]
    ohe = prep.named_transformers_["cat"]
    w = lr.coef_.ravel()
    n_num = len(NUMERIC_OUT)
    w_num = w[:n_num] / scaler.scale_
    intercept = float(lr.intercept_[0] - np.sum(w[:n_num] * scaler.mean_ / scaler.scale_))

    categorical, i = {}, n_num
    for col, cats, drop in zip(CATEGORICAL_OUT, ohe.categories_, ohe.drop_idx_ if ohe.drop_idx_ is not None
                               else [None] * len(CATEGORICAL_OUT)):
        weights = {}
        for j, cat in enumerate(cats):
            if drop is not None and j == drop:
                weights[str(cat)] = 0.0
            else:
                weights[str(cat)] = float(w[i])
                i += 1
        categorical[col] = weights
    assert i == len(w), "feature count mismatch"
    return {"intercept": intercept, "numeric": dict(zip(NUMERIC_OUT, w_num.round(8).tolist())),
            "categorical": categorical}


def export(bundle: dict) -> dict:
    folds = []
    for cc in bundle["model"].calibrated_classifiers_:
        cal = cc.calibrators[0]
        folds.append({**_linear_parts(cc.estimator), "cal_a": float(cal.a_), "cal_b": float(cal.b_)})

    # Explanations: linear SHAP = weight * (value - background mean), in raw feature units.
    explain = _linear_parts(bundle["explain_model"])
    feats = bundle["explain_model"].named_steps["features"].transform(bundle["background"])
    explain["numeric_mean"] = feats[NUMERIC_OUT].mean().round(6).to_dict()
    explain["categorical_freq"] = {c: feats[c].value_counts(normalize=True).round(6).to_dict()
                                   for c in CATEGORICAL_OUT}
    return {"model_name": bundle["model_name"], "threshold": bundle["threshold"],
            "economics": bundle["economics"], "folds": folds, "explain": explain}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="models/churn_model.joblib")
    ap.add_argument("--out", default="docs/model.json")
    a = ap.parse_args()
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(export(joblib.load(a.model)), indent=1))
    print(f"wrote {out} ({out.stat().st_size / 1024:.1f} KB)")


if __name__ == "__main__":
    main()
