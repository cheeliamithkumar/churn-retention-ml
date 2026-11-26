import pandas as pd

from churn.data import clean
from churn.features import ChurnFeatures


def test_engineered_features(sample_customer):
    X = clean(pd.DataFrame([sample_customer]))
    out = ChurnFeatures().fit_transform(X)
    row = out.iloc[0]
    assert row["n_addon_services"] == 2
    assert row["is_new_customer"] == 1
    assert row["auto_payment"] == 0
    assert row["has_fiber_no_support"] == 1
    assert abs(row["avg_monthly_spend"] - 95.05) < 1e-9


def test_zero_tenure_no_division_error(sample_customer):
    X = clean(pd.DataFrame([{**sample_customer, "tenure": 0, "TotalCharges": 0.0}]))
    out = ChurnFeatures().transform(X)
    assert out["avg_monthly_spend"].iloc[0] == 0.0
