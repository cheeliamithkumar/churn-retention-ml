"""Feature engineering as a scikit-learn transformer so it lives inside the
model pipeline (no train/serve skew, no leakage across CV folds)."""

from __future__ import annotations

import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin

from .data import BINARY, CATEGORICAL, NUMERIC

ADDON_SERVICES = [
    "OnlineSecurity", "OnlineBackup", "DeviceProtection",
    "TechSupport", "StreamingTV", "StreamingMovies",
]
ENGINEERED = [
    "n_addon_services", "avg_monthly_spend", "charge_drift",
    "is_new_customer", "auto_payment", "has_fiber_no_support",
]


class ChurnFeatures(BaseEstimator, TransformerMixin):
    """Adds domain-driven features. Stateless, so fit is a no-op."""

    def fit(self, X: pd.DataFrame, y=None):
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        X["n_addon_services"] = (X[ADDON_SERVICES] == "Yes").sum(axis=1)
        # Average historical spend vs. current bill: a price increase relative to
        # what the customer used to pay is a classic churn trigger.
        X["avg_monthly_spend"] = X["TotalCharges"] / X["tenure"].clip(lower=1)
        X["charge_drift"] = X["MonthlyCharges"] - X["avg_monthly_spend"]
        X["is_new_customer"] = (X["tenure"] <= 6).astype(int)
        X["auto_payment"] = X["PaymentMethod"].str.contains("automatic").astype(int)
        X["has_fiber_no_support"] = (
            (X["InternetService"] == "Fiber optic") & (X["TechSupport"] == "No")
        ).astype(int)
        return X[NUMERIC + BINARY + ENGINEERED + CATEGORICAL]

    def get_feature_names_out(self, input_features=None):
        return [*NUMERIC, *BINARY, *ENGINEERED, *CATEGORICAL]


NUMERIC_OUT = NUMERIC + BINARY + ENGINEERED
CATEGORICAL_OUT = CATEGORICAL
