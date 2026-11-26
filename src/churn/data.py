"""Loading, cleaning and validating the Telco churn dataset."""

from __future__ import annotations

import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

TARGET = "Churn"
ID_COL = "customerID"

NUMERIC = ["tenure", "MonthlyCharges", "TotalCharges"]
BINARY = ["SeniorCitizen", "Partner", "Dependents", "PhoneService", "PaperlessBilling"]
CATEGORICAL = [
    "gender", "MultipleLines", "InternetService", "OnlineSecurity", "OnlineBackup",
    "DeviceProtection", "TechSupport", "StreamingTV", "StreamingMovies",
    "Contract", "PaymentMethod",
]
EXPECTED_COLUMNS = [ID_COL, *NUMERIC, *BINARY, *CATEGORICAL, TARGET]


class DataValidationError(ValueError):
    """Raised when the raw data does not match the expected schema."""


def download(url: str, path: str | Path) -> Path:
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(url, path)
    return path


def validate(df: pd.DataFrame, require_target: bool = True) -> None:
    expected = EXPECTED_COLUMNS if require_target else [c for c in EXPECTED_COLUMNS if c != TARGET]
    missing = set(expected) - set(df.columns)
    if missing:
        raise DataValidationError(f"missing columns: {sorted(missing)}")
    if df[ID_COL].duplicated().any():
        raise DataValidationError("duplicate customer IDs")
    if (df["tenure"] < 0).any() or (df["MonthlyCharges"] <= 0).any():
        raise DataValidationError("negative tenure or non-positive monthly charges")
    if require_target and not set(df[TARGET].unique()) <= {0, 1}:
        raise DataValidationError("target must be binary 0/1 after cleaning")


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Fix types and known data-quality issues. Pure function: returns a copy."""
    df = df.copy()
    # TotalCharges is blank for 11 brand-new customers (tenure == 0): they have
    # not been billed yet, so 0 is the correct value, not a missing one.
    df["TotalCharges"] = pd.to_numeric(df["TotalCharges"].astype(str).str.strip().replace("", np.nan))
    df.loc[df["TotalCharges"].isna() & (df["tenure"] == 0), "TotalCharges"] = 0.0
    df["SeniorCitizen"] = df["SeniorCitizen"].map({1: "Yes", 0: "No"}).fillna(df["SeniorCitizen"])
    for col in BINARY:
        df[col] = (df[col].astype(str) == "Yes").astype(int)
    if TARGET in df:
        df[TARGET] = (df[TARGET].astype(str) == "Yes").astype(int)
    return df


def load(path: str | Path) -> pd.DataFrame:
    df = clean(pd.read_csv(path))
    validate(df)
    return df
