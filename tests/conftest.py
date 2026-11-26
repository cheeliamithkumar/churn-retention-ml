import sys
from pathlib import Path

import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RAW = ROOT / "data" / "raw" / "telco_churn.csv"


@pytest.fixture(scope="session")
def raw_df() -> pd.DataFrame:
    if not RAW.exists():
        pytest.skip("raw data not downloaded; run `make data`")
    return pd.read_csv(RAW)


@pytest.fixture
def sample_customer() -> dict:
    return {
        "customerID": "TEST-0001", "gender": "Female", "SeniorCitizen": 0, "Partner": "No",
        "Dependents": "No", "tenure": 2, "PhoneService": "Yes", "MultipleLines": "No",
        "InternetService": "Fiber optic", "OnlineSecurity": "No", "OnlineBackup": "No",
        "DeviceProtection": "No", "TechSupport": "No", "StreamingTV": "Yes",
        "StreamingMovies": "Yes", "Contract": "Month-to-month", "PaperlessBilling": "Yes",
        "PaymentMethod": "Electronic check", "MonthlyCharges": 95.5, "TotalCharges": 190.1,
    }
