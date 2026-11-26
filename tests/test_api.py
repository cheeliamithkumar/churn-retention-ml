from pathlib import Path

import pytest

MODEL = Path(__file__).resolve().parents[1] / "models" / "churn_model.joblib"
pytestmark = pytest.mark.skipif(not MODEL.exists(), reason="train the model first (`make train`)")


@pytest.fixture(scope="module")
def client():
    import os

    os.environ["CHURN_MODEL_PATH"] = str(MODEL)
    from fastapi.testclient import TestClient

    from churn.api import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    r = client.get("/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


def test_high_risk_customer(client, sample_customer):
    r = client.post("/predict", json=sample_customer)
    assert r.status_code == 200
    body = r.json()
    assert 0 <= body["churn_probability"] <= 1
    assert body["churn_probability"] > 0.5
    assert body["target_for_offer"] is True
    assert len(body["top_reasons"]) >= 1


def test_loyal_customer_low_risk(client, sample_customer):
    loyal = {**sample_customer, "tenure": 70, "Contract": "Two year", "InternetService": "DSL",
             "TechSupport": "Yes", "OnlineSecurity": "Yes", "PaymentMethod": "Credit card (automatic)",
             "MonthlyCharges": 60.0, "TotalCharges": 4200.0}
    body = client.post("/predict", json=loyal).json()
    assert body["churn_probability"] < 0.1
    assert body["risk_tier"] == "low"


def test_invalid_input_rejected(client, sample_customer):
    r = client.post("/predict", json={**sample_customer, "Contract": "Lifetime"})
    assert r.status_code == 422


def test_batch(client, sample_customer):
    batch = [{**sample_customer, "customerID": f"C{i}"} for i in range(5)]
    r = client.post("/predict/batch", json=batch)
    assert r.status_code == 200
    assert len(r.json()["predictions"]) == 5
