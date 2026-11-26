"""Real-time churn scoring service.

Run:   uvicorn churn.api:app --app-dir src --port 8000
Docs:  http://localhost:8000/docs
"""

from __future__ import annotations

import os
import time
from contextlib import asynccontextmanager
from typing import Literal

import joblib
import pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from . import __version__
from .data import ID_COL, DataValidationError, clean, validate
from .explain import Explainer

YesNo = Literal["Yes", "No"]
MODEL_PATH = os.getenv("CHURN_MODEL_PATH", "models/churn_model.joblib")
STATE: dict = {}


class Customer(BaseModel):
    customerID: str = Field(examples=["7590-VHVEG"])
    gender: Literal["Male", "Female"]
    SeniorCitizen: Literal[0, 1]
    Partner: YesNo
    Dependents: YesNo
    tenure: int = Field(ge=0, le=120, examples=[2])
    PhoneService: YesNo
    MultipleLines: Literal["Yes", "No", "No phone service"]
    InternetService: Literal["DSL", "Fiber optic", "No"]
    OnlineSecurity: Literal["Yes", "No", "No internet service"]
    OnlineBackup: Literal["Yes", "No", "No internet service"]
    DeviceProtection: Literal["Yes", "No", "No internet service"]
    TechSupport: Literal["Yes", "No", "No internet service"]
    StreamingTV: Literal["Yes", "No", "No internet service"]
    StreamingMovies: Literal["Yes", "No", "No internet service"]
    Contract: Literal["Month-to-month", "One year", "Two year"]
    PaperlessBilling: YesNo
    PaymentMethod: Literal["Electronic check", "Mailed check",
                           "Bank transfer (automatic)", "Credit card (automatic)"]
    MonthlyCharges: float = Field(gt=0, examples=[70.7])
    TotalCharges: float = Field(ge=0, examples=[151.65])


class Reason(BaseModel):
    feature: str
    impact: float


class Prediction(BaseModel):
    customerID: str
    churn_probability: float
    risk_tier: Literal["low", "medium", "high"]
    target_for_offer: bool
    expected_offer_value: float = Field(description="Expected $ gain from sending this customer the retention offer")
    top_reasons: list[Reason]


class BatchResponse(BaseModel):
    predictions: list[Prediction]
    model: str
    latency_ms: float


@asynccontextmanager
async def lifespan(app: FastAPI):
    bundle = joblib.load(MODEL_PATH)
    STATE.update(bundle)
    STATE["explainer"] = Explainer(bundle["explain_model"], bundle["background"])
    yield
    STATE.clear()


app = FastAPI(title="Churn Retention API", version=__version__, lifespan=lifespan)


def _tier(p: float, threshold: float) -> str:
    return "high" if p >= max(0.5, threshold) else "medium" if p >= threshold else "low"


def _score(customers: list[Customer]) -> list[Prediction]:
    df = clean(pd.DataFrame([c.model_dump() for c in customers]))
    try:
        validate(df, require_target=False)
    except DataValidationError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    X = df.drop(columns=[ID_COL])
    proba = STATE["model"].predict_proba(X)[:, 1]
    reasons = STATE["explainer"].reasons(X)
    econ, t = STATE["economics"], STATE["threshold"]
    preds = []
    for cid, p, mc, r in zip(df[ID_COL], proba, df["MonthlyCharges"], reasons):
        ev = p * econ["offer_success_rate"] * econ["clv_months"] * mc - econ["offer_cost"]
        preds.append(Prediction(
            customerID=cid, churn_probability=round(float(p), 4), risk_tier=_tier(p, t),
            target_for_offer=bool(p >= t), expected_offer_value=round(float(ev), 2),
            top_reasons=[Reason(**x) for x in r]))
    return preds


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "model": STATE.get("model_name"), "threshold": STATE.get("threshold")}


@app.post("/predict", response_model=Prediction)
def predict(customer: Customer) -> Prediction:
    return _score([customer])[0]


@app.post("/predict/batch", response_model=BatchResponse)
def predict_batch(customers: list[Customer]) -> BatchResponse:
    if not 1 <= len(customers) <= 1000:
        raise HTTPException(status_code=422, detail="batch size must be between 1 and 1000")
    t0 = time.perf_counter()
    preds = _score(customers)
    return BatchResponse(predictions=preds, model=STATE["model_name"],
                         latency_ms=round((time.perf_counter() - t0) * 1000, 2))
