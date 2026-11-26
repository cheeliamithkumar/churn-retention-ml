"""Metrics and the business layer: turning probabilities into a targeting decision."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    precision_score,
    recall_score,
    roc_auc_score,
)


@dataclass(frozen=True)
class Economics:
    offer_cost: float
    offer_success_rate: float
    clv_months: int


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict[str, float]:
    pred = (proba >= threshold).astype(int)
    return {
        "roc_auc": roc_auc_score(y_true, proba),
        "pr_auc": average_precision_score(y_true, proba),
        "log_loss": log_loss(y_true, proba),
        "brier": brier_score_loss(y_true, proba),
        "precision": precision_score(y_true, pred, zero_division=0),
        "recall": recall_score(y_true, pred),
        "f1": f1_score(y_true, pred),
    }


def campaign_profit(y_true, proba, monthly_charges, threshold: float, econ: Economics) -> float:
    """Expected profit of targeting every customer with proba >= threshold.

    Each targeted customer costs `offer_cost`. A targeted true churner is retained
    with probability `offer_success_rate`, recovering `clv_months` of their bill.
    Non-churners who receive the offer generate cost only.
    """
    y_true = np.asarray(y_true)
    target = np.asarray(proba) >= threshold
    value_saved = econ.offer_success_rate * econ.clv_months * np.asarray(monthly_charges)
    return float(np.sum(target * (y_true * value_saved - econ.offer_cost)))


def profit_curve(y_true, proba, monthly_charges, econ: Economics, grid=None):
    grid = np.linspace(0.0, 1.0, 101) if grid is None else grid
    profits = np.array([campaign_profit(y_true, proba, monthly_charges, t, econ) for t in grid])
    return grid, profits


def best_threshold(y_true, proba, monthly_charges, econ: Economics) -> tuple[float, float]:
    grid, profits = profit_curve(y_true, proba, monthly_charges, econ)
    i = int(np.argmax(profits))
    return float(grid[i]), float(profits[i])


def lift_table(y_true, proba, n_bins: int = 10):
    """Churn rate and lift by predicted-risk decile (decile 1 = highest risk)."""
    import pandas as pd

    df = pd.DataFrame({"y": np.asarray(y_true), "p": np.asarray(proba)})
    df["decile"] = pd.qcut(df["p"].rank(method="first", ascending=False), n_bins, labels=range(1, n_bins + 1))
    base = df["y"].mean()
    out = df.groupby("decile", observed=True).agg(customers=("y", "size"), churners=("y", "sum"), mean_score=("p", "mean"))
    out["churn_rate"] = out["churners"] / out["customers"]
    out["lift"] = out["churn_rate"] / base
    out["cum_capture"] = out["churners"].cumsum() / df["y"].sum()
    return out.reset_index()
