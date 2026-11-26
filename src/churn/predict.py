"""Score new customers with the trained model.

Usage:  python -m churn.predict input.csv output.csv [--model models/churn_model.joblib]
Input has the raw Telco columns (Churn optional). Output adds churn_probability
and a target_for_offer flag using the profit-optimal threshold.
"""

from __future__ import annotations

import argparse

import joblib
import pandas as pd

from .data import ID_COL, TARGET, clean, validate


def score(df_raw: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    df = clean(df_raw)
    validate(df, require_target=TARGET in df)
    X = df.drop(columns=[c for c in (TARGET, ID_COL) if c in df])
    proba = bundle["model"].predict_proba(X)[:, 1]
    out = pd.DataFrame({ID_COL: df[ID_COL], "churn_probability": proba.round(4)})
    out["target_for_offer"] = (proba >= bundle["threshold"]).astype(int)
    return out.sort_values("churn_probability", ascending=False)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("input")
    ap.add_argument("output")
    ap.add_argument("--model", default="models/churn_model.joblib")
    a = ap.parse_args()
    out = score(pd.read_csv(a.input), joblib.load(a.model))
    out.to_csv(a.output, index=False)
    print(f"Scored {len(out)} customers; {out['target_for_offer'].sum()} flagged for a retention offer -> {a.output}")


if __name__ == "__main__":
    main()
