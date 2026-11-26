"""Candidate model pipelines. Each takes the cleaned feature frame end-to-end."""

from __future__ import annotations

from lightgbm import LGBMClassifier
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from .features import CATEGORICAL_OUT, NUMERIC_OUT, ChurnFeatures


def _linear_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", StandardScaler(), NUMERIC_OUT),
        ("cat", OneHotEncoder(handle_unknown="ignore", drop="if_binary"), CATEGORICAL_OUT),
    ], verbose_feature_names_out=False)


def _tree_preprocessor() -> ColumnTransformer:
    return ColumnTransformer([
        ("num", "passthrough", NUMERIC_OUT),
        ("cat", OrdinalEncoder(handle_unknown="use_encoded_value", unknown_value=-1), CATEGORICAL_OUT),
    ], verbose_feature_names_out=False)


def build_candidates(seed: int) -> dict[str, Pipeline]:
    return {
        "baseline_prior": Pipeline([
            ("features", ChurnFeatures()),
            ("model", DummyClassifier(strategy="prior")),
        ]),
        "logistic_regression": Pipeline([
            ("features", ChurnFeatures()),
            ("prep", _linear_preprocessor()),
            ("model", LogisticRegression(C=0.5, max_iter=2000)),
        ]),
        "random_forest": Pipeline([
            ("features", ChurnFeatures()),
            ("prep", _tree_preprocessor()),
            ("model", RandomForestClassifier(
                n_estimators=400, min_samples_leaf=10, max_features=0.4,
                n_jobs=-1, random_state=seed)),
        ]),
        "lightgbm": Pipeline([
            ("features", ChurnFeatures()),
            ("prep", _tree_preprocessor()),
            ("model", LGBMClassifier(
                n_estimators=400, learning_rate=0.02, num_leaves=15,
                min_child_samples=40, subsample=0.8, subsample_freq=1,
                colsample_bytree=0.7, reg_lambda=1.0,
                random_state=seed, verbose=-1)),
        ]),
    }
