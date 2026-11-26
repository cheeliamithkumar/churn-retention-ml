"""Model-agnostic SHAP explanations: global importance for the report and
per-customer "reason codes" for the real-time API."""

from __future__ import annotations

import numpy as np
import pandas as pd
import shap


class Explainer:
    """Wraps a fitted (uncalibrated) pipeline: [features, prep, model]."""

    def __init__(self, pipeline, background: pd.DataFrame):
        self.pre = pipeline[:-1]
        self.names = list(self.pre.get_feature_names_out())
        bg = self._transform(background)
        # shap picks LinearExplainer / TreeExplainer automatically from the model type.
        self._explainer = shap.Explainer(pipeline[-1], bg, feature_names=self.names)

    def _transform(self, X: pd.DataFrame) -> pd.DataFrame:
        Xt = self.pre.transform(X)
        Xt = Xt.toarray() if hasattr(Xt, "toarray") else Xt
        return pd.DataFrame(np.asarray(Xt, dtype=float), columns=self.names, index=X.index)

    def shap_values(self, X: pd.DataFrame) -> shap.Explanation:
        sv = self._explainer(self._transform(X))
        return sv[:, :, 1] if sv.values.ndim == 3 else sv

    def global_importance(self, X: pd.DataFrame) -> pd.Series:
        sv = self.shap_values(X)
        return pd.Series(np.abs(sv.values).mean(axis=0), index=self.names, name="mean_abs_shap").sort_values(ascending=False)

    def reasons(self, X: pd.DataFrame, top_k: int = 3) -> list[list[dict]]:
        """Top features pushing each customer's risk up (positive SHAP, log-odds)."""
        sv = self.shap_values(X)
        out = []
        for row in sv.values:
            idx = np.argsort(row)[::-1][:top_k]
            out.append([{"feature": self.names[i], "impact": round(float(row[i]), 4)} for i in idx if row[i] > 0])
        return out


def save_beeswarm(explainer: Explainer, X: pd.DataFrame, path) -> None:
    import matplotlib.pyplot as plt

    plt.figure()
    shap.plots.beeswarm(explainer.shap_values(X), max_display=15, show=False)
    plt.title("What drives predicted churn (SHAP, test set)", loc="left", fontweight="bold")
    plt.savefig(path, bbox_inches="tight", dpi=150)
    plt.close("all")
