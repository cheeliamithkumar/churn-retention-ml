"""Static report figures (matplotlib). One consistent, colorblind-validated style."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.calibration import calibration_curve
from sklearn.metrics import precision_recall_curve, roc_curve

# Categorical slots in fixed order (validated palette), plus text/grid inks.
SERIES = ["#257de0", "#f47230", "#00b894", "#6a4ce2"]
TEXT, TEXT_2, GRID = "#191919", "#666666", "#e4e4e4"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
    "axes.titlelocation": "left", "axes.edgecolor": GRID, "axes.labelcolor": TEXT_2,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "xtick.color": TEXT_2, "ytick.color": TEXT_2, "text.color": TEXT,
    "lines.linewidth": 2, "legend.frameon": False,
})


def _save(fig, path: Path) -> Path:
    fig.savefig(path)
    plt.close(fig)
    return path


def churn_by_segment(df: pd.DataFrame, out: Path) -> Path:
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
    base = df["Churn"].mean()
    tenure_bins = pd.cut(df["tenure"], [-1, 6, 12, 24, 48, 72], labels=["0-6", "7-12", "13-24", "25-48", "49-72"])
    for ax, (title, key) in zip(axes, [("By contract", df["Contract"]),
                                       ("By tenure (months)", tenure_bins),
                                       ("By internet service", df["InternetService"])]):
        rates = df.groupby(key, observed=True)["Churn"].mean()
        bars = ax.bar(rates.index.astype(str), rates.values, color=SERIES[0], width=0.6)
        ax.bar_label(bars, labels=[f"{v:.0%}" for v in rates.values], padding=2, color=TEXT, fontsize=9)
        ax.axhline(base, color=TEXT_2, lw=1, ls="--")
        ax.set_title(title)
        ax.set_ylim(0, max(rates.max() * 1.2, base * 1.3))
        ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
        ax.grid(axis="x", visible=False)
        ax.tick_params(axis="x", labelsize=8.5)
    axes[0].set_ylabel("Churn rate")
    axes[-1].annotate(f"overall {base:.0%}", xy=(1, base), xycoords=("axes fraction", "data"),
                      xytext=(0, 4), textcoords="offset points", ha="right", color=TEXT_2, fontsize=8.5)
    fig.suptitle("Churn concentrates in month-to-month, new and fiber-optic customers",
                 x=0.0, ha="left", fontweight="bold", y=1.04)
    return _save(fig, out)


def model_comparison(cv_table: pd.DataFrame, out: Path) -> Path:
    t = cv_table.sort_values("roc_auc_mean")
    fig, ax = plt.subplots(figsize=(7, 0.6 * len(t) + 1.2))
    ax.errorbar(t["roc_auc_mean"], t.index, xerr=t["roc_auc_std"], fmt="o", ms=8,
                color=SERIES[0], ecolor=TEXT_2, elinewidth=1.5, capsize=4)
    for y, (m, s) in enumerate(zip(t["roc_auc_mean"], t["roc_auc_std"])):
        ax.annotate(f"{m:.3f}", (m + s, y), xytext=(6, 0), textcoords="offset points", va="center", fontsize=9)
    ax.set_xlabel("ROC AUC (5-fold CV, mean ± 1 sd)")
    ax.set_title("Model comparison on the training set")
    ax.grid(axis="y", visible=False)
    ax.set_xlim(0.45, 0.92)
    return _save(fig, out)


def roc_pr(y_true, curves: dict[str, np.ndarray], out: Path) -> Path:
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 4.4))
    for i, (name, p) in enumerate(curves.items()):
        fpr, tpr, _ = roc_curve(y_true, p)
        prec, rec, _ = precision_recall_curve(y_true, p)
        a1.plot(fpr, tpr, color=SERIES[i], label=name)
        a2.plot(rec, prec, color=SERIES[i], label=name)
    a1.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--")
    a2.axhline(np.mean(y_true), color=TEXT_2, lw=1, ls="--")
    a1.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve (test set)")
    a2.set(xlabel="Recall", ylabel="Precision", title="Precision–recall (test set)")
    a1.legend(loc="lower right")
    a2.legend(loc="upper right")
    return _save(fig, out)


def calibration(y_true, curves: dict[str, np.ndarray], out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(5.5, 5))
    ax.plot([0, 1], [0, 1], color=TEXT_2, lw=1, ls="--", label="perfect")
    for i, (name, p) in enumerate(curves.items()):
        frac, mean_pred = calibration_curve(y_true, p, n_bins=10, strategy="quantile")
        ax.plot(mean_pred, frac, "o-", ms=6, color=SERIES[i], label=name)
    ax.set(xlabel="Predicted churn probability", ylabel="Observed churn rate",
           title="Calibration (test set)", xlim=(0, 1), ylim=(0, 1))
    ax.legend(loc="upper left")
    return _save(fig, out)


def profit(grid, profits, chosen_t, out: Path, test_profit_at_t: float) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4.2))
    ax.plot(grid, profits / 1000, color=SERIES[0])
    ax.axhline(0, color=TEXT_2, lw=1)
    ax.axvline(chosen_t, color=SERIES[1], lw=1.5, ls="--")
    ax.annotate(f"chosen threshold {chosen_t:.2f}\n(selected on CV predictions)\ntest profit ${test_profit_at_t:,.0f}",
                (chosen_t, profits.max() / 1000), xytext=(10, -8), textcoords="offset points",
                va="top", fontsize=9)
    ax.set(xlabel="Targeting threshold on predicted churn probability",
           ylabel="Expected campaign profit ($k)", title="Retention-campaign profit vs. threshold (test set)")
    return _save(fig, out)


def lift(lift_df: pd.DataFrame, out: Path) -> Path:
    fig, ax = plt.subplots(figsize=(8, 4))
    bars = ax.bar(lift_df["decile"].astype(str), lift_df["churn_rate"], color=SERIES[0], width=0.65)
    ax.bar_label(bars, labels=[f"{v:.1f}×" for v in lift_df["lift"]], padding=2, fontsize=8.5)
    ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.set(xlabel="Risk decile (1 = highest predicted risk)", ylabel="Actual churn rate",
           title="Churn rate and lift by risk decile (test set)")
    ax.grid(axis="x", visible=False)
    return _save(fig, out)
