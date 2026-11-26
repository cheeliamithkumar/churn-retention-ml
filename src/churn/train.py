"""End-to-end training: split -> CV model selection -> calibration ->
profit-optimal threshold (on out-of-fold predictions) -> held-out test report.

Usage:  python -m churn.train [--config config.yaml]
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import yaml
from sklearn.base import clone
from sklearn.calibration import CalibratedClassifierCV
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_validate, train_test_split

from . import plots
from .data import ID_COL, TARGET, download, load
from .evaluate import Economics, best_threshold, campaign_profit, classification_metrics, lift_table, profit_curve
from .explain import Explainer, save_beeswarm

SCORING = {"roc_auc": "roc_auc", "pr_auc": "average_precision", "neg_log_loss": "neg_log_loss"}


def run(config_path: str = "config.yaml") -> dict:
    t0 = time.time()
    cfg = yaml.safe_load(Path(config_path).read_text())
    seed = cfg["seed"]
    econ = Economics(**cfg["economics"])
    reports = Path(cfg["output"]["reports_dir"])
    figs = reports / "figures"
    figs.mkdir(parents=True, exist_ok=True)

    df = load(download(cfg["data"]["url"], cfg["data"]["raw_path"]))
    X, y = df.drop(columns=[TARGET, ID_COL]), df[TARGET]
    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=cfg["data"]["test_size"], stratify=y, random_state=seed)
    plots.churn_by_segment(df.loc[X_tr.index], figs / "churn_by_segment.png")

    # 1. Model selection with stratified CV on the training set only.
    from .models import build_candidates

    cv = StratifiedKFold(cfg["cv"]["n_splits"], shuffle=True, random_state=seed)
    rows = {}
    for name, pipe in build_candidates(seed).items():
        res = cross_validate(pipe, X_tr, y_tr, cv=cv, scoring=SCORING, n_jobs=1)
        rows[name] = {f"{k}_{s}": getattr(res[f"test_{k}"], s)() for k in SCORING for s in ("mean", "std")}
        print(f"  {name:22s} AUC {rows[name]['roc_auc_mean']:.4f} ± {rows[name]['roc_auc_std']:.4f}")
    cv_table = pd.DataFrame(rows).T
    cv_table["log_loss_mean"] = -cv_table.pop("neg_log_loss_mean")
    cv_table["log_loss_std"] = cv_table.pop("neg_log_loss_std")
    plots.model_comparison(cv_table, figs / "model_comparison.png")

    # Choose by log loss: we need good *probabilities* for profit decisions, not just ranking.
    best_name = cv_table.drop(index="baseline_prior")["log_loss_mean"].idxmin()
    best = build_candidates(seed)[best_name]
    print(f"Selected: {best_name}")

    # 2. Calibrate, and get honest out-of-fold probabilities for threshold tuning.
    final = CalibratedClassifierCV(clone(best), method="sigmoid", cv=cv)
    oof = cross_val_predict(final, X_tr, y_tr, cv=cv, method="predict_proba")[:, 1]
    threshold, oof_profit = best_threshold(y_tr, oof, X_tr["MonthlyCharges"], econ)

    # 3. Fit on all training data; evaluate once on the untouched test set.
    final.fit(X_tr, y_tr)
    p_test = final.predict_proba(X_te)[:, 1]
    raw_best = clone(best).fit(X_tr, y_tr)
    logit = build_candidates(seed)["logistic_regression"].fit(X_tr, y_tr)
    curves = {f"{best_name} (calibrated)": p_test,
              f"{best_name} (raw)": raw_best.predict_proba(X_te)[:, 1],
              "logistic_regression": logit.predict_proba(X_te)[:, 1]}

    mc = X_te["MonthlyCharges"]
    test_metrics = classification_metrics(y_te, p_test, threshold)
    n_te = len(y_te)
    k = int((p_test >= threshold).sum())
    rng = np.random.default_rng(seed)
    random_profits = [campaign_profit(y_te, (rng.permutation(n_te) < k).astype(float), mc, 0.5, econ)
                      for _ in range(200)]
    strategies = {
        "model_targeting": campaign_profit(y_te, p_test, mc, threshold, econ),
        "target_everyone": campaign_profit(y_te, np.ones(n_te), mc, 0.5, econ),
        "target_nobody": 0.0,
        "random_same_budget": float(np.mean(random_profits)),
        "oracle_perfect_info": campaign_profit(y_te, y_te.astype(float), mc, 0.5, econ),
    }

    grid, profits = profit_curve(y_te, p_test, mc, econ)
    plots.profit(grid, profits, threshold, figs / "profit_curve.png", strategies["model_targeting"])
    plots.roc_pr(y_te, curves, figs / "roc_pr.png")
    plots.calibration(y_te, curves, figs / "calibration.png")
    lifts = lift_table(y_te, p_test)
    plots.lift(lifts, figs / "lift_by_decile.png")
    background = X_tr.sample(100, random_state=seed)
    explainer = Explainer(raw_best, background)
    save_beeswarm(explainer, X_te, figs / "shap_summary.png")
    importance = explainer.global_importance(X_te).to_frame()

    model_path = Path(cfg["output"]["model_path"])
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": final, "threshold": threshold, "model_name": best_name,
                 "explain_model": raw_best, "background": background,
                 "economics": cfg["economics"]}, model_path)

    results = {
        "selected_model": best_name,
        "threshold": threshold,
        "cv": cv_table.round(4).to_dict(orient="index"),
        "test_metrics": {k_: round(v, 4) for k_, v in test_metrics.items()},
        "test_customers": n_te,
        "customers_targeted": k,
        "campaign_profit_test": {k_: round(v, 2) for k_, v in strategies.items()},
        "oof_profit_train": round(oof_profit, 2),
        "economics": cfg["economics"],
        "top_features": importance.head(10)["mean_abs_shap"].round(4).to_dict(),
        "runtime_sec": round(time.time() - t0, 1),
    }
    (reports / "metrics.json").write_text(json.dumps(results, indent=2))
    lifts.round(4).to_csv(reports / "lift_table.csv", index=False)
    print(json.dumps({k_: results[k_] for k_ in ("selected_model", "threshold", "test_metrics", "campaign_profit_test")}, indent=2))
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config.yaml")
    run(ap.parse_args().config)


if __name__ == "__main__":
    main()
