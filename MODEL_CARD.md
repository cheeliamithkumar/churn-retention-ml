# Model Card: Churn Retention Model

## Overview
- **Task:** binary classification. Will a customer churn? The output is used to decide who receives a retention offer.
- **Model:** calibrated (sigmoid, 5-fold) logistic regression on 46 encoded features, chosen over LightGBM and random forest by cross-validated log loss.
- **Decision rule:** target if P(churn) ≥ 0.22, the threshold that maximises expected campaign profit under the economics in `config.yaml`.

## Intended use
Prioritising customers for retention outreach by a telecom marketing team. **Not** intended for
pricing, credit, or any decision that withholds service from a customer.

## Data
IBM Telco Customer Churn sample dataset (7,043 customers, one snapshot, 26.5% churn). Stratified 80/20 train/test split, seed 42.

## Performance (held-out test, n = 1,409)
| Metric | Value |
|---|---|
| ROC AUC | 0.845 |
| PR AUC | 0.654 |
| Brier score | 0.136 |
| Precision / recall @ 0.22 | 0.49 / 0.84 |
| Expected profit vs. target-all | $52.2k vs. $27.5k |

## Limitations
- **Single static snapshot:** no time dimension, so there's no out-of-time validation. Performance on future cohorts is unverified.
- **Assumed economics:** the 30% offer success rate and 12-month value are assumptions. The optimal threshold moves with them, so re-tune when real campaign data arrives.
- **Propensity, not uplift:** the model finds likely churners, not customers the offer will *persuade*. Some "sure things" and "lost causes" will be targeted.
- **Correlated features:** tenure, TotalCharges and avg spend are collinear, so individual SHAP attributions among them should be read as a group.

## Fairness considerations
`gender` and `SeniorCitizen` are model inputs. Because the action (an offer) is beneficial, using them is
lower-risk than in an adverse decision, but offer rates by group should be monitored. Dropping them
is a one-line change in `data.py` if policy requires it.
