# churn-retention-ml

[![CI](https://github.com/cheeliamithkumar/churn-retention-ml/actions/workflows/ci.yml/badge.svg)](https://github.com/cheeliamithkumar/churn-retention-ml/actions/workflows/ci.yml)

Predicting which telecom customers are about to churn, and deciding who should actually get a
retention offer based on expected profit instead of a default 0.5 cutoff. The model is served
through a small FastAPI service that returns a churn probability and the main reasons behind it.

**Live demo:** https://cheeliamithkumar.github.io/churn-retention-ml/ (runs in the browser, no server)

Dataset: [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) (7,043 customers, about 26.5% churned).

## Results

Evaluated once on a held-out test set of 1,409 customers:

| Strategy | Expected profit |
|---|---:|
| Target customers above the model threshold | $52,164 |
| Send the offer to everyone | $27,524 |
| Random customers, same number of offers | $12,770 |
| Perfect knowledge of who churns (upper bound) | $79,274 |

So targeting with the model roughly doubles the profit of a blanket campaign. Other numbers:

- ROC AUC 0.845, PR AUC 0.654, Brier score 0.136
- The top 20% highest-risk customers contain about half of all churners
- API latency around 55 ms for a single customer (including SHAP reasons), about 110 ms for a batch of 1,000

![profit curve](reports/figures/profit_curve.png)

## How the threshold is picked

A retention offer isn't free, so predicting churn well is only half the problem. I set up a
simple profit model (values in `config.yaml`):

- each offer costs $50
- if a customer who was going to churn gets the offer, there's a 30% chance they stay
- a customer who stays is worth 12 months of their monthly bill

Expected profit is computed for every threshold from 0 to 1 using out-of-fold predictions on the
training set, and the best one (0.22) is then applied to the test set. These numbers are
assumptions, so the threshold should be re-tuned once real campaign results exist.

## What I found in the data

![churn by segment](reports/figures/churn_by_segment.png)

- Contract type matters most: 43% churn on month-to-month vs 3% on two-year contracts.
- New customers are the riskiest. Over half of customers in their first 6 months leave.
- Fiber optic customers churn at 42%, more than double DSL, even though they pay more. That
  looks like a price/quality problem worth digging into.
- Customers with tech support or online security churn less.

![shap](reports/figures/shap_summary.png)

## Modelling

Compared with 5-fold stratified CV on the training set:

| Model | ROC AUC | PR AUC | Log loss |
|---|---|---|---|
| Baseline (predict the churn rate) | 0.500 | 0.265 | 0.579 |
| Logistic regression | 0.847 ± 0.011 | 0.662 | 0.414 |
| LightGBM | 0.845 ± 0.010 | 0.659 | 0.418 |
| Random forest | 0.842 ± 0.009 | 0.657 | 0.420 |

I expected LightGBM to win, but logistic regression was slightly better on log loss and about the
same on AUC, so I went with it since it's simpler and easier to explain. The final model is
calibrated with `CalibratedClassifierCV` (sigmoid) because the profit calculation relies on the
probabilities being realistic, not just on the ranking.

Some details:
- Feature engineering is a sklearn transformer inside the pipeline, so CV folds don't leak.
- Added features: number of add-on services, average historical spend, the gap between the
  current bill and that average, a new-customer flag, an auto-pay flag, and fiber-without-tech-support.
- 11 rows have a blank `TotalCharges`. They all have tenure 0 (not billed yet), so I set them to 0.
- The test set is only used for the final evaluation.

## API

```bash
make serve    # docs at http://localhost:8000/docs
```

```bash
curl -X POST localhost:8000/predict -H 'Content-Type: application/json' -d '{
  "customerID":"7590-VHVEG","gender":"Female","SeniorCitizen":0,"Partner":"Yes","Dependents":"No",
  "tenure":1,"PhoneService":"No","MultipleLines":"No phone service","InternetService":"DSL",
  "OnlineSecurity":"No","OnlineBackup":"Yes","DeviceProtection":"No","TechSupport":"No",
  "StreamingTV":"No","StreamingMovies":"No","Contract":"Month-to-month","PaperlessBilling":"Yes",
  "PaymentMethod":"Electronic check","MonthlyCharges":29.85,"TotalCharges":29.85}'
```

Response:

```json
{
  "customerID": "7590-VHVEG",
  "churn_probability": 0.6369,
  "risk_tier": "high",
  "target_for_offer": true,
  "expected_offer_value": 18.44,
  "top_reasons": [
    {"feature": "tenure", "impact": 0.7819},
    {"feature": "is_new_customer", "impact": 0.6031},
    {"feature": "Contract_Month-to-month", "impact": 0.299}
  ]
}
```

Endpoints: `GET /health`, `POST /predict`, `POST /predict/batch` (up to 1,000 customers).
Bad input like an unknown contract type or duplicate IDs returns a 422.

## Running it

```bash
make install   # dependencies
make train     # downloads the data, trains, writes reports/ and models/
make test
make serve
```

With Docker (train first so the model file exists):

```bash
docker build -t churn-retention-api .
docker run -p 8000:8000 churn-retention-api
```

To score a CSV: `make score IN=customers.csv OUT=scored.csv`

### Demo page

`docs/` is a static page hosted on GitHub Pages. Since the final model is linear,
`make web` exports its weights to `docs/model.json` and `docs/scorer.js` reproduces the
prediction in JavaScript (a test checks the exported weights match the Python model).
To preview locally: `python -m http.server -d docs`.

## Layout

```
config.yaml          settings and profit assumptions
src/churn/
  data.py            loading, cleaning, schema checks
  features.py        feature engineering
  models.py          candidate pipelines
  evaluate.py        metrics, profit calculation, lift table
  explain.py         SHAP (global + per customer)
  train.py           training script
  predict.py         batch scoring
  api.py             FastAPI app
  export_web.py      exports the model for the demo page
  plots.py           figures
docs/                demo page (GitHub Pages)
tests/
reports/             metrics.json, lift_table.csv, figures
MODEL_CARD.md        intended use and limitations
```

## Limitations / ideas

- The data is a single snapshot, so there's no way to test on a later time period.
- This predicts who will churn, not who the offer will actually change. An uplift model would
  be better but needs data from a real campaign with a control group.
- Would like to add drift monitoring and try survival analysis to predict *when* customers leave.
