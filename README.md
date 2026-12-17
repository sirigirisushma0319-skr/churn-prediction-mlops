# Churn Prediction: an end-to-end ML workflow

[![CI](https://github.com/sirigirisushma0319-skr/churn-prediction-mlops/actions/workflows/ci.yml/badge.svg)](https://github.com/sirigirisushma0319-skr/churn-prediction-mlops/actions)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)

A portfolio project that covers the full machine learning lifecycle on a customer-churn problem: data preparation, model benchmarking, **cost-based threshold selection**, experiment tracking, a **FastAPI** inference service, **Docker** packaging, **drift monitoring**, tests and CI.

> **Data note:** the dataset is synthetic (generated in `src/churn/data.py`) so the project runs anywhere with no downloads. It includes missing values, class imbalance, mixed feature types and an optional distribution shift. Because the labels are generated from a logistic relationship, logistic regression winning is expected; on real data I would expect the gradient-boosted models to compete.

## Results (hold-out test set, 1,200 customers, 19% churn rate)

| Model | 5-fold CV ROC-AUC |
|---|---|
| Majority-class baseline | 0.500 |
| **Logistic regression (selected)** | **0.783 ± 0.021** |
| Random forest | 0.769 ± 0.026 |
| Hist. gradient boosting | 0.760 ± 0.024 |

| Metric on hold-out | Threshold 0.5 | Cost-based threshold (0.52) |
|---|---|---|
| ROC-AUC | 0.808 | 0.808 |
| Recall | 0.78 | 0.76 |
| Precision | 0.38 | 0.39 |
| F1 | 0.51 | 0.52 |

Top drivers by permutation importance: contract type, monthly charges, tenure.

<p>
<img src="reports/figures/roc_curve.png" width="32%">
<img src="reports/figures/pr_curve.png" width="32%">
<img src="reports/figures/confusion_matrix.png" width="32%">
</p>

Exact numbers are regenerated into `reports/metrics.json` on each `make train`.

## Design decisions worth a look

- **No training-serving skew.** Imputation, scaling and encoding live inside one scikit-learn `Pipeline` that is saved and served as a single artifact. Unseen categories and missing values are handled and unit-tested.
- **Threshold chosen on business cost, not 0.5.** A missed churner costs more than a wasted retention offer (default ratio 5:1, configurable with `--cost-fn/--cost-fp`). The threshold is tuned on out-of-fold training predictions, so the test set is touched exactly once.
- **Honest benchmarking.** Every candidate gets identical preprocessing and CV folds, and must beat a majority-class baseline (asserted in tests).
- **Experiment tracking.** Logs to MLflow when installed, otherwise to JSON files under `runs/`.
- **Drift monitoring.** Population Stability Index per feature against a saved training profile, with a retrain recommendation. `make drift` scores a simulated shifted batch and flags `monthly_charges` and `tenure_months`.
- **Documentation.** See [`docs/MODEL_CARD.md`](docs/MODEL_CARD.md) for assumptions, limitations and retraining triggers.

## Quick start

```bash
pip install -e ".[serve,dev]"      # add ",extras" for XGBoost + MLflow
make train                          # trains, evaluates, saves models/ and reports/
make test
make drift                          # drift report on a shifted batch
make serve                          # API at http://localhost:8000/docs
```

Example request:

```bash
curl -X POST localhost:8000/predict -H "Content-Type: application/json" -d '{
  "tenure_months": 3, "monthly_charges": 95, "total_charges": 285,
  "num_support_tickets": 4, "contract": "month-to-month", "internet_service": "fiber",
  "payment_method": "electronic check", "tech_support": "no",
  "paperless_billing": "yes", "senior_citizen": "no"}'
# -> {"churn_probability": <float 0-1>, "will_churn": <bool>}
```

Docker: `docker build -t churn-api . && docker run -p 8000:8000 churn-api`

## Project layout

```
src/churn/
  data.py       synthetic data generator (with drift switch)
  features.py   preprocessing pipeline
  train.py      benchmark, select, threshold, evaluate, save
  evaluate.py   metrics, cost-based threshold, plots
  tracking.py   MLflow / JSON experiment logging
  monitor.py    PSI drift detection
  predict.py    inference + batch scoring CLI
  api.py        FastAPI service (/predict, /predict/batch, /health, /model-info)
tests/          pipeline, threshold, drift and API tests
```

## Author

Sirigiri Sushma Sri, AI / Machine Learning Engineer. [GitHub](https://github.com/sirigirisushma0319-skr)
