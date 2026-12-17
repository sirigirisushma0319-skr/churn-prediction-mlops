"""Train, compare, select, and save the churn model.

    python -m churn.train

Steps: generate data -> stratified split -> benchmark baseline vs. candidate
models with cross-validation -> pick the best -> choose a cost-based operating
threshold from out-of-fold predictions -> evaluate once on the hold-out set ->
save model, metrics, plots, and a drift reference profile.
"""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path

import joblib
import numpy as np
import sklearn
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_predict, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline

from .data import FEATURES, TARGET, generate_synthetic_churn
from .evaluate import choose_threshold, classification_metrics, save_plots
from .features import build_preprocessor
from .monitor import build_reference_profile
from .tracking import log_run


def candidate_models(seed: int) -> dict:
    models = {
        "baseline_majority": DummyClassifier(strategy="prior"),
        "logistic_regression": LogisticRegression(max_iter=1000, class_weight="balanced"),
        "random_forest": RandomForestClassifier(
            n_estimators=300, min_samples_leaf=5, class_weight="balanced", n_jobs=-1, random_state=seed
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            learning_rate=0.05, max_depth=4, max_iter=250, random_state=seed
        ),
    }
    try:  # optional: used automatically when installed
        from xgboost import XGBClassifier  # type: ignore

        models["xgboost"] = XGBClassifier(
            n_estimators=300, learning_rate=0.05, max_depth=4, subsample=0.9,
            eval_metric="logloss", random_state=seed,
        )
    except ImportError:
        pass
    return models


def run(n_samples: int = 6000, seed: int = 42, cost_fn: float = 5.0, cost_fp: float = 1.0,
        model_dir: str = "models", report_dir: str = "reports") -> dict:
    df = generate_synthetic_churn(n=n_samples, seed=seed)
    X, y = df[FEATURES], df[TARGET]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=seed
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    # 1) Benchmark every candidate with identical preprocessing and folds.
    leaderboard = {}
    for name, estimator in candidate_models(seed).items():
        pipe = Pipeline([("prep", build_preprocessor()), ("model", estimator)])
        scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="roc_auc")
        leaderboard[name] = {"cv_roc_auc_mean": float(scores.mean()), "cv_roc_auc_std": float(scores.std())}
        print(f"{name:26s} CV ROC-AUC = {scores.mean():.4f} +/- {scores.std():.4f}")

    best_name = max(leaderboard, key=lambda k: leaderboard[k]["cv_roc_auc_mean"])
    print(f"Selected model: {best_name}")
    best = Pipeline([("prep", build_preprocessor()), ("model", candidate_models(seed)[best_name])])

    # 2) Choose the threshold from out-of-fold predictions (never the test set).
    oof = cross_val_predict(best, X_train, y_train, cv=cv, method="predict_proba")[:, 1]
    threshold, _ = choose_threshold(y_train, oof, cost_fn=cost_fn, cost_fp=cost_fp)

    # 3) Fit on all training data, evaluate once on the untouched hold-out set.
    best.fit(X_train, y_train)
    proba = best.predict_proba(X_test)[:, 1]
    test_metrics = classification_metrics(y_test, proba, threshold)
    default_metrics = classification_metrics(y_test, proba, 0.5)
    print("Hold-out metrics:", json.dumps(test_metrics, indent=2))

    # 4) Explainability: permutation importance on the hold-out set.
    imp = permutation_importance(best, X_test, y_test, scoring="roc_auc", n_repeats=5, random_state=seed)
    importances = dict(sorted(zip(FEATURES, imp.importances_mean.round(4).tolist()), key=lambda kv: -kv[1]))

    # 5) Persist artifacts.
    Path(model_dir).mkdir(parents=True, exist_ok=True)
    Path(report_dir).mkdir(parents=True, exist_ok=True)
    metadata = {
        "model_name": best_name,
        "threshold": threshold,
        "features": FEATURES,
        "sklearn_version": sklearn.__version__,
        "python_version": platform.python_version(),
        "training_rows": int(len(X_train)),
        "cost_ratio_fn_to_fp": cost_fn / cost_fp,
    }
    joblib.dump({"pipeline": best, "metadata": metadata}, Path(model_dir) / "model.joblib")
    (Path(model_dir) / "reference_profile.json").write_text(json.dumps(build_reference_profile(X_train), indent=2))

    results = {
        "selected_model": best_name,
        "leaderboard": leaderboard,
        "holdout_metrics_at_cost_threshold": test_metrics,
        "holdout_metrics_at_0.5": default_metrics,
        "permutation_importance_roc_auc": importances,
        "class_balance_positive_rate": float(y.mean()),
        "n_samples": n_samples,
        "seed": seed,
    }
    metrics_path = Path(report_dir) / "metrics.json"
    metrics_path.write_text(json.dumps(results, indent=2))
    figures = save_plots(best, X_test, y_test, threshold, Path(report_dir) / "figures")

    run_id = log_run(
        name=best_name,
        params={"model": best_name, "seed": seed, "n_samples": n_samples, "cost_fn": cost_fn, "cost_fp": cost_fp},
        metrics={**test_metrics, **{f"cv_{k}": v["cv_roc_auc_mean"] for k, v in leaderboard.items()}},
        artifacts=[str(metrics_path), *figures],
    )
    print(f"Logged run {run_id}. Model saved to {model_dir}/model.joblib")
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-samples", type=int, default=6000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--cost-fn", type=float, default=5.0, help="relative cost of a missed churner")
    ap.add_argument("--cost-fp", type=float, default=1.0, help="relative cost of a wasted retention offer")
    args = ap.parse_args()
    np.random.seed(args.seed)
    run(args.n_samples, args.seed, args.cost_fn, args.cost_fp)


if __name__ == "__main__":
    main()
