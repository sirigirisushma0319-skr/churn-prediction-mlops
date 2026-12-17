"""Metrics, business-cost threshold selection, and plots."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    PrecisionRecallDisplay,
    RocCurveDisplay,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


def classification_metrics(y_true, proba, threshold: float = 0.5) -> dict:
    pred = (np.asarray(proba) >= threshold).astype(int)
    return {
        "roc_auc": float(roc_auc_score(y_true, proba)),
        "pr_auc": float(average_precision_score(y_true, proba)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "threshold": float(threshold),
    }


def choose_threshold(y_true, proba, cost_fn: float = 5.0, cost_fp: float = 1.0) -> tuple[float, float]:
    """Pick the probability threshold that minimises expected business cost.

    A missed churner (false negative) loses a customer; a false alarm (false
    positive) wastes a retention offer. Costs are relative, so the default says
    "losing a customer is 5x worse than a wasted offer".

    Returns (threshold, total_cost_at_threshold).
    """
    y = np.asarray(y_true)
    p = np.asarray(proba)
    best_t, best_cost = 0.5, np.inf
    for t in np.linspace(0.05, 0.95, 91):
        pred = p >= t
        fn = int(((~pred) & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        cost = cost_fn * fn + cost_fp * fp
        if cost < best_cost:
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost


def save_plots(model, X_test, y_test, threshold: float, out_dir: str | Path) -> list[str]:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    proba = model.predict_proba(X_test)[:, 1]
    paths = []

    fig, ax = plt.subplots(figsize=(5, 4))
    RocCurveDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title("ROC curve (hold-out test set)")
    paths.append(out / "roc_curve.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5, 4))
    PrecisionRecallDisplay.from_predictions(y_test, proba, ax=ax)
    ax.set_title("Precision-recall curve")
    paths.append(out / "pr_curve.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(4.5, 4))
    ConfusionMatrixDisplay.from_predictions(
        y_test, (proba >= threshold).astype(int), ax=ax, colorbar=False
    )
    ax.set_title(f"Confusion matrix @ threshold {threshold:.2f}")
    paths.append(out / "confusion_matrix.png")
    fig.tight_layout()
    fig.savefig(paths[-1], dpi=130)
    plt.close(fig)

    return [str(p) for p in paths]
