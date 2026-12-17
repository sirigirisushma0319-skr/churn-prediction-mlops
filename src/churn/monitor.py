"""Data-drift monitoring using the Population Stability Index (PSI).

Rule of thumb: PSI < 0.1 stable, 0.1-0.25 moderate shift, > 0.25 significant.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

from .data import CATEGORICAL, NUMERIC

EPS = 1e-4


def _psi(expected: np.ndarray, actual: np.ndarray) -> float:
    e = np.clip(expected, EPS, None)
    a = np.clip(actual, EPS, None)
    return float(np.sum((a - e) * np.log(a / e)))


def build_reference_profile(df: pd.DataFrame, bins: int = 10) -> dict:
    """Summarise the training data so later batches can be compared against it."""
    profile: dict = {"numeric": {}, "categorical": {}}
    for col in NUMERIC:
        values = df[col].dropna().to_numpy(dtype=float)
        edges = np.unique(np.quantile(values, np.linspace(0, 1, bins + 1)))
        edges[0], edges[-1] = -np.inf, np.inf
        counts, _ = np.histogram(values, bins=edges)
        profile["numeric"][col] = {
            "edges": [None if np.isinf(e) else float(e) for e in edges],
            "proportions": (counts / counts.sum()).tolist(),
        }
    for col in CATEGORICAL:
        props = df[col].dropna().value_counts(normalize=True)
        profile["categorical"][col] = {str(k): float(v) for k, v in props.items()}
    return profile


def drift_report(profile: dict, current: pd.DataFrame) -> dict:
    """Compare a new batch of data to the reference profile."""
    features = {}
    for col, spec in profile["numeric"].items():
        edges = np.array([-np.inf if e is None and i == 0 else (np.inf if e is None else e)
                          for i, e in enumerate(spec["edges"])])
        values = current[col].dropna().to_numpy(dtype=float)
        counts, _ = np.histogram(values, bins=edges)
        actual = counts / max(counts.sum(), 1)
        features[col] = _psi(np.array(spec["proportions"]), actual)
    for col, ref in profile["categorical"].items():
        cats = sorted(set(ref) | set(current[col].dropna().astype(str).unique()))
        expected = np.array([ref.get(c, 0.0) for c in cats])
        actual = current[col].dropna().astype(str).value_counts(normalize=True)
        actual_arr = np.array([float(actual.get(c, 0.0)) for c in cats])
        features[col] = _psi(expected, actual_arr)

    def status(v: float) -> str:
        return "significant" if v > 0.25 else "moderate" if v > 0.10 else "stable"

    return {
        "n_rows": int(len(current)),
        "max_psi": max(features.values()),
        "features": {k: {"psi": round(v, 4), "status": status(v)} for k, v in features.items()},
        "drifted_features": [k for k, v in features.items() if v > 0.25],
        "retrain_recommended": any(v > 0.25 for v in features.values()),
    }


def load_profile(path: str | Path) -> dict:
    return json.loads(Path(path).read_text())


def main() -> None:
    """Demo: compare a drifted batch to the saved training profile."""
    from .data import generate_synthetic_churn

    profile = load_profile("models/reference_profile.json")
    report = drift_report(profile, generate_synthetic_churn(n=2000, seed=7, drift=True))
    Path("reports").mkdir(exist_ok=True)
    Path("reports/drift_report.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
