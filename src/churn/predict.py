"""Inference helpers shared by the API and batch scoring."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from .data import FEATURES

DEFAULT_MODEL_PATH = Path("models/model.joblib")


def load_model(path: str | Path = DEFAULT_MODEL_PATH) -> dict:
    return joblib.load(path)


def score(artifact: dict, records: list[dict] | pd.DataFrame) -> list[dict]:
    """Return churn probability and a thresholded decision for each record."""
    df = records if isinstance(records, pd.DataFrame) else pd.DataFrame(records)
    missing = [c for c in FEATURES if c not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")
    proba = artifact["pipeline"].predict_proba(df[FEATURES])[:, 1]
    threshold = artifact["metadata"]["threshold"]
    return [
        {"churn_probability": round(float(p), 4), "will_churn": bool(p >= threshold)}
        for p in proba
    ]


def main() -> None:
    """Batch scoring: python -m churn.predict input.csv output.csv"""
    import sys

    src, dst = sys.argv[1], sys.argv[2]
    df = pd.read_csv(src)
    results = pd.DataFrame(score(load_model(), df))
    pd.concat([df.reset_index(drop=True), results], axis=1).to_csv(dst, index=False)
    print(f"Scored {len(df)} rows -> {dst}")


if __name__ == "__main__":
    main()
