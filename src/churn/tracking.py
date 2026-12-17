"""Experiment tracking.

Uses MLflow when it is installed; otherwise falls back to plain JSON run files
under ``runs/`` so the project works with a minimal install.
"""

from __future__ import annotations

import json
import time
import uuid
from pathlib import Path


def log_run(name: str, params: dict, metrics: dict, artifacts: list[str] | None = None,
            runs_dir: str | Path = "runs") -> str:
    artifacts = artifacts or []
    try:
        import mlflow  # type: ignore

        mlflow.set_experiment("churn-prediction")
        with mlflow.start_run(run_name=name) as run:
            mlflow.log_params({k: str(v) for k, v in params.items()})
            mlflow.log_metrics({k: v for k, v in metrics.items() if isinstance(v, (int, float))})
            for a in artifacts:
                if Path(a).exists():
                    mlflow.log_artifact(a)
            return run.info.run_id
    except ImportError:
        run_id = uuid.uuid4().hex[:12]
        out = Path(runs_dir) / run_id
        out.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": run_id,
            "name": name,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "params": params,
            "metrics": metrics,
            "artifacts": artifacts,
        }
        (out / "run.json").write_text(json.dumps(record, indent=2, default=str))
        return run_id
