import numpy as np
import pandas as pd
import pytest

from churn.data import FEATURES, TARGET, generate_synthetic_churn
from churn.evaluate import choose_threshold
from churn.features import build_preprocessor
from churn.monitor import build_reference_profile, drift_report
from churn.predict import score


@pytest.fixture(scope="module")
def df():
    return generate_synthetic_churn(n=1500, seed=1)


def test_data_is_reproducible_and_imbalanced(df):
    again = generate_synthetic_churn(n=1500, seed=1)
    pd.testing.assert_frame_equal(df, again)
    assert 0.1 < df[TARGET].mean() < 0.5
    assert df["total_charges"].isna().any()


def test_preprocessor_handles_missing_and_unseen_categories(df):
    prep = build_preprocessor().fit(df[FEATURES])
    row = df[FEATURES].head(3).copy()
    row["contract"] = "brand-new-contract"
    row["total_charges"] = np.nan
    out = prep.transform(row)
    assert not np.isnan(out.toarray() if hasattr(out, "toarray") else out).any()


def test_threshold_prefers_recall_when_misses_are_costly():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 2000)
    p = np.clip(y * 0.3 + rng.random(2000) * 0.7, 0, 1)
    t_costly, _ = choose_threshold(y, p, cost_fn=10, cost_fp=1)
    t_equal, _ = choose_threshold(y, p, cost_fn=1, cost_fp=1)
    assert t_costly <= t_equal


def test_drift_detects_shift_and_ignores_same_distribution(df):
    profile = build_reference_profile(df)
    same = drift_report(profile, generate_synthetic_churn(n=1500, seed=99))
    shifted = drift_report(profile, generate_synthetic_churn(n=1500, seed=99, drift=True))
    assert not same["retrain_recommended"]
    assert shifted["retrain_recommended"]
    assert "monthly_charges" in shifted["drifted_features"]


def test_train_and_score_end_to_end(tmp_path):
    from churn.predict import load_model
    from churn.train import run

    results = run(n_samples=1500, seed=3, model_dir=str(tmp_path / "m"), report_dir=str(tmp_path / "r"))
    base = results["leaderboard"]["baseline_majority"]["cv_roc_auc_mean"]
    assert results["leaderboard"][results["selected_model"]]["cv_roc_auc_mean"] > base + 0.1
    artifact = load_model(tmp_path / "m" / "model.joblib")
    sample = generate_synthetic_churn(n=5, seed=5)[FEATURES]
    preds = score(artifact, sample)
    assert len(preds) == 5
    assert all(0 <= p["churn_probability"] <= 1 for p in preds)


def test_score_rejects_missing_columns():
    with pytest.raises(ValueError):
        score({"pipeline": None, "metadata": {"threshold": 0.5}}, [{"tenure_months": 1}])
