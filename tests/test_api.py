import pytest

pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402

from churn.train import run  # noqa: E402

PAYLOAD = {
    "tenure_months": 3, "monthly_charges": 95.0, "total_charges": 285.0,
    "num_support_tickets": 4, "contract": "month-to-month", "internet_service": "fiber",
    "payment_method": "electronic check", "tech_support": "no",
    "paperless_billing": "yes", "senior_citizen": "no",
}


@pytest.fixture(scope="module")
def client(tmp_path_factory):
    import os

    d = tmp_path_factory.mktemp("art")
    run(n_samples=1500, seed=3, model_dir=str(d), report_dir=str(d / "r"))
    os.environ["MODEL_PATH"] = str(d / "model.joblib")
    from churn.api import app

    with TestClient(app) as c:
        yield c


def test_health(client):
    assert client.get("/health").json() == {"status": "ok", "model_loaded": True}


def test_predict(client):
    r = client.post("/predict", json=PAYLOAD)
    assert r.status_code == 200
    assert 0 <= r.json()["churn_probability"] <= 1


def test_validation_error(client):
    bad = {**PAYLOAD, "contract": "lifetime"}
    assert client.post("/predict", json=bad).status_code == 422


def test_batch(client):
    r = client.post("/predict/batch", json=[PAYLOAD, PAYLOAD])
    assert len(r.json()) == 2
