"""Synthetic telecom-style churn data.

The data is generated, not real: it lets the whole pipeline run anywhere with no
downloads or licensing concerns. The generator deliberately includes messy
real-world traits: missing values, class imbalance, mixed types, and an
optional distribution shift used to demonstrate drift monitoring.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

NUMERIC = ["tenure_months", "monthly_charges", "total_charges", "num_support_tickets"]
CATEGORICAL = [
    "contract",
    "internet_service",
    "payment_method",
    "tech_support",
    "paperless_billing",
    "senior_citizen",
]
FEATURES = NUMERIC + CATEGORICAL
TARGET = "churn"

PAYMENT_METHODS = ["electronic check", "mailed check", "bank transfer", "credit card"]


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def generate_synthetic_churn(n: int = 5000, seed: int = 42, drift: bool = False) -> pd.DataFrame:
    """Generate a churn dataset.

    Args:
        n: number of customers.
        seed: RNG seed for reproducibility.
        drift: if True, shift the population (more month-to-month contracts,
            higher bills, newer customers) to simulate production drift.
    """
    rng = np.random.default_rng(seed)

    p_contract = [0.70, 0.18, 0.12] if drift else [0.55, 0.25, 0.20]
    contract = rng.choice(["month-to-month", "one-year", "two-year"], n, p=p_contract)
    internet = rng.choice(["dsl", "fiber", "none"], n, p=[0.30, 0.55, 0.15] if drift else [0.35, 0.45, 0.20])
    payment = rng.choice(PAYMENT_METHODS, n, p=[0.35, 0.20, 0.23, 0.22])
    tech = rng.choice(["yes", "no"], n, p=[0.4, 0.6])
    paperless = rng.choice(["yes", "no"], n, p=[0.6, 0.4])
    senior = rng.choice(["yes", "no"], n, p=[0.16, 0.84])

    tenure_scale = 9.0 if drift else 14.0
    tenure = np.clip(rng.gamma(2.0, tenure_scale, n), 1, 72).round()
    base_price = np.select([internet == "none", internet == "dsl"], [20.0, 50.0], default=80.0)
    monthly = base_price + rng.normal(0, 8, n) + (tech == "yes") * 5 + (15 if drift else 0)
    monthly = np.clip(monthly, 18, 140).round(2)
    total = (monthly * tenure * rng.normal(1.0, 0.03, n)).round(2)
    tickets = rng.poisson(np.where(tech == "yes", 0.8, 1.6))

    logit = (
        -2.0
        + 1.3 * (contract == "month-to-month")
        - 1.1 * (contract == "two-year")
        - 0.035 * tenure
        + 0.015 * (monthly - 65)
        + 0.25 * tickets
        + 0.5 * (internet == "fiber")
        - 0.4 * (tech == "yes")
        + 0.35 * (payment == "electronic check")
        + 0.3 * (senior == "yes")
        + 0.15 * (paperless == "yes")
    )
    churn = (rng.random(n) < _sigmoid(logit)).astype(int)

    df = pd.DataFrame(
        {
            "customer_id": [f"C{i:06d}" for i in range(n)],
            "tenure_months": tenure,
            "monthly_charges": monthly,
            "total_charges": total,
            "num_support_tickets": tickets,
            "contract": contract,
            "internet_service": internet,
            "payment_method": payment,
            "tech_support": tech,
            "paperless_billing": paperless,
            "senior_citizen": senior,
            TARGET: churn,
        }
    )

    # Inject realistic missingness.
    df.loc[rng.random(n) < 0.03, "total_charges"] = np.nan
    df.loc[rng.random(n) < 0.02, "payment_method"] = None
    return df
