"""Reproducible multi-source dataset generator (CRM profiles + operational logs)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def generate_multisource_data(
    n_rows: int = 500_000,
    seed: int = 42,
    duplicate_frac: float = 0.015,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates CRM customer profiles and operational usage logs with realistic anomalies."""
    rng = np.random.default_rng(seed)

    customer_ids = np.arange(1, n_rows + 1, dtype=np.int64)
    plans = rng.choice(["starter", "growth", "enterprise", None], size=n_rows, p=[0.42, 0.36, 0.19, 0.03])
    regions = rng.choice(["apac", "emea", "amer", "latam"], size=n_rows, p=[0.32, 0.25, 0.33, 0.10])
    tenure_months = rng.integers(1, 60, size=n_rows).astype(np.float64)
    monthly_spend = np.round(rng.gamma(shape=3.2, scale=42.0, size=n_rows), 2)

    # Inject missing values & negative/extreme spend anomalies
    miss_tenure = rng.random(n_rows) < 0.04
    miss_spend = rng.random(n_rows) < 0.03
    outlier_spend = rng.random(n_rows) < 0.008
    tenure_months[miss_tenure] = np.nan
    monthly_spend[miss_spend] = np.nan
    monthly_spend[outlier_spend] *= 18.0

    crm_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "plan_tier": plans,
            "region": regions,
            "tenure_months": tenure_months,
            "monthly_spend": monthly_spend,
        }
    )

    # Operational telemetry table
    sessions_30d = rng.poisson(lam=18.0, size=n_rows).astype(np.float64)
    support_tickets = rng.poisson(lam=1.4, size=n_rows).astype(np.float64)
    avg_latency_ms = np.round(rng.normal(loc=145.0, scale=38.0, size=n_rows), 1)
    avg_latency_ms = np.clip(avg_latency_ms, 20.0, None)

    miss_sess = rng.random(n_rows) < 0.03
    outlier_tickets = rng.random(n_rows) < 0.006
    sessions_30d[miss_sess] = np.nan
    support_tickets[outlier_tickets] = rng.integers(25, 60, size=int(outlier_tickets.sum())).astype(np.float64)

    # True underlying churn propensity from tenure, tickets, latency, and sessions
    eff_tenure = np.where(np.isnan(tenure_months), 18.0, tenure_months)
    eff_sess = np.where(np.isnan(sessions_30d), 15.0, sessions_30d)
    logit = (
        -1.25
        + 0.72 * support_tickets
        - 0.048 * eff_tenure
        - 0.075 * eff_sess
        + 0.012 * (avg_latency_ms - 140.0)
    )
    prob = 1.0 / (1.0 + np.exp(-np.clip(logit, -15.0, 15.0)))
    churned = (rng.random(n_rows) < prob).astype(np.int8)

    ops_df = pd.DataFrame(
        {
            "customer_id": customer_ids,
            "sessions_30d": sessions_30d,
            "support_tickets": support_tickets,
            "avg_latency_ms": avg_latency_ms,
            "churned": churned,
        }
    )

    # Inject realistic duplicate rows into CRM
    n_dups = int(n_rows * duplicate_frac)
    if n_dups > 0:
        dup_sample = crm_df.iloc[:n_dups].copy()
        crm_df = pd.concat([crm_df, dup_sample], ignore_index=True)

    return crm_df, ops_df
