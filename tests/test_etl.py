"""Tests for multi-source generation, schema validation, deduplication, imputation, and IQR capping."""

import pandas as pd
import pytest

from pulsedata.etl import run_etl, validate_schemas
from pulsedata.generator import generate_multisource_data


def test_etl_cleans_duplicates_missing_values_and_outliers():
    crm_df, ops_df = generate_multisource_data(n_rows=5_000, seed=7)
    clean_df, quality = run_etl(crm_df, ops_df)

    assert quality.clean_rows == 5_000
    assert quality.duplicates_removed > 0
    assert quality.missing_values_imputed > 0
    assert quality.outliers_capped > 0
    assert int(clean_df.isna().sum().sum()) == 0
    assert {"spend_per_session", "ticket_rate_per_month", "engagement_score"}.issubset(clean_df.columns)


def test_validate_schemas_rejects_missing_columns():
    bad_crm = pd.DataFrame({"customer_id": [1, 2]})
    good_ops = pd.DataFrame(
        {"customer_id": [1, 2], "sessions_30d": [5, 6], "support_tickets": [0, 1], "avg_latency_ms": [100, 110], "churned": [0, 1]}
    )
    with pytest.raises(ValueError, match="CRM dataset missing required columns"):
        validate_schemas(bad_crm, good_ops)
