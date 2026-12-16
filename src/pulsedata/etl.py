"""High-speed Pandas & NumPy ETL pipeline: schema validation, dedup, imputation, and IQR filtering."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd

REQUIRED_CRM_COLS = {"customer_id", "plan_tier", "region", "tenure_months", "monthly_spend"}
REQUIRED_OPS_COLS = {"customer_id", "sessions_30d", "support_tickets", "avg_latency_ms", "churned"}


@dataclass
class QualityReport:
    raw_crm_rows: int
    raw_ops_rows: int
    duplicates_removed: int
    missing_values_imputed: int
    outliers_capped: int
    clean_rows: int
    churn_rate: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def validate_schemas(crm_df: pd.DataFrame, ops_df: pd.DataFrame) -> None:
    missing_crm = REQUIRED_CRM_COLS - set(crm_df.columns)
    if missing_crm:
        raise ValueError(f"CRM dataset missing required columns: {sorted(missing_crm)}")
    missing_ops = REQUIRED_OPS_COLS - set(ops_df.columns)
    if missing_ops:
        raise ValueError(f"Operational dataset missing required columns: {sorted(missing_ops)}")


def _cap_iqr_outliers(series: pd.Series, factor: float = 1.5) -> tuple[pd.Series, int]:
    q1 = float(series.quantile(0.25))
    q3 = float(series.quantile(0.75))
    iqr = q3 - q1
    if iqr <= 0:
        return series, 0
    lower = max(0.0, q1 - factor * iqr)
    upper = q3 + factor * iqr
    mask = (series < lower) | (series > upper)
    capped = series.clip(lower=lower, upper=upper)
    return capped, int(mask.sum())


def run_etl(crm_df: pd.DataFrame, ops_df: pd.DataFrame) -> tuple[pd.DataFrame, QualityReport]:
    """Cleans, joins, imputes, caps outliers, and engineers features across CRM and operational logs."""
    validate_schemas(crm_df, ops_df)
    raw_crm_rows = len(crm_df)
    raw_ops_rows = len(ops_df)

    crm_dedup = crm_df.drop_duplicates(subset=["customer_id"], keep="first")
    ops_dedup = ops_df.drop_duplicates(subset=["customer_id"], keep="first")
    duplicates_removed = (raw_crm_rows - len(crm_dedup)) + (raw_ops_rows - len(ops_dedup))

    merged = crm_dedup.merge(ops_dedup, on="customer_id", how="inner")

    numeric_cols = ["tenure_months", "monthly_spend", "sessions_30d", "support_tickets", "avg_latency_ms"]
    categorical_cols = ["plan_tier", "region"]

    missing_before = int(merged[numeric_cols + categorical_cols].isna().sum().sum())

    for col in numeric_cols:
        median_val = float(merged[col].median())
        merged[col] = merged[col].fillna(median_val)

    for col in categorical_cols:
        mode_series = merged[col].mode(dropna=True)
        fill_val = str(mode_series.iloc[0]) if not mode_series.empty else "unknown"
        merged[col] = merged[col].fillna(fill_val).astype(str)

    outliers_capped = 0
    for col in ["monthly_spend", "support_tickets", "avg_latency_ms"]:
        merged[col], count = _cap_iqr_outliers(merged[col], factor=2.0)
        outliers_capped += count

    # Vectorized feature engineering
    merged["spend_per_session"] = np.round(
        merged["monthly_spend"] / np.maximum(merged["sessions_30d"], 1.0), 2
    )
    merged["ticket_rate_per_month"] = np.round(
        merged["support_tickets"] / np.maximum(merged["tenure_months"], 1.0), 3
    )
    merged["engagement_score"] = np.round(
        (merged["sessions_30d"] / (merged["support_tickets"] + 1.0)) * np.log1p(merged["tenure_months"]), 3
    )

    report = QualityReport(
        raw_crm_rows=raw_crm_rows,
        raw_ops_rows=raw_ops_rows,
        duplicates_removed=duplicates_removed,
        missing_values_imputed=missing_before,
        outliers_capped=outliers_capped,
        clean_rows=len(merged),
        churn_rate=round(float(merged["churned"].mean()), 4),
    )
    return merged, report
