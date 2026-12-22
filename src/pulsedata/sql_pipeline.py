"""SQLite analytical pipeline joining structured telemetry with unstructured notes via SQL CTEs and windows."""

from __future__ import annotations

import sqlite3
from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd


@dataclass(frozen=True)
class SQLDatasetSummary:
    total_sql_rows: int
    high_risk_note_rows: int
    avg_region_churn_rate: float
    top_risk_region: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def build_sql_feature_dataset(
    clean_df: pd.DataFrame,
    max_rows: int = 25_000,
) -> tuple[pd.DataFrame, SQLDatasetSummary]:
    """Ingests structured customer data and unstructured support notes into SQLite and builds SQL features."""
    sample_df = clean_df.head(max_rows).copy()

    # Deterministic unstructured support/merchant review notes paired with structured telemetry
    notes = []
    for tickets, spend, lat in zip(
        sample_df["support_tickets"],
        sample_df["monthly_spend"],
        sample_df["avg_latency_ms"],
    ):
        if tickets >= 4 or lat >= 210:
            notes.append("Escalated payout delay and high retry latency; requested dispute escalation.")
        elif spend >= 200:
            notes.append("Verified high-volume merchant account; smooth settlement and fast checkout.")
        else:
            notes.append("Routine account activity; standard settlement cycle.")

    notes_df = pd.DataFrame(
        {
            "customer_id": sample_df["customer_id"].to_numpy(),
            "support_note": notes,
        }
    )

    conn = sqlite3.connect(":memory:")
    try:
        sample_df[
            [
                "customer_id",
                "plan_tier",
                "region",
                "tenure_months",
                "monthly_spend",
                "support_tickets",
                "avg_latency_ms",
                "engagement_score",
                "churned",
            ]
        ].to_sql("customer_telemetry", conn, index=False, if_exists="replace")
        notes_df.to_sql("unstructured_notes", conn, index=False, if_exists="replace")

        query = """
        WITH joined AS (
            SELECT
                c.customer_id,
                c.plan_tier,
                c.region,
                c.tenure_months,
                c.monthly_spend,
                c.support_tickets,
                c.avg_latency_ms,
                c.engagement_score,
                c.churned,
                n.support_note,
                CASE
                    WHEN LOWER(n.support_note) LIKE '%dispute%' OR LOWER(n.support_note) LIKE '%escalated%'
                    THEN 1 ELSE 0
                END AS note_escalation_flag
            FROM customer_telemetry c
            INNER JOIN unstructured_notes n
                ON c.customer_id = n.customer_id
        ),
        enriched AS (
            SELECT
                *,
                ROUND(AVG(monthly_spend) OVER (PARTITION BY region), 2) AS region_avg_spend,
                ROUND(AVG(CAST(churned AS REAL)) OVER (PARTITION BY region), 4) AS region_churn_rate,
                RANK() OVER (PARTITION BY plan_tier ORDER BY monthly_spend DESC) AS tier_spend_rank
            FROM joined
        )
        SELECT * FROM enriched
        """
        sql_df = pd.read_sql_query(query, conn)
    finally:
        conn.close()

    region_stats = sql_df.groupby("region")["region_churn_rate"].mean()
    top_region = str(region_stats.idxmax()) if not region_stats.empty else "unknown"
    summary = SQLDatasetSummary(
        total_sql_rows=len(sql_df),
        high_risk_note_rows=int(sql_df["note_escalation_flag"].sum()),
        avg_region_churn_rate=round(float(sql_df["churned"].mean()), 4),
        top_risk_region=top_region,
    )
    return sql_df, summary
