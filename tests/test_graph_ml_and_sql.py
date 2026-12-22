"""Tests for SQL structured/unstructured feature store and Graph ML risk ablation."""

from pulsedata.etl import run_etl
from pulsedata.generator import generate_multisource_data
from pulsedata.graph_ml import run_graph_ml_ablation
from pulsedata.sql_pipeline import build_sql_feature_dataset


def test_sql_feature_dataset_joins_structured_and_unstructured_notes():
    crm_df, ops_df = generate_multisource_data(n_rows=1_500, seed=5)
    clean_df, _ = run_etl(crm_df, ops_df)
    sql_df, summary = build_sql_feature_dataset(clean_df, max_rows=1_000)

    assert summary.total_sql_rows == 1_000
    assert summary.high_risk_note_rows > 0
    assert {"region_avg_spend", "region_churn_rate", "tier_spend_rank", "note_escalation_flag"}.issubset(
        sql_df.columns
    )


def test_graph_ml_ablation_lifts_fraud_detection_over_tabular_baseline():
    res = run_graph_ml_ablation(n_tx=3_000, seed=42)
    assert res.transactions_evaluated == 3_000
    assert res.graph_ml_roc_auc > res.tabular_roc_auc
    assert res.graph_ml_pr_auc > res.tabular_pr_auc
    assert res.scoring_latency_ms > 0.0
    assert 0.0 <= res.fairness_max_accuracy_gap <= 0.25
    assert res.recommendation_hit_rate_at_2 >= 0.40
