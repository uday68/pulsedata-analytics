"""Tests for Scikit-learn churn cross-validation, feature importance, and KMeans segmentation."""

from pulsedata.etl import run_etl
from pulsedata.generator import generate_multisource_data
from pulsedata.modeling import FEATURE_COLUMNS, train_and_evaluate


def test_churn_models_and_kmeans_segmentation():
    crm_df, ops_df = generate_multisource_data(n_rows=4_000, seed=11)
    clean_df, _ = run_etl(crm_df, ops_df)
    scored_df, results = train_and_evaluate(clean_df, n_clusters=4, cv_folds=3)

    assert results.scored_rows == 4_000
    assert results.rf_cv_roc_auc > 0.70
    assert results.logreg_cv_roc_auc > 0.70
    assert set(results.feature_importances.keys()) == set(FEATURE_COLUMNS)
    assert abs(sum(results.feature_importances.values()) - 1.0) < 0.02
    assert len(results.cluster_profiles) == 4
    assert "churn_probability" in scored_df.columns
    assert "segment_id" in scored_df.columns
