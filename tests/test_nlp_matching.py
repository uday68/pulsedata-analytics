"""Tests for NLP text cleaning, TF-IDF cosine similarity, clustering, and customer deduplication."""

from pulsedata.nlp_matching import (
    build_synthetic_customer_pairs,
    clean_entity_text,
    train_and_deduplicate_customers,
)


def test_clean_entity_text_normalizes_suffixes_and_punctuation():
    assert clean_entity_text("Apex Cloud Systems Inc. - Bengaluru!") == "apex cloud systems bengaluru"
    assert clean_entity_text("BlueRiver Retail, LLC.") == "blueriver retail"


def test_nlp_customer_matching_and_clustering_dedup():
    rec_df, pairs_df = build_synthetic_customer_pairs(n_entities=120, seed=42)
    dedup_df, metrics = train_and_deduplicate_customers(rec_df, pairs_df)

    assert "dedup_cluster_id" in dedup_df.columns
    assert metrics.clusters_found < len(rec_df)
    assert metrics.f1 >= 0.85
    assert metrics.precision >= 0.80
    assert metrics.recall >= 0.85
