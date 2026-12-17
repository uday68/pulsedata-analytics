"""NLP customer matching and entity deduplication via text cleaning, TF-IDF similarity, clustering, and ML scoring."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from difflib import SequenceMatcher
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import AgglomerativeClustering
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.model_selection import train_test_split

_LEGAL_SUFFIX_RE = re.compile(r"\b(?:inc|llc|ltd|corp|co|pvt|gmbh)\b\.?", re.IGNORECASE)
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")
_SPACE_RE = re.compile(r"\s+")


@dataclass(frozen=True)
class NLPMatchMetrics:
    pairs_evaluated: int
    precision: float
    recall: float
    f1: float
    clusters_found: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def clean_entity_text(text: str) -> str:
    """Normalizes customer/company text by stripping legal suffixes, punctuation, and extra spaces."""
    lowered = text.lower().strip()
    without_suffix = _LEGAL_SUFFIX_RE.sub(" ", lowered)
    alnum = _NON_ALNUM_RE.sub(" ", without_suffix)
    return _SPACE_RE.sub(" ", alnum).strip()


def _jaccard_tokens(a: str, b: str) -> float:
    sa, sb = set(a.split()), set(b.split())
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def build_synthetic_customer_pairs(n_entities: int = 120, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Generates noisy customer records and labeled candidate pairs for matching & deduplication."""
    rng = np.random.default_rng(seed)
    base_names = [
        "Apex Cloud Systems",
        "BlueRiver Retail",
        "Crescent Analytics",
        "Delta Logistics",
        "Evergreen Health",
        "Frontier FinTech",
        "GlobalPulse Media",
        "Horizon Robotics",
        "Vertex Data Labs",
        "SilverOak Commerce",
    ]
    records = []
    for idx in range(n_entities):
        canonical = base_names[idx % len(base_names)]
        city = ["Bengaluru", "Mumbai", "Hyderabad", "Pune"][idx % 4]
        suffix = ["Inc.", "LLC", "Pvt Ltd", ""][int(rng.integers(0, 4))]
        noisy_variant = f"{canonical} {suffix} - {city}".strip()
        if idx % 3 == 0:
            noisy_variant = noisy_variant.replace("Analytics", "Anlytics").replace("Systems", "Sys")
        records.append(
            {
                "record_id": idx,
                "canonical_entity": f"{canonical}::{city}",
                "raw_name": noisy_variant,
                "cleaned_name": clean_entity_text(noisy_variant),
            }
        )

    rec_df = pd.DataFrame(records)
    pairs = []
    for i in range(len(rec_df)):
        for j in range(i + 1, min(i + 25, len(rec_df))):
            r1, r2 = rec_df.iloc[i], rec_df.iloc[j]
            pairs.append(
                {
                    "id_a": int(r1["record_id"]),
                    "id_b": int(r2["record_id"]),
                    "text_a": r1["cleaned_name"],
                    "text_b": r2["cleaned_name"],
                    "is_match": int(r1["canonical_entity"] == r2["canonical_entity"]),
                }
            )
    return rec_df, pd.DataFrame(pairs)


def train_and_deduplicate_customers(
    records_df: pd.DataFrame,
    pairs_df: pd.DataFrame,
    distance_threshold: float = 0.45,
) -> tuple[pd.DataFrame, NLPMatchMetrics]:
    """Computes TF-IDF cosine similarity, trains entity-matching classifier, and clusters duplicates."""
    cleaned = [clean_entity_text(str(x)) for x in records_df["raw_name"].tolist()]
    vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))
    tfidf_mat = vectorizer.fit_transform(cleaned)

    # Hierarchical clustering on cosine distance for entity deduplication
    cos_sim = cosine_similarity(tfidf_mat)
    cos_dist = np.clip(1.0 - cos_sim, 0.0, 2.0)
    clustering = AgglomerativeClustering(
        n_clusters=None,
        metric="precomputed",
        linkage="average",
        distance_threshold=distance_threshold,
    )
    cluster_ids = clustering.fit_predict(cos_dist)

    out_records = records_df.copy()
    out_records["cleaned_name"] = cleaned
    out_records["dedup_cluster_id"] = cluster_ids

    # Pairwise NLP similarity features for supervised customer matching
    word_vec = TfidfVectorizer(analyzer="word", ngram_range=(1, 2))
    word_vec.fit(cleaned)
    w_a = word_vec.transform(pairs_df["text_a"].tolist())
    w_b = word_vec.transform(pairs_df["text_b"].tolist())
    pair_word_cos = np.asarray(w_a.multiply(w_b).sum(axis=1)).ravel()

    vec_a = vectorizer.transform(pairs_df["text_a"].tolist())
    vec_b = vectorizer.transform(pairs_df["text_b"].tolist())
    pair_tfidf_cos = np.asarray(vec_a.multiply(vec_b).sum(axis=1)).ravel()

    jaccard = np.array(
        [_jaccard_tokens(a, b) for a, b in zip(pairs_df["text_a"], pairs_df["text_b"])],
        dtype=np.float64,
    )
    seq_ratio = np.array(
        [SequenceMatcher(None, a, b).ratio() for a, b in zip(pairs_df["text_a"], pairs_df["text_b"])],
        dtype=np.float64,
    )

    X = np.column_stack([pair_tfidf_cos, pair_word_cos, jaccard, seq_ratio])
    y = pairs_df["is_match"].to_numpy(dtype=np.int32)

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    clf = LogisticRegression(C=10.0, random_state=42)
    clf.fit(X_train, y_train)
    preds = clf.predict(X_test)

    metrics = NLPMatchMetrics(
        pairs_evaluated=len(y_test),
        precision=round(float(precision_score(y_test, preds, zero_division=0)), 4),
        recall=round(float(recall_score(y_test, preds, zero_division=0)), 4),
        f1=round(float(f1_score(y_test, preds, zero_division=0)), 4),
        clusters_found=int(out_records["dedup_cluster_id"].nunique()),
    )
    return out_records, metrics
