"""Scikit-learn churn classification (Stratified CV + feature importance) and KMeans segmentation."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

FEATURE_COLUMNS = [
    "tenure_months",
    "monthly_spend",
    "sessions_30d",
    "support_tickets",
    "avg_latency_ms",
    "spend_per_session",
    "ticket_rate_per_month",
    "engagement_score",
]


@dataclass
class ModelingResults:
    rf_cv_roc_auc: float
    rf_cv_f1: float
    logreg_cv_roc_auc: float
    logreg_cv_f1: float
    feature_importances: dict[str, float]
    silhouette_score: float
    cluster_profiles: list[dict[str, Any]]
    scored_rows: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def train_and_evaluate(
    df: pd.DataFrame,
    n_clusters: int = 4,
    cv_folds: int = 3,
    max_fit_rows: int = 50_000,
    random_state: int = 42,
) -> tuple[pd.DataFrame, ModelingResults]:
    """Trains churn classifiers with stratified CV and segments customers with KMeans."""
    if len(df) > max_fit_rows:
        fit_df = df.sample(n=max_fit_rows, random_state=random_state)
    else:
        fit_df = df

    X_fit = fit_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    y_fit = fit_df["churned"].to_numpy(dtype=np.int32)

    cv = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=random_state)
    scoring = {"roc_auc": "roc_auc", "f1": "f1"}

    rf = RandomForestClassifier(
        n_estimators=50,
        max_depth=8,
        min_samples_leaf=10,
        class_weight="balanced",
        n_jobs=1,
        random_state=random_state,
    )
    rf_cv = cross_validate(rf, X_fit, y_fit, cv=cv, scoring=scoring, n_jobs=1)

    logreg = Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", LogisticRegression(max_iter=300, class_weight="balanced", random_state=random_state)),
        ]
    )
    lr_cv = cross_validate(logreg, X_fit, y_fit, cv=cv, scoring=scoring, n_jobs=1)

    rf.fit(X_fit, y_fit)
    importances = {
        col: round(float(val), 4)
        for col, val in sorted(zip(FEATURE_COLUMNS, rf.feature_importances_), key=lambda kv: kv[1], reverse=True)
    }

    # Customer segmentation via KMeans
    seg_cols = ["tenure_months", "monthly_spend", "sessions_30d", "support_tickets", "engagement_score"]
    scaler = StandardScaler()
    X_seg_fit = scaler.fit_transform(fit_df[seg_cols].to_numpy(dtype=np.float64))
    kmeans = KMeans(n_clusters=n_clusters, n_init=10, random_state=random_state)
    fit_labels = kmeans.fit_predict(X_seg_fit)

    sil_sample = min(len(X_seg_fit), 5_000)
    sil = float(silhouette_score(X_seg_fit[:sil_sample], fit_labels[:sil_sample]))

    # Score full dataset
    scored_df = df.copy()
    X_all = scored_df[FEATURE_COLUMNS].to_numpy(dtype=np.float64)
    scored_df["churn_probability"] = np.round(rf.predict_proba(X_all)[:, 1], 4)
    X_seg_all = scaler.transform(scored_df[seg_cols].to_numpy(dtype=np.float64))
    scored_df["segment_id"] = kmeans.predict(X_seg_all)

    profiles_df = (
        scored_df.groupby("segment_id")
        .agg(
            customers=("customer_id", "count"),
            avg_spend=("monthly_spend", "mean"),
            avg_tenure=("tenure_months", "mean"),
            avg_tickets=("support_tickets", "mean"),
            churn_rate=("churned", "mean"),
        )
        .reset_index()
    )
    cluster_profiles = [
        {
            "segment_id": int(r["segment_id"]),
            "customers": int(r["customers"]),
            "avg_spend": round(float(r["avg_spend"]), 2),
            "avg_tenure": round(float(r["avg_tenure"]), 1),
            "avg_tickets": round(float(r["avg_tickets"]), 2),
            "churn_rate": round(float(r["churn_rate"]), 4),
        }
        for _, r in profiles_df.iterrows()
    ]

    results = ModelingResults(
        rf_cv_roc_auc=round(float(np.mean(rf_cv["test_roc_auc"])), 4),
        rf_cv_f1=round(float(np.mean(rf_cv["test_f1"])), 4),
        logreg_cv_roc_auc=round(float(np.mean(lr_cv["test_roc_auc"])), 4),
        logreg_cv_f1=round(float(np.mean(lr_cv["test_f1"])), 4),
        feature_importances=importances,
        silhouette_score=round(sil, 4),
        cluster_profiles=cluster_profiles,
        scored_rows=len(scored_df),
    )
    return scored_df, results
