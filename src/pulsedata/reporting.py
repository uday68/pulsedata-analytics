"""Visual reporting (Matplotlib static PNGs + Plotly interactive specs) and stakeholder summaries."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from pulsedata.etl import QualityReport
from pulsedata.modeling import ModelingResults


def generate_matplotlib_charts(
    scored_df: pd.DataFrame,
    quality: QualityReport,
    modeling: ModelingResults,
    output_dir: Path,
) -> list[Path]:
    """Creates crisp high-DPI Matplotlib visual charts for executive reporting."""
    output_dir.mkdir(parents=True, exist_ok=True)
    created: list[Path] = []

    # 1. Churn Drivers Feature Importance
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    features = list(modeling.feature_importances.keys())[::-1]
    scores = [modeling.feature_importances[f] for f in features]
    ax.barh(features, scores, color="#2563EB")
    ax.set_title("Top Customer Churn Drivers (Random Forest Feature Importance)", fontsize=11, fontweight="bold")
    ax.set_xlabel("Relative Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    p1 = output_dir / "churn_feature_importance.png"
    fig.savefig(p1)
    plt.close(fig)
    created.append(p1)

    # 2. Customer Segment Spend vs Churn Rate
    prof_df = pd.DataFrame(modeling.cluster_profiles)
    fig, ax1 = plt.subplots(figsize=(8, 4.5), dpi=150)
    x = [f"Segment {int(s)}" for s in prof_df["segment_id"]]
    bars = ax1.bar(x, prof_df["avg_spend"], color="#0D9488", alpha=0.85, label="Avg Monthly Spend ($)")
    ax1.set_ylabel("Avg Monthly Spend ($)", color="#0D9488")
    ax1.set_title("Customer Segments: Monthly Spend vs. Churn Rate", fontsize=11, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.plot(x, prof_df["churn_rate"] * 100.0, color="#DC2626", marker="o", linewidth=2.2, label="Churn Rate (%)")
    ax2.set_ylabel("Churn Rate (%)", color="#DC2626")
    for bar, cnt in zip(bars, prof_df["customers"]):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 2, f"n={cnt:,}", ha="center", fontsize=8)
    fig.tight_layout()
    p2 = output_dir / "segment_spend_vs_churn.png"
    fig.savefig(p2)
    plt.close(fig)
    created.append(p2)

    # 3. Data Quality Cleaning Summary
    fig, ax = plt.subplots(figsize=(7.5, 4.0), dpi=150)
    labels = ["Duplicates Removed", "Missing Imputed", "Outliers Capped"]
    vals = [quality.duplicates_removed, quality.missing_values_imputed, quality.outliers_capped]
    ax.bar(labels, vals, color=["#6366F1", "#F59E0B", "#EF4444"])
    ax.set_title(f"ETL Data Hygiene Summary ({quality.clean_rows:,} Clean Records)", fontsize=11, fontweight="bold")
    ax.set_ylabel("Records / Fields Corrected")
    for i, v in enumerate(vals):
        ax.text(i, v + max(vals) * 0.02, f"{v:,}", ha="center", fontsize=9)
    fig.tight_layout()
    p3 = output_dir / "etl_quality_summary.png"
    fig.savefig(p3)
    plt.close(fig)
    created.append(p3)

    return created


def build_plotly_figures(modeling: ModelingResults) -> dict[str, Any]:
    """Builds interactive Plotly figures when plotly is installed (returns empty dict otherwise)."""
    try:
        import plotly.express as px  # type: ignore
    except ImportError:
        return {}

    feat_df = pd.DataFrame(
        [{"feature": k, "importance": v} for k, v in modeling.feature_importances.items()]
    )
    prof_df = pd.DataFrame(modeling.cluster_profiles)
    return {
        "feature_importance": px.bar(
            feat_df, x="importance", y="feature", orientation="h", title="Churn Drivers"
        ),
        "segments": px.scatter(
            prof_df,
            x="avg_spend",
            y="churn_rate",
            size="customers",
            color="segment_id",
            title="Customer Segments: Spend vs. Churn Risk",
        ),
    }


def render_executive_findings(quality: QualityReport, modeling: ModelingResults) -> str:
    """Produces a plain-language stakeholder report summarizing ETL hygiene and ML insights."""
    top_features = list(modeling.feature_importances.items())[:3]
    top_lines = "\n".join(f"- **{name}** (importance `{score:.3f}`)" for name, score in top_features)
    seg_lines = "\n".join(
        f"| Segment {s['segment_id']} | {s['customers']:,} | ${s['avg_spend']:.2f} | "
        f"{s['avg_tenure']:.1f} mo | {s['avg_tickets']:.2f} | {s['churn_rate'] * 100:.1f}% |"
        for s in modeling.cluster_profiles
    )

    return "\n".join(
        [
            "# PulseData Analytics — Executive Findings Report",
            "",
            "## 1. Data Pipeline & Hygiene Summary",
            f"- **Clean Unified Dataset:** **{quality.clean_rows:,} records** joined from CRM profiles ({quality.raw_crm_rows:,} raw) and operational telemetry ({quality.raw_ops_rows:,} raw).",
            f"- **Automated Cleaning:** Removed **{quality.duplicates_removed:,}** duplicate records, imputed **{quality.missing_values_imputed:,}** missing fields, and capped **{quality.outliers_capped:,}** extreme outlier values.",
            f"- **Baseline Churn Rate:** **{quality.churn_rate * 100:.2f}%** across active accounts.",
            "",
            "## 2. Predictive Churn Modeling (Stratified Cross-Validation)",
            f"- **Random Forest Classifier:** ROC-AUC **{modeling.rf_cv_roc_auc:.4f}**, F1 **{modeling.rf_cv_f1:.4f}**",
            f"- **Logistic Regression Baseline:** ROC-AUC **{modeling.logreg_cv_roc_auc:.4f}**, F1 **{modeling.logreg_cv_f1:.4f}**",
            "",
            "### Top Churn Drivers",
            top_lines,
            "",
            f"## 3. Customer Segmentation (K-Means, Silhouette Score: {modeling.silhouette_score:.3f})",
            "| Segment | Customers | Avg Monthly Spend | Avg Tenure | Avg Support Tickets | Churn Rate |",
            "|---|---:|---:|---:|---:|---:|",
            seg_lines,
            "",
            "## 4. Recommended Actions for Cross-Functional Teams",
            "- **Support & Success:** Proactively flag accounts with elevated `ticket_rate_per_month` and rising `support_tickets` for early outreach.",
            "- **Product & Engineering:** Prioritize latency optimization (`avg_latency_ms`) and onboarding engagement (`engagement_score`) for newer cohorts.",
        ]
    ) + "\n"
