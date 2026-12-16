"""Interactive Streamlit visual analytics dashboard for PulseData Analytics."""

from __future__ import annotations

from pulsedata.etl import run_etl
from pulsedata.generator import generate_multisource_data
from pulsedata.modeling import train_and_evaluate
from pulsedata.reporting import build_plotly_figures


def render_dashboard() -> None:
    import streamlit as st  # type: ignore

    st.set_page_config(page_title="PulseData Analytics", layout="wide")
    st.title("PulseData Analytics — ETL, ML Churn Scoring & Segmentation")

    rows = st.sidebar.slider("Synthetic Multi-Source Rows", min_value=25_000, max_value=500_000, value=100_000, step=25_000)
    crm_df, ops_df = generate_multisource_data(n_rows=rows)
    clean_df, quality = run_etl(crm_df, ops_df)
    scored_df, modeling = train_and_evaluate(clean_df)

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Clean Records", f"{quality.clean_rows:,}")
    k2.metric("Missing Imputed", f"{quality.missing_values_imputed:,}")
    k3.metric("RF CV ROC-AUC", f"{modeling.rf_cv_roc_auc:.4f}")
    k4.metric("Silhouette Score", f"{modeling.silhouette_score:.3f}")

    figs = build_plotly_figures(modeling)
    if figs:
        c1, c2 = st.columns(2)
        c1.plotly_chart(figs["feature_importance"], use_container_width=True)
        c2.plotly_chart(figs["segments"], use_container_width=True)

    st.subheader("Sample Scored High-Risk Customers")
    st.dataframe(
        scored_df.sort_values("churn_probability", ascending=False).head(25),
        use_container_width=True,
    )


if __name__ == "__main__":  # pragma: no cover
    render_dashboard()
