"""Tests for Matplotlib chart generation and executive stakeholder findings report."""

from pathlib import Path

from pulsedata.etl import run_etl
from pulsedata.generator import generate_multisource_data
from pulsedata.modeling import train_and_evaluate
from pulsedata.reporting import generate_matplotlib_charts, render_executive_findings


def test_reporting_creates_png_charts_and_markdown(tmp_path: Path):
    crm_df, ops_df = generate_multisource_data(n_rows=2_500, seed=9)
    clean_df, quality = run_etl(crm_df, ops_df)
    scored_df, modeling = train_and_evaluate(clean_df, n_clusters=3, cv_folds=3)

    charts = generate_matplotlib_charts(scored_df, quality, modeling, tmp_path)
    assert len(charts) == 3
    for chart_path in charts:
        assert chart_path.exists()
        assert chart_path.stat().st_size > 5_000

    md = render_executive_findings(quality, modeling)
    assert "Executive Findings Report" in md
    assert "Random Forest Classifier" in md
    assert "Customer Segmentation" in md
