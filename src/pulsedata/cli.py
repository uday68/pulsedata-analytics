"""End-to-end CLI running multi-source generation, ETL, ML modeling, and visual reporting."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from pulsedata.etl import run_etl
from pulsedata.generator import generate_multisource_data
from pulsedata.graph_ml import run_graph_ml_ablation
from pulsedata.modeling import train_and_evaluate
from pulsedata.nlp_matching import build_synthetic_customer_pairs, train_and_deduplicate_customers
from pulsedata.reporting import generate_matplotlib_charts, render_executive_findings
from pulsedata.sql_pipeline import build_sql_feature_dataset


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run PulseData Analytics pipeline.")
    parser.add_argument("--rows", type=int, default=500_000)
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--findings-doc", type=Path, default=Path("docs/EXECUTIVE_FINDINGS.md"))
    args = parser.parse_args(argv)

    t0 = time.perf_counter()
    crm_df, ops_df = generate_multisource_data(n_rows=args.rows)
    clean_df, quality = run_etl(crm_df, ops_df)
    scored_df, modeling = train_and_evaluate(clean_df)
    _, sql_summary = build_sql_feature_dataset(clean_df)
    graph_ml_res = run_graph_ml_ablation()
    rec_df, pairs_df = build_synthetic_customer_pairs()
    _, nlp_metrics = train_and_deduplicate_customers(rec_df, pairs_df)
    charts = generate_matplotlib_charts(scored_df, quality, modeling, args.output)
    findings_md = render_executive_findings(quality, modeling, sql_summary=sql_summary, graph_ml=graph_ml_res)

    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "quality_report.json").write_text(json.dumps(quality.to_dict(), indent=2), encoding="utf-8")
    (args.output / "modeling_summary.json").write_text(json.dumps(modeling.to_dict(), indent=2), encoding="utf-8")
    (args.output / "nlp_matching_summary.json").write_text(json.dumps(nlp_metrics.to_dict(), indent=2), encoding="utf-8")
    (args.output / "sql_dataset_summary.json").write_text(json.dumps(sql_summary.to_dict(), indent=2), encoding="utf-8")
    (args.output / "graph_ml_summary.json").write_text(json.dumps(graph_ml_res.to_dict(), indent=2), encoding="utf-8")
    args.findings_doc.parent.mkdir(parents=True, exist_ok=True)
    args.findings_doc.write_text(findings_md, encoding="utf-8")

    elapsed = round(time.perf_counter() - t0, 2)
    print(
        f"PulseData complete in {elapsed}s | clean_rows={quality.clean_rows:,} | "
        f"RF ROC-AUC={modeling.rf_cv_roc_auc:.4f} | GraphML PR-AUC={graph_ml_res.graph_ml_pr_auc:.4f} "
        f"(+{graph_ml_res.pr_auc_lift:.4f}) | NLP Dedup F1={nlp_metrics.f1:.4f} | charts={len(charts)}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
