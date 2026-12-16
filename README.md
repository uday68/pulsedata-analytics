# PulseData Analytics

Scalable Python ETL pipeline, `Scikit-learn` ML scoring & customer segmentation engine, and visual reporting suite (`Matplotlib`, `Plotly`, `Streamlit`) containerized with Docker.

## Key Capabilities

- **500K+ Record Multi-Source ETL (`Pandas` + `NumPy`):** Ingests CRM customer profiles and operational telemetry logs, performs schema validation, deduplication, automated median/mode missing-value imputation, IQR outlier capping, and vectorized feature engineering.
- **ML Classification & Segmentation (`Scikit-learn`):**
  - **Churn Prediction:** Stratified k-fold cross-validation (`StratifiedKFold`) across `RandomForestClassifier` and `LogisticRegression` with ROC-AUC, F1, precision/recall, and feature importance extraction.
  - **Customer Segmentation:** Standardized `KMeans` clustering with silhouette scoring and plain-language segment profiles.
- **Visual & Stakeholder Reporting (`Matplotlib`, `Plotly`, `Streamlit`):** Generates high-DPI diagnostic charts, interactive Plotly/Streamlit dashboards, and non-technical [Executive Findings](docs/EXECUTIVE_FINDINGS.md) & [Data Dictionary](docs/DATA_DICTIONARY.md).
- **Dockerized Execution:** Single-command reproducible container for batch ETL + reporting or interactive Streamlit exploration.

## Architecture

```mermaid
flowchart LR
    CRM[CRM Profiles CSV/Parquet] --> ETL[Pandas/NumPy ETL: Schema + Dedup + Impute + IQR]
    OPS[Operational Usage Logs] --> ETL
    ETL --> ML1[Scikit-learn Churn Classifier + Stratified CV]
    ETL --> ML2[Scikit-learn KMeans Segmentation]
    ML1 --> REP[Matplotlib + Plotly + Streamlit Visuals]
    ML2 --> REP
    REP --> DOCS[Executive Findings + Data Dictionary]
```

## Quickstart

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
pip install -e .

# Run full 500,000-record ETL, ML training, and visual reporting pipeline
PYTHONPATH=src python3 -m pulsedata.cli --rows 500000 --output artifacts

# Run automated test suite
PYTHONPATH=src pytest -v

# Launch interactive Streamlit dashboard
PYTHONPATH=src streamlit run src/pulsedata/dashboard.py
```

## Docker

```bash
docker build -t pulsedata-analytics .
docker run --rm -v "$(pwd)/artifacts:/app/artifacts" pulsedata-analytics
```
