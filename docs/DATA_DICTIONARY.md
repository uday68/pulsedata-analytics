# PulseData Analytics — Data Dictionary

Plain-language field definitions, business rules, and quality transformations for cross-functional product, support, and analytics teams.

## Source & Cleaned Fields

| Column | Source | Type | Cleaning / Transformation Rule | Business Meaning |
|---|---|---|---|---|
| `customer_id` | CRM + Ops | `int64` | Deduplicated (`keep="first"`), inner-joined | Unique account identifier |
| `plan_tier` | CRM | `string` | Missing values imputed with modal tier | Subscription tier (`starter`, `growth`, `enterprise`) |
| `region` | CRM | `string` | Validated against allowed region codes | Geographic billing region |
| `tenure_months` | CRM | `float64` | Missing values imputed with median tenure | Months since initial customer activation |
| `monthly_spend` | CRM | `float64` | Median-imputed; IQR outlier-capped (`2.0 * IQR`) | Normalized recurring monthly spend in USD |
| `sessions_30d` | Ops Telemetry | `float64` | Median-imputed | Active product sessions in trailing 30 days |
| `support_tickets` | Ops Telemetry | `float64` | Median-imputed; IQR outlier-capped (`2.0 * IQR`) | Support tickets filed in trailing 30 days |
| `avg_latency_ms` | Ops Telemetry | `float64` | Median-imputed; IQR outlier-capped (`2.0 * IQR`) | Mean API/app response latency experienced |
| `churned` | Ops Telemetry | `int8` | Target label (`0` = retained, `1` = churned) | Account cancellation outcome |

## Engineered Features & Model Outputs

| Column | Formula / Origin | Purpose |
|---|---|---|
| `spend_per_session` | `monthly_spend / max(sessions_30d, 1)` | Unit monetization efficiency |
| `ticket_rate_per_month` | `support_tickets / max(tenure_months, 1)` | Support friction normalized by tenure |
| `engagement_score` | `(sessions_30d / (support_tickets + 1)) * log(1 + tenure_months)` | Composite account health indicator |
| `churn_probability` | `RandomForestClassifier.predict_proba()` | Predicted probability of churn (`0.0` to `1.0`) |
| `segment_id` | `KMeans(n_clusters=4)` | Behavioral customer cluster (`0`–`3`) |
