# PulseData Analytics — Executive Findings Report

## 1. Data Pipeline & Hygiene Summary
- **Clean Unified Dataset:** **500,000 records** joined from CRM profiles (507,500 raw) and operational telemetry (500,000 raw).
- **Automated Cleaning:** Removed **7,500** duplicate records, imputed **65,180** missing fields, and capped **19,645** extreme outlier values.
- **Baseline Churn Rate:** **9.51%** across active accounts.

## 2. Predictive Churn Modeling (Stratified Cross-Validation)
- **Random Forest Classifier:** ROC-AUC **0.8038**, F1 **0.3650**
- **Logistic Regression Baseline:** ROC-AUC **0.8074**, F1 **0.3463**

### Top Churn Drivers
- **engagement_score** (importance `0.318`)
- **ticket_rate_per_month** (importance `0.233`)
- **support_tickets** (importance `0.166`)

## 3. Customer Segmentation (K-Means, Silhouette Score: 0.209)
| Segment | Customers | Avg Monthly Spend | Avg Tenure | Avg Support Tickets | Churn Rate |
|---|---:|---:|---:|---:|---:|
| Segment 0 | 147,001 | $108.32 | 43.1 mo | 2.15 | 9.2% |
| Segment 1 | 117,592 | $123.68 | 36.9 mo | 0.24 | 2.0% |
| Segment 2 | 159,871 | $108.71 | 13.5 mo | 1.51 | 15.3% |
| Segment 3 | 75,536 | $262.24 | 29.0 mo | 1.51 | 9.6% |

## 4. Recommended Actions for Cross-Functional Teams
- **Support & Success:** Proactively flag accounts with elevated `ticket_rate_per_month` and rising `support_tickets` for early outreach.
- **Product & Engineering:** Prioritize latency optimization (`avg_latency_ms`) and onboarding engagement (`engagement_score`) for newer cohorts.
