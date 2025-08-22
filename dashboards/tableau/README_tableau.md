# Tableau Starter (Churn Dashboard)

1. **Data Source**: Connect to `data/feature_table.csv`.
2. **Sheets**:
   - **Churn Overview**: Bar chart of `SUM(churned)` or `AVG(churned)` by `contract_type` and `region`.
   - **Model Metrics**: Create parameters or text objects to show saved threshold (from `models/threshold.json`, type manually), and show precision/recall from `reports/metrics.json` (or replicate by calculating in Tableau if you import a summary CSV).
   - **Customer List**: Table with `customer_id`, `region`, `contract_type`, `tickets_90d`, `days_since_last_login`, and `churn_proba`. Sort by `churn_proba` desc.
3. **Filters**: Region, Contract Type, Promo flag.
4. **Actions**: Drill-down from Overview to Customer List.
