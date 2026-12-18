# MLOps Architecture Design Document

> **Instructions:** Complete each section below as you implement Milestones 1–4. Replace all `<!-- TODO: ... -->` placeholders with your concrete implementation choices, model comparison results, and Grafana evidence.

---

## 1. End-to-End System Architecture

```mermaid
flowchart LR
    Raw["Parquet Splits (T0 / T1 / T2)"] --> Spark["PySpark Feature Engineering"]
    Spark --> MinIO[("MinIO: feast-offline")]
    MinIO --> Feast["Feast Feature Store"]
    Feast --> Redis[("Redis Online Store")]
    Feast --> Train["02_train_model.py (Temporal Split)"]
    Train --> MLflow["MLflow Tracking & Registry (@champion)"]
    MLflow --> MinIOArt[("MinIO: mlflow artifacts")]
    MLflow --> Infer["03_batch_inference.py"]
    Raw --> Infer
    Infer --> Preds["Predictions Parquet (T1 / T2)"]
    Preds --> Monitor["04_drift_monitoring.py (Evidently 0.7)"]
    Monitor --> Pushgw["Prometheus Pushgateway"]
    Pushgw --> Prom["Prometheus"]
    Monitor --> PG[("Postgres: mlops_monitoring.drift_runs")]
    Prom --> Grafana["Grafana Dashboard & Alerts"]
    PG --> Grafana
```

---

## 2. Feast Point-in-Time Join & Leakage Prevention (Milestone 1)

PySpark partitions by `emp_id` and orders daily snapshots by their UTC calendar day. The 7-day window covers offsets −6 through 0 and the 30-day window covers −29 through 0. Both include the current snapshot and earlier snapshots in the window. Calendar-day ranges also respect gaps in the incoming data.

Feast uses `emp_id` as the entity key, `event_timestamp` as event time and `created_timestamp` to distinguish records with the same event time. The historical join selects the latest available feature row at or before each labeled snapshot. The online store keeps the latest values for each employee.

- **Offline Store URI:** `s3://feast-offline/features/employee_churn_features.parquet`
- **Online Store:** Redis (`redis:6379`)
- **Rolling features** — `avg_daily_hours_7d`, `avg_daily_hours_30d`, `overtime_days_7d`, `weekend_work_days_30d` and `avg_billable_ratio_30d`.

---

## 3. Experiment Comparison & Champion Promotion Policy (Milestone 2)

Both class-balanced pipelines train on 158,434 rows before the cutoff and evaluate on the same 52,617 later rows. They log the feature list, metrics, importance plot and model signature to MLflow.

| Model | Temporal Split Cutoff | Validation ROC-AUC | Validation F1 | Business Profit (EUR) | Promoted to `@champion`? |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Logistic Regression (Baseline) | `2026-05-15` | 0.8584 | 0.1205 | −12,230,000 | No |
| LightGBM (Challenger) | `2026-05-15` | 0.8091 | 0.3645 | +3,014,000 | Version 1 |

The gate compares simulated business profit on the same validation rows. It assigns the best candidate when the alias is absent and promotes a challenger over an existing champion only when profit improves.

---

## 4. Drift Monitoring, Alert Thresholds & Incident Diagnosis (Milestones 3–4)

Inference loads the LightGBM champion through MLflow, reuses the same PySpark windows and writes probabilities with the original input columns. The model pipeline imputes missing numeric inputs with training-set medians. It scored all 20,781 T2 rows, including the 3,117 rows with missing eNPS. The output preserves those missing values for monitoring.

| Batch | Dataset Drift | Drifted Features | `daily_hours` PSI | Missing eNPS | Mean `daily_hours` | Mean Predicted Churn |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `T1_normal` | Stable | 2/16 (12.50%) | 0.0043 | 0% | 5.283 | 1.584% |
| `T2_drift` | Alert | 3/16 (18.75%) | 4.4115 | 15.00% | 7.396 | 1.236% |

The monitor flags a batch when at least 30% of monitored columns drift, or when prediction PSI or `daily_hours` PSI reaches 0.20. The separate eNPS rule fires above 5% missing values. Both Grafana rules were verified in the inactive state after T1 and in the firing state after T2. Prediction PSI needs scores in both periods. The default unscored T0 reference leaves that comparison unavailable, and the published prediction PSI gauge uses the starter's zero fallback. PostgreSQL records the model version when the batch supplies an explicit version.

T1's two drifting columns reflect calendar growth in tenure and time since promotion. In T2, the seed script multiplies logged hours by 1.4 and injects missing eNPS values. The large hours shift triggers the dataset alert even though only 3 of 16 features drifted. The eNPS alert identifies the separate survey data-quality issue. Validate hours against the source time entries and check survey joins and ingestion completeness before retraining on affected data.

### Grafana Evidence

- T1 before the T2 run. [Stable dashboard](images/t1-dashboard.png) · [Both alert rules normal](images/t1-alerts.png)
- T2 after the alert rules evaluated. [Drift dashboard](images/t2-dashboard.png) · [Both alert rules firing](images/t2-alerts.png)
