# Operations Runbook

> **Instructions:** Keep this runbook updated with verified commands, troubleshooting notes, and port/credential references for operating the local MLOps stack.

---

## 1. Prerequisites & First Boot

- **Required:** Docker Desktop (with Docker Compose v2)
- **Optional (local linting / tests without Docker):** [`uv`](https://docs.astral.sh/uv/)

1. Create `.env` from the example template:
   ```bash
   cp .env.example .env
   ```
2. Build and start all services:
   ```bash
   make up
   # Windows PowerShell:
   .\scripts\run.ps1 -Task up
   ```
3. Verify all containers are running / healthy (`minio-init` should exit `0`):
   ```bash
   docker compose ps
   ```

---

## 2. Downloading & Seeding Datasets (`T0`, `T1`, `T2`)

### Primary: Cloudflare R2 Landing Dataset (same bucket as `spark-lakehouse-starter`)
1. Populate `R2_ACCOUNT_ID`, `R2_BUCKET_NAME`, `R2_PREFIX=course-2026`, `R2_STUDENT_ACCESS_KEY_ID`, and `R2_STUDENT_SECRET_ACCESS_KEY` in `.env` (or pass `--url` / set `DATASET_DOWNLOAD_URL`).
2. Download & verify checksums into `./data/landing`:
   ```bash
   ./scripts/download_data.sh
   # Windows PowerShell: .\scripts\download_data.ps1
   # Verify existing files only: ./scripts/download_data.sh --verify-only
   ```
3. Build `data/raw_T0_train.parquet`, `data/raw_T1_prod_normal.parquet`, and `data/raw_T2_prod_drift.parquet` (auto-downloads from R2 if `./data/landing` is empty and `.env` is configured):
   ```bash
   make seed-data
   # PowerShell: .\scripts\run.ps1 -Task seed-data
   ```

### Optional Fallbacks: Custom Landing Path or Offline Synthetic Demo
```bash
# Convert an already-downloaded landing directory from another path:
uv run python scripts/seed_data.py --from-landing ../spark-lakehouse-starter/data/landing

# Offline synthetic dataset when Cloudflare R2 credentials are not set:
make seed-data-synthetic
# PowerShell: .\scripts\run.ps1 -Task seed-data-synthetic
```

---

## 3. Running Milestones 1–4

```bash
# Milestone 1: Compute PySpark features & materialize Feast (MinIO + Redis)
make build-features

# Milestone 2: Train & register @champion model in MLflow
make train

# Milestone 3: Score T1_normal and T2_drift via models:/corptech_employee_churn@champion
make infer

# Milestone 4: Run Evidently AI drift checks -> Prometheus Pushgateway & Postgres
make monitor
```

*(On Windows without GNU `make`, substitute `.\scripts\run.ps1 -Task <task>`.)*

---

## 4. Service Endpoints & Default Credentials

| Service | URL | Default Credentials |
| :--- | :--- | :--- |
| JupyterLab | `http://localhost:8888` | Token disabled (local dev) |
| Spark UI *(active job)* | `http://localhost:4040` | — |
| MLflow UI | `http://localhost:5000` | — |
| MinIO Console | `http://localhost:9001` | `minioadmin` / `minioadmin` |
| Prometheus | `http://localhost:9090` | — |
| Pushgateway | `http://localhost:9091` | — |
| Grafana | `http://localhost:3000` | `admin` / `admin` |

---

## 5. Verification & Troubleshooting

See [**`docs/SANITY_CHECKS.md`**](./SANITY_CHECKS.md) for expected row counts, class balance numbers, Feast/MLflow verification steps, and Grafana drift benchmarks across `T0`, `T1`, and `T2`.

```bash
# Run unit tests
make test

# Run Ruff lint & format checks
make lint

# Inspect Grafana or MLflow logs
docker compose logs -f grafana mlflow
```

### Monitor one batch at a time

Run T1 first to capture the healthy dashboard before T2 activates the global alert rules.

```powershell
docker compose exec -T spark-jupyter python src/04_drift_monitoring.py --reference data/raw_T0_train.parquet --current data/predictions_T1_normal.parquet --batch-name T1_normal --html-report reports/drift_T1_normal.html
docker compose exec -T spark-jupyter python src/04_drift_monitoring.py --reference data/raw_T0_train.parquet --current data/predictions_T2_drift.parquet --batch-name T2_drift --html-report reports/drift_T2_drift.html
```

Open [the Grafana drift dashboard](http://localhost:3000/d/corptech-churn-drift) and wait at least one Prometheus scrape and Grafana evaluation interval. The alerts evaluate the maximum across the published batches. The dashboard identifies each batch and includes the PostgreSQL audit history. HTML reports are saved in `reports/`.

To check the monitoring sinks from the project directory:

```powershell
Invoke-RestMethod 'http://localhost:9090/api/v1/query?query=mlops_dataset_drift_detected'
docker compose exec -T postgres psql -U mlops -d mlops_monitoring -c "SELECT evaluated_at, batch_name, dataset_drift_detected, enps_missing_ratio FROM drift_runs ORDER BY evaluated_at DESC;"
```

After a restart, open Docker Desktop and run `docker compose up -d` to reuse the existing volumes. Check MinIO at `http://localhost:9000/minio/health/live` and MLflow at `http://localhost:5000/health`. If a Feast request fails to resolve `minio`, check service health and retry once the Docker network is responding. If Grafana has no drift data, check Pushgateway at `http://localhost:9091/metrics` and the Pushgateway scrape target in Prometheus before rerunning monitoring.
