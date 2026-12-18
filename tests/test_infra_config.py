"""Tests verifying infrastructure provisioning, Feast config, and clean student TODO skeletons."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
)
from src.common.spark_session import get_spark_session

REPO_ROOT = Path(__file__).resolve().parent.parent


def test_feast_feature_store_yaml_config() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "feature_repo" / "feature_store.yaml").read_text("utf-8"))
    assert cfg["project"] == "corptech_churn_mlops"
    assert cfg["registry"].startswith("s3://feast-offline/")
    assert cfg["online_store"]["type"] == "redis"
    assert cfg["online_store"]["connection_string"] == "redis:6379"
    assert cfg["offline_store"]["type"] == "file"


def test_prometheus_scrapes_pushgateway() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "infra" / "prometheus" / "prometheus.yml").read_text("utf-8"))
    jobs = {job["job_name"]: job for job in cfg["scrape_configs"]}
    assert "pushgateway" in jobs
    assert jobs["pushgateway"]["honor_labels"] is True
    assert "pushgateway:9091" in jobs["pushgateway"]["static_configs"][0]["targets"]


def test_grafana_provisioning_and_dashboard() -> None:
    ds_cfg = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/datasources/datasources.yml").read_text("utf-8")
    )
    datasources = {ds["uid"]: ds for ds in ds_cfg["datasources"]}
    assert "prometheus" in datasources
    assert "postgres-monitoring" in datasources
    assert datasources["postgres-monitoring"]["user"] == "$POSTGRES_USER"
    assert datasources["postgres-monitoring"]["secureJsonData"]["password"] == "$POSTGRES_PASSWORD"

    alerts_cfg = yaml.safe_load(
        (REPO_ROOT / "infra/grafana/provisioning/alerting/drift_alerts.yml").read_text("utf-8")
    )
    rules = alerts_cfg["groups"][0]["rules"]
    rule_uids = {rule["uid"] for rule in rules}
    assert {"mlops_dataset_drift_alert", "mlops_enps_missing_bug_alert"}.issubset(rule_uids)

    dashboard = json.loads(
        (REPO_ROOT / "infra/grafana/dashboards/mlops_drift_dashboard.json").read_text("utf-8")
    )
    dashboard_text = json.dumps(dashboard)
    for metric in (
        METRIC_DATA_DRIFT_PSI,
        METRIC_DATASET_DRIFT_SHARE,
        METRIC_DATASET_DRIFT_DETECTED,
        METRIC_PREDICTION_DRIFT_SCORE,
        METRIC_MISSING_VALUE_RATIO,
        METRIC_MEAN_PREDICTED_PROB,
    ):
        assert metric in dashboard_text
    assert "drift_runs" in dashboard_text


def test_sandbox_notebook_is_valid_nbformat_v4() -> None:
    nb = json.loads((REPO_ROOT / "notebooks" / "sandbox.ipynb").read_text("utf-8"))
    assert nb["nbformat"] == 4
    assert len(nb["cells"]) >= 4


def test_makefile_recipes_use_tab_indentation() -> None:
    lines = (REPO_ROOT / "Makefile").read_text("utf-8").splitlines()
    in_target = False
    for line in lines:
        if not line.strip() or line.lstrip().startswith("#"):
            in_target = False
            continue
        if ":" in line and not line.startswith("\t") and not line.startswith(" "):
            in_target = True
            continue
        if in_target and line.startswith(" "):
            raise AssertionError(f"Makefile recipe line uses spaces instead of TAB: {line!r}")


def test_employee_rolling_features_respect_calendar_days_and_employee() -> None:
    build_features = importlib.import_module("src.01_build_features").build_features
    spark = get_spark_session("test-employee-rolling-features", master="local[1]")
    try:
        snapshots = spark.sql("""
            SELECT emp_id, CAST(ts AS TIMESTAMP) AS event_timestamp, daily_hours,
                   is_weekend_work, billable_ratio
            FROM VALUES
                ('A', '2026-01-01', 8D, 1, 0.1D),
                ('A', '2026-01-02', 20D, 0, 0.4D),
                ('A', '2026-01-24', 18D, 1, 0.5D),
                ('A', '2026-01-25', 10D, 1, 0.6D),
                ('A', '2026-01-31', 9D, 0, 0.9D),
                ('A', '2026-02-01', 99D, 1, 0.2D),
                ('B', '2026-01-31', 99D, 1, 0.2D)
            AS snapshots(emp_id, ts, daily_hours, is_weekend_work, billable_ratio)
        """)
        row = (
            build_features(snapshots)
            .where("emp_id = 'A' AND event_timestamp = TIMESTAMP '2026-01-31 00:00:00'")
            .first()
        )
        assert row.avg_daily_hours_7d == 9.5
        assert row.avg_daily_hours_30d == 14.25
        assert row.overtime_days_7d == 1
        assert row.weekend_work_days_30d == 2
        assert row.avg_billable_ratio_30d == pytest.approx(0.6)
        assert row.created_timestamp is not None
    finally:
        spark.stop()


def test_training_split_starts_validation_at_cutoff_and_scores_profit() -> None:
    training = importlib.import_module("src.02_train_model")
    data = pd.DataFrame(
        {
            "event_timestamp": pd.to_datetime(
                ["2026-05-16", "2026-05-14", "2026-05-15", "2026-05-13"], utc=True
            ),
            training.TARGET: [1, 0, 0, 1],
            "probability": [0.8, 0.1, 0.7, 0.9],
        }
    )
    train, validation = training.temporal_split(data, "2026-05-15")
    assert set(train.index) == {1, 3}
    assert set(validation.index) == {0, 2}

    class FixedModel:
        def predict(self, features):
            return features["probability"].gt(0.5).to_numpy(dtype=int)

        def predict_proba(self, features):
            positive = features["probability"]
            return np.column_stack((1 - positive, positive))

    metrics = training.score_model(FixedModel(), validation, validation[training.TARGET])
    assert metrics == pytest.approx({"roc_auc": 1.0, "f1": 2 / 3, "business_profit_eur": 11_000})


def test_batch_inference_preserves_missing_monitoring_values(tmp_path, monkeypatch) -> None:
    inference = importlib.import_module("src.03_batch_inference")
    input_path = tmp_path / "input.parquet"
    output_path = tmp_path / "output.parquet"
    pd.DataFrame(
        {
            "emp_id": ["A", "A"],
            "event_timestamp": np.array(["2026-08-01", "2026-08-02"], dtype="datetime64[us]"),
            "daily_hours": [8.0, 10.0],
            "is_weekend_work": [0, 1],
            "billable_ratio": [0.5, 0.7],
            "enps_score": [7.0, np.nan],
        }
    ).to_parquet(input_path, index=False)

    class RegisteredModel:
        feature_names_in_ = ["avg_daily_hours_7d", "enps_score"]
        classes_ = np.array([0, 1])

        def predict(self, features):
            return np.array([0, 1])

        def predict_proba(self, features):
            assert list(features) == self.feature_names_in_
            ordered = features.sort_values("avg_daily_hours_7d")
            assert ordered["avg_daily_hours_7d"].tolist() == [8.0, 9.0]
            assert ordered["enps_score"].isna().tolist() == [False, True]
            return np.array([[0.8, 0.2], [0.3, 0.7]])

    monkeypatch.setattr(inference.mlflow.sklearn, "load_model", lambda uri: RegisteredModel())
    uri = "models:/corptech_employee_churn@champion"
    inference.run(input_path, output_path, "T2_drift", uri)

    scored = pd.read_parquet(output_path)
    assert sorted(scored["prediction"].tolist()) == [0, 1]
    assert sorted(scored["prediction_proba"].tolist()) == [0.2, 0.7]
    assert scored["daily_hours"].sort_values().tolist() == [8.0, 10.0]
    assert scored["enps_score"].isna().sum() == 1
    assert scored["batch_name"].unique().tolist() == ["T2_drift"]
    assert scored["model_uri"].unique().tolist() == [uri]


def test_monitoring_reads_evidently_drift_results() -> None:
    from evidently import Report
    from evidently.presets import DataDriftPreset

    monitoring = importlib.import_module("src.04_drift_monitoring")
    baseline = pd.DataFrame(
        {"daily_hours": np.arange(100, dtype=float), "enps_score": np.arange(100, dtype=float)}
    )
    shifted = baseline.assign(daily_hours=baseline["daily_hours"] * 1.4)
    snapshot = Report([DataDriftPreset(method="psi")]).run(
        reference_data=baseline, current_data=shifted
    )

    share, psi = monitoring.parse_drift_metrics(snapshot.dict()["metrics"])
    assert share == 0.5
    assert psi["daily_hours"] > monitoring.CRITICAL_PSI_THRESHOLD
    assert psi["enps_score"] == pytest.approx(0)


def test_docker_compose_and_spark_dockerfile_settings() -> None:
    dockerfile_text = (REPO_ROOT / "docker" / "spark-jupyter" / "Dockerfile").read_text("utf-8")
    assert "hadoop-aws-${HADOOP_AWS_VERSION}.jar" in dockerfile_text
    assert "aws-java-sdk-bundle-${AWS_SDK_VERSION}.jar" in dockerfile_text
    assert "uv sync --frozen --dev --no-install-project" in dockerfile_text
    assert "ENV PYTHONPATH=/opt/workspace" in dockerfile_text
    assert "corptech_workspace.pth" in dockerfile_text

    compose_cfg = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text("utf-8"))
    volumes = compose_cfg["services"]["spark-jupyter"]["volumes"]
    assert "./notebooks:/opt/workspace/notebooks" in volumes
    assert "./src:/opt/workspace/src" in volumes
    assert "./pyproject.toml:/opt/workspace/pyproject.toml:ro" in volumes
    assert "./uv.lock:/opt/workspace/uv.lock:ro" in volumes
    assert "./.env.example:/opt/workspace/.env.example:ro" in volumes

    mlflow_env = compose_cfg["services"]["mlflow"]["environment"]
    allowed_hosts = mlflow_env.get("MLFLOW_SERVER_ALLOWED_HOSTS", "")
    assert "mlflow:5000" in allowed_hosts
    assert "localhost:5000" in allowed_hosts


def test_r2_download_configuration_and_scripts() -> None:
    env_example = (REPO_ROOT / ".env.example").read_text("utf-8")
    for expected in (
        "R2_ACCOUNT_ID=",
        "R2_BUCKET_NAME=",
        "R2_PREFIX=course-2026",
        "R2_STUDENT_ACCESS_KEY_ID=",
        "R2_STUDENT_SECRET_ACCESS_KEY=",
        "DATASET_DOWNLOAD_URL=",
    ):
        assert expected in env_example

    compose_cfg = yaml.safe_load((REPO_ROOT / "docker-compose.yml").read_text("utf-8"))
    spark_env = compose_cfg["services"]["spark-jupyter"]["environment"]
    for key in (
        "R2_ACCOUNT_ID",
        "R2_BUCKET_NAME",
        "R2_PREFIX",
        "R2_STUDENT_ACCESS_KEY_ID",
        "R2_STUDENT_SECRET_ACCESS_KEY",
        "DATASET_DOWNLOAD_URL",
    ):
        assert key in spark_env

    for script_name in ("download_data.py", "download_data.sh", "download_data.ps1"):
        assert (REPO_ROOT / "scripts" / script_name).is_file()

    sh_bytes = (REPO_ROOT / "scripts" / "download_data.sh").read_bytes()
    assert b"\r" not in sh_bytes

    makefile_text = (REPO_ROOT / "Makefile").read_text("utf-8")
    assert "download-data:" in makefile_text
    assert "seed-data-synthetic:" in makefile_text
