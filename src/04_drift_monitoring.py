"""Compare production batches with Evidently and publish monitoring metrics."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd
import psycopg2
from evidently import Report
from evidently.metrics import MissingValueCount
from evidently.presets import DataDriftPreset
from prometheus_client import CollectorRegistry, Gauge, push_to_gateway

from src.common.config import (
    METRIC_DATA_DRIFT_PSI,
    METRIC_DATASET_DRIFT_DETECTED,
    METRIC_DATASET_DRIFT_SHARE,
    METRIC_MEAN_PREDICTED_PROB,
    METRIC_MISSING_VALUE_RATIO,
    METRIC_PREDICTION_DRIFT_SCORE,
    PUSHGATEWAY_JOB_NAME,
    Settings,
)

MONITORED_COLUMNS = (
    "department",
    "seniority_level",
    "work_mode",
    "hourly_rate_eur",
    "compa_ratio",
    "tenure_years",
    "months_since_promotion",
    "distance_km",
    "daily_hours",
    "is_weekend_work",
    "billable_ratio",
    "enps_score",
    "work_life_balance",
    "compensation_fairness",
    "manager_support",
    "career_growth",
    "prediction_proba",
)
DRIFT_SHARE_THRESHOLD = 0.30
CRITICAL_PSI_THRESHOLD = 0.20


def parse_drift_metrics(metrics: list[dict]) -> tuple[float, dict[str, float]]:
    """Read the drifted share and per-column PSI from Evidently's snapshot."""
    share = next(
        float(metric["value"]["share"])
        for metric in metrics
        if metric["config"]["type"].endswith(":DriftedColumnsCount")
    )
    per_feature = {
        metric["config"]["column"]: float(metric["value"])
        for metric in metrics
        if metric["config"]["type"].endswith(":ValueDrift")
    }
    return share, per_feature


def run(
    reference_path: Path,
    current_path: Path,
    batch_name: str,
    html_report_path: Path | None = None,
) -> None:
    """Compare one batch and publish its latest gauges and audit history."""
    settings = Settings.from_env()
    reference = pd.read_parquet(reference_path)
    current = pd.read_parquet(current_path)
    if reference.empty or current.empty:
        raise ValueError("The reference and current batches both need data.")
    if not {"daily_hours", "enps_score"} <= set(reference.columns).intersection(current.columns):
        raise ValueError("Both batches need daily_hours and enps_score.")
    if "prediction_proba" not in current:
        raise ValueError("The current batch needs prediction_proba from batch inference.")

    columns = [
        name for name in MONITORED_COLUMNS if name in reference.columns and name in current.columns
    ]
    report = Report(
        [
            DataDriftPreset(method="psi", drift_share=DRIFT_SHARE_THRESHOLD),
            MissingValueCount(column="enps_score"),
        ],
        include_tests=True,
    )
    snapshot = report.run(reference_data=reference[columns], current_data=current[columns])
    drift_share, feature_psi = parse_drift_metrics(snapshot.dict()["metrics"])
    prediction_psi = feature_psi.get("prediction_proba", 0.0)
    # A severe change in logged hours is actionable even when few columns drift.
    drift_detected = (
        drift_share >= DRIFT_SHARE_THRESHOLD
        or prediction_psi >= CRITICAL_PSI_THRESHOLD
        or feature_psi["daily_hours"] >= CRITICAL_PSI_THRESHOLD
    )
    missing_ratios = current[columns].isna().mean()
    mean_probability = float(current["prediction_proba"].mean())

    if html_report_path is not None:
        html_report_path.parent.mkdir(parents=True, exist_ok=True)
        snapshot.save_html(str(html_report_path))

    model_name = settings.mlflow_model_name
    model_version = None
    if "model_uri" in current:
        model_uris = current["model_uri"].dropna().unique()
        if len(model_uris) != 1 or not model_uris[0].startswith("models:/"):
            raise ValueError("The batch must contain exactly one MLflow Registry model URI.")
        model_name, _, selector = (
            model_uris[0].removeprefix("models:/").replace("@", "/", 1).partition("/")
        )
        if selector.isdecimal():
            model_version = selector
    if "model_version" in current:
        versions = current["model_version"].dropna().unique()
        if len(versions) > 1:
            raise ValueError("The batch contains multiple model versions.")
        if len(versions) == 1:
            model_version = str(versions[0])

    registry = CollectorRegistry()
    psi_gauge = Gauge(
        METRIC_DATA_DRIFT_PSI, "Population stability index", ["feature"], registry=registry
    )
    for feature, psi in feature_psi.items():
        psi_gauge.labels(feature=feature).set(psi)

    missing_gauge = Gauge(
        METRIC_MISSING_VALUE_RATIO, "Missing value share", ["feature"], registry=registry
    )
    for feature, missing_ratio in missing_ratios.items():
        missing_gauge.labels(feature=feature).set(missing_ratio)

    for name, description, value in (
        (METRIC_DATASET_DRIFT_SHARE, "Share of features with detected drift", drift_share),
        (METRIC_DATASET_DRIFT_DETECTED, "Dataset drift detected", int(drift_detected)),
        (METRIC_PREDICTION_DRIFT_SCORE, "Prediction population stability index", prediction_psi),
        (METRIC_MEAN_PREDICTED_PROB, "Mean predicted churn probability", mean_probability),
    ):
        Gauge(name, description, registry=registry).set(value)

    connection = psycopg2.connect(settings.monitoring_postgres_dsn, connect_timeout=10)
    try:
        with connection, connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO drift_runs (
                    batch_name, model_name, model_version, dataset_drift_detected,
                    drifted_features_share, max_feature_psi, prediction_drift_score,
                    enps_missing_ratio, daily_hours_mean, mean_predicted_prob, report_path
                ) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    batch_name,
                    model_name,
                    model_version,
                    bool(drift_detected),
                    drift_share,
                    max(feature_psi.values()),
                    prediction_psi,
                    float(missing_ratios["enps_score"]),
                    float(current["daily_hours"].mean()),
                    mean_probability,
                    str(html_report_path) if html_report_path else None,
                ),
            )
            push_to_gateway(
                settings.pushgateway_url,
                job=PUSHGATEWAY_JOB_NAME,
                grouping_key={"batch": batch_name},
                registry=registry,
            )
    finally:
        connection.close()
    print(
        f"{batch_name}: drift={drift_detected}, features drifting={drift_share:.1%}, "
        f"daily_hours PSI={feature_psi['daily_hours']:.4f}, "
        f"missing eNPS={missing_ratios['enps_score']:.1%}."
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate data & prediction drift with Evidently AI."
    )
    parser.add_argument(
        "--reference",
        type=Path,
        required=True,
        help="Reference dataset Parquet (e.g. data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--current",
        type=Path,
        required=True,
        help="Current scored production batch Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Batch label shown in Grafana and Postgres (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--html-report",
        type=Path,
        default=None,
        help="Optional HTML report path (e.g. reports/drift_T1_normal.html).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        reference_path=args.reference,
        current_path=args.current,
        batch_name=args.batch_name,
        html_report_path=args.html_report,
    )
