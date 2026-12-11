"""Feast definitions for CorpTech employee churn features."""

from __future__ import annotations

import os
from datetime import timedelta

from feast import Entity, FeatureView, Field, FileSource, ValueType
from feast.types import Float64, Int64, String

OFFLINE_FEATURES_URI = "s3://feast-offline/features/employee_churn_features.parquet"
S3_ENDPOINT_URL = os.getenv("FEAST_S3_ENDPOINT_URL", "http://minio:9000")
DEFAULT_FEATURE_TTL = timedelta(days=365)

emp_id = Entity(name="emp_id", join_keys=["emp_id"], value_type=ValueType.STRING)


def make_feature_view(path: str = OFFLINE_FEATURES_URI) -> FeatureView:
    """Define the online view and its corresponding offline Parquet source."""
    source = FileSource(
        name="employee_churn_parquet",
        path=path,
        timestamp_field="event_timestamp",
        created_timestamp_column="created_timestamp",
        s3_endpoint_override=S3_ENDPOINT_URL,
    )
    return FeatureView(
        name="employee_churn_features",
        entities=[emp_id],
        ttl=DEFAULT_FEATURE_TTL,
        schema=[
            Field(name="avg_daily_hours_7d", dtype=Float64),
            Field(name="avg_daily_hours_30d", dtype=Float64),
            Field(name="overtime_days_7d", dtype=Int64),
            Field(name="weekend_work_days_30d", dtype=Int64),
            Field(name="avg_billable_ratio_30d", dtype=Float64),
            Field(name="department", dtype=String),
            Field(name="seniority_level", dtype=String),
            Field(name="work_mode", dtype=String),
            Field(name="compa_ratio", dtype=Float64),
            Field(name="tenure_years", dtype=Float64),
            Field(name="months_since_promotion", dtype=Float64),
            Field(name="distance_km", dtype=Float64),
            Field(name="daily_hours", dtype=Float64),
            Field(name="enps_score", dtype=Float64),
            Field(name="work_life_balance", dtype=Float64),
            Field(name="compensation_fairness", dtype=Float64),
            Field(name="manager_support", dtype=Float64),
            Field(name="career_growth", dtype=Float64),
        ],
        source=source,
        online=True,
    )


employee_churn_features = make_feature_view()
