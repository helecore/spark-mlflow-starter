"""Build point-in-time employee features and sync the Feast online store."""

from __future__ import annotations

import argparse
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
from feast import FeatureStore, FeatureView
from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

from feature_repo.features import OFFLINE_FEATURES_URI, emp_id, make_feature_view
from src.common.spark_session import get_spark_session

ROLLING_FEATURES = [
    "avg_daily_hours_7d",
    "avg_daily_hours_30d",
    "overtime_days_7d",
    "weekend_work_days_30d",
    "avg_billable_ratio_30d",
]


def build_features(raw: DataFrame) -> DataFrame:
    """Calculate trailing windows over calendar days for daily employee snapshots."""
    # The input has one snapshot per employee and UTC date. Date ranges keep
    # their intended width if any snapshot dates are missing.
    by_day = Window.partitionBy("emp_id").orderBy(F.unix_date(F.to_date("event_timestamp")))
    last_7_days = by_day.rangeBetween(-6, 0)
    last_30_days = by_day.rangeBetween(-29, 0)
    return raw.withColumns(
        {
            "avg_daily_hours_7d": F.avg("daily_hours").over(last_7_days),
            "avg_daily_hours_30d": F.avg("daily_hours").over(last_30_days),
            "overtime_days_7d": F.sum(F.when(F.col("daily_hours") > 9.0, 1).otherwise(0)).over(
                last_7_days
            ),
            "weekend_work_days_30d": F.sum("is_weekend_work").over(last_30_days),
            "avg_billable_ratio_30d": F.avg("billable_ratio").over(last_30_days),
            "created_timestamp": F.current_timestamp(),
        }
    )


def sync_feast(features: DataFrame, store: FeatureStore, view: FeatureView) -> None:
    """Register the view, populate Redis, and verify historical and online values."""
    event_time = F.unix_micros("event_timestamp")
    bounds = features.agg(F.min(event_time).alias("start"), F.max(event_time).alias("end")).first()
    if bounds.start is None:
        raise ValueError("Cannot materialize an empty feature table.")

    start = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=bounds.start)
    end = datetime(1970, 1, 1, tzinfo=UTC) + timedelta(microseconds=bounds.end)
    store.apply([emp_id, view])
    store.materialize(start, end + timedelta(microseconds=1), feature_views=[view.name])

    employee = (
        features.filter(event_time == bounds.end).select("emp_id").orderBy("emp_id").first().emp_id
    )
    sample = (
        features.filter(F.col("emp_id") == employee)
        .orderBy(F.desc("event_timestamp"))
        .select("emp_id", "event_timestamp", *ROLLING_FEATURES)
        .limit(2)
        .toPandas()
    )
    entity_rows = sample[["emp_id", "event_timestamp"]].copy()
    entity_rows["event_timestamp"] = pd.to_datetime(entity_rows["event_timestamp"], utc=True)
    if len(entity_rows) == 2:
        # Query immediately before the newest row to catch any future leakage.
        entity_rows.loc[1, "event_timestamp"] = entity_rows.loc[
            0, "event_timestamp"
        ] - pd.Timedelta(microseconds=1)
    refs = [f"{view.name}:{name}" for name in ROLLING_FEATURES]
    historical = store.get_historical_features(entity_df=entity_rows, features=refs).to_df()
    historical = historical.sort_values("event_timestamp", ascending=False).reset_index(drop=True)
    pd.testing.assert_frame_equal(
        historical[ROLLING_FEATURES], sample[ROLLING_FEATURES], check_dtype=False
    )

    online = store.get_online_features(features=refs, entity_rows=[{"emp_id": employee}]).to_dict()
    pd.testing.assert_frame_equal(
        pd.DataFrame(online)[ROLLING_FEATURES], sample.loc[:0, ROLLING_FEATURES], check_dtype=False
    )
    print(f"Verified {len(sample)} historical lookup(s) and Redis features for {employee}.")


def run(
    input_path: Path,
    output_uri: str = OFFLINE_FEATURES_URI,
    feast_repo: Path = Path("feature_repo"),
    skip_materialize: bool = False,
) -> None:
    """Write the offline features, then register and materialize them in Feast."""
    if output_uri.startswith("s3a://"):
        output_uri = output_uri.replace("s3a://", "s3://", 1)
    if "://" not in output_uri:
        output_uri = Path(output_uri).resolve().as_posix()
    spark_output = (
        output_uri.replace("s3://", "s3a://", 1) if output_uri.startswith("s3://") else output_uri
    )
    view = make_feature_view(output_uri)
    spark = get_spark_session(
        "corptech-build-features",
        extra_conf={"spark.sql.parquet.outputTimestampType": "TIMESTAMP_MICROS"},
    )
    try:
        features = build_features(spark.read.parquet(input_path.as_posix())).select(
            "emp_id", "event_timestamp", "created_timestamp", *(field.name for field in view.schema)
        )
        features.write.mode("overwrite").parquet(spark_output)
        print(f"Wrote offline features to {output_uri}.")
        if not skip_materialize:
            store = FeatureStore(repo_path=str(feast_repo))
            sync_feast(spark.read.parquet(spark_output), store, view)
    finally:
        spark.stop()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build employee churn features and sync Feast.")
    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Input raw Parquet dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--output-uri",
        default=OFFLINE_FEATURES_URI,
        help=f"Target MinIO S3 URI for offline features (default: {OFFLINE_FEATURES_URI}).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=Path("feature_repo"),
        help="Path to the Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--skip-materialize",
        action="store_true",
        help="Skip Feast apply/materialize step after writing offline features.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_uri=args.output_uri,
        feast_repo=args.feast_repo,
        skip_materialize=args.skip_materialize,
    )
