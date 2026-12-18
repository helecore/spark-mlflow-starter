"""Shared rolling employee features for training and batch inference."""

from pyspark.sql import DataFrame, Window
from pyspark.sql import functions as F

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
