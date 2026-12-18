"""Score production batches using a model from the MLflow registry."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import NamedTemporaryFile

import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd

from src.common.config import Settings
from src.common.rolling_features import build_features
from src.common.spark_session import get_spark_session


def run(
    input_path: Path,
    output_path: Path,
    batch_name: str,
    model_uri: str,
) -> None:
    """Compute rolling features, score a batch, and publish its Parquet output."""
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    model = mlflow.sklearn.load_model(model_uri)
    feature_names = list(model.feature_names_in_)
    (positive_class,) = np.flatnonzero(model.classes_ == 1)

    spark = get_spark_session("corptech-batch-inference")
    try:
        raw = spark.read.parquet(input_path.as_posix())
        batch = build_features(raw).drop("created_timestamp")
        missing = sorted(set(feature_names).difference(batch.columns))
        if missing:
            raise ValueError(f"Missing model inputs: {', '.join(missing)}")
        scored = batch.toPandas()
    finally:
        spark.stop()

    scored["event_timestamp"] = pd.to_datetime(scored["event_timestamp"], utc=True)
    inputs = scored[feature_names]
    scored["prediction"] = model.predict(inputs).astype("int32")
    scored["prediction_proba"] = model.predict_proba(inputs)[:, positive_class]
    scored["batch_name"] = batch_name
    scored["model_uri"] = model_uri

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=output_path.parent, suffix=".parquet", delete=False) as handle:
        temporary_path = Path(handle.name)
    try:
        scored.to_parquet(temporary_path, index=False)
        temporary_path.replace(output_path)
    finally:
        temporary_path.unlink(missing_ok=True)
    print(f"Scored {len(scored):,} rows for {batch_name} using {model_uri}: {output_path}.")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    default_uri = f"models:/{settings.mlflow_model_name}@{settings.mlflow_champion_alias}"
    parser = argparse.ArgumentParser(description="Run batch inference via MLflow @champion.")
    parser.add_argument(
        "--input",
        type=Path,
        required=True,
        help="Input production batch Parquet (e.g. data/raw_T1_prod_normal.parquet).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="Output predictions Parquet (e.g. data/predictions_T1_normal.parquet).",
    )
    parser.add_argument(
        "--batch-name",
        required=True,
        help="Logical batch identifier (e.g. T1_normal or T2_drift).",
    )
    parser.add_argument(
        "--model-uri",
        default=default_uri,
        help=f"MLflow Model Registry URI (default: {default_uri}).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        input_path=args.input,
        output_path=args.output,
        batch_name=args.batch_name,
        model_uri=args.model_uri,
    )
