"""Train and evaluate two churn models on point-in-time Feast features."""

from __future__ import annotations

import argparse
from pathlib import Path

import dask
import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import numpy as np
import pandas as pd
from feast import FeatureStore
from lightgbm import LGBMClassifier
from mlflow import MlflowClient
from mlflow.exceptions import MlflowException
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.common.config import Settings

TARGET = "churned_within_30d"
ENTITY_COLUMNS = ["emp_id", "event_timestamp", TARGET]
FEATURE_VIEW = "employee_churn_features"
CATEGORICAL_FEATURES = ["department", "seniority_level", "work_mode"]
RETENTION_SAVINGS_EUR = 13_000.0
INTERVENTION_COST_EUR = 2_000.0


def load_training_data(entity_input: Path, feast_repo: Path) -> tuple[pd.DataFrame, list[str]]:
    """Retrieve historical features for each labeled employee snapshot in T0."""
    spine = pd.read_parquet(entity_input, columns=ENTITY_COLUMNS)
    if spine.empty:
        raise ValueError("The training entity spine is empty.")
    spine["event_timestamp"] = pd.to_datetime(spine["event_timestamp"], utc=True)
    keys = ["emp_id", "event_timestamp"]
    if spine[keys].isna().any().any() or spine.duplicated(keys).any():
        raise ValueError("The training entity spine requires complete, unique employee-time keys.")
    if not spine[TARGET].isin([0, 1]).all():
        raise ValueError("The churn label must be binary and present on every training row.")

    store = FeatureStore(repo_path=str(feast_repo))
    feature_names = [field.name for field in store.get_feature_view(FEATURE_VIEW).features]
    feature_refs = [f"{FEATURE_VIEW}:{name}" for name in feature_names]
    # The file offline store merges on employee ID before filtering timestamps.
    # Bound the intermediate join size while keeping the full feature history available.
    batch_size = 4_000
    batches = []
    print(f"Retrieving point-in-time Feast features for {len(spine):,} snapshots.")
    with dask.config.set(scheduler="synchronous"):
        for start in range(0, len(spine), batch_size):
            batch = spine.iloc[start : start + batch_size]
            job = store.get_historical_features(entity_df=batch, features=feature_refs)
            batches.append(job.to_df())
            if len(batches) % 10 == 0:
                print(f"Joined {min(start + batch_size, len(spine)):,} snapshots.")
    joined = pd.concat(batches, ignore_index=True)
    if len(joined) != len(spine) or joined.duplicated(keys).any():
        raise ValueError("The Feast historical join changed the employee-time spine.")
    if joined["avg_daily_hours_7d"].isna().any():
        raise ValueError("Some labeled snapshots have no matching point-in-time feature row.")
    return joined, feature_names


def temporal_split(data: pd.DataFrame, cutoff_date: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Use UTC snapshots strictly before the cutoff for training."""
    cutoff = pd.to_datetime(cutoff_date, utc=True, format="%Y-%m-%d")
    before_cutoff = data["event_timestamp"] < cutoff
    train, validation = data.loc[before_cutoff], data.loc[~before_cutoff]
    if train[TARGET].nunique() != 2 or validation[TARGET].nunique() != 2:
        raise ValueError("Both temporal splits need examples of both churn classes.")
    return train, validation


def candidate_pipelines(feature_names: list[str]) -> dict[str, Pipeline]:
    """Build independent pipelines with the same feature inputs."""
    categorical = [name for name in feature_names if name in CATEGORICAL_FEATURES]
    numerical = [name for name in feature_names if name not in categorical]
    estimators = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=500),
        "lightgbm": LGBMClassifier(
            class_weight="balanced",
            importance_type="gain",
            learning_rate=0.05,
            n_estimators=200,
            n_jobs=4,
            random_state=42,
            verbosity=-1,
        ),
    }
    pipelines = {}
    for name, classifier in estimators.items():
        preprocess = ColumnTransformer(
            [
                (
                    "numeric",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="median")),
                            ("scaler", StandardScaler()),
                        ]
                    ),
                    numerical,
                ),
                (
                    "category",
                    Pipeline(
                        [
                            ("imputer", SimpleImputer(strategy="most_frequent")),
                            (
                                "one_hot",
                                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                            ),
                        ]
                    ),
                    categorical,
                ),
            ],
            verbose_feature_names_out=False,
        ).set_output(transform="pandas")
        pipelines[name] = Pipeline([("preprocess", preprocess), ("classifier", classifier)])
    return pipelines


def score_model(model: Pipeline, features: pd.DataFrame, labels: pd.Series) -> dict[str, float]:
    """Score the model with its persisted classifier decision rule."""
    predictions = model.predict(features)
    probabilities = model.predict_proba(features)[:, 1]
    flagged = predictions == 1
    true_positives = np.count_nonzero(flagged & (labels.to_numpy() == 1))
    false_positives = np.count_nonzero(flagged & (labels.to_numpy() == 0))
    return {
        "roc_auc": float(roc_auc_score(labels, probabilities)),
        "f1": float(f1_score(labels, predictions, zero_division=0)),
        "business_profit_eur": float(
            true_positives * RETENTION_SAVINGS_EUR - false_positives * INTERVENTION_COST_EUR
        ),
    }


def feature_importance_plot(model: Pipeline, family: str) -> plt.Figure:
    names = model.named_steps["preprocess"].get_feature_names_out()
    classifier = model.named_steps["classifier"]
    if isinstance(classifier, LogisticRegression):
        importance = np.abs(classifier.coef_[0])
        x_label = "Absolute coefficient"
    else:
        importance = classifier.feature_importances_
        x_label = "Split gain"
    top = pd.Series(importance, index=names).nlargest(15).sort_values()
    fig, axis = plt.subplots(figsize=(8, 6), layout="constrained")
    top.plot.barh(ax=axis, title=f"Feature importance: {family}")
    axis.set_xlabel(x_label)
    return fig


def run(
    entity_input: Path,
    feast_repo: Path,
    experiment_name: str,
    model_name: str,
    champion_alias: str,
    cutoff_date: str,
) -> None:
    """Track both model families and promote the best profitable challenger."""
    data, feature_names = load_training_data(entity_input, feast_repo)
    train, validation = temporal_split(data, cutoff_date)
    train_x, train_y = train[feature_names], train[TARGET]
    val_x, val_y = validation[feature_names], validation[TARGET]
    print(
        f"Train: {len(train):,} rows, {int(train_y.sum()):,} positives. "
        f"Validation: {len(validation):,} rows, {int(val_y.sum()):,} positives."
    )

    plt.switch_backend("Agg")
    mlflow.set_tracking_uri(Settings.from_env().mlflow_tracking_uri)
    mlflow.set_experiment(experiment_name)
    client = MlflowClient()
    winning_profit = -float("inf")
    winning_uri = ""
    for family, candidate in candidate_pipelines(feature_names).items():
        candidate.fit(train_x, train_y)
        metrics = score_model(candidate, val_x, val_y)
        with mlflow.start_run(run_name=family):
            mlflow.log_params(
                {
                    "family": family,
                    "cutoff_date": cutoff_date,
                    "train_rows": len(train),
                    "validation_rows": len(validation),
                    **candidate.named_steps["classifier"].get_params(deep=False),
                }
            )
            mlflow.log_dict({"features": feature_names}, "features.json")
            mlflow.log_metrics(metrics)
            figure = feature_importance_plot(candidate, family)
            try:
                mlflow.log_figure(figure, "feature_importance.png")
            finally:
                plt.close(figure)
            example = val_x.head(5)
            model_info = mlflow.sklearn.log_model(
                sk_model=candidate,
                name="model",
                signature=infer_signature(example, candidate.predict(example)),
                input_example=example,
                skops_trusted_types=[
                    "collections.OrderedDict",
                    "numpy.dtype",
                    "lightgbm.basic.Booster",
                    "lightgbm.sklearn.LGBMClassifier",
                ],
            )
        print(f"{family}: {metrics}")
        if metrics["business_profit_eur"] > winning_profit:
            winning_profit = metrics["business_profit_eur"]
            winning_uri = model_info.model_uri

    try:
        champion = client.get_model_version_by_alias(model_name, champion_alias)
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
    else:
        current = mlflow.sklearn.load_model(f"models:/{model_name}/{champion.version}")
        current_profit = score_model(current, val_x, val_y)["business_profit_eur"]
        if winning_profit <= current_profit:
            print(f"Kept @{champion_alias} v{champion.version}: EUR {current_profit:,.0f}.")
            return

    version = mlflow.register_model(winning_uri, model_name)
    client.set_registered_model_alias(model_name, champion_alias, version.version)
    print(f"Promoted @{champion_alias} to version {version.version}: EUR {winning_profit:,.0f}.")


def parse_args() -> argparse.Namespace:
    settings = Settings.from_env()
    parser = argparse.ArgumentParser(
        description="Train churn model via Feast & register @champion in MLflow."
    )
    parser.add_argument(
        "--entity-input",
        type=Path,
        default=Path("data/raw_T0_train.parquet"),
        help="Path to labeled T0 entity dataset (default: data/raw_T0_train.parquet).",
    )
    parser.add_argument(
        "--feast-repo",
        type=Path,
        default=settings.feast_repo_path,
        help="Path to Feast repository (default: feature_repo).",
    )
    parser.add_argument(
        "--experiment-name",
        default="corptech-employee-churn",
        help="MLflow experiment name (default: corptech-employee-churn).",
    )
    parser.add_argument(
        "--model-name",
        default=settings.mlflow_model_name,
        help=f"MLflow registered model name (default: {settings.mlflow_model_name}).",
    )
    parser.add_argument(
        "--champion-alias",
        default=settings.mlflow_champion_alias,
        help=f"MLflow alias for production model (default: {settings.mlflow_champion_alias}).",
    )
    parser.add_argument(
        "--cutoff-date",
        default="2026-05-15",
        help="Temporal train/validation cutoff date YYYY-MM-DD (default: 2026-05-15).",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    run(
        entity_input=args.entity_input,
        feast_repo=args.feast_repo,
        experiment_name=args.experiment_name,
        model_name=args.model_name,
        champion_alias=args.champion_alias,
        cutoff_date=args.cutoff_date,
    )
