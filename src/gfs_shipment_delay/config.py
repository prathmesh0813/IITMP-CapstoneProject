"""Configuration management for GFS Shipment Delay Risk Prediction."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

DEFAULT_LEAKAGE_COLUMNS: tuple[str, ...] = (
    "penalty_cost",
    "complaint_flag",
    "customer_satisfaction_score",
)

DEFAULT_IDENTIFIER_COLUMNS: tuple[str, ...] = (
    "shipment_id",
    "supplier_internal_code",
    "warehouse_manager_id",
)

DEFAULT_NON_PREDICTIVE_COLUMNS: tuple[str, ...] = (
    "shipment_color_code",
    "routing_template_version",
    "operational_cluster_id",
)

DEFAULT_MODELS: tuple[str, ...] = (
    "dummy",
    "logistic_regression",
    "decision_tree",
    "random_forest",
    "extra_trees",
    "xgboost",
    "lightgbm",
    "catboost",
)


@dataclass(frozen=True)
class ProjectConfig:
    """Strongly typed configuration for training, auditing, and inference."""

    project_name: str = "gfs-shipment-delay"
    experiment_name: str = "gfs-shipment-delay"
    random_seed: int = 42

    raw_features: Path = Path("data/raw/GFS_Project_Horizon.csv")
    raw_labels: Path = Path("data/raw/delay_labels.csv")
    processed_dir: Path = Path("data/processed")
    artifacts_dir: Path = Path("artifacts")
    mlflow_tracking_uri: str = "sqlite:///mlflow.db"

    date_column: str = "shipment_date"
    id_column: str = "shipment_id"
    target_column: str = "delay_flag"
    train_frac: float = 0.70
    val_frac: float = 0.15
    test_frac: float = 0.15

    leakage_columns: tuple[str, ...] = DEFAULT_LEAKAGE_COLUMNS
    identifier_columns: tuple[str, ...] = DEFAULT_IDENTIFIER_COLUMNS
    non_predictive_columns: tuple[str, ...] = DEFAULT_NON_PREDICTIVE_COLUMNS

    models: tuple[str, ...] = DEFAULT_MODELS
    threshold_strategy: str = "f1"
    shap_sample_size: int = 500
    registered_model_name: str = "gfs-shipment-delay-champion"
    champion_alias: str = "champion"
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ProjectConfig":
        """Load configuration from a YAML file, resolving defaults."""
        config_path = Path(path)
        raw = yaml.safe_load(config_path.read_text(encoding="utf-8")) or {}
        paths = raw.get("paths", {})
        split = raw.get("split", {})
        audit = raw.get("audit", {})
        modeling = raw.get("modeling", {})

        return cls(
            project_name=raw.get("project_name", cls.project_name),
            experiment_name=raw.get("experiment_name", cls.experiment_name),
            random_seed=int(raw.get("random_seed", cls.random_seed)),
            raw_features=Path(paths.get("raw_features", cls.raw_features)),
            raw_labels=Path(paths.get("raw_labels", cls.raw_labels)),
            processed_dir=Path(paths.get("processed_dir", cls.processed_dir)),
            artifacts_dir=Path(paths.get("artifacts_dir", cls.artifacts_dir)),
            mlflow_tracking_uri=str(
                paths.get("mlflow_tracking_uri", cls.mlflow_tracking_uri)
            ),
            date_column=str(split.get("date_column", cls.date_column)),
            id_column=str(split.get("id_column", cls.id_column)),
            target_column=str(split.get("target_column", cls.target_column)),
            train_frac=float(split.get("train_frac", cls.train_frac)),
            val_frac=float(split.get("val_frac", cls.val_frac)),
            test_frac=float(split.get("test_frac", cls.test_frac)),
            leakage_columns=tuple(audit.get("leakage_columns", DEFAULT_LEAKAGE_COLUMNS)),
            identifier_columns=tuple(
                audit.get("identifier_columns", DEFAULT_IDENTIFIER_COLUMNS)
            ),
            non_predictive_columns=tuple(
                audit.get("non_predictive_columns", DEFAULT_NON_PREDICTIVE_COLUMNS)
            ),
            models=tuple(modeling.get("models", DEFAULT_MODELS)),
            threshold_strategy=str(
                modeling.get("threshold_strategy", cls.threshold_strategy)
            ),
            shap_sample_size=int(
                modeling.get("shap_sample_size", cls.shap_sample_size)
            ),
            registered_model_name=str(
                modeling.get("registered_model_name", cls.registered_model_name)
            ),
            champion_alias=str(
                modeling.get("champion_alias", cls.champion_alias)
            ),
        )
