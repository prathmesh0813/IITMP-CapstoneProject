"""Model factory for candidate and gradient-boosting classifiers."""

from __future__ import annotations

from typing import Any

from lightgbm import LGBMClassifier
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier


def build_estimator(model_name: str, pos_weight: float = 1.0, random_seed: int = 42) -> tuple[Any, dict[str, Any]]:
    """Return an instantiated classifier and its logged hyperparameters."""
    name = model_name.strip().lower()

    if name == "dummy":
        params = {"strategy": "most_frequent"}
        return DummyClassifier(**params), params
    if name == "logistic_regression":
        params = {"max_iter": 1000, "class_weight": "balanced", "random_state": random_seed}
        return LogisticRegression(**params), params
    if name == "decision_tree":
        params = {"max_depth": 8, "min_samples_leaf": 20, "class_weight": "balanced", "random_state": random_seed}
        return DecisionTreeClassifier(**params), params
    if name == "random_forest":
        params = {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 10, "class_weight": "balanced_subsample", "n_jobs": -1, "random_state": random_seed}
        return RandomForestClassifier(**params), params
    if name == "extra_trees":
        params = {"n_estimators": 200, "max_depth": 14, "min_samples_leaf": 10, "class_weight": "balanced_subsample", "n_jobs": -1, "random_state": random_seed}
        return ExtraTreesClassifier(**params), params
    if name == "xgboost":
        params = {"n_estimators": 300, "max_depth": 5, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": round(float(pos_weight), 4), "eval_metric": "aucpr", "n_jobs": -1, "random_state": random_seed}
        return XGBClassifier(**params), params
    if name == "lightgbm":
        params = {"n_estimators": 300, "max_depth": 6, "num_leaves": 31, "learning_rate": 0.05, "subsample": 0.8, "colsample_bytree": 0.8, "scale_pos_weight": round(float(pos_weight), 4), "n_jobs": -1, "random_state": random_seed, "verbose": -1}
        return LGBMClassifier(**params), params

    raise ValueError(f"Unsupported model name: {model_name}")
