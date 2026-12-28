"""Imbalance-aware evaluation and operational capacity reporting."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
)


def select_optimal_threshold(y_true: np.ndarray, y_prob: np.ndarray, strategy: str = "f1") -> float:
    """Select a validation threshold using F1 optimization."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.asarray(y_prob, dtype=float)
    if len(np.unique(y_prob)) <= 1:
        return 0.5

    precision, recall, thresholds = precision_recall_curve(y_true, y_prob)
    if len(thresholds) == 0:
        return 0.5
    if strategy != "f1":
        raise ValueError(f"Unsupported threshold strategy: {strategy}")

    precision = precision[:-1]
    recall = recall[:-1]
    denominator = precision + recall
    f1 = np.where(denominator > 0, 2 * precision * recall / denominator, 0.0)
    return float(thresholds[int(np.argmax(f1))])


def compute_classification_metrics(y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5) -> dict[str, float]:
    """Compute ranking, binary classification, and calibration metrics."""
    y_true = np.asarray(y_true, dtype=int)
    y_prob = np.clip(np.asarray(y_prob, dtype=float), 1e-7, 1 - 1e-7)
    y_pred = (y_prob >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    has_both = len(np.unique(y_true)) > 1

    return {
        "pr_auc": float(average_precision_score(y_true, y_prob)) if has_both else 0.0,
        "roc_auc": float(roc_auc_score(y_true, y_prob)) if has_both else 0.5,
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "brier_score": float(brier_score_loss(y_true, y_prob)),
        "threshold": float(threshold),
        "positive_rate_pred": float(y_pred.mean()),
        "tn": float(tn), "fp": float(fp), "fn": float(fn), "tp": float(tp),
    }


def compute_threshold_tradeoffs(y_true: np.ndarray, y_prob: np.ndarray, thresholds: tuple[float, ...] = (0.30, 0.40, 0.50, 0.60, 0.70, 0.80)) -> pd.DataFrame:
    """Compare fixed probability cutoffs for operations trade-offs."""
    rows = []
    for threshold in thresholds:
        metrics = compute_classification_metrics(y_true, y_prob, threshold)
        rows.append({
            "threshold": round(threshold, 4),
            "alert_rate": round(metrics["positive_rate_pred"], 4),
            "precision": round(metrics["precision"], 4),
            "recall": round(metrics["recall"], 4),
            "f1": round(metrics["f1"], 4),
            "tp": int(metrics["tp"]), "fp": int(metrics["fp"]), "fn": int(metrics["fn"]),
        })
    return pd.DataFrame(rows)


def compute_daily_capacity_report(
    val_dates: pd.Series,
    y_val: np.ndarray,
    val_prob: np.ndarray,
    test_dates: pd.Series,
    y_test: np.ndarray,
    test_prob: np.ndarray,
    daily_capacities: tuple[int, ...] = (5, 8, 10, 12, 15),
    f1_threshold: float | None = None,
) -> pd.DataFrame:
    """Calibrate review-volume thresholds on validation and test once on holdout."""
    val_days = max(int(pd.to_datetime(val_dates).dt.date.nunique()), 1)
    test_days = max(int(pd.to_datetime(test_dates).dt.date.nunique()), 1)
    val_avg_daily_shipments = len(y_val) / val_days
    test_base_rate = float(np.mean(y_test))
    test_total_delays = max(int(np.sum(y_test)), 1)

    rows: list[dict[str, object]] = []
    for capacity in daily_capacities:
        target_alert_rate = min(max(capacity / max(val_avg_daily_shipments, 1), 0.01), 0.99)
        threshold = float(np.quantile(val_prob, 1 - target_alert_rate))
        metrics = compute_classification_metrics(y_test, test_prob, threshold)
        total_alerts = int(metrics["tp"] + metrics["fp"])
        tp = int(metrics["tp"])
        rows.append({
            "operating_mode": f"Capacity {capacity}/day",
            "target_daily_reviews": capacity,
            "val_calibrated_threshold": round(threshold, 6),
            "test_days": test_days,
            "test_actual_daily_alerts": round(total_alerts / test_days, 2),
            "test_total_alerts": total_alerts,
            "test_delays_identified_tp": tp,
            "test_delays_identified_per_day": round(tp / test_days, 2),
            "test_total_actual_delays": test_total_delays,
            "test_recall_pct": round(metrics["recall"] * 100, 2),
            "test_precision_pct": round(metrics["precision"] * 100, 2),
            "test_f1": round(metrics["f1"], 4),
            "lift_vs_random": round(metrics["precision"] / max(test_base_rate, 1e-6), 2),
        })

    if f1_threshold is not None:
        metrics = compute_classification_metrics(y_test, test_prob, f1_threshold)
        total_alerts = int(metrics["tp"] + metrics["fp"])
        rows.append({
            "operating_mode": "F1-Optimal (Val)",
            "target_daily_reviews": round(total_alerts / test_days, 1),
            "val_calibrated_threshold": round(float(f1_threshold), 6),
            "test_days": test_days,
            "test_actual_daily_alerts": round(total_alerts / test_days, 2),
            "test_total_alerts": total_alerts,
            "test_delays_identified_tp": int(metrics["tp"]),
            "test_delays_identified_per_day": round(metrics["tp"] / test_days, 2),
            "test_total_actual_delays": test_total_delays,
            "test_recall_pct": round(metrics["recall"] * 100, 2),
            "test_precision_pct": round(metrics["precision"] * 100, 2),
            "test_f1": round(metrics["f1"], 4),
            "lift_vs_random": round(metrics["precision"] / max(test_base_rate, 1e-6), 2),
        })

    return pd.DataFrame(rows)


def compute_operational_insights(df: pd.DataFrame, target_col: str = "delay_flag") -> dict[str, Any]:
    """Summarize delay prevalence across operational segments."""
    insights: dict[str, Any] = {}
    for column in ("storm_warning", "shipment_type", "shipment_priority", "supplier_region", "customer_tier"):
        if column not in df.columns:
            continue
        grouped = df.groupby(column, dropna=False)[target_col].agg(["count", "sum", "mean"])
        grouped = grouped.sort_values("mean", ascending=False)
        insights[column] = [{"segment": str(index), "shipments": int(row["count"]), "delayed": int(row["sum"]), "delay_rate": round(float(row["mean"]), 4)} for index, row in grouped.iterrows()]

    if "warehouse_utilization_pct" in df.columns:
        bins = pd.cut(df["warehouse_utilization_pct"], bins=[0, 60, 75, 85, 100], labels=["<=60%", "60-75%", "75-85%", ">85%"], include_lowest=True)
        grouped = df.groupby(bins, observed=False)[target_col].agg(["count", "sum", "mean"])
        insights["warehouse_utilization_bucket"] = [{"segment": str(index), "shipments": int(row["count"]), "delayed": int(row["sum"]), "delay_rate": round(float(row["mean"]), 4)} for index, row in grouped.iterrows()]
    return insights
