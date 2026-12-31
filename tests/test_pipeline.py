"""Focused tests for Abhishek Jha's boosting and evaluation contribution."""

from __future__ import annotations

import numpy as np
import pandas as pd

from gfs_shipment_delay.evaluate import (
    compute_daily_capacity_report,
    compute_operational_insights,
    compute_threshold_tradeoffs,
    select_optimal_threshold,
)
from gfs_shipment_delay.models import build_estimator


def test_xgboost_and_lightgbm_factories() -> None:
    xgb, xgb_params = build_estimator("xgboost", pos_weight=5.0)
    lgbm, lgbm_params = build_estimator("lightgbm", pos_weight=5.0)

    assert xgb.__class__.__name__ == "XGBClassifier"
    assert lgbm.__class__.__name__ == "LGBMClassifier"
    assert xgb_params["scale_pos_weight"] == 5.0
    assert lgbm_params["scale_pos_weight"] == 5.0


def test_metrics_threshold_and_capacity_report() -> None:
    y_true = np.array([0, 0, 0, 1, 1, 1])
    y_prob = np.array([0.05, 0.10, 0.25, 0.60, 0.80, 0.90])

    threshold = select_optimal_threshold(y_true, y_prob, strategy="f1")
    tradeoffs = compute_threshold_tradeoffs(y_true, y_prob)
    assert threshold >= 0.5
    assert len(tradeoffs) == 6

    val_dates = pd.Series(pd.date_range("2025-01-01", periods=6, freq="D"))
    test_dates = pd.Series(pd.date_range("2025-01-07", periods=6, freq="D"))
    report = compute_daily_capacity_report(
        val_dates,
        y_true,
        y_prob,
        test_dates,
        y_true,
        y_prob,
        daily_capacities=(5, 10),
        f1_threshold=threshold,
    )

    assert len(report) == 3
    assert "test_delays_identified_tp" in report.columns


def test_operational_segment_insights() -> None:
    df = pd.DataFrame({
        "delay_flag": [0, 1, 1, 0],
        "storm_warning": [0, 1, 1, 0],
        "warehouse_utilization_pct": [50, 90, 95, 70],
    })

    insights = compute_operational_insights(df)
    assert insights["storm_warning"][0]["segment"] in {"1", "0"}
    assert len(insights["warehouse_utilization_bucket"]) == 4
