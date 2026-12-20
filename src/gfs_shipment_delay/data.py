"""Day 2 (W1-D2-D): CSV ingestion, schema validation, deduplication, and region canonicalization."""

from __future__ import annotations

import pandas as pd

from gfs_shipment_delay.config import ProjectConfig

REQUIRED_FEATURE_COLUMNS: tuple[str, ...] = (
    "shipment_id",
    "shipment_date",
    "shipment_type",
    "shipment_priority",
    "shipment_weight_kg",
    "shipment_volume_cbm",
    "supplier_id",
    "supplier_rating",
    "supplier_region",
    "supplier_previous_delay_count",
    "warehouse_id",
    "warehouse_capacity",
    "warehouse_utilization_pct",
    "warehouse_processing_time_hrs",
    "vehicle_type",
    "vehicle_age_years",
    "maintenance_overdue_days",
    "route_id",
    "route_distance_km",
    "estimated_travel_time_hrs",
    "route_risk_score",
    "temperature",
    "rainfall_mm",
    "storm_warning",
    "inventory_available",
    "inventory_shortage_flag",
    "customer_tier",
    "customer_region",
    "transportation_cost",
    "warehouse_cost",
    "fuel_cost",
)

REGION_CANONICAL_MAP: dict[str, str] = {
    "n": "North",
    "north": "North",
    "s": "South",
    "south": "South",
    "e": "East",
    "east": "East",
    "w": "West",
    "west": "West",
}


def canonicalize_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Normalize string categoricals and clean dirty region codes."""
    out = df.copy()
    object_cols = out.select_dtypes(include=["object", "string"]).columns
    for col in object_cols:
        out[col] = out[col].astype("string").str.strip()

    if "supplier_region" in out.columns:
        lowered = out["supplier_region"].str.lower()
        mapped = lowered.map(REGION_CANONICAL_MAP)
        out["supplier_region"] = mapped.fillna(out["supplier_region"])

    if "customer_region" in out.columns:
        lowered = out["customer_region"].str.lower()
        mapped = lowered.map(REGION_CANONICAL_MAP)
        out["customer_region"] = mapped.fillna(out["customer_region"])

    return out


def validate_schema(
    features_df: pd.DataFrame, labels_df: pd.DataFrame, config: ProjectConfig
) -> None:
    """Validate that required feature and target columns exist."""
    missing_feat = [c for c in REQUIRED_FEATURE_COLUMNS if c not in features_df.columns]
    if missing_feat:
        raise ValueError(f"Missing required feature columns: {missing_feat}")

    required_label_cols = [config.id_column, config.target_column]
    missing_lbl = [c for c in required_label_cols if c not in labels_df.columns]
    if missing_lbl:
        raise ValueError(f"Missing required label columns: {missing_lbl}")


def load_and_clean_data(config: ProjectConfig) -> tuple[pd.DataFrame, dict[str, object]]:
    """Load raw CSVs, validate schema, deduplicate shipments, and canonicalize regions."""
    features_df = pd.read_csv(config.raw_features)
    labels_df = pd.read_csv(config.raw_labels)
    validate_schema(features_df, labels_df, config)

    raw_feature_rows = len(features_df)
    dedup_features = features_df.drop_duplicates(
        subset=[config.id_column], keep="first"
    ).copy()
    dedup_labels = labels_df.drop_duplicates(
        subset=[config.id_column], keep="first"
    ).copy()
    duplicate_rows_removed = raw_feature_rows - len(dedup_features)

    dedup_features = canonicalize_categories(dedup_features)

    merged = dedup_features.merge(
        dedup_labels[[config.id_column, config.target_column]],
        on=config.id_column,
        how="inner",
        validate="one_to_one",
    )

    merged[config.date_column] = pd.to_datetime(
        merged[config.date_column], format="%d-%m-%Y", errors="raise"
    )
    merged = merged.sort_values(
        [config.date_column, config.id_column], ascending=[True, True]
    ).reset_index(drop=True)

    summary: dict[str, object] = {
        "raw_feature_rows": raw_feature_rows,
        "raw_label_rows": len(labels_df),
        "duplicate_rows_removed": duplicate_rows_removed,
        "unique_shipments": len(merged),
        "supplier_regions": sorted(merged["supplier_region"].dropna().unique().tolist()),
        "date_min": str(merged[config.date_column].min().date()),
        "date_max": str(merged[config.date_column].max().date()),
    }
    return merged, summary