"""
STAGE I - PART 4: Data Integration & Feature Engineering

Uses local datasets only.
Raw datasets are never modified.
Engineered outputs are saved in data/processed/.
"""

import pandas as pd
import numpy as np
import os
import json


# ============================================================
# 0. PATHS
# ============================================================

RAW_TAB = r"data/tabular/Predictive Maintenance Dataset.csv"
RAW_TS = r"data/time series/smart_manufacturing_data.csv"

OUT_DIR = "data/processed"
os.makedirs(OUT_DIR, exist_ok=True)


# ============================================================
# 1. LOAD DATA
# ============================================================

tab = pd.read_csv(RAW_TAB)
ts = pd.read_csv(RAW_TS)

print("Tabular shape:", tab.shape)
print("Time-series shape:", ts.shape)


# ============================================================
# 2. TABULAR DATA - FEATURE ENGINEERING
# ============================================================

tab_feat = tab.copy()

# Mechanical power estimate
tab_feat["power_estimate_W"] = (
    tab_feat["Torque [Nm]"]
    * tab_feat["Rotational speed [rpm]"]
    * (2 * np.pi / 60)
)

# Temperature difference
tab_feat["temp_diff_K"] = (
    tab_feat["Process temperature [K]"]
    - tab_feat["Air temperature [K]"]
)

# Tool wear operational bands
tab_feat["tool_wear_band"] = pd.cut(
    tab_feat["Tool wear [min]"],
    bins=[-1, 50, 100, 150, 200, 300],
    labels=[
        "0-50",
        "51-100",
        "101-150",
        "151-200",
        "201+"
    ]
)

# Torque / RPM ratio
tab_feat["torque_per_rpm"] = (
    tab_feat["Torque [Nm]"]
    / tab_feat["Rotational speed [rpm]"]
)

# Save
tab_feat.to_csv(
    f"{OUT_DIR}/ai4i_tabular_features.csv",
    index=False
)

print(
    "Tabular engineered shape:",
    tab_feat.shape
)


# ============================================================
# 3. TIME-SERIES CLEANING
# ============================================================

ts["timestamp"] = pd.to_datetime(
    ts["timestamp"],
    errors="coerce"
)

# Remove invalid timestamps
ts = ts.dropna(
    subset=["timestamp"]
)

# Sort chronologically per machine
ts = ts.sort_values(
    ["machine_id", "timestamp"]
).reset_index(drop=True)


# ============================================================
# 4. CHECK SAMPLING GAPS
# ============================================================

ts["time_delta_min"] = (
    ts.groupby("machine_id")["timestamp"]
    .diff()
    .dt.total_seconds()
    / 60
)

gap_summary = (
    ts.groupby("machine_id")["time_delta_min"]
    .agg(["mean", "std", "max"])
    .reset_index()
)

gap_summary.to_csv(
    f"{OUT_DIR}/timeseries_sampling_gap_summary.csv",
    index=False
)

print(
    "Median sampling interval:",
    ts["time_delta_min"].median(),
    "minutes"
)


# ============================================================
# 5. TIME-SERIES LAG + ROLLING FEATURES
# ============================================================

SENSOR_COLS = [
    "temperature",
    "vibration",
    "humidity",
    "pressure",
    "energy_consumption"
]

pieces = []

for machine_id, g in ts.groupby("machine_id"):

    g = g.sort_values(
        "timestamp"
    ).copy()

    for col in SENSOR_COLS:

        # Previous readings
        g[f"{col}_lag1"] = (
            g[col].shift(1)
        )

        g[f"{col}_lag3"] = (
            g[col].shift(3)
        )

        # Past-only values
        past = g[col].shift(1)

        # Rolling mean
        g[f"{col}_roll_mean_5"] = (
            past
            .rolling(
                window=5,
                min_periods=1
            )
            .mean()
        )

        # Rolling standard deviation
        g[f"{col}_roll_std_5"] = (
            past
            .rolling(
                window=5,
                min_periods=1
            )
            .std()
        )

        # Rolling minimum
        g[f"{col}_roll_min_5"] = (
            past
            .rolling(
                window=5,
                min_periods=1
            )
            .min()
        )

        # Rolling maximum
        g[f"{col}_roll_max_5"] = (
            past
            .rolling(
                window=5,
                min_periods=1
            )
            .max()
        )

        # Previous change
        g[f"{col}_diff_1"] = (
            g[col].shift(1)
            - g[col].shift(2)
        )

    pieces.append(g)


# ============================================================
# 6. CONCAT
# ============================================================

ts_feat = pd.concat(
    pieces,
    axis=0,
    ignore_index=True
)


# ============================================================
# 7. TIME FEATURES
# ============================================================

ts_feat["hour"] = (
    ts_feat["timestamp"].dt.hour
)

ts_feat["dayofweek"] = (
    ts_feat["timestamp"].dt.dayofweek
)

# Cyclical encoding
ts_feat["hour_sin"] = np.sin(
    2 * np.pi
    * ts_feat["hour"]
    / 24
)

ts_feat["hour_cos"] = np.cos(
    2 * np.pi
    * ts_feat["hour"]
    / 24
)


# ============================================================
# 8. MACHINE-LEVEL BASELINE + MERGE
# ============================================================

machine_baseline = (
    ts.groupby("machine_id")[SENSOR_COLS]
    .mean()
    .add_suffix("_machine_avg")
    .reset_index()
)

ts_feat = ts_feat.merge(
    machine_baseline,
    on="machine_id",
    how="left"
)


# ============================================================
# 9. ADDITIONAL SENSOR FEATURES
# ============================================================

# Temperature-vibration interaction
ts_feat["temperature_vibration_ratio"] = (
    ts_feat["temperature"]
    / (ts_feat["vibration"] + 1e-6)
)

# Energy per pressure
ts_feat["energy_pressure_ratio"] = (
    ts_feat["energy_consumption"]
    / (ts_feat["pressure"] + 1e-6)
)


# ============================================================
# 10. SAVE TIME-SERIES FEATURES
# ============================================================

ts_feat.to_csv(
    f"{OUT_DIR}/smart_manufacturing_features.csv",
    index=False
)

print(
    "Time-series engineered shape:",
    ts_feat.shape
)


# ============================================================
# 11. CONCAT DEMONSTRATION
# ============================================================

# Create a small combined sample from the two engineered datasets.
# This demonstrates concat without inventing a relationship between
# AI4I Product IDs and time-series machine IDs.

tab_sample = tab_feat.head(5).copy()
ts_sample = ts_feat.head(5).copy()

combined_sample = pd.concat(
    [
        tab_sample,
        ts_sample
    ],
    axis=0,
    ignore_index=True,
    sort=False
)

combined_sample.to_csv(
    f"{OUT_DIR}/integration_concat_sample.csv",
    index=False
)

print(
    "Concat sample shape:",
    combined_sample.shape
)


# ============================================================
# 12. LEAKAGE DOCUMENTATION
# ============================================================

leakage_columns = [
    "Machine failure",
    "TWF",
    "HDF",
    "PWF",
    "OSF",
    "RNF",
    "anomaly_flag",
    "downtime_risk",
    "maintenance_required",
    "predicted_remaining_life",
    "failure_type"
]


# ============================================================
# 13. SUMMARY
# ============================================================

summary = {

    "tabular_shape": list(tab.shape),

    "tabular_engineered_shape":
        list(tab_feat.shape),

    "timeseries_shape":
        list(ts.shape),

    "timeseries_engineered_shape":
        list(ts_feat.shape),

    "tabular_new_features": [
        "power_estimate_W",
        "temp_diff_K",
        "tool_wear_band",
        "torque_per_rpm"
    ],

    "timeseries_new_features": [
        "lag1",
        "lag3",
        "rolling_mean_5",
        "rolling_std_5",
        "rolling_min_5",
        "rolling_max_5",
        "diff_1",
        "hour",
        "dayofweek",
        "hour_sin",
        "hour_cos",
        "machine_average_features",
        "temperature_vibration_ratio",
        "energy_pressure_ratio"
    ],

    "integration_operations": [
        "merge: machine-level baseline back to time-series data",
        "concat: engineered sample demonstration"
    ],

    "leakage_columns_excluded_from_engineering":
        leakage_columns,

    "assumptions": [
        "Time-series records are grouped by machine_id.",
        "Rows are sorted chronologically before lag and rolling features.",
        "Rolling features use only previous observations.",
        "No artificial key was created between tabular and time-series datasets.",
        "Raw datasets remain unchanged."
    ],

    "limitations": [
        "The tabular and time-series datasets do not have a documented common machine key.",
        "Therefore, they are not forcefully merged.",
        "The text folder contains a duplicate manufacturing CSV rather than maintenance notes."
    ]
}


# ============================================================
# 14. SAVE SUMMARY
# ============================================================

with open(
    f"{OUT_DIR}/part4_feature_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        default=str
    )


# ============================================================
# 15. FINAL OUTPUT
# ============================================================

print("\n=== PART 4 SUMMARY ===")

print(
    "Tabular:",
    tab.shape,
    "->",
    tab_feat.shape
)

print(
    "Time-series:",
    ts.shape,
    "->",
    ts_feat.shape
)

print(
    "Outputs saved in:",
    OUT_DIR
)

print("\nDONE - Part 4 complete")