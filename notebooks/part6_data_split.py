"""
PART 6 - Train / Validation / Test Split
Runs entirely on local files. Never uploads/sends data anywhere.
Reads the Part 4 engineered features (does not modify them).
"""
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
import json
import os

TAB_FEAT_PATH = "data/processed/ai4i_tabular_features.csv"
TS_FEAT_PATH = "data/processed/smart_manufacturing_features.csv"
OUT_DIR = "data/processed"
PLOTS_DIR = "plots"
os.makedirs(OUT_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)

RANDOM_STATE = 42
summary = {}

# ============================================================
# A. AI4I TABULAR — stratified random split (70/15/15)
# ============================================================
tab = pd.read_csv(TAB_FEAT_PATH)

LEAK_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLS = ["UDI", "Product ID"]
TARGET = "Machine failure"

drop_cols = [c for c in LEAK_COLS + ID_COLS if c in tab.columns]
tab_model = tab.drop(columns=drop_cols)

y = tab_model[TARGET]

# 70% train / 15% val / 15% test, stratified on the target, random_state=42
tab_train, tab_temp = train_test_split(
    tab_model, test_size=0.30, random_state=RANDOM_STATE, stratify=y
)
tab_val, tab_test = train_test_split(
    tab_temp, test_size=0.50, random_state=RANDOM_STATE, stratify=tab_temp[TARGET]
)

tab_train.to_csv(f"{OUT_DIR}/tabular_train.csv", index=False)
tab_val.to_csv(f"{OUT_DIR}/tabular_validation.csv", index=False)
tab_test.to_csv(f"{OUT_DIR}/tabular_test.csv", index=False)

def class_dist(df, col=TARGET):
    counts = df[col].value_counts().to_dict()
    pct = (df[col].value_counts(normalize=True) * 100).round(2).to_dict()
    return {"counts": counts, "pct": pct}

tab_dist = {
    "train": class_dist(tab_train),
    "validation": class_dist(tab_val),
    "test": class_dist(tab_test),
}

print("=== AI4I Tabular split ===")
print("Dropped columns (leakage/ID):", drop_cols)
print("Train:", tab_train.shape, tab_dist["train"])
print("Validation:", tab_val.shape, tab_dist["validation"])
print("Test:", tab_test.shape, tab_dist["test"])

summary["tabular"] = {
    "dropped_columns": drop_cols,
    "train_shape": list(tab_train.shape),
    "validation_shape": list(tab_val.shape),
    "test_shape": list(tab_test.shape),
    "class_distribution": tab_dist,
    "split_method": "stratified random split (70/15/15), random_state=42",
}

# ============================================================
# B. TIME SERIES — chronological split (70/15/15), NOT random
# ============================================================
ts = pd.read_csv(TS_FEAT_PATH)
ts["timestamp"] = pd.to_datetime(ts["timestamp"])
ts = ts.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

# Chronological split done PER MACHINE (each machine's own timeline split 70/15/15)
# so validation/test always come strictly after that machine's training period —
# prevents future information leaking into training for any single machine.
train_parts, val_parts, test_parts = [], [], []
for machine_id, g in ts.groupby("machine_id"):
    g = g.sort_values("timestamp").reset_index(drop=True)
    n = len(g)
    train_end = int(n * 0.70)
    val_end = int(n * 0.85)
    train_parts.append(g.iloc[:train_end])
    val_parts.append(g.iloc[train_end:val_end])
    test_parts.append(g.iloc[val_end:])

ts_train = pd.concat(train_parts, axis=0, ignore_index=True)
ts_val = pd.concat(val_parts, axis=0, ignore_index=True)
ts_test = pd.concat(test_parts, axis=0, ignore_index=True)

ts_train.to_csv(f"{OUT_DIR}/timeseries_train.csv", index=False)
ts_val.to_csv(f"{OUT_DIR}/timeseries_validation.csv", index=False)
ts_test.to_csv(f"{OUT_DIR}/timeseries_test.csv", index=False)

# sanity check: confirm no chronological overlap per machine (train end <= val start, etc.)
overlap_violations = 0
for machine_id in ts["machine_id"].unique():
    tr_max = ts_train.loc[ts_train.machine_id == machine_id, "timestamp"].max()
    va_min = ts_val.loc[ts_val.machine_id == machine_id, "timestamp"].min()
    va_max = ts_val.loc[ts_val.machine_id == machine_id, "timestamp"].max()
    te_min = ts_test.loc[ts_test.machine_id == machine_id, "timestamp"].min()
    if pd.notna(tr_max) and pd.notna(va_min) and tr_max > va_min:
        overlap_violations += 1
    if pd.notna(va_max) and pd.notna(te_min) and va_max > te_min:
        overlap_violations += 1

print("\n=== Time-series split (chronological, per machine) ===")
print("Train:", ts_train.shape, "| Validation:", ts_val.shape, "| Test:", ts_test.shape)
print("Chronological overlap violations (should be 0):", overlap_violations)

summary["timeseries"] = {
    "split_method": "chronological per-machine split (earliest 70% train / next 15% validation / latest 15% test) — NOT random, to prevent future leakage",
    "train_shape": list(ts_train.shape),
    "validation_shape": list(ts_val.shape),
    "test_shape": list(ts_test.shape),
    "chronological_overlap_violations": overlap_violations,
}

# ============================================================
# LEAKAGE RULES — explicit confirmation (no scaler/encoder fit here; that
# belongs to the modeling stage, but we confirm the split itself introduces
# no leakage and preserves the past-only engineered features as-is)
# ============================================================
leakage_notes = [
    "No scaler/encoder was fit in this script — preprocessing must be fit on "
    "tabular_train.csv / timeseries_train.csv ONLY in the next (modeling) stage, "
    "then applied unchanged to validation/test.",
    "Tabular: TWF/HDF/PWF/OSF/RNF (target-derived leakage columns) and ID columns "
    "were dropped from all three splits before saving.",
    "Time-series: split is chronological per machine, so no validation/test reading "
    "ever appears earlier in time than a training reading for that machine.",
    "All previously engineered lag/rolling features (computed with shift(1) in Part 4) "
    "are preserved unchanged in this script — no re-computation, no leakage introduced.",
]
summary["leakage_rules_applied"] = leakage_notes
for note in leakage_notes:
    print("-", note)

with open(f"{PLOTS_DIR}/part6_split_summary.json", "w") as f:
    json.dump(summary, f, indent=2, default=str)

print("\nSaved splits to:", OUT_DIR)
print("Saved summary:", f"{PLOTS_DIR}/part6_split_summary.json")
print("\nDONE - Part 6 complete")
