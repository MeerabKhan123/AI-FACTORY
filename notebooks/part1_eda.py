"""
STAGE I - PART 1: DATA INSPECTION & INITIAL EDA
AI Factory Intelligence Command Center

Reads the three RAW datasets (read-only), performs inspection + EDA,
and writes all outputs (text report + plots) to outputs/stage1_part1_eda/.
Does NOT modify, clean, merge, or split any raw data.
"""

import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# This script lives in notebooks/, so the project root is its parent folder.
# Using relative paths (based on this file's location) means it works on
# ANY machine/OS without editing hardcoded paths.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SCRIPT_DIR)  # project root (parent of notebooks/)

PLOT_DIR = os.path.join(BASE, "reports", "plots")
REPORT_PATH = os.path.join(BASE, "reports", "part1_eda_report.txt")
os.makedirs(PLOT_DIR, exist_ok=True)
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

PATHS = {
    "tabular": os.path.join(BASE, "data", "tabular", "Predictive Maintenance Dataset.csv"),
    "time_series": os.path.join(BASE, "data", "time series", "smart_manufacturing_data.csv"),
    "text": os.path.join(BASE, "data", "text", "synthetic_maintenance_notes.csv"),
}

report_lines = []


def log(msg=""):
    print(msg)
    report_lines.append(str(msg))


def section(title):
    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


# ---------------------------------------------------------------------------
# 0. FILE PATH VERIFICATION
# ---------------------------------------------------------------------------
section("0. FILE PATH VERIFICATION")
for name, p in PATHS.items():
    exists = os.path.exists(p)
    size_kb = os.path.getsize(p) / 1024 if exists else 0
    log(f"[{name}] path={p}")
    log(f"          exists={exists}  size={size_kb:,.1f} KB")

# ---------------------------------------------------------------------------
# Load datasets (read-only; never write back to these paths)
# ---------------------------------------------------------------------------
df_tab = pd.read_csv(PATHS["tabular"])
df_ts = pd.read_csv(PATHS["time_series"], parse_dates=["timestamp"])
df_txt = pd.read_csv(PATHS["text"])

# Clean the BOM artifact pandas may leave on the first column name (read-only,
# in-memory only -- does not touch the raw file on disk)
df_tab.columns = [c.replace("\ufeff", "") for c in df_tab.columns]

datasets = {
    "TABULAR - Predictive Maintenance Dataset.csv": df_tab,
    "TIME SERIES - smart_manufacturing_data.csv": df_ts,
    "TEXT - synthetic_maintenance_notes.csv": df_txt,
}

# ---------------------------------------------------------------------------
# 1. SHAPE, COLUMNS, DTYPES
# ---------------------------------------------------------------------------
section("1. SHAPE, COLUMNS, DATA TYPES")
for name, df in datasets.items():
    log(f"\n--- {name} ---")
    log(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
    log("Columns and dtypes:")
    for col, dt in df.dtypes.items():
        log(f"   {col:30s} {dt}")

# ---------------------------------------------------------------------------
# 2. MISSING VALUES
# ---------------------------------------------------------------------------
section("2. MISSING VALUES")
for name, df in datasets.items():
    log(f"\n--- {name} ---")
    miss = df.isnull().sum()
    miss_pct = (miss / len(df) * 100).round(2)
    miss_df = pd.DataFrame({"missing_count": miss, "missing_pct": miss_pct})
    miss_df = miss_df[miss_df["missing_count"] > 0]
    if miss_df.empty:
        log("No missing values in any column.")
    else:
        log(miss_df.to_string())

# ---------------------------------------------------------------------------
# 3. DUPLICATES
# ---------------------------------------------------------------------------
section("3. DUPLICATE ROWS")
for name, df in datasets.items():
    dup_count = df.duplicated().sum()
    log(f"{name}: {dup_count} fully duplicated rows")

# Extra duplicate checks relevant to each dataset's likely key
log("\nKey-based duplicate checks:")
if "UDI" in df_tab.columns:
    log(f"  Tabular - duplicate UDI values: {df_tab['UDI'].duplicated().sum()}")
if "Product ID" in df_tab.columns:
    log(f"  Tabular - duplicate Product ID values: {df_tab['Product ID'].duplicated().sum()}")
if {"timestamp", "machine_id"}.issubset(df_ts.columns):
    dup_ts_key = df_ts.duplicated(subset=["timestamp", "machine_id"]).sum()
    log(f"  Time series - duplicate (timestamp, machine_id) pairs: {dup_ts_key}")
if "Note_ID" in df_txt.columns:
    log(f"  Text - duplicate Note_ID values: {df_txt['Note_ID'].duplicated().sum()}")
if "Text" in df_txt.columns:
    log(f"  Text - duplicate note text (exact match): {df_txt['Text'].duplicated().sum()}")

# ---------------------------------------------------------------------------
# 4. UNIQUE CATEGORICAL VALUES
# ---------------------------------------------------------------------------
section("4. UNIQUE CATEGORICAL VALUES")

log("\n--- Tabular: Predictive Maintenance Dataset.csv ---")
for col in ["Type"]:
    if col in df_tab.columns:
        log(f"{col}: {df_tab[col].value_counts().to_dict()}")
for col in ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]:
    if col in df_tab.columns:
        log(f"{col} (binary flag) value counts: {df_tab[col].value_counts().to_dict()}")

log("\n--- Time Series: smart_manufacturing_data.csv ---")
for col in ["machine_status", "anomaly_flag", "failure_type", "maintenance_required"]:
    if col in df_ts.columns:
        log(f"{col}: {df_ts[col].value_counts(dropna=False).to_dict()}")
if "machine_id" in df_ts.columns:
    log(f"machine_id: {df_ts['machine_id'].nunique()} unique machines "
        f"(range {df_ts['machine_id'].min()}-{df_ts['machine_id'].max()})")

log("\n--- Text: synthetic_maintenance_notes.csv ---")
if "Urgency_Label" in df_txt.columns:
    log(f"Urgency_Label: {df_txt['Urgency_Label'].value_counts().to_dict()}")
if "Machine_ID" in df_txt.columns:
    log(f"Machine_ID: {df_txt['Machine_ID'].nunique()} unique machines")

# ---------------------------------------------------------------------------
# 5. DESCRIPTIVE STATISTICS
# ---------------------------------------------------------------------------
section("5. DESCRIPTIVE STATISTICS (numeric columns)")
for name, df in datasets.items():
    log(f"\n--- {name} ---")
    num_df = df.select_dtypes(include=[np.number])
    if num_df.shape[1] > 0:
        log(num_df.describe().T.to_string())
    else:
        log("No numeric columns.")

section("5b. TEXT LENGTH STATISTICS (text dataset)")
if "Text" in df_txt.columns:
    df_txt["_char_len"] = df_txt["Text"].astype(str).str.len()
    df_txt["_word_count"] = df_txt["Text"].astype(str).str.split().apply(len)
    log(df_txt[["_char_len", "_word_count"]].describe().to_string())

# ---------------------------------------------------------------------------
# 6. TIME RANGE / TIME SERIES BASICS
# ---------------------------------------------------------------------------
section("6. TIME SERIES DATE RANGE")
if "timestamp" in df_ts.columns:
    log(f"smart_manufacturing_data.csv timestamp range: "
        f"{df_ts['timestamp'].min()} to {df_ts['timestamp'].max()}")
    freq_check = df_ts.sort_values("timestamp")["timestamp"].diff().dropna().mode()
    log(f"Most common timestamp interval: {freq_check.iloc[0] if len(freq_check) else 'N/A'}")

if "Date" in df_txt.columns:
    df_txt["_date_parsed"] = pd.to_datetime(df_txt["Date"], errors="coerce")
    log(f"synthetic_maintenance_notes.csv date range: "
        f"{df_txt['_date_parsed'].min()} to {df_txt['_date_parsed'].max()}")
    log(f"Unparseable dates: {df_txt['_date_parsed'].isna().sum()}")

# ---------------------------------------------------------------------------
# VISUALIZATIONS
# ---------------------------------------------------------------------------
section("7. VISUALIZATIONS GENERATED")

# --- Tabular: missing value bar removed (none), correlation heatmap ---
plt.figure(figsize=(10, 8))
num_cols_tab = df_tab.select_dtypes(include=[np.number]).columns
sns.heatmap(df_tab[num_cols_tab].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Tabular Dataset: Correlation Heatmap (Predictive Maintenance)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/01_tabular_correlation_heatmap.png")
plt.close()
log("Saved: 01_tabular_correlation_heatmap.png")

# Distributions of key tabular numeric features
fig, axes = plt.subplots(2, 3, figsize=(16, 9))
tab_features = ["Air temperature [K]", "Process temperature [K]",
                 "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]
for ax, col in zip(axes.flat, tab_features):
    if col in df_tab.columns:
        sns.histplot(df_tab[col], kde=True, ax=ax, color="steelblue")
        ax.set_title(col)
axes.flat[-1].axis("off")
plt.suptitle("Tabular Dataset: Feature Distributions")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/02_tabular_feature_distributions.png")
plt.close()
log("Saved: 02_tabular_feature_distributions.png")

# Machine failure class balance + by product type
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
if "Machine failure" in df_tab.columns:
    df_tab["Machine failure"].value_counts().plot(kind="bar", ax=axes[0], color=["seagreen", "indianred"])
    axes[0].set_title("Machine Failure Class Balance")
    axes[0].set_xlabel("Machine failure (0=No, 1=Yes)")
if "Type" in df_tab.columns:
    df_tab["Type"].value_counts().plot(kind="bar", ax=axes[1], color="slateblue")
    axes[1].set_title("Product Type Distribution")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/03_tabular_target_and_type_balance.png")
plt.close()
log("Saved: 03_tabular_target_and_type_balance.png")

# Boxplots for outlier visibility (inspection only, no removal)
plt.figure(figsize=(14, 6))
plot_df = df_tab[tab_features].copy()
for c in plot_df.columns:
    plot_df[c] = (plot_df[c] - plot_df[c].mean()) / plot_df[c].std()  # z-score just for shared axis
sns.boxplot(data=plot_df)
plt.xticks(rotation=20)
plt.title("Tabular Dataset: Standardized Boxplots (for outlier inspection only)")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/04_tabular_boxplots_standardized.png")
plt.close()
log("Saved: 04_tabular_boxplots_standardized.png")

# --- Time series: trends over time (sampled/aggregated for readability) ---
ts_features = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]
ts_hourly = df_ts.set_index("timestamp")[ts_features].resample("1h").mean()

fig, axes = plt.subplots(len(ts_features), 1, figsize=(14, 12), sharex=True)
for ax, col in zip(axes, ts_features):
    ax.plot(ts_hourly.index, ts_hourly[col], color="darkorange", linewidth=0.8)
    ax.set_ylabel(col)
axes[0].set_title("Time Series Dataset: Hourly-Averaged Sensor Trends")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/05_timeseries_hourly_trends.png")
plt.close()
log("Saved: 05_timeseries_hourly_trends.png")

# machine_status / anomaly_flag / failure_type distributions
fig, axes = plt.subplots(1, 3, figsize=(16, 5))
if "machine_status" in df_ts.columns:
    df_ts["machine_status"].value_counts().plot(kind="bar", ax=axes[0], color="teal")
    axes[0].set_title("machine_status distribution")
if "anomaly_flag" in df_ts.columns:
    df_ts["anomaly_flag"].value_counts().plot(kind="bar", ax=axes[1], color="crimson")
    axes[1].set_title("anomaly_flag distribution")
if "failure_type" in df_ts.columns:
    df_ts["failure_type"].value_counts().plot(kind="bar", ax=axes[2], color="darkslateblue")
    axes[2].set_title("failure_type distribution")
    axes[2].tick_params(axis="x", rotation=30)
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/06_timeseries_status_flags.png")
plt.close()
log("Saved: 06_timeseries_status_flags.png")

# Time series correlation heatmap
plt.figure(figsize=(9, 7))
num_cols_ts = df_ts.select_dtypes(include=[np.number]).columns
sns.heatmap(df_ts[num_cols_ts].corr(), annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Time Series Dataset: Correlation Heatmap")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/07_timeseries_correlation_heatmap.png")
plt.close()
log("Saved: 07_timeseries_correlation_heatmap.png")

# --- Text dataset: urgency label balance + text length distribution ---
fig, axes = plt.subplots(1, 2, figsize=(13, 5))
if "Urgency_Label" in df_txt.columns:
    df_txt["Urgency_Label"].value_counts().plot(kind="bar", ax=axes[0], color="goldenrod")
    axes[0].set_title("Urgency_Label distribution")
sns.histplot(df_txt["_word_count"], kde=True, ax=axes[1], color="mediumpurple")
axes[1].set_title("Note word-count distribution")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/08_text_urgency_and_length.png")
plt.close()
log("Saved: 08_text_urgency_and_length.png")

# Notes volume over time
if "_date_parsed" in df_txt.columns:
    plt.figure(figsize=(14, 5))
    df_txt.set_index("_date_parsed").resample("W").size().plot(color="darkgreen")
    plt.title("Text Dataset: Maintenance Notes Volume per Week")
    plt.ylabel("Number of notes")
    plt.tight_layout()
    plt.savefig(f"{PLOT_DIR}/09_text_notes_over_time.png")
    plt.close()
    log("Saved: 09_text_notes_over_time.png")

section("PART 1 COMPLETE - report and plots saved")
log(f"Report saved to: {REPORT_PATH}")
log(f"Plots saved to: {PLOT_DIR}")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report_lines))

print("\nDONE.")