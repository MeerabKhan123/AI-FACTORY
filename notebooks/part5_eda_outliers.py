"""
PART 5 - EDA + Outlier Analysis
Runs entirely on local files. Never uploads/sends data anywhere.
Reads raw data only (does not modify it). Saves plots/ and a JSON summary.
"""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import json
import os

TAB_PATH = "data/tabular/Predictive Maintenance Dataset.csv"
TS_PATH = "data/time series/smart_manufacturing_data.csv"
TEXT_PATH = "data/text/synthetic_maintenance_notes.csv"
PLOTS_DIR = "plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

report = {}

# ============================================================
# A. AI4I TABULAR
# ============================================================
tab = pd.read_csv(TAB_PATH)

report["tabular"] = {
    "shape": list(tab.shape),
    "dtypes": tab.dtypes.astype(str).to_dict(),
    "missing_values": tab.isna().sum().to_dict(),
    "duplicates": int(tab.duplicated().sum()),
    "machine_failure_distribution": tab["Machine failure"].value_counts().to_dict(),
}

num_cols = ["Air temperature [K]", "Process temperature [K]", "Rotational speed [rpm]",
            "Torque [Nm]", "Tool wear [min]"]

report["tabular"]["describe"] = tab[num_cols].describe().round(3).to_dict()

# class distribution plot
plt.figure(figsize=(5, 4))
tab["Machine failure"].value_counts().plot(kind="bar", color=["steelblue", "indianred"])
plt.title("Machine Failure Class Distribution")
plt.xlabel("Machine failure (0=No, 1=Yes)")
plt.ylabel("Count")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/eda_class_distribution.png", dpi=130)
plt.close()

# correlation heatmap (numeric features only, target included)
plt.figure(figsize=(7, 6))
corr = tab[num_cols + ["Machine failure"]].corr()
sns.heatmap(corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
plt.title("Correlation Heatmap - AI4I Numeric Features")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/eda_correlation.png", dpi=130)
plt.close()

# boxplots for outlier visualization
fig, axes = plt.subplots(1, len(num_cols), figsize=(3 * len(num_cols), 4))
for ax, col in zip(axes, num_cols):
    sns.boxplot(y=tab[col], ax=ax, color="lightseagreen")
    ax.set_title(col, fontsize=9)
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/eda_boxplots.png", dpi=130)
plt.close()

# IQR-based outlier detection (report only, do not remove valid extremes)
outlier_summary = {}
for col in num_cols:
    q1, q3 = tab[col].quantile(0.25), tab[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (tab[col] < lower) | (tab[col] > upper)
    outlier_summary[col] = {
        "lower_bound": round(float(lower), 3),
        "upper_bound": round(float(upper), 3),
        "outlier_count": int(mask.sum()),
        "outlier_pct": round(float(mask.mean() * 100), 2),
    }
report["tabular"]["iqr_outliers"] = outlier_summary

# Only flag physically IMPOSSIBLE values (not just statistical extremes) — e.g. negative
# or zero readings where physically impossible. These are the only candidates for
# correction; everything else stays as valid extreme operational data.
invalid_checks = {
    "negative_or_zero_rotational_speed": int((tab["Rotational speed [rpm]"] <= 0).sum()),
    "negative_torque": int((tab["Torque [Nm]"] < 0).sum()),
    "negative_tool_wear": int((tab["Tool wear [min]"] < 0).sum()),
    "air_temp_below_absolute_zero_check_K": int((tab["Air temperature [K]"] <= 0).sum()),
}
report["tabular"]["invalid_value_checks"] = invalid_checks
report["tabular"]["invalid_value_note"] = (
    "No physically impossible values found in this run; all IQR-flagged points are "
    "statistically extreme but physically plausible sensor readings and were NOT removed."
    if sum(invalid_checks.values()) == 0 else
    "Physically impossible values detected — see invalid_value_checks; these (only) "
    "would be candidates for correction, not the wider IQR-flagged set."
)

print("AI4I: shape", tab.shape, "| duplicates:", tab.duplicated().sum(),
      "| failures:", tab["Machine failure"].sum())

# ============================================================
# B. TIME SERIES
# ============================================================
ts = pd.read_csv(TS_PATH)
ts["timestamp"] = pd.to_datetime(ts["timestamp"])

dup_full = int(ts.duplicated().sum())
dup_key = int(ts.duplicated(subset=["machine_id", "timestamp"]).sum())

ts = ts.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)

report["timeseries"] = {
    "shape": list(ts.shape),
    "missing_values": ts.isna().sum().to_dict(),
    "duplicates_full_row": dup_full,
    "duplicates_machine_timestamp": dup_key,
    "machine_count": int(ts["machine_id"].nunique()),
    "date_range": [str(ts["timestamp"].min()), str(ts["timestamp"].max())],
}

sensor_cols = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]

# plot sensor trends for a few sample machines to keep the plot light/readable
sample_machines = sorted(ts["machine_id"].unique())[:3]
fig, axes = plt.subplots(len(sensor_cols), 1, figsize=(9, 2.2 * len(sensor_cols)), sharex=False)
for ax, col in zip(axes, sensor_cols):
    for m in sample_machines:
        sub = ts[ts["machine_id"] == m]
        ax.plot(sub["timestamp"], sub[col], label=f"machine {m}", linewidth=0.8)
    ax.set_title(col, fontsize=9)
    ax.legend(fontsize=6, loc="upper right")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/eda_timeseries.png", dpi=130)
plt.close()

ts_outliers = {}
for col in sensor_cols:
    q1, q3 = ts[col].quantile(0.25), ts[col].quantile(0.75)
    iqr = q3 - q1
    lower, upper = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    mask = (ts[col] < lower) | (ts[col] > upper)
    ts_outliers[col] = {
        "lower_bound": round(float(lower), 3),
        "upper_bound": round(float(upper), 3),
        "outlier_count": int(mask.sum()),
        "outlier_pct": round(float(mask.mean() * 100), 2),
    }
report["timeseries"]["iqr_outliers"] = ts_outliers
report["timeseries"]["outlier_note"] = (
    "IQR-flagged sensor readings are reported only; none removed, since sensor spikes "
    "(e.g. during machine stress/anomaly windows) are valid operational signal, not "
    "measurement error."
)

print("Time-series: shape", ts.shape, "| dup rows:", dup_full,
      "| dup (machine,timestamp):", dup_key, "| machines:", ts["machine_id"].nunique())

# ============================================================
# C. TEXT (maintenance notes)
# ============================================================
text_df = pd.read_csv(TEXT_PATH)

text_df["Text"] = text_df["Text"].astype(str).str.strip()
text_df["text_length_chars"] = text_df["Text"].str.len()
text_df["text_word_count"] = text_df["Text"].str.split().str.len()

report["text"] = {
    "shape": list(text_df.shape),
    "missing_values": text_df.isna().sum().to_dict(),
    "duplicates": int(text_df.duplicated().sum()),
    "urgency_label_distribution": text_df["Urgency_Label"].value_counts().to_dict(),
    "text_length_stats": text_df["text_length_chars"].describe().round(2).to_dict(),
    "word_count_stats": text_df["text_word_count"].describe().round(2).to_dict(),
}

fig, axes = plt.subplots(1, 3, figsize=(12, 4))
text_df["Urgency_Label"].value_counts().plot(kind="bar", ax=axes[0], color="slateblue")
axes[0].set_title("Urgency Label Distribution")
axes[1].hist(text_df["text_length_chars"], bins=30, color="teal")
axes[1].set_title("Text Length (chars)")
axes[2].hist(text_df["text_word_count"], bins=30, color="darkorange")
axes[2].set_title("Word Count")
plt.tight_layout()
plt.savefig(f"{PLOTS_DIR}/eda_text_distribution.png", dpi=130)
plt.close()

print("Text: shape", text_df.shape, "| duplicates:", text_df.duplicated().sum())

# ============================================================
# SAVE REPORT
# ============================================================
with open(f"{PLOTS_DIR}/part5_eda_report.json", "w") as f:
    json.dump(report, f, indent=2, default=str)

print("\nSaved plots:")
for p in ["eda_class_distribution.png", "eda_correlation.png", "eda_boxplots.png",
          "eda_timeseries.png", "eda_text_distribution.png"]:
    print(" -", f"{PLOTS_DIR}/{p}")
print("Saved report:", f"{PLOTS_DIR}/part5_eda_report.json")

print("\nDONE - Part 5 complete")
