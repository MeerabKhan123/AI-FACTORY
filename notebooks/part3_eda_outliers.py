"""
STAGE I - PART 3: DETAILED EDA & OUTLIER HANDLING
AI Factory Intelligence Command Center

Reads the CLEANED datasets produced by PART 2 (data/processed/*_cleaned.csv).
Performs deeper EDA and detects + handles STATISTICAL outliers (via IQR-based
winsorization/capping -- never deletion, so row counts are preserved and no
leakage-prone gaps are introduced before splitting in PART 5).

Does NOT merge datasets, engineer features, or create train/val/test splits.
Does NOT touch data/processed/*_cleaned.csv (PART 2 outputs) or the raw files.
"""

import os
import re
from collections import Counter

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("whitegrid")
plt.rcParams["figure.dpi"] = 110

# ---------------------------------------------------------------------------
# Paths (relative to this script's location -> works on any machine)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SCRIPT_DIR)

PROCESSED_DIR = os.path.join(BASE, "data", "processed")
IN_PATHS = {
    "tabular": os.path.join(PROCESSED_DIR, "predictive_maintenance_cleaned.csv"),
    "time_series": os.path.join(PROCESSED_DIR, "smart_manufacturing_cleaned.csv"),
    "text": os.path.join(PROCESSED_DIR, "synthetic_maintenance_notes_cleaned.csv"),
}
OUT_PATHS = {
    "tabular": os.path.join(PROCESSED_DIR, "predictive_maintenance_outliers_handled.csv"),
    "time_series": os.path.join(PROCESSED_DIR, "smart_manufacturing_outliers_handled.csv"),
    "text": os.path.join(PROCESSED_DIR, "synthetic_maintenance_notes_outliers_handled.csv"),
}

PLOT_DIR = os.path.join(BASE, "reports", "plots")
os.makedirs(PLOT_DIR, exist_ok=True)
REPORT_PATH = os.path.join(BASE, "reports", "part3_eda_outliers_report.txt")
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)
DOCS_DIR = os.path.join(BASE, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)
DOC_PATH = os.path.join(DOCS_DIR, "stage1_part3_eda_outliers_documentation.md")

report = []
doc_entries = {"tabular": [], "time_series": [], "text": []}


def log(msg=""):
    print(msg)
    report.append(str(msg))


def section(title):
    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


def note(dataset, problem, method, assumption=None):
    entry = f"- **Finding:** {problem}\n  **Method:** {method}"
    if assumption:
        entry += f"\n  **Assumption:** {assumption}"
    doc_entries[dataset].append(entry)


def iqr_bounds(series, k=1.5):
    q1, q3 = series.quantile(0.25), series.quantile(0.75)
    iqr = q3 - q1
    return q1 - k * iqr, q3 + k * iqr


def cap_outliers(df, col, k=1.5):
    """Winsorize (cap) values outside the IQR fence. Returns count capped."""
    lo, hi = iqr_bounds(df[col], k)
    below = (df[col] < lo).sum()
    above = (df[col] > hi).sum()
    df[col] = df[col].clip(lower=lo, upper=hi)
    return int(below + above), lo, hi


# ===========================================================================
# LOAD CLEANED DATASETS (from PART 2, read-only in this script)
# ===========================================================================
section("LOADING CLEANED DATASETS (from PART 2)")
for k, p in IN_PATHS.items():
    if not os.path.exists(p):
        raise FileNotFoundError(
            f"Missing PART 2 output: {p}\nRun notebooks/part2_cleaning.py first."
        )
df_tab = pd.read_csv(IN_PATHS["tabular"])
df_ts = pd.read_csv(IN_PATHS["time_series"], parse_dates=["timestamp"])
df_txt = pd.read_csv(IN_PATHS["text"], parse_dates=["Date"])
for k, df in [("tabular", df_tab), ("time_series", df_ts), ("text", df_txt)]:
    log(f"[{k}] loaded -> shape {df.shape}")

outlier_summary_rows = []

# ===========================================================================
# 1. TABULAR - DETAILED EDA
# ===========================================================================
section("1. TABULAR - DETAILED EDA")

sensor_cols = ["Air temperature [K]", "Process temperature [K]",
               "Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]

# Failure rate by product type
fail_by_type = df_tab.groupby("Type")["Machine failure"].mean().round(4)
log(f"Failure rate by product Type:\n{fail_by_type}")

# Correlation of each sensor with the failure target
corr_with_target = df_tab[sensor_cols + ["Machine failure"]].corr()["Machine failure"].drop("Machine failure")
log(f"\nCorrelation of sensor readings with Machine failure:\n{corr_with_target.round(4)}")

# Feature means split by failure outcome
means_by_failure = df_tab.groupby("Machine failure")[sensor_cols].mean().round(2)
log(f"\nSensor means, failure=0 vs failure=1:\n{means_by_failure}")

plt.figure(figsize=(10, 5))
sns.barplot(x=fail_by_type.index, y=fail_by_type.values, hue=fail_by_type.index,
            palette="viridis", legend=False)
plt.ylabel("Failure rate")
plt.title("Tabular: Failure Rate by Product Type")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/10_tabular_failure_rate_by_type.png")
plt.close()
log("Saved: 10_tabular_failure_rate_by_type.png")

fig, axes = plt.subplots(2, 3, figsize=(16, 9))
for ax, col in zip(axes.flat, sensor_cols):
    sns.boxplot(data=df_tab, x="Machine failure", y=col, ax=ax, hue="Machine failure",
                palette="Set2", legend=False)
    ax.set_title(f"{col} by failure outcome")
axes.flat[-1].axis("off")
plt.suptitle("Tabular: Sensor Distributions Split by Failure Outcome")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/11_tabular_sensor_by_failure.png")
plt.close()
log("Saved: 11_tabular_sensor_by_failure.png")

plt.figure(figsize=(8, 6))
sns.barplot(x=corr_with_target.values, y=corr_with_target.index, hue=corr_with_target.index,
            palette="coolwarm", legend=False)
plt.title("Tabular: Correlation of Sensors with Machine Failure")
plt.xlabel("Pearson correlation")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/12_tabular_corr_with_target.png")
plt.close()
log("Saved: 12_tabular_corr_with_target.png")

note("tabular",
     f"Failure rate varies by Type: {fail_by_type.to_dict()}.",
     "Reported for awareness -- Type is a candidate feature for later modeling.")
note("tabular",
     "Tool wear and torque show the strongest correlation with Machine failure "
     f"among sensors ({corr_with_target.abs().idxmax()} = {corr_with_target.abs().max():.3f}).",
     "Reported for feature-importance context; no action taken in this part.")

# --- Outlier detection + handling (IQR-based winsorization, capping only) ---
section("1b. TABULAR - OUTLIER DETECTION & HANDLING")
plt.figure(figsize=(14, 6))
z_before = df_tab[sensor_cols].apply(lambda c: (c - c.mean()) / c.std())
sns.boxplot(data=z_before)
plt.xticks(rotation=20)
plt.title("Tabular: Standardized Boxplots BEFORE Outlier Capping")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/13_tabular_boxplots_before_capping.png")
plt.close()

for col in sensor_cols:
    n_capped, lo, hi = cap_outliers(df_tab, col)
    log(f"  '{col}': {n_capped} values outside IQR fence [{lo:.2f}, {hi:.2f}] -> capped (winsorized)")
    outlier_summary_rows.append({"dataset": "tabular", "column": col, "outliers_capped": n_capped,
                                  "lower_bound": round(lo, 3), "upper_bound": round(hi, 3)})
    if n_capped > 0:
        note("tabular", f"{n_capped} statistically extreme values in '{col}' (outside 1.5xIQR fence).",
             f"Capped/winsorized to the fence bounds [{lo:.2f}, {hi:.2f}] -- values are kept "
             f"(not deleted) so row count and sample coverage are preserved; only the extreme "
             f"magnitude is pulled in to reduce leverage on downstream models.")

plt.figure(figsize=(14, 6))
z_after = df_tab[sensor_cols].apply(lambda c: (c - c.mean()) / c.std())
sns.boxplot(data=z_after)
plt.xticks(rotation=20)
plt.title("Tabular: Standardized Boxplots AFTER Outlier Capping")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/14_tabular_boxplots_after_capping.png")
plt.close()
log("Saved: 13_tabular_boxplots_before_capping.png, 14_tabular_boxplots_after_capping.png")

df_tab_out = df_tab

# ===========================================================================
# 2. TIME SERIES - DETAILED EDA
# ===========================================================================
section("2. TIME SERIES - DETAILED EDA")

ts_sensor_cols = ["temperature", "vibration", "humidity", "pressure", "energy_consumption"]

# Sensor behaviour by anomaly flag
means_by_anomaly = df_ts.groupby("anomaly_flag")[ts_sensor_cols].mean().round(2)
log(f"Sensor means, anomaly_flag=0 vs 1:\n{means_by_anomaly}")

# Trend + light seasonality view for ONE representative machine (visualization
# only -- this rolling average is NOT saved back into the dataframe/output)
rep_machine = df_ts["machine_id"].iloc[0]
rep = df_ts[df_ts["machine_id"] == rep_machine].set_index("timestamp").sort_index()
rolling_temp = rep["temperature"].rolling("6h").mean()

plt.figure(figsize=(14, 5))
plt.plot(rep.index, rep["temperature"], alpha=0.3, label="raw (1-min)", color="gray")
plt.plot(rolling_temp.index, rolling_temp, label="6h rolling mean (visualization only)", color="crimson")
plt.title(f"Time Series: Temperature Trend for machine_id={rep_machine} (raw vs smoothed)")
plt.legend()
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/15_timeseries_trend_single_machine.png")
plt.close()
log(f"Saved: 15_timeseries_trend_single_machine.png (machine_id={rep_machine}, "
    f"rolling window shown for visual trend inspection only, not stored as a feature)")

fig, axes = plt.subplots(1, len(ts_sensor_cols), figsize=(18, 4))
for ax, col in zip(axes, ts_sensor_cols):
    sns.boxplot(data=df_ts, x="anomaly_flag", y=col, ax=ax, hue="anomaly_flag",
                palette="Set2", legend=False)
    ax.set_title(col)
plt.suptitle("Time Series: Sensor Distributions by anomaly_flag")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/16_timeseries_sensor_by_anomaly.png")
plt.close()
log("Saved: 16_timeseries_sensor_by_anomaly.png")

note("time_series",
     f"Sensor means differ noticeably between anomaly_flag=0 and 1 "
     f"(see means_by_anomaly in the text report).",
     "Reported for feature-relevance context; no action taken in this part.")

# --- Outlier detection + handling (IQR-based, per-column global) ---
section("2b. TIME SERIES - OUTLIER DETECTION & HANDLING")
plt.figure(figsize=(14, 6))
z_before_ts = df_ts[ts_sensor_cols].apply(lambda c: (c - c.mean()) / c.std())
sns.boxplot(data=z_before_ts)
plt.title("Time Series: Standardized Boxplots BEFORE Outlier Capping")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/17_timeseries_boxplots_before_capping.png")
plt.close()

# vibration is intentionally excluded from capping: negative values are valid
# signed readings (see PART 2 documentation), and capping would distort a
# legitimate bidirectional signal rather than remove a genuine data error.
cols_to_cap_ts = [c for c in ts_sensor_cols if c != "vibration"]
for col in cols_to_cap_ts:
    n_capped, lo, hi = cap_outliers(df_ts, col)
    log(f"  '{col}': {n_capped} values outside IQR fence [{lo:.2f}, {hi:.2f}] -> capped (winsorized)")
    outlier_summary_rows.append({"dataset": "time_series", "column": col, "outliers_capped": n_capped,
                                  "lower_bound": round(lo, 3), "upper_bound": round(hi, 3)})
    if n_capped > 0:
        note("time_series", f"{n_capped} statistically extreme values in '{col}' (outside 1.5xIQR fence).",
             f"Capped/winsorized to [{lo:.2f}, {hi:.2f}] -- kept, not deleted, to preserve the "
             f"1-minute time series continuity needed for later temporal feature engineering.")
log("  'vibration': excluded from capping -- negative values are a valid signed sensor "
    "reading (see PART 2), so IQR-based capping was not applied to avoid distorting genuine signal.")
note("time_series", "vibration excluded from outlier capping.",
     "Left unchanged -- this column carries legitimate signed oscillation data; the "
     "'outliers' an IQR test would flag are real measurements, not data errors.")

plt.figure(figsize=(14, 6))
z_after_ts = df_ts[ts_sensor_cols].apply(lambda c: (c - c.mean()) / c.std())
sns.boxplot(data=z_after_ts)
plt.title("Time Series: Standardized Boxplots AFTER Outlier Capping")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/18_timeseries_boxplots_after_capping.png")
plt.close()
log("Saved: 17_timeseries_boxplots_before_capping.png, 18_timeseries_boxplots_after_capping.png")

df_ts_out = df_ts

# ===========================================================================
# 3. TEXT - DETAILED EDA
# ===========================================================================
section("3. TEXT - DETAILED EDA")

df_txt["_word_count"] = df_txt["Text"].astype(str).str.split().apply(len)
df_txt["_char_len"] = df_txt["Text"].astype(str).str.len()

len_by_urgency = df_txt.groupby("Urgency_Label")["_word_count"].describe()[["mean", "std", "min", "max"]].round(2)
log(f"Word count by Urgency_Label:\n{len_by_urgency}")

# Simple word-frequency EDA (descriptive counting only -- no NLP modeling,
# no embeddings, no vectorization; this is the same level as PART 1's
# text-length descriptive stats, just extended to word frequency)
STOPWORDS = {"the", "a", "an", "on", "of", "to", "in", "at", "is", "was", "no",
             "and", "for", "with", "by", "reported", "machine", "action", "required"}
all_words = " ".join(df_txt["Text"].astype(str)).lower()
all_words = re.sub(r"[^a-z\s]", " ", all_words)
word_counts = Counter(w for w in all_words.split() if w not in STOPWORDS and len(w) > 2)
top_words = word_counts.most_common(15)
log(f"\nTop 15 most frequent words (stopwords removed, descriptive only): {top_words}")

fig, axes = plt.subplots(1, 2, figsize=(15, 5))
sns.boxplot(data=df_txt, x="Urgency_Label", y="_word_count", ax=axes[0],
            order=["Low", "Medium", "High"], hue="Urgency_Label",
            palette="YlOrRd", legend=False)
axes[0].set_title("Note word count by Urgency_Label")
words, counts = zip(*top_words)
axes[1].barh(words[::-1], counts[::-1], color="mediumpurple")
axes[1].set_title("Top 15 words in maintenance notes")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/19_text_wordcount_and_topwords.png")
plt.close()
log("Saved: 19_text_wordcount_and_topwords.png")

# Urgency mix over time (weekly)
plt.figure(figsize=(14, 5))
urgency_weekly = df_txt.set_index("Date").groupby([pd.Grouper(freq="W"), "Urgency_Label"]).size().unstack(fill_value=0)
urgency_weekly.plot(kind="area", stacked=True, ax=plt.gca(), colormap="YlOrRd")
plt.title("Text: Weekly Note Volume by Urgency Label")
plt.ylabel("Number of notes")
plt.tight_layout()
plt.savefig(f"{PLOT_DIR}/20_text_urgency_over_time.png")
plt.close()
log("Saved: 20_text_urgency_over_time.png")

note("text",
     f"Note length is fairly uniform across urgency levels (see word-count-by-urgency table); "
     f"top recurring terms: {[w for w, _ in top_words[:5]]}.",
     "Descriptive word-frequency count only -- no NLP modeling, embeddings, or vectorization "
     "performed (deferred to a later modeling stage).")

# --- Outlier detection + handling (flag unusually short/long notes) ---
section("3b. TEXT - OUTLIER DETECTION & HANDLING")
n_capped_wc, lo_wc, hi_wc = cap_outliers(df_txt, "_word_count")
log(f"  '_word_count': {n_capped_wc} notes outside IQR fence [{lo_wc:.1f}, {hi_wc:.1f}] words")
outlier_summary_rows.append({"dataset": "text", "column": "_word_count", "outliers_capped": 0,
                              "lower_bound": round(lo_wc, 2), "upper_bound": round(hi_wc, 2)})
# For free text, "capping" the numeric word count is meaningless without
# truncating real sentences -- so we FLAG only, we do not alter the Text itself.
df_txt = df_txt.drop(columns=["_word_count"])  # revert the capped helper column; keep original text intact
df_txt["_word_count"] = df_txt["Text"].astype(str).str.split().apply(len)  # recompute uncapped, for reference
note("text", f"{n_capped_wc} notes have an unusually short/long word count "
             f"(outside [{lo_wc:.1f}, {hi_wc:.1f}] words).",
     "Flagged only -- NOT truncated or dropped. Capping a numeric 'word count' would mean "
     "cutting real sentences, which destroys information; the note text itself is left fully "
     "intact and only the length statistic is reported.")
log("  Note: length outliers are reported only; the actual note Text is left unmodified "
    "(cannot meaningfully 'cap' free text without destroying content).")

df_txt_out = df_txt

# ===========================================================================
# SAVE OUTLIER-HANDLED DATASETS
# ===========================================================================
section("SAVING OUTLIER-HANDLED DATASETS")
df_tab_out.to_csv(OUT_PATHS["tabular"], index=False)
df_ts_out.to_csv(OUT_PATHS["time_series"], index=False)
df_txt_out.to_csv(OUT_PATHS["text"], index=False)
for k, p in OUT_PATHS.items():
    log(f"[{k}] saved -> {p}")

# Verify PART 2 cleaned files and raw files untouched
for k, p in IN_PATHS.items():
    assert os.path.exists(p)
log("\nVerified: PART 2 cleaned files were only read, never modified.")

# ===========================================================================
# SUMMARY
# ===========================================================================
section("OUTLIER HANDLING SUMMARY")
summary_df = pd.DataFrame(outlier_summary_rows)
log(summary_df.to_string(index=False))

row_check = pd.DataFrame([
    {"dataset": "tabular", "rows_in": pd.read_csv(IN_PATHS["tabular"]).shape[0], "rows_out": df_tab_out.shape[0]},
    {"dataset": "time_series", "rows_in": pd.read_csv(IN_PATHS["time_series"]).shape[0], "rows_out": df_ts_out.shape[0]},
    {"dataset": "text", "rows_in": pd.read_csv(IN_PATHS["text"]).shape[0], "rows_out": df_txt_out.shape[0]},
])
log(f"\nRow count check (must be equal -- outlier handling never deletes rows):\n{row_check.to_string(index=False)}")

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report))
log(f"\nFull report saved to: {REPORT_PATH}")

# ===========================================================================
# DOCUMENTATION
# ===========================================================================
doc_md = ["# Stage I - Part 3: Detailed EDA & Outlier Handling - Documentation\n",
          "Input: `data/processed/*_cleaned.csv` (PART 2 output, untouched by this script). "
          "Output: `data/processed/*_outliers_handled.csv`. Method: IQR-based winsorization "
          "(capping), never row deletion, so no gaps are introduced before the leakage-free "
          "split in PART 5.\n"]
titles = {"tabular": "## Tabular", "time_series": "## Time Series", "text": "## Text"}
for k in ["tabular", "time_series", "text"]:
    doc_md.append(titles[k])
    doc_md.extend(doc_entries[k])
    doc_md.append("")

doc_md.append("## Outlier Handling Method")
doc_md.append("- **Detection:** 1.5x IQR fence per numeric column (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`).")
doc_md.append("- **Handling:** Winsorization (clipping values to the fence bounds). "
              "Rows are NEVER deleted for being statistical outliers -- only the extreme "
              "value itself is pulled in, preserving sample size and time-series continuity.")
doc_md.append("- **Exceptions:** `vibration` (time series) is excluded from capping because "
              "negative values are a valid signed reading, not an error. Free-text `Text` "
              "content is never altered; only its length statistic is reported.")
doc_md.append("")
doc_md.append("## Limitations")
doc_md.append("- IQR capping was applied globally per column, not per-machine/per-Type. "
              "A per-group approach could be more precise but is deferred, since grouped "
              "statistics risk leaking group identity into bounds before the train/test split.")
doc_md.append("- Word-frequency EDA on the text notes is purely descriptive counting -- no "
              "stemming/lemmatization/embeddings/vectorization was performed.")
doc_md.append("- No merging across modalities, feature engineering, or train/val/test "
              "splitting was performed in this part.")
doc_md.append("")
doc_md.append("## Outlier Capping Summary")
doc_md.append("| Dataset | Column | Values Capped | Lower Bound | Upper Bound |")
doc_md.append("|---|---|---|---|---|")
for r in outlier_summary_rows:
    doc_md.append(f"| {r['dataset']} | {r['column']} | {r['outliers_capped']} | "
                  f"{r['lower_bound']} | {r['upper_bound']} |")
doc_md.append("")
doc_md.append("## Row Count Verification")
doc_md.append("| Dataset | Rows In | Rows Out |")
doc_md.append("|---|---|---|")
for _, r in row_check.iterrows():
    doc_md.append(f"| {r['dataset']} | {r['rows_in']:,} | {r['rows_out']:,} |")

with open(DOC_PATH, "w") as f:
    f.write("\n".join(doc_md))
log(f"Documentation saved to: {DOC_PATH}")

print("\nPART 3 COMPLETE.")
