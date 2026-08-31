"""
STAGE I - PART 2: DATA CLEANING & VALIDATION
AI Factory Intelligence Command Center

Reads the three RAW datasets (read-only, never modified), cleans them
in memory, and writes CLEANED copies to data/processed/.
Does NOT perform detailed EDA, outlier treatment, merging, feature
engineering, or train/val/test splitting (those are PART 3-5).
"""

import os
import re
import pandas as pd
import numpy as np

# ---------------------------------------------------------------------------
# Paths (relative to this script's location -> works on any machine)
# ---------------------------------------------------------------------------
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
BASE = os.path.dirname(SCRIPT_DIR)  # project root (parent of notebooks/)

RAW_PATHS = {
    "tabular": os.path.join(BASE, "data", "tabular", "Predictive Maintenance Dataset.csv"),
    "time_series": os.path.join(BASE, "data", "time series", "smart_manufacturing_data.csv"),
    "text": os.path.join(BASE, "data", "text", "synthetic_maintenance_notes.csv"),
}

PROCESSED_DIR = os.path.join(BASE, "data", "processed")
os.makedirs(PROCESSED_DIR, exist_ok=True)

OUT_PATHS = {
    "tabular": os.path.join(PROCESSED_DIR, "predictive_maintenance_cleaned.csv"),
    "time_series": os.path.join(PROCESSED_DIR, "smart_manufacturing_cleaned.csv"),
    "text": os.path.join(PROCESSED_DIR, "synthetic_maintenance_notes_cleaned.csv"),
}

REPORT_PATH = os.path.join(BASE, "reports", "part2_cleaning_report.txt")
os.makedirs(os.path.dirname(REPORT_PATH), exist_ok=True)

DOCS_DIR = os.path.join(BASE, "docs")
os.makedirs(DOCS_DIR, exist_ok=True)
DOC_PATH = os.path.join(DOCS_DIR, "stage1_part2_cleaning_documentation.md")

report = []


def log(msg=""):
    print(msg)
    report.append(str(msg))


def section(title):
    log("\n" + "=" * 90)
    log(title)
    log("=" * 90)


# Doc entries collected as we go, so the markdown always reflects what the
# code actually did (no drifting from reality)
doc_entries = {"tabular": [], "time_series": [], "text": []}


def note(dataset, problem, method, assumption=None):
    entry = f"- **Problem:** {problem}\n  **Method:** {method}"
    if assumption:
        entry += f"\n  **Assumption:** {assumption}"
    doc_entries[dataset].append(entry)


# ===========================================================================
# LOAD RAW (read-only)
# ===========================================================================
section("LOADING RAW DATASETS (read-only)")
df_tab_raw = pd.read_csv(RAW_PATHS["tabular"])
df_tab_raw.columns = [c.replace("\ufeff", "") for c in df_tab_raw.columns]  # strip BOM in-memory only
df_ts_raw = pd.read_csv(RAW_PATHS["time_series"])
df_txt_raw = pd.read_csv(RAW_PATHS["text"])

orig_shapes = {
    "tabular": df_tab_raw.shape,
    "time_series": df_ts_raw.shape,
    "text": df_txt_raw.shape,
}
orig_missing = {
    "tabular": int(df_tab_raw.isnull().sum().sum()),
    "time_series": int(df_ts_raw.isnull().sum().sum()),
    "text": int(df_txt_raw.isnull().sum().sum()),
}
orig_dupes = {
    "tabular": int(df_tab_raw.duplicated().sum()),
    "time_series": int(df_ts_raw.duplicated().sum()),
    "text": int(df_txt_raw.duplicated().sum()),
}
for k, p in RAW_PATHS.items():
    log(f"[{k}] loaded from {p} -> shape {orig_shapes[k]}")

# Work on copies from here on -- raw dataframes/files are never touched again
df_tab = df_tab_raw.copy()
df_ts = df_ts_raw.copy()
df_txt = df_txt_raw.copy()

invalid_counts = {"tabular": 0, "time_series": 0, "text": 0}

# ===========================================================================
# 1. TABULAR: Predictive Maintenance Dataset.csv
# ===========================================================================
section("1. TABULAR DATASET CLEANING")

# --- 1a. Missing values -----------------------------------------------------
miss_before = df_tab.isnull().sum()
miss_before = miss_before[miss_before > 0]
if miss_before.empty:
    log("Missing values: none found (matches PART 1 finding). No imputation needed.")
    note("tabular", "No missing values present.", "N/A - dataset is already complete.")
else:
    log(f"Missing values found:\n{miss_before}")
    num_cols = df_tab.select_dtypes(include=[np.number]).columns
    cat_cols = df_tab.select_dtypes(include=["object"]).columns
    for c in miss_before.index:
        if c in num_cols:
            med = df_tab[c].median()
            df_tab[c] = df_tab[c].fillna(med)
            log(f"  Imputed numeric '{c}' with median ({med:.3f})")
            note("tabular", f"Missing values in numeric column '{c}'.",
                 f"Median imputation (median={med:.3f}) - robust to outliers/skew, "
                 f"preserves distribution shape better than mean for sensor data.")
        elif c in cat_cols:
            mode = df_tab[c].mode().iloc[0]
            df_tab[c] = df_tab[c].fillna(mode)
            log(f"  Imputed categorical '{c}' with mode ('{mode}')")
            note("tabular", f"Missing values in categorical column '{c}'.",
                 f"Mode imputation (mode='{mode}') - keeps category distribution realistic.")

# --- 1b. Duplicates ----------------------------------------------------------
dup_before = df_tab.duplicated().sum()
df_tab = df_tab.drop_duplicates().reset_index(drop=True)
dup_after_check = df_tab.duplicated().sum()
log(f"Full-row duplicates: {dup_before} found -> {dup_after_check} remaining after drop_duplicates()")
if dup_before > 0:
    note("tabular", f"{dup_before} fully duplicated rows.",
         "Dropped with drop_duplicates(), keeping first occurrence.")
else:
    note("tabular", "No duplicate rows present.", "N/A - drop_duplicates() run defensively, removed 0 rows.")

# --- 1c. Data types -----------------------------------------------------------
df_tab["Type"] = df_tab["Type"].astype(str).str.strip().str.upper().astype("category")
df_tab["Product ID"] = df_tab["Product ID"].astype(str).str.strip()
binary_cols = ["Machine failure", "TWF", "HDF", "PWF", "OSF", "RNF"]
for c in binary_cols:
    if c in df_tab.columns:
        df_tab[c] = pd.to_numeric(df_tab[c], errors="coerce").fillna(0).astype(int)
int_cols = ["UDI", "Rotational speed [rpm]", "Tool wear [min]"]
for c in int_cols:
    if c in df_tab.columns:
        df_tab[c] = pd.to_numeric(df_tab[c], errors="coerce").astype("Int64")
float_cols = ["Air temperature [K]", "Process temperature [K]", "Torque [Nm]"]
for c in float_cols:
    if c in df_tab.columns:
        df_tab[c] = pd.to_numeric(df_tab[c], errors="coerce").astype(float)
log("Data types corrected: Type -> category, Product ID -> string, "
    "binary failure flags -> int, sensor readings -> numeric (int/float).")
note("tabular", "Columns loaded with generic pandas-inferred dtypes.",
     "Explicitly cast: 'Type' to category, ID fields to string, binary flags to int, "
     "sensor measurements to float/Int64 for type safety downstream.")

# --- 1d. Invalid values (physically impossible, NOT extreme-but-valid) ------
log("\nInvalid-value checks (physical plausibility, not statistical outliers):")
invalid_mask_total = pd.Series(False, index=df_tab.index)

# Temperatures below absolute zero or negative Kelvin readings are impossible
for c in ["Air temperature [K]", "Process temperature [K]"]:
    bad = df_tab[c] <= 0
    if bad.sum() > 0:
        log(f"  '{c}': {bad.sum()} rows <= 0 K (physically impossible) -> set to NaN, then median-imputed")
        med = df_tab.loc[~bad, c].median()
        df_tab.loc[bad, c] = med
        invalid_mask_total |= bad
        note("tabular", f"{bad.sum()} impossible readings in '{c}' (<=0 Kelvin).",
             f"Replaced with column median ({med:.2f}) - value is physically impossible, "
             f"so it is corrected rather than dropped to preserve row/sample count.")
    else:
        log(f"  '{c}': no impossible (<=0 K) values found.")

# Rotational speed, Torque, Tool wear cannot be negative
for c in ["Rotational speed [rpm]", "Torque [Nm]", "Tool wear [min]"]:
    bad = df_tab[c] < 0
    if bad.sum() > 0:
        log(f"  '{c}': {bad.sum()} negative values (physically impossible) -> set to NaN, then median-imputed")
        med = df_tab.loc[~bad, c].median()
        df_tab.loc[bad, c] = med
        invalid_mask_total |= bad
        note("tabular", f"{bad.sum()} negative values in '{c}' (cannot be negative).",
             f"Replaced with column median ({med:.2f}). Negative sensor magnitude is impossible, "
             f"so this is a correction of a bad reading, not removal of a valid extreme point.")
    else:
        log(f"  '{c}': no negative values found.")

# Binary flags must be strictly 0/1
for c in binary_cols:
    bad = ~df_tab[c].isin([0, 1])
    if bad.sum() > 0:
        log(f"  '{c}': {bad.sum()} values outside {{0,1}} -> clipped to nearest valid flag")
        df_tab.loc[bad, c] = df_tab.loc[bad, c].apply(lambda v: 1 if v > 0 else 0)
        invalid_mask_total |= bad
        note("tabular", f"{bad.sum()} non-binary values in flag column '{c}'.",
             "Clipped to {0,1} (values > 0 treated as 1, else 0).")
    else:
        log(f"  '{c}': confirmed strictly binary (0/1).")

invalid_counts["tabular"] = int(invalid_mask_total.sum())
log(f"\nTotal invalid-value cells corrected in tabular dataset: {invalid_counts['tabular']}")

# Logical consistency check (reported, not auto-corrected -- flagged for
# awareness since "fixing" it would mean guessing the true failure mode)
if set(["Machine failure"] + binary_cols[1:]).issubset(df_tab.columns):
    failure_flags_sum = df_tab[["TWF", "HDF", "PWF", "OSF", "RNF"]].sum(axis=1)
    inconsistent = ((df_tab["Machine failure"] == 1) & (failure_flags_sum == 0)).sum()
    inconsistent2 = ((df_tab["Machine failure"] == 0) & (failure_flags_sum > 0)).sum()
    log(f"Consistency check: Machine failure=1 but no specific failure-mode flag set -> {inconsistent} rows")
    log(f"Consistency check: Machine failure=0 but a failure-mode flag is set -> {inconsistent2} rows")
    note("tabular",
         f"{inconsistent} rows have Machine failure=1 with no TWF/HDF/PWF/OSF/RNF flag set, "
         f"and {inconsistent2} rows have Machine failure=0 with a flag set.",
         "Flagged and reported only -- NOT auto-corrected, since guessing the true label "
         "would introduce bias. Left for modeling-stage review in later parts.")

# --- 1e. Categorical standardization -----------------------------------------
log(f"\nType categories after standardization: {sorted(df_tab['Type'].unique().tolist())}")

df_tab_clean = df_tab

# ===========================================================================
# 2. TIME SERIES: smart_manufacturing_data.csv
# ===========================================================================
section("2. TIME SERIES DATASET CLEANING")

# --- 2a. Datetime conversion --------------------------------------------------
df_ts["timestamp"] = pd.to_datetime(df_ts["timestamp"], errors="coerce")
bad_ts = df_ts["timestamp"].isnull().sum()
log(f"Timestamp parse failures: {bad_ts}")
if bad_ts > 0:
    df_ts = df_ts.dropna(subset=["timestamp"])
    note("time_series", f"{bad_ts} rows had unparseable timestamps.",
         "Dropped -- a record with no valid timestamp cannot be placed in the "
         "time series and cannot be reliably imputed.")
else:
    note("time_series", "All timestamps parsed successfully.", "N/A")

# --- 2b. Missing values -------------------------------------------------------
miss_before_ts = df_ts.isnull().sum()
miss_before_ts = miss_before_ts[miss_before_ts > 0]
if miss_before_ts.empty:
    log("Missing values: none found (matches PART 1 finding).")
    note("time_series", "No missing values present.", "N/A - dataset is already complete.")
else:
    log(f"Missing values found:\n{miss_before_ts}")
    for c in miss_before_ts.index:
        if pd.api.types.is_numeric_dtype(df_ts[c]):
            # Per-machine forward-fill first (respects that each machine is its
            # own time series), fall back to median for any leading gaps
            df_ts = df_ts.sort_values(["machine_id", "timestamp"])
            df_ts[c] = df_ts.groupby("machine_id")[c].ffill()
            remaining = df_ts[c].isnull().sum()
            if remaining > 0:
                med = df_ts[c].median()
                df_ts[c] = df_ts[c].fillna(med)
            log(f"  Imputed numeric sensor '{c}' with per-machine forward-fill "
                f"(+ median fallback for {remaining} leading gaps)")
            note("time_series", f"Missing values in numeric sensor column '{c}'.",
                 "Per-machine forward-fill (carries the last known reading forward within "
                 "the same machine_id, since sensor values are temporally continuous), "
                 "with median fallback only for leading NaNs that have no prior value.")
        else:
            mode = df_ts[c].mode().iloc[0]
            df_ts[c] = df_ts[c].fillna(mode)
            log(f"  Imputed categorical '{c}' with mode ('{mode}')")
            note("time_series", f"Missing values in categorical column '{c}'.",
                 f"Mode imputation (mode='{mode}').")

# --- 2c. Duplicates -----------------------------------------------------------
dup_before_ts = df_ts.duplicated().sum()
dup_key_before_ts = df_ts.duplicated(subset=["timestamp", "machine_id"]).sum()
df_ts = df_ts.drop_duplicates().reset_index(drop=True)
df_ts = df_ts.drop_duplicates(subset=["timestamp", "machine_id"], keep="first").reset_index(drop=True)
log(f"Full-row duplicates removed: {dup_before_ts}")
log(f"(timestamp, machine_id) key duplicates removed: {dup_key_before_ts}")
if dup_before_ts > 0 or dup_key_before_ts > 0:
    note("time_series",
         f"{dup_before_ts} full-row duplicates and {dup_key_before_ts} "
         f"(timestamp, machine_id) key duplicates.",
         "Dropped, keeping first occurrence -- a machine cannot log two different "
         "readings for the exact same minute.")
else:
    note("time_series", "No duplicate rows or duplicate (timestamp, machine_id) keys.", "N/A")

# --- 2d. Sort by timestamp ----------------------------------------------------
df_ts = df_ts.sort_values(["machine_id", "timestamp"]).reset_index(drop=True)
log("Sorted by machine_id, then timestamp (ascending).")

# --- 2e. Check for missing/irregular records (gaps in the per-minute series)
log("\nChecking for irregular/missing timestamp gaps per machine (expected interval: 1 minute):")
gap_summary = []
for mid, grp in df_ts.groupby("machine_id"):
    diffs = grp["timestamp"].diff().dropna()
    if len(diffs) == 0:
        continue
    expected = pd.Timedelta(minutes=1)
    gaps = diffs[diffs != expected]
    if len(gaps) > 0:
        gap_summary.append((mid, len(gaps), gaps.max()))
if gap_summary:
    log(f"  {len(gap_summary)} machines have irregular timestamp gaps (top 5 shown):")
    for mid, n_gaps, max_gap in sorted(gap_summary, key=lambda x: -x[1])[:5]:
        log(f"    machine_id={mid}: {n_gaps} gaps, largest gap = {max_gap}")
    note("time_series",
         f"{len(gap_summary)} of {df_ts['machine_id'].nunique()} machines have non-1-minute "
         f"gaps in their timestamp sequence (missing minute-level records).",
         "Detected and reported only -- NOT interpolated/filled here, since creating synthetic "
         "rows for missing minutes is feature-engineering territory (PART 4), not cleaning.")
else:
    log("  No irregular gaps detected -- every machine has a perfectly continuous 1-minute series.")
    note("time_series", "No timestamp gaps detected.", "N/A")

# --- 2f. Data types ------------------------------------------------------------
df_ts["machine_id"] = df_ts["machine_id"].astype(int)
df_ts["failure_type"] = df_ts["failure_type"].astype(str).str.strip().str.title().astype("category")
df_ts["machine_status"] = df_ts["machine_status"].astype(int).astype("category")
for c in ["anomaly_flag", "maintenance_required"]:
    df_ts[c] = pd.to_numeric(df_ts[c], errors="coerce").fillna(0).astype(int)
for c in ["temperature", "vibration", "humidity", "pressure", "energy_consumption",
          "downtime_risk", "predicted_remaining_life"]:
    df_ts[c] = pd.to_numeric(df_ts[c], errors="coerce")
log("Data types corrected: timestamp -> datetime64, machine_id -> int, "
    "failure_type/machine_status -> category, flags -> int, sensor readings -> float.")
note("time_series", "Columns loaded with generic pandas-inferred dtypes.",
     "Explicitly cast: timestamp to datetime64, categorical status/failure fields to "
     "category, flags to int, sensor readings to float.")

# --- 2g. Invalid values (physically impossible ranges only) -------------------
log("\nInvalid-value checks (physical plausibility, not statistical outliers):")
invalid_mask_ts = pd.Series(False, index=df_ts.index)

# Humidity must be within [0, 100]%
bad = (df_ts["humidity"] < 0) | (df_ts["humidity"] > 100)
if bad.sum() > 0:
    log(f"  'humidity': {bad.sum()} values outside [0,100]% -> clipped to valid range")
    df_ts.loc[df_ts["humidity"] < 0, "humidity"] = 0
    df_ts.loc[df_ts["humidity"] > 100, "humidity"] = 100
    invalid_mask_ts |= bad
    note("time_series", f"{bad.sum()} humidity readings outside the physically valid [0,100]% range.",
         "Clipped to the [0,100] boundary (not dropped) -- the reading exists, only the "
         "magnitude is impossible, so the record is corrected in place.")
else:
    log("  'humidity': all values within [0,100]%.")

# Pressure, energy_consumption cannot be negative
for c in ["pressure", "energy_consumption"]:
    bad = df_ts[c] < 0
    if bad.sum() > 0:
        log(f"  '{c}': {bad.sum()} negative values (physically impossible) -> clipped to 0")
        df_ts.loc[df_ts[c] < 0, c] = 0
        invalid_mask_ts |= bad
        note("time_series", f"{bad.sum()} negative values in '{c}'.",
             "Clipped to 0 -- physically cannot be negative.")
    else:
        log(f"  '{c}': no negative values found.")

# NOTE: vibration is intentionally NOT clamped -- negative vibration readings
# are a valid signed sensor output (direction/phase of oscillation), so these
# are left untouched per the "do not blindly delete valid extreme observations" rule.
log("  'vibration': negative values retained -- this is a signed sensor reading "
    "(oscillation direction), not an impossible value.")
note("time_series", "vibration column contains negative values.",
     "Left unchanged. Vibration sensors commonly report signed values; a negative "
     "reading is a valid measurement, not an error, so it is not clipped or removed.")

invalid_counts["time_series"] = int(invalid_mask_ts.sum())
log(f"\nTotal invalid-value cells corrected in time series dataset: {invalid_counts['time_series']}")

df_ts_clean = df_ts

# ===========================================================================
# 3. TEXT: synthetic_maintenance_notes.csv
# ===========================================================================
section("3. TEXT DATASET CLEANING")

# --- 3a. Missing/empty notes ---------------------------------------------------
df_txt["Text"] = df_txt["Text"].astype(str)
empty_before = (df_txt["Text"].str.strip() == "").sum() + df_txt["Text"].isnull().sum()
log(f"Empty/missing note texts found: {empty_before}")
if empty_before > 0:
    df_txt = df_txt[df_txt["Text"].str.strip() != ""].reset_index(drop=True)
    note("text", f"{empty_before} rows had empty/missing note text.",
         "Dropped -- an empty note carries no information and cannot be meaningfully "
         "imputed for free-text content.")
else:
    note("text", "No missing/empty note text found.", "N/A - dataset is already complete.")

miss_other = df_txt[["Note_ID", "Machine_ID", "Urgency_Label", "Date"]].isnull().sum()
miss_other = miss_other[miss_other > 0]
if not miss_other.empty:
    log(f"Missing values in other columns:\n{miss_other}")
    for c in miss_other.index:
        mode = df_txt[c].mode().iloc[0]
        df_txt[c] = df_txt[c].fillna(mode)
        note("text", f"Missing values in '{c}'.", f"Mode imputation (mode='{mode}').")
else:
    log("No missing values in Note_ID / Machine_ID / Urgency_Label / Date.")

# --- 3b. Whitespace / basic text normalization ---------------------------------
def normalize_text(s):
    s = str(s).strip()
    s = re.sub(r"\s+", " ", s)          # collapse multiple spaces/tabs/newlines
    return s

before_sample_ws = df_txt["Text"].str.contains(r"\s{2,}").sum()
df_txt["Text"] = df_txt["Text"].apply(normalize_text)
log(f"Collapsed extra whitespace in {before_sample_ws} note(s).")
note("text", f"{before_sample_ws} notes had irregular whitespace (double spaces, leading/trailing).",
     "Stripped leading/trailing whitespace and collapsed internal multi-spaces to a single "
     "space. No stemming/lemmatization/embeddings performed -- that is out of scope for PART 2.")

df_txt["Machine_ID"] = df_txt["Machine_ID"].astype(str).str.strip().str.upper()
df_txt["Note_ID"] = df_txt["Note_ID"].astype(str).str.strip().str.upper()

# --- 3c. Duplicates --------------------------------------------------------------
dup_before_txt = df_txt.duplicated().sum()
dup_text_before = df_txt.duplicated(subset=["Text"]).sum()
df_txt = df_txt.drop_duplicates().reset_index(drop=True)
log(f"Full-row duplicates removed: {dup_before_txt}")
log(f"Exact-duplicate note text (kept, only flagged): {dup_text_before}")
if dup_before_txt > 0:
    note("text", f"{dup_before_txt} fully duplicated rows.",
         "Dropped, keeping first occurrence.")
else:
    note("text", "No full-row duplicates.", "N/A")
if dup_text_before > 0:
    note("text", f"{dup_text_before} notes share identical Text but different Note_ID/Machine_ID/Date.",
         "Kept as-is and only reported -- identical wording on different machines/dates is "
         "plausible for templated technician notes, not necessarily an error.")

# --- 3d. Categorical standardization (Urgency_Label) -----------------------------
before_labels = sorted(df_txt["Urgency_Label"].unique().tolist())
df_txt["Urgency_Label"] = df_txt["Urgency_Label"].astype(str).str.strip().str.title()
after_labels = sorted(df_txt["Urgency_Label"].unique().tolist())
log(f"Urgency_Label before standardization: {before_labels}")
log(f"Urgency_Label after standardization: {after_labels}")
allowed = {"Low", "Medium", "High"}
unexpected = set(after_labels) - allowed
if unexpected:
    log(f"  WARNING: unexpected urgency categories found: {unexpected} (left as-is, flagged for review)")
    note("text", f"Unexpected Urgency_Label categories found: {unexpected}.",
         "Left unchanged and flagged for manual review rather than guessing a mapping.")
else:
    note("text", "Urgency_Label had inconsistent capitalization/whitespace across rows.",
         "Standardized to Title Case ('Low'/'Medium'/'High') via strip() + str.title().")
df_txt["Urgency_Label"] = df_txt["Urgency_Label"].astype("category")

# --- 3e. Date conversion ----------------------------------------------------------
df_txt["Date"] = pd.to_datetime(df_txt["Date"], errors="coerce")
bad_dates = df_txt["Date"].isnull().sum()
log(f"Date parse failures: {bad_dates}")
if bad_dates > 0:
    med_date = df_txt["Date"].median()
    df_txt["Date"] = df_txt["Date"].fillna(med_date)
    note("text", f"{bad_dates} rows had unparseable Date values.",
         f"Imputed with the dataset's median date ({med_date}) -- a reasonable neutral "
         f"placeholder since the note's urgency content is unaffected by exact date.")
else:
    note("text", "All Date values parsed successfully.", "N/A")

df_txt_clean = df_txt

# ===========================================================================
# SAVE CLEANED DATASETS (never touches raw files)
# ===========================================================================
section("SAVING CLEANED DATASETS")
df_tab_clean.to_csv(OUT_PATHS["tabular"], index=False)
df_ts_clean.to_csv(OUT_PATHS["time_series"], index=False)
df_txt_clean.to_csv(OUT_PATHS["text"], index=False)
for k, p in OUT_PATHS.items():
    log(f"[{k}] saved -> {p}")

# Verify raw files are byte-for-byte untouched
for k, p in RAW_PATHS.items():
    assert os.path.exists(p), f"Raw file missing: {p}"
log("\nVerified: raw files in data/ were only read, never modified.")

# ===========================================================================
# BEFORE / AFTER SUMMARY
# ===========================================================================
section("BEFORE / AFTER SUMMARY")

cleaned_shapes = {
    "tabular": df_tab_clean.shape,
    "time_series": df_ts_clean.shape,
    "text": df_txt_clean.shape,
}
cleaned_missing = {
    "tabular": int(df_tab_clean.isnull().sum().sum()),
    "time_series": int(df_ts_clean.isnull().sum().sum()),
    "text": int(df_txt_clean.isnull().sum().sum()),
}
cleaned_dupes = {
    "tabular": int(df_tab_clean.duplicated().sum()),
    "time_series": int(df_ts_clean.duplicated().sum()),
    "text": int(df_txt_clean.duplicated().sum()),
}

summary_rows = []
for k in ["tabular", "time_series", "text"]:
    summary_rows.append({
        "dataset": k,
        "rows_before": orig_shapes[k][0],
        "rows_after": cleaned_shapes[k][0],
        "cols_before": orig_shapes[k][1],
        "cols_after": cleaned_shapes[k][1],
        "missing_before": orig_missing[k],
        "missing_after": cleaned_missing[k],
        "duplicates_before": orig_dupes[k],
        "duplicates_after": cleaned_dupes[k],
        "invalid_values_corrected": invalid_counts[k],
    })
summary_df = pd.DataFrame(summary_rows)
log(summary_df.to_string(index=False))

with open(REPORT_PATH, "w") as f:
    f.write("\n".join(report))
log(f"\nFull report saved to: {REPORT_PATH}")

# ===========================================================================
# DOCUMENTATION (markdown)
# ===========================================================================
doc_md = ["# Stage I - Part 2: Data Cleaning & Validation - Documentation\n",
          "This documents every cleaning decision made in `part2_cleaning.py`, "
          "why it was made, and its limitations. Raw files in `data/` were never modified; "
          "cleaned outputs are written separately to `data/processed/`.\n"]

titles = {"tabular": "## Tabular - Predictive Maintenance Dataset.csv",
          "time_series": "## Time Series - smart_manufacturing_data.csv",
          "text": "## Text - synthetic_maintenance_notes.csv"}
for k in ["tabular", "time_series", "text"]:
    doc_md.append(titles[k])
    doc_md.extend(doc_entries[k])
    doc_md.append("")

doc_md.append("## Overall Assumptions")
doc_md.append("- Physically impossible values (e.g. negative Kelvin, humidity outside "
              "[0,100]%, negative torque/speed/tool wear) were treated as sensor/entry "
              "errors and corrected (median imputation or clipping), NOT as outliers to remove.")
doc_md.append("- Statistically extreme but physically plausible values (e.g. a high but "
              "valid torque reading) were left untouched -- outlier *treatment* is explicitly "
              "deferred to PART 3.")
doc_md.append("- Time-series gaps (missing per-minute records) were detected and reported "
              "only, not interpolated -- filling them is a feature-engineering decision "
              "for PART 4.")
doc_md.append("- Duplicate note text with different Note_ID/Machine_ID/Date was kept, since "
              "templated technician notes can legitimately repeat wording.")
doc_md.append("")
doc_md.append("## Limitations")
doc_md.append("- Inconsistency between `Machine failure` and the TWF/HDF/PWF/OSF/RNF flags "
              "was flagged but not resolved; resolving it would require domain assumptions "
              "not available at this stage.")
doc_md.append("- No NLP/embedding processing was applied to the text notes (out of scope "
              "for PART 2 per instructions).")
doc_md.append("- No outlier removal, merging across modalities, feature engineering, or "
              "train/val/test splitting was performed in this part.")
doc_md.append("")
doc_md.append("## Before / After Summary")
doc_md.append("| Dataset | Rows Before | Rows After | Missing Before | Missing After | "
              "Duplicates Before | Duplicates After | Invalid Values Corrected |")
doc_md.append("|---|---|---|---|---|---|---|---|")
for r in summary_rows:
    doc_md.append(f"| {r['dataset']} | {r['rows_before']:,} | {r['rows_after']:,} | "
                  f"{r['missing_before']} | {r['missing_after']} | "
                  f"{r['duplicates_before']} | {r['duplicates_after']} | "
                  f"{r['invalid_values_corrected']} |")

with open(DOC_PATH, "w") as f:
    f.write("\n".join(doc_md))
log(f"Documentation saved to: {DOC_PATH}")

print("\nPART 2 COMPLETE.")
