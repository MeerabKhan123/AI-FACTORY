# Stage I - Part 2: Data Cleaning & Validation - Documentation

This documents every cleaning decision made in `part2_cleaning.py`, why it was made, and its limitations. Raw files in `data/` were never modified; cleaned outputs are written separately to `data/processed/`.

## Tabular - Predictive Maintenance Dataset.csv
- **Problem:** No missing values present.
  **Method:** N/A - dataset is already complete.
- **Problem:** No duplicate rows present.
  **Method:** N/A - drop_duplicates() run defensively, removed 0 rows.
- **Problem:** Columns loaded with generic pandas-inferred dtypes.
  **Method:** Explicitly cast: 'Type' to category, ID fields to string, binary flags to int, sensor measurements to float/Int64 for type safety downstream.
- **Problem:** 9 rows have Machine failure=1 with no TWF/HDF/PWF/OSF/RNF flag set, and 18 rows have Machine failure=0 with a flag set.
  **Method:** Flagged and reported only -- NOT auto-corrected, since guessing the true label would introduce bias. Left for modeling-stage review in later parts.

## Time Series - smart_manufacturing_data.csv
- **Problem:** All timestamps parsed successfully.
  **Method:** N/A
- **Problem:** No missing values present.
  **Method:** N/A - dataset is already complete.
- **Problem:** No duplicate rows or duplicate (timestamp, machine_id) keys.
  **Method:** N/A
- **Problem:** 50 of 50 machines have non-1-minute gaps in their timestamp sequence (missing minute-level records).
  **Method:** Detected and reported only -- NOT interpolated/filled here, since creating synthetic rows for missing minutes is feature-engineering territory (PART 4), not cleaning.
- **Problem:** Columns loaded with generic pandas-inferred dtypes.
  **Method:** Explicitly cast: timestamp to datetime64, categorical status/failure fields to category, flags to int, sensor readings to float.
- **Problem:** vibration column contains negative values.
  **Method:** Left unchanged. Vibration sensors commonly report signed values; a negative reading is a valid measurement, not an error, so it is not clipped or removed.

## Text - synthetic_maintenance_notes.csv
- **Problem:** No missing/empty note text found.
  **Method:** N/A - dataset is already complete.
- **Problem:** 0 notes had irregular whitespace (double spaces, leading/trailing).
  **Method:** Stripped leading/trailing whitespace and collapsed internal multi-spaces to a single space. No stemming/lemmatization/embeddings performed -- that is out of scope for PART 2.
- **Problem:** No full-row duplicates.
  **Method:** N/A
- **Problem:** Urgency_Label had inconsistent capitalization/whitespace across rows.
  **Method:** Standardized to Title Case ('Low'/'Medium'/'High') via strip() + str.title().
- **Problem:** All Date values parsed successfully.
  **Method:** N/A

## Overall Assumptions
- Physically impossible values (e.g. negative Kelvin, humidity outside [0,100]%, negative torque/speed/tool wear) were treated as sensor/entry errors and corrected (median imputation or clipping), NOT as outliers to remove.
- Statistically extreme but physically plausible values (e.g. a high but valid torque reading) were left untouched -- outlier *treatment* is explicitly deferred to PART 3.
- Time-series gaps (missing per-minute records) were detected and reported only, not interpolated -- filling them is a feature-engineering decision for PART 4.
- Duplicate note text with different Note_ID/Machine_ID/Date was kept, since templated technician notes can legitimately repeat wording.

## Limitations
- Inconsistency between `Machine failure` and the TWF/HDF/PWF/OSF/RNF flags was flagged but not resolved; resolving it would require domain assumptions not available at this stage.
- No NLP/embedding processing was applied to the text notes (out of scope for PART 2 per instructions).
- No outlier removal, merging across modalities, feature engineering, or train/val/test splitting was performed in this part.

## Before / After Summary
| Dataset | Rows Before | Rows After | Missing Before | Missing After | Duplicates Before | Duplicates After | Invalid Values Corrected |
|---|---|---|---|---|---|---|---|
| tabular | 10,000 | 10,000 | 0 | 0 | 0 | 0 | 0 |
| time_series | 100,000 | 100,000 | 0 | 0 | 0 | 0 | 0 |
| text | 3,000 | 3,000 | 0 | 0 | 0 | 0 | 0 |