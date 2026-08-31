# Stage I - Part 3: Detailed EDA & Outlier Handling - Documentation

Input: `data/processed/*_cleaned.csv` (PART 2 output, untouched by this script). Output: `data/processed/*_outliers_handled.csv`. Method: IQR-based winsorization (capping), never row deletion, so no gaps are introduced before the leakage-free split in PART 5.

## Tabular
- **Finding:** Failure rate varies by Type: {'H': 0.0209, 'L': 0.0392, 'M': 0.0277}.
  **Method:** Reported for awareness -- Type is a candidate feature for later modeling.
- **Finding:** Tool wear and torque show the strongest correlation with Machine failure among sensors (Torque [Nm] = 0.191).
  **Method:** Reported for feature-importance context; no action taken in this part.
- **Finding:** 418 statistically extreme values in 'Rotational speed [rpm]' (outside 1.5xIQR fence).
  **Method:** Capped/winsorized to the fence bounds [1139.50, 1895.50] -- values are kept (not deleted) so row count and sample coverage are preserved; only the extreme magnitude is pulled in to reduce leverage on downstream models.
- **Finding:** 69 statistically extreme values in 'Torque [Nm]' (outside 1.5xIQR fence).
  **Method:** Capped/winsorized to the fence bounds [12.80, 67.20] -- values are kept (not deleted) so row count and sample coverage are preserved; only the extreme magnitude is pulled in to reduce leverage on downstream models.

## Time Series
- **Finding:** Sensor means differ noticeably between anomaly_flag=0 and 1 (see means_by_anomaly in the text report).
  **Method:** Reported for feature-relevance context; no action taken in this part.
- **Finding:** 752 statistically extreme values in 'temperature' (outside 1.5xIQR fence).
  **Method:** Capped/winsorized to [48.04, 101.97] -- kept, not deleted, to preserve the 1-minute time series continuity needed for later temporal feature engineering.
- **Finding:** vibration excluded from outlier capping.
  **Method:** Left unchanged -- this column carries legitimate signed oscillation data; the 'outliers' an IQR test would flag are real measurements, not data errors.

## Text
- **Finding:** Note length is fairly uniform across urgency levels (see word-count-by-urgency table); top recurring terms: ['technician', 'maintenance', 'scheduled', 'next', 'engine'].
  **Method:** Descriptive word-frequency count only -- no NLP modeling, embeddings, or vectorization performed (deferred to a later modeling stage).
- **Finding:** 0 notes have an unusually short/long word count (outside [14.0, 22.0] words).
  **Method:** Flagged only -- NOT truncated or dropped. Capping a numeric 'word count' would mean cutting real sentences, which destroys information; the note text itself is left fully intact and only the length statistic is reported.

## Outlier Handling Method
- **Detection:** 1.5x IQR fence per numeric column (`Q1 - 1.5*IQR`, `Q3 + 1.5*IQR`).
- **Handling:** Winsorization (clipping values to the fence bounds). Rows are NEVER deleted for being statistical outliers -- only the extreme value itself is pulled in, preserving sample size and time-series continuity.
- **Exceptions:** `vibration` (time series) is excluded from capping because negative values are a valid signed reading, not an error. Free-text `Text` content is never altered; only its length statistic is reported.

## Limitations
- IQR capping was applied globally per column, not per-machine/per-Type. A per-group approach could be more precise but is deferred, since grouped statistics risk leaking group identity into bounds before the train/test split.
- Word-frequency EDA on the text notes is purely descriptive counting -- no stemming/lemmatization/embeddings/vectorization was performed.
- No merging across modalities, feature engineering, or train/val/test splitting was performed in this part.

## Outlier Capping Summary
| Dataset | Column | Values Capped | Lower Bound | Upper Bound |
|---|---|---|---|---|
| tabular | Air temperature [K] | 0 | 293.5 | 306.3 |
| tabular | Process temperature [K] | 0 | 305.35 | 314.55 |
| tabular | Rotational speed [rpm] | 418 | 1139.5 | 1895.5 |
| tabular | Torque [Nm] | 69 | 12.8 | 67.2 |
| tabular | Tool wear [min] | 0 | -110.5 | 325.5 |
| time_series | temperature | 752 | 48.044 | 101.974 |
| time_series | humidity | 0 | 5.05 | 104.97 |
| time_series | pressure | 0 | -1.0 | 7.0 |
| time_series | energy_consumption | 0 | -1.73 | 7.23 |
| text | _word_count | 0 | 14.0 | 22.0 |

## Row Count Verification
| Dataset | Rows In | Rows Out |
|---|---|---|
| tabular | 10,000 | 10,000 |
| time_series | 100,000 | 100,000 |
| text | 3,000 | 3,000 |