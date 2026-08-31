# Stage I — Data Engineering & EDA

## 1. Project / Data Overview

This project focuses on manufacturing predictive maintenance.
Multiple local datasets are used for machine condition analysis,
maintenance prediction, time-series monitoring and maintenance notes.

All data processing was performed locally. Raw datasets were not
uploaded to or sent to any cloud service or external API.

---

## 2. Data Sources

### AI4I Predictive Maintenance Dataset
Used for tabular machine-failure prediction.

### Smart Manufacturing Time-Series Dataset
Used for machine monitoring, sensor trends and time-series feature
engineering.

### Synthetic Maintenance Notes Dataset
Used for maintenance-note/text analysis and text-based feature
engineering.

---

## 3. Dataset Information

### AI4I Predictive Maintenance

- Rows: 10000
- Columns: 14
- Missing values: 0
- Duplicate rows: 0

### Smart Manufacturing Time Series

- Rows: 100000
- Columns: 13
- Missing values: 0
- Duplicate rows: 0

### Synthetic Maintenance Notes

- Rows: 100000
- Columns: 13
- Missing values: 0
- Duplicate rows: 0

---

## 4. Data Cleaning

The datasets were inspected for:

- Missing values
- Duplicate records
- Incorrect data types
- Invalid values
- Inconsistent records

Raw datasets were kept unchanged. Cleaning and engineered outputs
were saved separately inside `data/processed/`.

---

## 5. Exploratory Data Analysis

EDA included:

- Dataset shape and descriptive statistics
- Class distribution
- Numerical feature distributions
- Correlation analysis
- Boxplots
- Time-series sensor trends
- Text/urgency distribution

The generated EDA visualizations are stored in the `plots/` directory.

---

## 6. Outlier Detection and Handling

The Interquartile Range (IQR) method was used to identify potential
outliers in numerical sensor and machine measurements.

Extreme values were not automatically deleted because unusual sensor
values may represent genuine machine operating conditions.

Only clearly invalid values should be corrected or removed, while
legitimate extreme observations are retained.

---

## 7. Data Integration

Pandas merge, join and concat operations were used where valid
relationships existed.

The AI4I Product ID and maintenance-note Machine_ID were checked for
exact matching IDs before integration.

The time-series `machine_id` uses a separate integer ID space and was
not artificially merged with unrelated datasets.

Per-machine aggregation and merge operations were also used within
the time-series and maintenance-note datasets.

---

## 8. Feature Engineering

### Tabular Features

Created features include:

- `power_estimate_W`
- `temp_diff_K`
- `tool_wear_band`
- `torque_per_rpm`

### Text Features

Created features include:

- `text_length_chars`
- `text_word_count`
- `note_count`
- `avg_text_length`
- `last_note_date`
- `high_urgency_note_count`

### Time-Series Features

Created features include:

- Lag-1 features
- Lag-3 features
- Rolling mean
- Rolling standard deviation
- Rolling minimum
- Rolling maximum
- Difference/rate-of-change features
- Hour
- Day of week
- Cyclical hour encoding
- Machine-level sensor averages

Rolling features were calculated using past observations to avoid
look-ahead leakage.

---

## 9. Leakage Prevention

The target and target-derived failure-mode columns were not used as
predictors during feature engineering.

For the AI4I dataset, the following failure-mode columns were excluded:

- TWF
- HDF
- PWF
- OSF
- RNF

Time-series features were created using past observations only.

Preprocessing must be fitted only on training data before being applied
to validation and test data.

---

## 10. Train / Validation / Test Strategy

### Tabular Data

The dataset was divided into:

- 70% Training
- 15% Validation
- 15% Testing

Stratification was used because machine failures are imbalanced.

### Time-Series Data

A chronological split was used:

- Earliest 70% → Training
- Next 15% → Validation
- Latest 15% → Testing

Random shuffling was avoided for time-series data to prevent future
information from entering the training set.

---

## 11. Assumptions

- Sensor measurements represent machine operating conditions.
- Extreme sensor readings may be legitimate.
- Exact dataset relationships are used only when supported by matching
  identifiers.
- Synthetic maintenance notes are treated as synthetic data.
- Time-series ordering represents temporal order.

---

## 12. Limitations

- Some datasets use different machine identifiers and cannot be safely
  joined.
- The maintenance notes dataset is synthetic.
- Machine-failure data is highly imbalanced.
- CPU-based experimentation may require smaller training subsets.
- Dataset relationships without verified keys are intentionally not
  forced.

---

## 13. Stage I Final Summary

Stage I completed the data engineering and EDA requirements:

- Data collection and local storage
- Data quality checks
- Missing-value and duplicate analysis
- Exploratory data analysis
- Outlier detection
- Dataset integration
- Feature engineering
- Time-series lag and rolling features
- Leakage prevention
- Train/validation/test strategy
- Documentation of assumptions and limitations

All processing was performed locally and raw datasets were preserved.

