# STAGE I — PART 4: Data Integration & Feature Engineering

## 1. Key discovery (before any merge)

| Pair | Result | Decision |
|---|---|---|
| AI4I `Product ID` ↔ Notes `Machine_ID` | **27 exact string matches** (genuine, unmodified IDs) | ✅ Merged — real key |
| Time-series `machine_id` (int 1–50) ↔ AI4I `Product ID` / Notes `Machine_ID` | No documented relationship, different ID space | ❌ Not merged — would be a fabricated key |

Per the instructions, the time-series file is **not** forced into a join with the other two —
it's integrated only through its own internal structure (per-machine, per-timestamp).

## 2. Merge / Join / Concat operations demonstrated

| Operation | Where used | Why |
|---|---|---|
| `pd.merge(..., how="left")` | AI4I ⨝ Notes on `Product ID` = `Machine_ID` | Keep all 10,000 AI4I rows, attach any real matching note(s) |
| `pd.merge(..., how="inner")` | AI4I ⨝ Notes on the same key | Isolate just the 169 genuinely-overlapping records for inspection |
| `groupby().agg()` + `pd.merge()` | Notes: per-machine note count / avg length / last date merged back onto detail rows | Self-consistent key (`Machine_ID` exists on both sides of the same file) |
| `groupby().agg()` + `pd.merge()` | Time-series: per-machine sensor averages merged back onto every reading for that machine | Same pattern, valid internal key (`machine_id`) |
| `pd.concat(axis=0)` | Time-series: per-machine feature-engineered pieces (built in a `groupby` loop) reassembled into one DataFrame | Each machine's lag/rolling features must be computed independently so no machine "bleeds" into another's rolling window; concat reassembles them afterward |

### Result of the AI4I ↔ Notes merge
- Left join: **10,142 rows** (some Product IDs matched more than one note → row multiplication, expected/documented behavior of a one-to-many join).
- Inner join: **169 rows** — the only records with genuine, corroborated evidence in both files.
- This overlap is **small and coincidental** (synthetic notes happened to reuse some real AI4I ID strings) — it is reported honestly as a limited, illustrative integration, not treated as if the datasets are fully linked.

## 3. Time-series feature engineering (`smart_manufacturing_features.csv`)

- Sorted by `machine_id`, then `timestamp` (irregular sampling — median gap ≈ 35 min per machine; a per-machine gap summary is saved to `timeseries_sampling_gap_summary.csv` rather than fabricating rows to force a fixed frequency).
- Per sensor column (`temperature`, `vibration`, `humidity`, `pressure`, `energy_consumption`), computed **per machine** (grouped, never leaking across machines):
  - `..._lag1`, `..._lag3` — value 1 and 3 readings ago
  - `..._roll_mean_5`, `..._roll_std_5`, `..._roll_min_5`, `..._roll_max_5` — rolling stats over the **previous 5 readings only** (computed on `shift(1)` before rolling, so the current row's own value is never included → no look-ahead leakage)
  - `..._diff_1` — short-horizon rate of change between two past lags
- Calendar features: `hour`, `dayofweek`, plus cyclical `hour_sin`/`hour_cos` (so hour 23 and hour 0 are treated as close, not distant).
- Per-machine sensor baselines (`..._machine_avg`) merged back in.
- **First reading per machine** has no history → lag/rolling columns are `NaN` there (50 rows total, one per machine) — left as `NaN` rather than back-filled, since inventing a "before the data starts" value would itself be a form of fabricated data.

## 4. AI4I tabular features (`ai4i_tabular_features.csv`)

| Feature | Formula | Rationale |
|---|---|---|
| `power_estimate_W` | `Torque × Rotational speed × 2π/60` | Physical mechanical power estimate |
| `temp_diff_K` | `Process temperature − Air temperature` | Known driver of thermal wear |
| `tool_wear_band` | Binned `Tool wear [min]` into 5 ranges | Coarser operational category for later modeling/EDA |
| `torque_per_rpm` | `Torque / Rotational speed` | Simple strain/efficiency proxy |

## 5. Notes text features (`maintenance_notes_features.csv`)

`text_length_chars`, `text_word_count` (per note), plus per-`Machine_ID` aggregates
(`note_count`, `avg_text_length`, `last_note_date`, `high_urgency_note_count`) merged back
onto every note row.

## 6. Leakage avoidance — explicit checklist

- **AI4I**: `TWF, HDF, PWF, OSF, RNF, Machine failure` were **not** used in constructing any new feature — every engineered column derives only from raw sensor readings (temperature, speed, torque, tool wear).
- **Time-series**: `anomaly_flag, downtime_risk, maintenance_required, predicted_remaining_life, failure_type` are candidate future modeling **targets** — none were used to build lag/rolling/baseline features; only the five raw sensor columns were used.
- **Time-series look-ahead**: every rolling/lag feature uses `shift(1)` before computing rolling statistics, so a row's features only ever reflect *earlier* readings, never its own or later ones.

## 7. Assumptions & limitations

- The AI4I ↔ Notes overlap (27 IDs / 169 rows) is coincidental rather than a designed relational link between the two datasets; it should be treated as a small illustrative integration, not relied on for a large-scale merged modeling dataset.
- The time-series `machine_id` remains logically separate from AI4I/Notes machine identifiers — no cross-dataset time-series model should assume they refer to the same physical machines.
- Rolling window size (5) and lag depths (1, 3) are reasonable defaults for irregularly-sampled ~35-minute-interval data; they were not tuned against any target yet (no modeling has been done in this stage).
- `NaN`s at each machine's first 1 (or first 3, for lag3) readings are expected and were left as-is; any imputation strategy for them should be decided at modeling time based on the chosen algorithm's requirements.

## 8. Files created (all in `data/processed/`)

| File | Rows × Cols | Description |
|---|---|---|
| `ai4i_tabular_features.csv` | 10,000 × 18 | AI4I + 4 new derived features |
| `smart_manufacturing_features.csv` | 100,000 × 58 | Time-series + lag/rolling/calendar/baseline features |
| `maintenance_notes_features.csv` | 3,000 × 11 | Notes + text-length + per-machine note aggregates |
| `tabular_notes_merged_left.csv` | 10,142 × 18 | AI4I left-joined with any matching notes |
| `tabular_notes_merged_inner.csv` | 169 × 18 | Only the genuinely-overlapping AI4I/notes records |
| `timeseries_sampling_gap_summary.csv` | 50 × 4 | Per-machine sampling interval stats (mean/std/max gap) |
| `part4_feature_summary.json` | — | Machine-readable summary of every new feature created |

**No models were trained in this stage. Raw files under `data/raw/` were not modified.**
