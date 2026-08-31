import os
import json
import joblib
import warnings
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, roc_curve
)

warnings.filterwarnings("ignore")
np.random.seed(42)

# ============================================================
# PATHS
# ============================================================

DATA = r"data/tabular/Predictive Maintenance Dataset.csv"

PLOTS = "plots"
PROCESSED = "data/processed"
MODELS = "models"
DOCS = "docs"

for folder in [PLOTS, PROCESSED, MODELS, DOCS]:
    os.makedirs(folder, exist_ok=True)

# ============================================================
# 1. LOAD DATA
# ============================================================

df = pd.read_csv(DATA)

print("\nDataset shape:", df.shape)
print("\nColumns:")
print(df.columns.tolist())

TARGET = "Machine failure"

# Leakage columns
LEAK_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]

# ID columns
ID_COLS = ["UDI", "Product ID"]

# ============================================================
# 2. CLEANING
# ============================================================

df = df.drop_duplicates().copy()

# Remove invalid target values
df = df[df[TARGET].isin([0, 1])].copy()

X = df.drop(columns=ID_COLS + LEAK_COLS + [TARGET])
y = df[TARGET].astype(int)

num_cols = [
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]

cat_cols = ["Type"]

print("\nClass balance:")
print(y.value_counts(normalize=True))

# ============================================================
# 3. TRAIN / VALIDATION / TEST
# ============================================================

X_train, X_temp, y_train, y_temp = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

X_val, X_test, y_val, y_test = train_test_split(
    X_temp,
    y_temp,
    test_size=0.50,
    random_state=42,
    stratify=y_temp
)

print("\nSplit sizes:")
print("Train:", len(X_train))
print("Validation:", len(X_val))
print("Test:", len(X_test))

# ============================================================
# 4. PREPROCESSING
# ============================================================

preprocessor = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(
        drop="first",
        handle_unknown="ignore"
    ), cat_cols)
])

# ============================================================
# 5. BASELINE RANDOM FOREST
# ============================================================

baseline = Pipeline([
    ("pre", preprocessor),
    ("model", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

baseline.fit(X_train, y_train)

val_proba_baseline = baseline.predict_proba(X_val)[:, 1]

# ============================================================
# 6. IMPROVED RANDOM FOREST
# ============================================================

improved_models = []

settings = [
    {
        "n_estimators": 400,
        "max_depth": 12,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 500,
        "max_depth": 16,
        "min_samples_leaf": 2
    },
    {
        "n_estimators": 500,
        "max_depth": None,
        "min_samples_leaf": 3
    }
]

for i, params in enumerate(settings):

    model = Pipeline([
        ("pre", preprocessor),
        ("model", RandomForestClassifier(
            **params,
            class_weight="balanced_subsample",
            random_state=42,
            n_jobs=-1
        ))
    ])

    model.fit(X_train, y_train)

    val_proba = model.predict_proba(X_val)[:, 1]
    val_pred = (val_proba >= 0.5).astype(int)

    f1 = f1_score(y_val, val_pred)
    recall = recall_score(y_val, val_pred)
    precision = precision_score(y_val, val_pred)
    auc = roc_auc_score(y_val, val_proba)

    improved_models.append({
        "model": model,
        "name": f"RF_Improved_{i+1}",
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "roc_auc": auc,
        "params": params
    })

    print(
        f"\nRF {i+1}: "
        f"Precision={precision:.4f}, "
        f"Recall={recall:.4f}, "
        f"F1={f1:.4f}, "
        f"ROC-AUC={auc:.4f}"
    )

# ============================================================
# 7. SELECT BEST MODEL USING F1
# ============================================================

best = max(improved_models, key=lambda x: x["f1"])

best_model = best["model"]

print("\nBest model:", best["name"])

# ============================================================
# 8. THRESHOLD TUNING
# ============================================================

val_proba = best_model.predict_proba(X_val)[:, 1]

threshold_results = []

for threshold in np.arange(0.20, 0.81, 0.05):

    pred = (val_proba >= threshold).astype(int)

    precision = precision_score(
        y_val, pred, zero_division=0
    )

    recall = recall_score(
        y_val, pred, zero_division=0
    )

    f1 = f1_score(
        y_val, pred, zero_division=0
    )

    threshold_results.append({
        "threshold": round(float(threshold), 2),
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4)
    })

threshold_df = pd.DataFrame(threshold_results)

# Select threshold with best F1
best_threshold_row = threshold_df.loc[
    threshold_df["f1"].idxmax()
]

BEST_THRESHOLD = float(
    best_threshold_row["threshold"]
)

print("\nBest threshold:", BEST_THRESHOLD)
print(best_threshold_row)

threshold_df.to_csv(
    f"{PROCESSED}/threshold_results.csv",
    index=False
)

# ============================================================
# 9. FINAL TEST EVALUATION
# ============================================================

test_proba = best_model.predict_proba(X_test)[:, 1]

test_pred = (
    test_proba >= BEST_THRESHOLD
).astype(int)

precision = precision_score(
    y_test, test_pred, zero_division=0
)

recall = recall_score(
    y_test, test_pred, zero_division=0
)

f1 = f1_score(
    y_test, test_pred, zero_division=0
)

roc_auc = roc_auc_score(
    y_test, test_proba
)

cm = confusion_matrix(
    y_test, test_pred
)

print("\n================ FINAL MODEL ================")

print("Model:", best["name"])
print("Threshold:", BEST_THRESHOLD)
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nConfusion Matrix:")
print(cm)

# ============================================================
# 10. SAVE FINAL MODEL
# ============================================================

joblib.dump(
    best_model,
    f"{MODELS}/best_predictive_maintenance_model.pkl"
)

# ============================================================
# 11. SAVE PREDICTIONS
# ============================================================

predictions = X_test.copy()

predictions["actual_failure"] = y_test.values
predictions["failure_probability"] = test_proba
predictions["predicted_failure"] = test_pred

predictions.to_csv(
    f"{PROCESSED}/final_ml_predictions.csv",
    index=False
)

# ============================================================
# 12. FEATURE IMPORTANCE
# ============================================================

rf_model = best_model.named_steps["model"]

feature_names = (
    best_model
    .named_steps["pre"]
    .get_feature_names_out()
)

importance = rf_model.feature_importances_

feature_importance = pd.DataFrame({
    "feature": feature_names,
    "importance": importance
}).sort_values(
    "importance",
    ascending=False
)

feature_importance.to_csv(
    f"{PROCESSED}/feature_importance.csv",
    index=False
)

# Plot top 10
top10 = feature_importance.head(10).sort_values(
    "importance"
)

plt.figure(figsize=(9, 6))

plt.barh(
    top10["feature"],
    top10["importance"]
)

plt.title("Top 10 Important Features")
plt.xlabel("Importance")
plt.tight_layout()

plt.savefig(
    f"{PLOTS}/feature_importance.png",
    dpi=150
)

plt.close()

# ============================================================
# 13. CONFUSION MATRIX
# ============================================================

plt.figure(figsize=(6, 5))

plt.imshow(cm)

plt.title("Final Model Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(2):
    for j in range(2):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.xticks([0, 1], ["Normal", "Failure"])
plt.yticks([0, 1], ["Normal", "Failure"])

plt.tight_layout()

plt.savefig(
    f"{PLOTS}/final_confusion_matrix.png",
    dpi=150
)

plt.close()

# ============================================================
# 14. ROC CURVE
# ============================================================

fpr, tpr, _ = roc_curve(
    y_test,
    test_proba
)

plt.figure(figsize=(7, 6))

plt.plot(
    fpr,
    tpr,
    label=f"ROC-AUC = {roc_auc:.3f}"
)

plt.plot(
    [0, 1],
    [0, 1],
    linestyle="--"
)

plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("Final Model ROC Curve")
plt.legend()

plt.tight_layout()

plt.savefig(
    f"{PLOTS}/final_roc_curve.png",
    dpi=150
)

plt.close()

# ============================================================
# 15. MODEL RESULTS JSON
# ============================================================

final_results = {
    "best_model": best["name"],
    "threshold": BEST_THRESHOLD,
    "precision": round(float(precision), 4),
    "recall": round(float(recall), 4),
    "f1": round(float(f1), 4),
    "roc_auc": round(float(roc_auc), 4),
    "confusion_matrix": cm.tolist(),
    "train_rows": len(X_train),
    "validation_rows": len(X_val),
    "test_rows": len(X_test),
    "class_balance": {
        str(k): float(v)
        for k, v in y.value_counts(
            normalize=True
        ).items()
    },
    "top_features": feature_importance.head(
        10
    ).to_dict(orient="records")
}

with open(
    f"{PLOTS}/model_improvement_results.json",
    "w"
) as f:

    json.dump(
        final_results,
        f,
        indent=2
    )

# ============================================================
# 16. FINAL PROJECT SUMMARY
# ============================================================

summary = {

    "project": "Factory AI Predictive Maintenance",

    "business_problem":
        "Predict machine failure early to support "
        "preventive maintenance decisions.",

    "dataset": {
        "name":
            "AI4I 2020 Predictive Maintenance Dataset",
        "rows": int(len(df)),
        "features": int(df.shape[1])
    },

    "preprocessing": [
        "Duplicate records removed",
        "Invalid target values removed",
        "Numeric features standardized",
        "Categorical Type feature one-hot encoded",
        "Failure-mode leakage columns removed"
    ],

    "leakage_columns_removed": LEAK_COLS,

    "data_split": {
        "train": len(X_train),
        "validation": len(X_val),
        "test": len(X_test)
    },

    "models": [
        "Random Forest baseline",
        "Improved Random Forest",
        "ANN/MLP from previous stage",
        "CNN/image model from previous stage"
    ],

    "final_model": best["name"],

    "final_metrics": {
        "precision": round(float(precision), 4),
        "recall": round(float(recall), 4),
        "f1": round(float(f1), 4),
        "roc_auc": round(float(roc_auc), 4)
    },

    "threshold": BEST_THRESHOLD,

    "explainability":
        "Random Forest feature importance identifies "
        "the most influential machine sensor features.",

    "limitations": [
        "The dataset is relatively small for industrial deployment.",
        "Machine failure is highly imbalanced.",
        "Public benchmark data may not represent every real factory.",
        "Predictions should support human maintenance decisions, "
        "not replace expert supervision."
    ]
}

with open(
    f"{PROCESSED}/final_project_summary.json",
    "w"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )

# ============================================================
# 17. REPORT-READY MARKDOWN
# ============================================================

report = f"""
# Factory AI — Final Results

## 1. Problem

The system predicts potential machine failure using
industrial sensor and operational data.

## 2. Data

Dataset:
AI4I 2020 Predictive Maintenance Dataset

Rows:
{len(df)}

The target variable is `Machine failure`.

## 3. Data Engineering

Duplicate records were removed.

Categorical variables were one-hot encoded.

Numeric variables were standardized.

Failure-mode columns TWF, HDF, PWF, OSF and RNF
were excluded to prevent target leakage.

## 4. Train / Validation / Test

Training rows: {len(X_train)}

Validation rows: {len(X_val)}

Test rows: {len(X_test)}

The test set was kept separate for final evaluation.

## 5. Machine Learning

Random Forest was used as the baseline model.

Several improved Random Forest configurations were evaluated.

The selected model was:

**{best["name"]}**

## 6. Threshold Tuning

The classification threshold was evaluated using the
validation set.

Selected threshold:

**{BEST_THRESHOLD}**

The threshold was selected using validation F1-score.

## 7. Final Performance

| Metric | Score |
|---|---:|
| Precision | {precision:.4f} |
| Recall | {recall:.4f} |
| F1 Score | {f1:.4f} |
| ROC-AUC | {roc_auc:.4f} |

## 8. Explainability

Feature importance was calculated from the final
Random Forest model.

The top influential features are stored in:

`data/processed/feature_importance.csv`

## 9. Error Analysis

The confusion matrix identifies false positives and
false negatives.

False negatives are particularly important because
they represent machine failures that were not detected.

## 10. Leakage Prevention

The failure-mode columns were excluded from the model.

Preprocessing was performed through a pipeline so that
scaling and encoding are fitted using training data.

The validation set was used for threshold/model selection.

The test set was reserved for final evaluation.

## 11. Limitations

The public benchmark dataset may not represent every
real manufacturing environment.

The failure class is highly imbalanced.

The system is decision support and should not replace
human maintenance expertise.

## 12. Conclusion

The final predictive-maintenance model provides machine
failure probability, classification and explainability
evidence that can be integrated into the broader Factory AI
decision-support workflow.
"""

with open(
    f"{DOCS}/final_results.md",
    "w",
    encoding="utf-8"
) as f:

    f.write(report)

# ============================================================
# DONE
# ============================================================

print("\n==============================================")
print("PART 8 + PART 9 COMPLETE")
print("==============================================")

print("\nBest Model:", best["name"])
print("Threshold:", BEST_THRESHOLD)
print("Precision:", round(precision, 4))
print("Recall:", round(recall, 4))
print("F1:", round(f1, 4))
print("ROC-AUC:", round(roc_auc, 4))

print("\nCreated files:")

print("models/best_predictive_maintenance_model.pkl")
print("data/processed/final_ml_predictions.csv")
print("data/processed/feature_importance.csv")
print("data/processed/final_project_summary.json")
print("data/processed/threshold_results.csv")
print("plots/model_improvement_results.json")
print("plots/feature_importance.png")
print("plots/final_confusion_matrix.png")
print("plots/final_roc_curve.png")
print("docs/final_results.md")

print("\nDONE")