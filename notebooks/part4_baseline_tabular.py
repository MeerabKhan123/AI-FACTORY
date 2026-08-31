import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import (
    precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix
)
import json
import os

np.random.seed(42)

# Local dataset
df = pd.read_csv(r"data/tabular/Predictive Maintenance Dataset.csv")

LEAK_COLS = ["TWF", "HDF", "PWF", "OSF", "RNF"]
ID_COLS = ["UDI", "Product ID"]
TARGET = "Machine failure"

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

print("Class balance:\n", y.value_counts(normalize=True))

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

pre = ColumnTransformer([
    ("num", StandardScaler(), num_cols),
    ("cat", OneHotEncoder(drop="first"), cat_cols),
])

# Random Forest
rf = Pipeline([
    ("pre", pre),
    ("clf", RandomForestClassifier(
        n_estimators=300,
        class_weight="balanced_subsample",
        random_state=42,
        n_jobs=-1
    ))
])

rf.fit(X_train, y_train)

rf_proba = rf.predict_proba(X_test)[:, 1]
rf_pred = rf.predict(X_test)

# ANN
ann = Pipeline([
    ("pre", pre),
    ("clf", MLPClassifier(
        hidden_layer_sizes=(64, 32),
        activation="relu",
        solver="adam",
        alpha=1e-4,
        max_iter=500,
        early_stopping=True,
        random_state=42
    ))
])

ann.fit(X_train, y_train)

ann_proba = ann.predict_proba(X_test)[:, 1]
ann_pred = ann.predict(X_test)


def metrics_dict(y_true, y_pred, y_proba, name):
    return {
        "model": name,
        "precision": round(precision_score(y_true, y_pred), 4),
        "recall": round(recall_score(y_true, y_pred), 4),
        "f1": round(f1_score(y_true, y_pred), 4),
        "roc_auc": round(roc_auc_score(y_true, y_proba), 4),
        "confusion_matrix": confusion_matrix(
            y_true, y_pred
        ).tolist()
    }


results = [
    metrics_dict(
        y_test, rf_pred, rf_proba,
        "Baseline_RandomForest"
    ),
    metrics_dict(
        y_test, ann_pred, ann_proba,
        "DeepLearning_ANN_MLP"
    )
]

for r in results:
    print(r)

# Error analysis
test_df = X_test.copy()
test_df["y_true"] = y_test.values
test_df["rf_pred"] = rf_pred
test_df["ann_pred"] = ann_pred

fn_rf = test_df[
    (test_df.y_true == 1) &
    (test_df.rf_pred == 0)
]

fn_ann = test_df[
    (test_df.y_true == 1) &
    (test_df.ann_pred == 0)
]

error_summary = {
    "n_test": len(test_df),
    "n_actual_failures": int(y_test.sum()),
    "rf_false_negatives": len(fn_rf),
    "ann_false_negatives": len(fn_ann),
    "rf_fn_mean_tool_wear":
        round(fn_rf["Tool wear [min]"].mean(), 2)
        if len(fn_rf) else None,
    "overall_mean_tool_wear_failures":
        round(
            test_df[test_df.y_true == 1]
            ["Tool wear [min]"].mean(), 2
        )
}

print("Error summary:", error_summary)

# Make sure output folders exist
os.makedirs("plots", exist_ok=True)
os.makedirs("data/processed", exist_ok=True)

# Save results
with open("plots/tabular_results.json", "w") as f:
    json.dump(
        {
            "results": results,
            "error_summary": error_summary
        },
        f,
        indent=2
    )

# Save predictions
test_df.to_csv(
    "data/processed/tabular_test_predictions.csv",
    index=False
)

print("DONE")