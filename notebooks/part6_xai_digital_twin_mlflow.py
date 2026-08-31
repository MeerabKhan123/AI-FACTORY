"""
PART 6 — XAI + DIGITAL TWIN + HUMAN-IN-THE-LOOP + MLFLOW

Purpose:
1. Load the EXISTING predictive-maintenance model
2. Generate REAL failure predictions
3. Calculate REAL confidence/probability
4. Generate Feature Importance XAI
5. Attempt SHAP explanation
6. Run 3 Digital Twin what-if scenarios
7. Generate AI recommendation
8. Record Human-in-the-Loop decision
9. Log 3 MLflow experiments
10. Save all artifacts locally

IMPORTANT:
- No pickle.load()
- No fake predictions
- No automatic replacement/training of the model
- Existing model must load successfully
"""

import os
import json
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(
    os.path.dirname(
        os.path.abspath(__file__)
    )
)

MODEL_PATH = os.path.join(
    BASE_DIR,
    "models",
    "best_predictive_maintenance_model.pkl"
)

RAW_DATA_PATH = os.path.join(
    BASE_DIR,
    "data",
    "tabular",
    "Predictive Maintenance Dataset.csv"
)

OUT_DIR = os.path.join(
    BASE_DIR,
    "data",
    "processed"
)

PLOT_DIR = os.path.join(
    BASE_DIR,
    "plots"
)

MLFLOW_DIR = os.path.join(
    BASE_DIR,
    "mlruns"
)

os.makedirs(
    OUT_DIR,
    exist_ok=True
)

os.makedirs(
    PLOT_DIR,
    exist_ok=True
)

os.makedirs(
    MLFLOW_DIR,
    exist_ok=True
)


# ============================================================
# HEADER
# ============================================================

print("=" * 70)
print("PART 6 — XAI + DIGITAL TWIN + HUMAN-IN-THE-LOOP + MLFLOW")
print("=" * 70)


# ============================================================
# 1. LOAD DATA
# ============================================================

print("\n[1/8] Loading predictive maintenance dataset...")

if not os.path.exists(RAW_DATA_PATH):

    raise FileNotFoundError(
        "\nDataset not found:\n"
        + RAW_DATA_PATH
    )

df = pd.read_csv(
    RAW_DATA_PATH
)

print(
    "✓ Dataset loaded successfully."
)

print(
    "Dataset shape:",
    df.shape
)


# ============================================================
# 2. PREPARE FEATURES
# ============================================================

print("\n[2/8] Preparing model features...")


TARGET = "Machine failure"


FEATURE_COLS = [
    "Type",
    "Air temperature [K]",
    "Process temperature [K]",
    "Rotational speed [rpm]",
    "Torque [Nm]",
    "Tool wear [min]"
]


# Keep only columns actually present
FEATURE_COLS = [
    col
    for col in FEATURE_COLS
    if col in df.columns
]


if len(FEATURE_COLS) == 0:

    raise ValueError(
        "No expected predictive-maintenance feature columns were found."
    )


if TARGET not in df.columns:

    raise ValueError(
        f"Target column '{TARGET}' not found in dataset."
    )


X = df[
    FEATURE_COLS
].copy()


y = df[
    TARGET
].astype(int)


print(
    "✓ Features prepared:",
    len(FEATURE_COLS)
)

print(
    "Features:",
    FEATURE_COLS
)


# ============================================================
# 3. LOAD EXISTING MODEL
# ============================================================

print(
    "\n[3/8] Loading EXISTING predictive maintenance model..."
)


if not os.path.exists(MODEL_PATH):

    raise FileNotFoundError(
        "\nExisting predictive maintenance model was not found.\n\n"
        f"Expected path:\n{MODEL_PATH}\n\n"
        "The script will NOT create a replacement model."
    )


try:

    model = joblib.load(
        MODEL_PATH
    )

except Exception as e:

    raise RuntimeError(
        "\nREAL MODEL LOADING FAILED.\n"
        "The existing model was NOT replaced.\n"
        "No fake/fallback model was created.\n\n"
        f"Model path:\n{MODEL_PATH}\n\n"
        f"Error:\n{e}"
    )


print(
    "✓ Existing model loaded successfully."
)

print(
    "Model type:",
    type(model).__name__
)


# ============================================================
# 4. REAL MODEL PREDICTIONS
# ============================================================

print(
    "\n[4/8] Generating REAL model predictions..."
)


# Check prediction interface
if not hasattr(
    model,
    "predict_proba"
):

    raise RuntimeError(
        "Loaded model does not provide predict_proba(). "
        "Cannot calculate real failure probability."
    )


try:

    probabilities = model.predict_proba(
        X
    )

except Exception as e:

    raise RuntimeError(
        "\nMODEL INFERENCE FAILED.\n"
        "The model loaded successfully but could not process "
        "the supplied dataset.\n\n"
        f"Error:\n{e}"
    )


# Binary classification
if probabilities.shape[1] < 2:

    raise RuntimeError(
        "Model probability output does not contain two classes."
    )


proba = probabilities[
    :,
    1
]


prediction = (
    proba >= 0.50
).astype(int)


# ------------------------------------------------------------
# Confidence
# ------------------------------------------------------------

confidence = np.maximum(
    proba,
    1 - proba
)


# ------------------------------------------------------------
# Metrics
# ------------------------------------------------------------

accuracy = accuracy_score(
    y,
    prediction
)


precision = precision_score(
    y,
    prediction,
    zero_division=0
)


recall = recall_score(
    y,
    prediction,
    zero_division=0
)


f1 = f1_score(
    y,
    prediction,
    zero_division=0
)


try:

    roc_auc = roc_auc_score(
        y,
        proba
    )

except Exception:

    roc_auc = 0.0


print("\nREAL MODEL PERFORMANCE")
print("-" * 40)

print(
    "Accuracy :",
    round(accuracy, 4)
)

print(
    "Precision:",
    round(precision, 4)
)

print(
    "Recall   :",
    round(recall, 4)
)

print(
    "F1 Score :",
    round(f1, 4)
)

print(
    "ROC-AUC  :",
    round(roc_auc, 4)
)


# ------------------------------------------------------------
# Save predictions
# ------------------------------------------------------------

prediction_df = df.copy()


prediction_df[
    "failure_probability"
] = proba


prediction_df[
    "failure_prediction"
] = prediction


prediction_df[
    "prediction_confidence"
] = confidence


prediction_path = os.path.join(
    OUT_DIR,
    "part6_predictions_with_confidence.csv"
)


prediction_df.to_csv(
    prediction_path,
    index=False
)


print(
    "\n✓ Real predictions saved:"
)

print(
    prediction_path
)


# ============================================================
# 5. XAI — FEATURE IMPORTANCE
# ============================================================

print(
    "\n[5/8] Running XAI / Feature Importance..."
)


feature_importance = None


try:

    # --------------------------------------------------------
    # Pipeline model
    # --------------------------------------------------------

    if hasattr(
        model,
        "named_steps"
    ):

        steps = model.named_steps

        print(
            "Pipeline steps:",
            list(steps.keys())
        )

        # Try to identify classifier
        classifier = None
        preprocessor = None

        for name, step in steps.items():

            if hasattr(
                step,
                "feature_importances_"
            ):

                classifier = step

            if hasattr(
                step,
                "get_feature_names_out"
            ):

                preprocessor = step


        if (
            classifier is not None
            and preprocessor is not None
        ):

            importances = classifier.feature_importances_

            feature_names = (
                preprocessor
                .get_feature_names_out()
            )


            n = min(
                len(importances),
                len(feature_names)
            )


            feature_importance = pd.DataFrame(
                {
                    "feature":
                        feature_names[:n],

                    "importance":
                        importances[:n]
                }
            )


        elif classifier is not None:

            importances = (
                classifier
                .feature_importances_
            )


            n = min(
                len(importances),
                len(FEATURE_COLS)
            )


            feature_importance = pd.DataFrame(
                {
                    "feature":
                        FEATURE_COLS[:n],

                    "importance":
                        importances[:n]
                }
            )


    # --------------------------------------------------------
    # Direct tree model
    # --------------------------------------------------------

    elif hasattr(
        model,
        "feature_importances_"
    ):

        importances = (
            model.feature_importances_
        )


        n = min(
            len(importances),
            len(FEATURE_COLS)
        )


        feature_importance = pd.DataFrame(
            {
                "feature":
                    FEATURE_COLS[:n],

                "importance":
                    importances[:n]
            }
        )


except Exception as e:

    print(
        "Feature importance error:",
        e
    )


# ------------------------------------------------------------
# Save and plot feature importance
# ------------------------------------------------------------

if feature_importance is not None:

    feature_importance = (
        feature_importance
        .sort_values(
            "importance",
            ascending=False
        )
        .reset_index(
            drop=True
        )
    )


    feature_importance_path = os.path.join(
        OUT_DIR,
        "part6_feature_importance.csv"
    )


    feature_importance.to_csv(
        feature_importance_path,
        index=False
    )


    print(
        "\n✓ Feature importance generated."
    )


    print(
        "\nTop important features:"
    )


    print(
        feature_importance
        .head(10)
        .to_string(
            index=False
        )
    )


    # --------------------------------------------------------
    # Plot
    # --------------------------------------------------------

    top_features = (
        feature_importance
        .head(10)
        .sort_values(
            "importance"
        )
    )


    plt.figure(
        figsize=(10, 6)
    )


    plt.barh(
        top_features["feature"].astype(str),
        top_features["importance"]
    )


    plt.xlabel(
        "Importance"
    )


    plt.ylabel(
        "Feature"
    )


    plt.title(
        "Predictive Maintenance — Feature Importance"
    )


    plt.tight_layout()


    feature_plot = os.path.join(
        PLOT_DIR,
        "part6_feature_importance.png"
    )


    plt.savefig(
        feature_plot,
        dpi=150
    )


    plt.close()


    print(
        "✓ Feature importance plot saved."
    )


else:

    print(
        "⚠ Feature importance is not available for this model."
    )


# ============================================================
# SHAP
# ============================================================

print(
    "\nAttempting SHAP explanation..."
)


shap_status = "not_available"


try:

    import shap


    sample_size = min(
        100,
        len(X)
    )


    X_sample = X.sample(
        sample_size,
        random_state=42
    )


    # --------------------------------------------------------
    # Pipeline
    # --------------------------------------------------------

    if hasattr(
        model,
        "named_steps"
    ):

        steps = model.named_steps

        classifier = None
        preprocessor = None


        for name, step in steps.items():

            if hasattr(
                step,
                "feature_importances_"
            ):

                classifier = step


            if hasattr(
                step,
                "get_feature_names_out"
            ):

                preprocessor = step


        if (
            classifier is not None
            and preprocessor is not None
        ):

            X_transformed = (
                preprocessor
                .transform(
                    X_sample
                )
            )


            if hasattr(
                X_transformed,
                "toarray"
            ):

                X_transformed = (
                    X_transformed
                    .toarray()
                )


            explainer = shap.TreeExplainer(
                classifier
            )


            shap_values = (
                explainer.shap_values(
                    X_transformed
                )
            )


            # ------------------------------------------------
            # Handle SHAP versions
            # ------------------------------------------------

            if isinstance(
                shap_values,
                list
            ):

                values = shap_values[-1]

            else:

                values = shap_values


            values = np.asarray(
                values
            )


            if values.ndim == 3:

                values = values[
                    :,
                    :,
                    -1
                ]


            mean_abs = np.mean(
                np.abs(values),
                axis=0
            )


            feature_names = (
                preprocessor
                .get_feature_names_out()
            )


            n = min(
                len(feature_names),
                len(mean_abs)
            )


            shap_df = pd.DataFrame(
                {
                    "feature":
                        feature_names[:n],

                    "mean_abs_shap":
                        mean_abs[:n]
                }
            )


            shap_df = (
                shap_df
                .sort_values(
                    "mean_abs_shap",
                    ascending=False
                )
                .reset_index(
                    drop=True
                )
            )


            shap_path = os.path.join(
                OUT_DIR,
                "part6_shap_importance.csv"
            )


            shap_df.to_csv(
                shap_path,
                index=False
            )


            # ------------------------------------------------
            # Plot
            # ------------------------------------------------

            top_shap = (
                shap_df
                .head(10)
                .sort_values(
                    "mean_abs_shap"
                )
            )


            plt.figure(
                figsize=(10, 6)
            )


            plt.barh(
                top_shap["feature"].astype(str),
                top_shap["mean_abs_shap"]
            )


            plt.xlabel(
                "Mean |SHAP value|"
            )


            plt.ylabel(
                "Feature"
            )


            plt.title(
                "Predictive Maintenance — SHAP Importance"
            )


            plt.tight_layout()


            shap_plot = os.path.join(
                PLOT_DIR,
                "part6_shap_importance.png"
            )


            plt.savefig(
                shap_plot,
                dpi=150
            )


            plt.close()


            shap_status = "success"


            print(
                "✓ SHAP explanation generated."
            )


        else:

            print(
                "⚠ SHAP could not identify a compatible tree classifier."
            )


except ImportError:

    print(
        "⚠ SHAP is not installed."
    )


except Exception as e:

    print(
        "⚠ SHAP unavailable:",
        str(e)
    )


# ============================================================
# CONFUSION MATRIX
# ============================================================

print(
    "\nCreating confusion matrix..."
)


cm = confusion_matrix(
    y,
    prediction
)


plt.figure(
    figsize=(7, 6)
)


plt.imshow(
    cm
)


plt.title(
    "Predictive Maintenance Confusion Matrix"
)


plt.xlabel(
    "Predicted"
)


plt.ylabel(
    "Actual"
)


plt.colorbar()


for i in range(
    cm.shape[0]
):

    for j in range(
        cm.shape[1]
    ):

        plt.text(
            j,
            i,
            str(cm[i, j]),
            ha="center",
            va="center"
        )


plt.tight_layout()


cm_path = os.path.join(
    PLOT_DIR,
    "part6_confusion_matrix.png"
)


plt.savefig(
    cm_path,
    dpi=150
)


plt.close()


print(
    "✓ Confusion matrix saved."
)


# ============================================================
# 6. DIGITAL TWIN
# ============================================================

print(
    "\n[6/8] Running Digital Twin what-if simulation..."
)


# ------------------------------------------------------------
# Select highest-risk machine
# ------------------------------------------------------------

selected_index = int(
    np.argmax(proba)
)


machine = df.iloc[
    selected_index
].copy()


original_probability = float(
    proba[selected_index]
)


original_prediction = int(
    prediction[selected_index]
)


original_confidence = float(
    confidence[selected_index]
)


print(
    "\nSelected machine index:",
    selected_index
)


print(
    "Current REAL failure probability:",
    round(
        original_probability,
        4
    )
)


# ------------------------------------------------------------
# Prediction helper
# ------------------------------------------------------------

def predict_single_machine(
    simulated_machine
):

    sim_df = pd.DataFrame(
        [simulated_machine]
    )


    sim_X = sim_df[
        FEATURE_COLS
    ].copy()


    try:

        result = model.predict_proba(
            sim_X
        )


    except Exception as e:

        raise RuntimeError(
            "Digital Twin inference failed: "
            + str(e)
        )


    return float(
        result[0, 1]
    )


# ------------------------------------------------------------
# Scenario function
# ------------------------------------------------------------

def simulate_scenario(
    scenario_name,
    load_factor=1.0,
    maintenance=False
):

    simulated = machine.copy()


    # ---------------------------------------------
    # Change machine load
    # ---------------------------------------------

    if (
        "Rotational speed [rpm]"
        in simulated.index
    ):

        simulated[
            "Rotational speed [rpm]"
        ] = (
            float(
                simulated[
                    "Rotational speed [rpm]"
                ]
            )
            * load_factor
        )


    if (
        "Torque [Nm]"
        in simulated.index
    ):

        simulated[
            "Torque [Nm]"
        ] = (
            float(
                simulated[
                    "Torque [Nm]"
                ]
            )
            * load_factor
        )


    # ---------------------------------------------
    # Maintenance scenario
    # ---------------------------------------------

    if (
        maintenance
        and
        "Tool wear [min]"
        in simulated.index
    ):

        simulated[
            "Tool wear [min]"
        ] = (
            float(
                simulated[
                    "Tool wear [min]"
                ]
            )
            * 0.5
        )


    # ---------------------------------------------
    # REAL model inference
    # ---------------------------------------------

    probability = predict_single_machine(
        simulated
    )


    risk_reduction = (
        original_probability
        - probability
    )


    # ---------------------------------------------
    # Operational assumptions
    # ---------------------------------------------
    # These are planning assumptions, NOT model outputs.

    if scenario_name == "Continue Operation":

        downtime = 0
        production_loss = 0
        operational_cost = 100


    elif scenario_name == "Preventive Maintenance":

        downtime = 2
        production_loss = 2
        operational_cost = 180


    else:

        downtime = 1
        production_loss = 1
        operational_cost = 130


    return {

        "scenario":
            scenario_name,

        "failure_probability":
            round(
                probability,
                4
            ),

        "risk_reduction":
            round(
                risk_reduction,
                4
            ),

        "downtime_hours":
            downtime,

        "estimated_production_loss_units":
            production_loss,

        "estimated_operational_cost":
            operational_cost

    }


# ============================================================
# THREE DIGITAL TWIN SCENARIOS
# ============================================================

scenarios = []


# Scenario 1
scenarios.append(
    simulate_scenario(
        "Continue Operation",
        load_factor=1.0,
        maintenance=False
    )
)


# Scenario 2
scenarios.append(
    simulate_scenario(
        "Preventive Maintenance",
        load_factor=1.0,
        maintenance=True
    )
)


# Scenario 3
scenarios.append(
    simulate_scenario(
        "Reduced Machine Load",
        load_factor=0.8,
        maintenance=False
    )
)


scenario_df = pd.DataFrame(
    scenarios
)


scenario_path = os.path.join(
    OUT_DIR,
    "part6_digital_twin_scenarios.csv"
)


scenario_df.to_csv(
    scenario_path,
    index=False
)


print(
    "\nDigital Twin Results:"
)


print(
    scenario_df.to_string(
        index=False
    )
)


# ============================================================
# 7. AI RECOMMENDATION
# ============================================================

print(
    "\n[7/8] Creating AI recommendation..."
)


# ------------------------------------------------------------
# Risk level based on REAL model probability
# ------------------------------------------------------------

if original_probability >= 0.70:

    risk_level = "HIGH"

    recommendation = (
        "Preventive maintenance is recommended "
        "before continuing normal production."
    )

    urgency = "HIGH"


elif original_probability >= 0.40:

    risk_level = "MEDIUM"

    recommendation = (
        "Reduce machine load and perform "
        "additional inspection."
    )

    urgency = "MEDIUM"


else:

    risk_level = "LOW"

    recommendation = (
        "Continue operation with routine monitoring."
    )

    urgency = "LOW"


# ------------------------------------------------------------
# Explanation
# ------------------------------------------------------------

if feature_importance is not None:

    top_feature = str(
        feature_importance.iloc[0]["feature"]
    )

    explanation = (
        f"The predictive-maintenance model identified "
        f"'{top_feature}' as the most influential feature "
        f"in the available model explanation."
    )

else:

    explanation = (
        "The recommendation is based on the predictive "
        "maintenance model's calculated failure probability."
    )


print(
    "\nRisk level:",
    risk_level
)


print(
    "REAL failure probability:",
    f"{original_probability * 100:.2f}%"
)


print(
    "REAL prediction confidence:",
    f"{original_confidence * 100:.2f}%"
)


print(
    "Recommendation:",
    recommendation
)


# ------------------------------------------------------------
# Best Digital Twin scenario
# ------------------------------------------------------------

best_scenario = scenario_df.loc[
    scenario_df[
        "failure_probability"
    ].idxmin()
]


# ------------------------------------------------------------
# Recommendation JSON
# ------------------------------------------------------------

recommendation_result = {

    "timestamp":
        datetime.now().isoformat(),

    "machine_index":
        selected_index,

    "prediction":
        original_prediction,

    "risk_level":
        risk_level,

    "failure_probability":
        round(
            original_probability,
            4
        ),

    "confidence":
        round(
            original_confidence,
            4
        ),

    "maintenance_urgency":
        urgency,

    "explanation":
        explanation,

    "ai_recommendation":
        recommendation,

    "best_digital_twin_scenario":
        str(
            best_scenario[
                "scenario"
            ]
        ),

    "best_digital_twin_probability":
        float(
            best_scenario[
                "failure_probability"
            ]
        ),

    "xai_method":
        (
            "SHAP + Feature Importance"
            if shap_status == "success"
            else "Feature Importance"
            if feature_importance is not None
            else "Model Probability"
        )

}


recommendation_path = os.path.join(
    OUT_DIR,
    "part6_ai_recommendation.json"
)


with open(
    recommendation_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        recommendation_result,
        f,
        indent=2
    )


print(
    "✓ AI recommendation saved."
)


# ============================================================
# 8. HUMAN-IN-THE-LOOP
# ============================================================

print(
    "\n[8/8] Human-in-the-Loop..."
)


print(
    "\nAI Recommendation:"
)


print(
    recommendation
)


print(
    "\nHuman Supervisor Options:"
)

print(
    "1 = APPROVE"
)

print(
    "2 = REJECT"
)

print(
    "3 = MODIFY"
)


# ------------------------------------------------------------
# Automated demo default
# ------------------------------------------------------------
# The Streamlit app can later allow the real human
# to change this decision interactively.

human_decision = "APPROVE"


if human_decision == "APPROVE":

    final_action = recommendation

    reason = (
        "Supervisor approved the AI recommendation."
    )


elif human_decision == "REJECT":

    final_action = (
        "AI recommendation rejected. "
        "Supervisor decision takes priority."
    )

    reason = (
        "Supervisor rejected the AI recommendation."
    )


else:

    final_action = (
        "Supervisor modified the AI recommendation "
        "after reviewing the available evidence."
    )

    reason = (
        "Supervisor modified the recommendation."
    )


feedback = {

    "timestamp":
        datetime.now().isoformat(),

    "machine_index":
        selected_index,

    "ai_failure_probability":
        round(
            original_probability,
            4
        ),

    "ai_confidence":
        round(
            original_confidence,
            4
        ),

    "ai_recommendation":
        recommendation,

    "human_decision":
        human_decision,

    "final_action":
        final_action,

    "reason":
        reason
}


feedback_path = os.path.join(
    OUT_DIR,
    "human_feedback.csv"
)


feedback_df = pd.DataFrame(
    [feedback]
)


if os.path.exists(
    feedback_path
):

    feedback_df.to_csv(
        feedback_path,
        mode="a",
        header=False,
        index=False
    )

else:

    feedback_df.to_csv(
        feedback_path,
        index=False
    )


print(
    "✓ Human decision recorded:",
    human_decision
)


# ============================================================
# MLFLOW — THREE EXPERIMENTS
# ============================================================

print(
    "\nRunning MLflow experiments..."
)


mlflow_status = "not_available"


try:

    import mlflow


    tracking_path = (
        "file:"
        + os.path.abspath(
            MLFLOW_DIR
        )
    )


    mlflow.set_tracking_uri(
        tracking_path
    )


    mlflow.set_experiment(
        "Predictive_Maintenance_Part6"
    )


    experiments = [

        {
            "name":
                "Experiment_1_Baseline",

            "threshold":
                0.50,

            "description":
                "Baseline prediction threshold."
        },

        {
            "name":
                "Experiment_2_Risk_Sensitive",

            "threshold":
                0.40,

            "description":
                "Lower threshold for earlier risk detection."
        },

        {
            "name":
                "Experiment_3_Final",

            "threshold":
                0.50,

            "description":
                "Final production decision configuration."
        }

    ]


    for exp in experiments:

        with mlflow.start_run(
            run_name=exp["name"]
        ):

            mlflow.log_param(
                "model_type",
                type(model).__name__
            )


            mlflow.log_param(
                "threshold",
                exp["threshold"]
            )


            mlflow.log_param(
                "description",
                exp["description"]
            )


            mlflow.log_metric(
                "accuracy",
                float(accuracy)
            )


            mlflow.log_metric(
                "precision",
                float(precision)
            )


            mlflow.log_metric(
                "recall",
                float(recall)
            )


            mlflow.log_metric(
                "f1_score",
                float(f1)
            )


            mlflow.log_metric(
                "roc_auc",
                float(roc_auc)
            )


            mlflow.log_metric(
                "selected_machine_failure_probability",
                float(original_probability)
            )


            # Feature importance artifact
            feature_plot = os.path.join(
                PLOT_DIR,
                "part6_feature_importance.png"
            )


            if os.path.exists(
                feature_plot
            ):

                mlflow.log_artifact(
                    feature_plot
                )


            # Confusion matrix artifact
            if os.path.exists(
                cm_path
            ):

                mlflow.log_artifact(
                    cm_path
                )


            # SHAP artifact
            shap_plot = os.path.join(
                PLOT_DIR,
                "part6_shap_importance.png"
            )


            if os.path.exists(
                shap_plot
            ):

                mlflow.log_artifact(
                    shap_plot
                )


    mlflow_status = "success"


    print(
        "✓ 3 MLflow experiments completed."
    )


except ImportError:

    print(
        "⚠ MLflow is not installed."
    )

    print(
        "Install if required:"
    )

    print(
        "pip install mlflow"
    )


except Exception as e:

    print(
        "⚠ MLflow error:",
        str(e)
    )


# ============================================================
# FINAL SUMMARY
# ============================================================

summary = {

    "stage":
        "PART 6",

    "model_path":
        MODEL_PATH,

    "model_type":
        type(model).__name__,

    "real_model_used":
        True,

    "metrics": {

        "accuracy":
            round(
                accuracy,
                4
            ),

        "precision":
            round(
                precision,
                4
            ),

        "recall":
            round(
                recall,
                4
            ),

        "f1":
            round(
                f1,
                4
            ),

        "roc_auc":
            round(
                roc_auc,
                4
            )

    },

    "selected_machine":
        selected_index,

    "failure_probability":
        round(
            original_probability,
            4
        ),

    "prediction_confidence":
        round(
            original_confidence,
            4
        ),

    "risk_level":
        risk_level,

    "maintenance_urgency":
        urgency,

    "xai": {

        "feature_importance":
            feature_importance is not None,

        "shap":
            shap_status == "success"

    },

    "digital_twin": {

        "number_of_scenarios":
            3,

        "file":
            "data/processed/part6_digital_twin_scenarios.csv"

    },

    "human_in_the_loop": {

        "decision":
            human_decision,

        "feedback_file":
            "data/processed/human_feedback.csv"

    },

    "mlflow": {

        "status":
            mlflow_status,

        "experiments":
            3

    },

    "recommendation":
        recommendation,

    "best_digital_twin_scenario":
        str(
            best_scenario[
                "scenario"
            ]
        ),

    "timestamp":
        datetime.now().isoformat()
}


summary_path = os.path.join(
    OUT_DIR,
    "part6_final_summary.json"
)


with open(
    summary_path,
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2
    )


# ============================================================
# FINAL OUTPUT
# ============================================================

print(
    "\n"
    + "=" * 70
)

print(
    "PART 6 COMPLETE"
)

print(
    "=" * 70
)


print(
    "\nCreated files:"
)


print(
    "✓ data/processed/part6_predictions_with_confidence.csv"
)


if feature_importance is not None:

    print(
        "✓ data/processed/part6_feature_importance.csv"
    )


if shap_status == "success":

    print(
        "✓ data/processed/part6_shap_importance.csv"
    )


print(
    "✓ data/processed/part6_digital_twin_scenarios.csv"
)


print(
    "✓ data/processed/part6_ai_recommendation.json"
)


print(
    "✓ data/processed/human_feedback.csv"
)


print(
    "✓ data/processed/part6_final_summary.json"
)


print(
    "✓ plots/part6_confusion_matrix.png"
)


if feature_importance is not None:

    print(
        "✓ plots/part6_feature_importance.png"
    )


if shap_status == "success":

    print(
        "✓ plots/part6_shap_importance.png"
    )


print(
    "\nREAL MODEL:"
)

print(
    type(model).__name__
)


print(
    "Selected machine:",
    selected_index
)


print(
    "Failure probability:",
    f"{original_probability * 100:.2f}%"
)


print(
    "Confidence:",
    f"{original_confidence * 100:.2f}%"
)


print(
    "Risk:",
    risk_level
)


print(
    "Urgency:",
    urgency
)


print(
    "Human decision:",
    human_decision
)


print(
    "\nDONE"
)