import os
import glob
import json
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from PIL import Image

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix,
)

warnings.filterwarnings("ignore")

# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
MODELS_DIR = os.path.join(BASE_DIR, "models")

os.makedirs(PROCESSED_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("=" * 60)
print("PART A — COMPUTER VISION + NLP")
print("=" * 60)


# ============================================================
# PART 1 — COMPUTER VISION
# Existing casting image dataset
# ============================================================

IMAGE_BASE = os.path.join(
    DATA_DIR,
    "image",
    "engine image",
    "casting_data",
    "casting_data"
)

IMG_SIZE = 64


def load_images(split):

    X = []
    y = []
    paths = []

    for label, cls in enumerate(["ok_front", "def_front"]):

        folder = os.path.join(IMAGE_BASE, split, cls)

        files = sorted(
            glob.glob(os.path.join(folder, "*.jpeg"))
        )

        print(f"{split}/{cls}: {len(files)} images")

        for file in files:

            try:
                img = (
                    Image.open(file)
                    .convert("L")
                    .resize((IMG_SIZE, IMG_SIZE))
                )

                arr = np.asarray(
                    img,
                    dtype=np.float32
                ) / 255.0

                X.append(arr)
                y.append(label)
                paths.append(file)

            except Exception as e:
                print("Skipped:", file, e)

    return (
        np.array(X),
        np.array(y),
        paths
    )


print("\n[1] Loading casting images...")

X_train, y_train, train_paths = load_images("train")
X_test, y_test, test_paths = load_images("test")

print("Train shape:", X_train.shape)
print("Test shape :", X_test.shape)

cv_result = {
    "task": "Casting Defect Classification",
    "classes": {
        "0": "OK",
        "1": "Defective"
    },
    "train_samples": int(len(X_train)),
    "test_samples": int(len(X_test)),
}


# ============================================================
# Lightweight CV baseline
# Uses image pixels + Logistic Regression
# ============================================================

print("\n[2] Training lightweight CV classifier...")

Xtr_flat = X_train.reshape(len(X_train), -1)
Xte_flat = X_test.reshape(len(X_test), -1)

cv_model = LogisticRegression(
    max_iter=500,
    class_weight="balanced",
    random_state=42
)

cv_model.fit(Xtr_flat, y_train)

cv_pred = cv_model.predict(Xte_flat)
cv_proba = cv_model.predict_proba(Xte_flat)[:, 1]

cv_precision = precision_score(
    y_test,
    cv_pred,
    zero_division=0
)

cv_recall = recall_score(
    y_test,
    cv_pred,
    zero_division=0
)

cv_f1 = f1_score(
    y_test,
    cv_pred,
    zero_division=0
)

cv_result.update({
    "precision": round(float(cv_precision), 4),
    "recall": round(float(cv_recall), 4),
    "f1": round(float(cv_f1), 4)
})

print("\nCV Results")
print("Precision:", round(cv_precision, 4))
print("Recall   :", round(cv_recall, 4))
print("F1       :", round(cv_f1, 4))


# Save CV predictions

cv_predictions = pd.DataFrame({
    "image_path": test_paths,
    "true_label": y_test,
    "predicted_label": cv_pred,
    "defect_probability": cv_proba
})

cv_predictions["prediction"] = np.where(
    cv_pred == 1,
    "Defective",
    "OK"
)

cv_predictions.to_csv(
    os.path.join(
        PROCESSED_DIR,
        "cv_predictions.csv"
    ),
    index=False
)


# Save confusion matrix

cm = confusion_matrix(
    y_test,
    cv_pred
)

plt.figure(figsize=(5, 4))
plt.imshow(cm)
plt.title("Computer Vision Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")

for i in range(cm.shape[0]):
    for j in range(cm.shape[1]):
        plt.text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center"
        )

plt.xticks(
    [0, 1],
    ["OK", "Defective"]
)

plt.yticks(
    [0, 1],
    ["OK", "Defective"]
)

plt.tight_layout()

plt.savefig(
    os.path.join(
        PLOTS_DIR,
        "cv_confusion_matrix.png"
    ),
    dpi=150
)

plt.close()


# Save model

import joblib

joblib.dump(
    cv_model,
    os.path.join(
        MODELS_DIR,
        "cv_defect_model.pkl"
    )
)


# ============================================================
# PART 2 — NLP
# Automatically find maintenance text CSV
# ============================================================

print("\n[3] Searching for maintenance text dataset...")

csv_files = glob.glob(
    os.path.join(
        DATA_DIR,
        "**",
        "*.csv"
    ),
    recursive=True
)

text_file = None

for file in csv_files:

    name = os.path.basename(file).lower()

    if (
        "synthetic_maintenance_notes" in name
        or "maintenance_notes" in name
    ):
        text_file = file
        break


if text_file is None:

    print(
        "Maintenance notes dataset not found."
    )

    nlp_result = {
        "status": "skipped",
        "reason": "Maintenance text CSV not found locally."
    }

else:

    print("Found:", text_file)

    notes = pd.read_csv(text_file)

    print(
        "NLP dataset shape:",
        notes.shape
    )

    print(
        "Columns:",
        notes.columns.tolist()
    )


    # --------------------------------------------------------
    # Detect text column
    # --------------------------------------------------------

    text_col = None

    for col in [
        "Text",
        "text",
        "Note",
        "notes",
        "maintenance_note"
    ]:

        if col in notes.columns:
            text_col = col
            break


    if text_col is None:

        nlp_result = {
            "status": "skipped",
            "reason": "No maintenance text column found."
        }

    else:

        notes[text_col] = (
            notes[text_col]
            .fillna("")
            .astype(str)
            .str.strip()
        )

        notes["text_length_chars"] = (
            notes[text_col].str.len()
        )

        notes["text_word_count"] = (
            notes[text_col]
            .str.split()
            .str.len()
        )


        # ----------------------------------------------------
        # If Urgency_Label exists → supervised NLP
        # ----------------------------------------------------

        if "Urgency_Label" in notes.columns:

            notes["Urgency_Label"] = (
                notes["Urgency_Label"]
                .fillna("Medium")
                .astype(str)
                .str.strip()
            )

            valid = notes[text_col].str.len() > 0

            work = notes.loc[
                valid,
                [text_col, "Urgency_Label"]
            ].copy()

            if work["Urgency_Label"].nunique() >= 2:

                X_text = work[text_col]
                y_text = work["Urgency_Label"]

                Xtr, Xte, ytr, yte = train_test_split(
                    X_text,
                    y_text,
                    test_size=0.2,
                    random_state=42,
                    stratify=y_text
                )

                nlp_model = Pipeline([
                    (
                        "tfidf",
                        TfidfVectorizer(
                            lowercase=True,
                            stop_words="english",
                            ngram_range=(1, 2),
                            max_features=5000
                        )
                    ),
                    (
                        "clf",
                        LogisticRegression(
                            max_iter=500
                        )
                    )
                ])

                print(
                    "\n[4] Training NLP urgency classifier..."
                )

                nlp_model.fit(Xtr, ytr)

                nlp_pred = nlp_model.predict(Xte)

                nlp_f1 = f1_score(
                    yte,
                    nlp_pred,
                    average="weighted",
                    zero_division=0
                )

                nlp_precision = precision_score(
                    yte,
                    nlp_pred,
                    average="weighted",
                    zero_division=0
                )

                nlp_recall = recall_score(
                    yte,
                    nlp_pred,
                    average="weighted",
                    zero_division=0
                )

                print("\nNLP Results")
                print(
                    "Precision:",
                    round(nlp_precision, 4)
                )

                print(
                    "Recall   :",
                    round(nlp_recall, 4)
                )

                print(
                    "F1       :",
                    round(nlp_f1, 4)
                )


                # Predict complete dataset

                notes["predicted_urgency"] = (
                    nlp_model.predict(
                        notes[text_col]
                    )
                )

                if hasattr(
                    nlp_model,
                    "predict_proba"
                ):

                    probs = (
                        nlp_model
                        .predict_proba(
                            notes[text_col]
                        )
                    )

                    notes["urgency_confidence"] = (
                        probs.max(axis=1)
                    )

                else:

                    notes[
                        "urgency_confidence"
                    ] = np.nan


                nlp_result = {
                    "status": "completed",
                    "task": "Maintenance Text Urgency Classification",
                    "samples": int(len(work)),
                    "precision": round(
                        float(nlp_precision),
                        4
                    ),
                    "recall": round(
                        float(nlp_recall),
                        4
                    ),
                    "f1": round(
                        float(nlp_f1),
                        4
                    )
                }


                joblib.dump(
                    nlp_model,
                    os.path.join(
                        MODELS_DIR,
                        "nlp_urgency_model.pkl"
                    )
                )

            else:

                nlp_result = {
                    "status": "skipped",
                    "reason": "Urgency_Label has fewer than two classes."
                }

        else:

            # ------------------------------------------------
            # Rule-based fallback
            # ------------------------------------------------

            print(
                "\nUrgency_Label not found."
            )

            print(
                "Using transparent rule-based urgency analysis."
            )

            high_words = [
                "critical",
                "urgent",
                "failure",
                "failed",
                "danger",
                "shutdown",
                "broken",
                "overheat",
                "overheating"
            ]

            medium_words = [
                "warning",
                "maintenance",
                "issue",
                "abnormal",
                "vibration",
                "temperature"
            ]


            def detect_urgency(text):

                t = text.lower()

                high = sum(
                    word in t
                    for word in high_words
                )

                medium = sum(
                    word in t
                    for word in medium_words
                )

                if high >= 1:
                    return "High"

                if medium >= 1:
                    return "Medium"

                return "Low"


            notes["predicted_urgency"] = (
                notes[text_col]
                .apply(detect_urgency)
            )

            notes["urgency_confidence"] = np.nan

            nlp_result = {
                "status": "completed",
                "task": "Rule-based Maintenance Urgency Analysis",
                "method": "Keyword-based transparent rules"
            }


    # Save NLP output

    notes.to_csv(
        os.path.join(
            PROCESSED_DIR,
            "nlp_predictions.csv"
        ),
        index=False
    )


# ============================================================
# PART 3 — MULTIMODAL FACTORY WORKFLOW
# ============================================================

print("\n[5] Creating multimodal factory workflow...")


# Vision summary

vision_summary = {
    "vision_prediction": (
        "Defective"
        if float(cv_proba.mean()) >= 0.5
        else "OK"
    ),
    "vision_mean_defect_probability":
        round(float(cv_proba.mean()), 4),
    "vision_precision":
        round(float(cv_precision), 4),
    "vision_recall":
        round(float(cv_recall), 4),
    "vision_f1":
        round(float(cv_f1), 4)
}


# NLP summary

if text_file is not None and "notes" in locals():

    urgency_counts = (
        notes["predicted_urgency"]
        .value_counts()
        .to_dict()
    )

else:

    urgency_counts = {}


multimodal = pd.DataFrame([
    {
        "component": "Computer Vision",
        "task": "Casting defect classification",
        "status": vision_summary[
            "vision_prediction"
        ],
        "confidence": vision_summary[
            "vision_mean_defect_probability"
        ]
    },
    {
        "component": "NLP",
        "task": "Maintenance urgency analysis",
        "status": (
            max(
                urgency_counts,
                key=urgency_counts.get
            )
            if urgency_counts
            else "Unavailable"
        ),
        "confidence": np.nan
    }
])


multimodal.to_csv(
    os.path.join(
        PROCESSED_DIR,
        "multimodal_factory_analysis.csv"
    ),
    index=False
)


# ============================================================
# PART 4 — SAVE RESULTS
# ============================================================

summary = {
    "part": "Part A — Computer Vision + NLP",

    "local_only": True,

    "computer_vision": cv_result,

    "nlp": nlp_result,

    "workflow": {
        "vision_component": True,
        "nlp_component": True,
        "connected_to_factory_workflow": True,
        "no_fake_machine_mapping": True
    },

    "output_files": [
        "data/processed/cv_predictions.csv",
        "data/processed/nlp_predictions.csv",
        "data/processed/multimodal_factory_analysis.csv",
        "data/processed/partA_summary.json",
        "plots/cv_confusion_matrix.png",
        "models/cv_defect_model.pkl"
    ]
}


with open(
    os.path.join(
        PROCESSED_DIR,
        "partA_summary.json"
    ),
    "w",
    encoding="utf-8"
) as f:

    json.dump(
        summary,
        f,
        indent=2,
        default=str
    )


# ============================================================
# DOCUMENTATION
# ============================================================

doc = f"""# PART A — Computer Vision + NLP

## Computer Vision

Task: Casting defect classification.

Classes:
- 0 = OK
- 1 = Defective

Train samples: {len(X_train)}
Test samples: {len(X_test)}

Precision: {cv_precision:.4f}
Recall: {cv_recall:.4f}
F1: {cv_f1:.4f}

## NLP

Task: Maintenance text urgency analysis.

Method:
{nlp_result}

## Integration

Computer Vision and NLP are connected at the factory workflow
level. No artificial machine/image mapping was created.

## Data Privacy

All processing uses local project files.
No dataset is uploaded or sent to a cloud service.

## Limitations

The CV baseline uses a lightweight pixel-based classifier.
The NLP component depends on the available maintenance text
labels; if labels are unavailable, transparent rule-based
urgency analysis is used.
"""


with open(
    os.path.join(
        BASE_DIR,
        "docs",
        "partA_results.md"
    ),
    "w",
    encoding="utf-8"
) as f:

    os.makedirs(
        os.path.join(BASE_DIR, "docs"),
        exist_ok=True
    )

    f.write(doc)


print("\n" + "=" * 60)
print("PART A COMPLETE")
print("=" * 60)

print("\nCreated/updated files:")

for file in [
    "data/processed/cv_predictions.csv",
    "data/processed/nlp_predictions.csv",
    "data/processed/multimodal_factory_analysis.csv",
    "data/processed/partA_summary.json",
    "plots/cv_confusion_matrix.png",
    "models/cv_defect_model.pkl",
    "docs/partA_results.md"
]:

    print("✓", file)

print("\nDONE")