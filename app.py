# ============================================================
# FACTORY AI 2.0 — AI FACTORY INTELLIGENCE COMMAND CENTER
# ============================================================
#
# Run:
#     streamlit run app.py
#
# Integrated:
#   Computer Vision
#   Predictive Maintenance
#   NLP
#   RAG / Knowledge Agent
#   Multi-Agent Decision
#   XAI
#   Digital Twin
#   Human-in-the-Loop
#   MLflow evidence
#   Automated DOCX report
#
# ============================================================

import os
import io
import json
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

warnings.filterwarnings("ignore")


# ============================================================
# CONFIG
# ============================================================

st.set_page_config(
    page_title="FactoryAI Intelligence Center",
    page_icon="🏭",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ============================================================
# PATHS
# ============================================================

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODELS_DIR = os.path.join(BASE_DIR, "models")
DATA_DIR = os.path.join(BASE_DIR, "data")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")
PLOTS_DIR = os.path.join(BASE_DIR, "plots")
DOCS_DIR = os.path.join(BASE_DIR, "docs")
KNOWLEDGE_DIR = os.path.join(BASE_DIR, "knowledge_base")
MLFLOW_DIR = os.path.join(BASE_DIR, "mlruns")

CV_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "cv_defect_model.pkl"
)

ML_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "best_predictive_maintenance_model.pkl"
)

NLP_MODEL_PATH = os.path.join(
    MODELS_DIR,
    "nlp_urgency_model.pkl"
)

PREDICTIONS_PATH = os.path.join(
    PROCESSED_DIR,
    "final_ml_predictions.csv"
)

FEATURE_IMPORTANCE_PATH = os.path.join(
    PROCESSED_DIR,
    "part6_feature_importance.csv"
)

SHAP_PATH = os.path.join(
    PROCESSED_DIR,
    "part6_shap_importance.csv"
)

SCENARIO_PATH = os.path.join(
    PROCESSED_DIR,
    "part6_digital_twin_scenarios.csv"
)

RECOMMENDATION_PATH = os.path.join(
    PROCESSED_DIR,
    "part6_ai_recommendation.json"
)

SUMMARY_PATH = os.path.join(
    PROCESSED_DIR,
    "part6_final_summary.json"
)

FEEDBACK_PATH = os.path.join(
    PROCESSED_DIR,
    "human_feedback.csv"
)


for directory in [
    PROCESSED_DIR,
    PLOTS_DIR,
    DOCS_DIR,
]:
    os.makedirs(directory, exist_ok=True)


# ============================================================
# SESSION STATE
# ============================================================

DEFAULT_STATE = {
    "inspection_done": False,
    "vision_result": None,
    "maintenance_result": None,
    "nlp_result": None,
    "rag_result": None,
    "agent_result": None,
    "final_recommendation": None,
    "selected_image": None,
    "incident_text": "",
    "human_decision": None,
    "human_reason": "",
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:
        st.session_state[key] = value


# ============================================================
# STYLE
# ============================================================

st.markdown(
    """
<style>

#MainMenu {
    visibility: hidden;
}

footer {
    visibility: hidden;
}

header {
    visibility: hidden;
}

/* Main background */

.stApp {
    background:
        radial-gradient(
            circle at 10% 5%,
            rgba(99,102,241,0.10),
            transparent 28%
        ),
        radial-gradient(
            circle at 90% 10%,
            rgba(14,165,233,0.08),
            transparent 25%
        ),
        #f7f8fc;
}

/* Sidebar */

section[data-testid="stSidebar"] {
    background: #111827;
    border-right: 1px solid #1f2937;
}

section[data-testid="stSidebar"] * {
    color: #e5e7eb;
}

/* Hero */

.hero {
    background:
        linear-gradient(
            135deg,
            #111827 0%,
            #1e1b4b 55%,
            #312e81 100%
        );
    padding: 38px;
    border-radius: 28px;
    margin-bottom: 28px;
    color: white;
    box-shadow: 0 18px 45px rgba(30,41,59,0.18);
}

.hero-title {
    font-size: 44px;
    font-weight: 800;
    letter-spacing: -1.5px;
}

.hero-subtitle {
    font-size: 17px;
    margin-top: 8px;
    color: #cbd5e1;
}

/* Section */

.section-title {
    font-size: 28px;
    font-weight: 800;
    color: #111827;
    margin: 18px 0;
}

/* Cards */

.result-card {
    background: white;
    border: 1px solid #e5e7eb;
    border-radius: 22px;
    padding: 24px;
    min-height: 235px;
    box-shadow: 0 8px 26px rgba(15,23,42,0.07);
}

.result-label {
    color: #64748b;
    font-size: 14px;
    font-weight: 700;
    margin-bottom: 14px;
}

.result-value {
    color: #111827;
    font-size: 27px;
    font-weight: 800;
    margin-bottom: 9px;
}

.result-detail {
    color: #475569;
    font-size: 15px;
    line-height: 1.55;
}

.explanation-box {
    background: #ffffff;
    border: 1px solid #e2e8f0;
    border-radius: 20px;
    padding: 22px;
    box-shadow: 0 7px 24px rgba(15,23,42,0.05);
}

.recommendation {
    background: linear-gradient(
        135deg,
        #eef2ff,
        #f8fafc
    );
    border: 1px solid #c7d2fe;
    border-radius: 22px;
    padding: 25px;
}

.agent-card {
    background: white;
    border-radius: 18px;
    border: 1px solid #e5e7eb;
    padding: 20px;
    min-height: 175px;
    box-shadow: 0 6px 20px rgba(15,23,42,0.06);
}

</style>
""",
    unsafe_allow_html=True,
)


# ============================================================
# UTILITIES
# ============================================================

def safe_pickle_load(path):

    if not os.path.exists(path):
        return None, f"File not found: {path}"

    try:

        with open(path, "rb") as f:
            obj = pickle.load(f)

        return obj, None

    except Exception as e:

        return None, str(e)


def load_json_file(path):

    if not os.path.exists(path):
        return None

    try:

        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)

    except Exception:
        return None


def clean_text(value):

    if value is None:
        return "Prediction Unavailable"

    text = str(value).strip()

    if not text:
        return "Prediction Unavailable"

    return text


def percent(value):

    if value is None:
        return "Unavailable"

    try:

        value = float(value)

        if value <= 1:
            return f"{value * 100:.1f}%"

        return f"{value:.1f}%"

    except:
        return "Unavailable"


def read_csv_if_exists(path):

    if not os.path.exists(path):
        return None

    try:
        return pd.read_csv(path)
    except:
        return None


# ============================================================
# MODEL LOADERS
# ============================================================

@st.cache_resource
def load_cv_model():

    return safe_pickle_load(
        CV_MODEL_PATH
    )


@st.cache_resource
def load_ml_model():

    return safe_pickle_load(
        ML_MODEL_PATH
    )


@st.cache_resource
def load_nlp_model():

    return safe_pickle_load(
        NLP_MODEL_PATH
    )


# ============================================================
# COMPUTER VISION
# ============================================================

def preprocess_image_for_model(
    image,
    size=(128, 128)
):

    image = image.convert("RGB")

    image = image.resize(size)

    array = np.asarray(
        image
    ).astype(
        "float32"
    ) / 255.0

    return array


def predict_image(model, image):

    """
    Attempts common formats for existing image models.
    """

    errors = []

    sizes = [
        (128, 128),
        (150, 150),
        (224, 224),
        (64, 64),
    ]

    for size in sizes:

        try:

            arr = preprocess_image_for_model(
                image,
                size
            )

            # ----------------------------------------------
            # Keras / CNN
            # ----------------------------------------------

            if hasattr(
                model,
                "predict"
            ):

                x = np.expand_dims(
                    arr,
                    axis=0
                )

                prediction = model.predict(
                    x,
                    verbose=0
                )

                prediction = np.asarray(
                    prediction
                )

                prediction = prediction.reshape(
                    -1
                )

                if len(prediction) == 1:

                    probability = float(
                        prediction[0]
                    )

                else:

                    probability = float(
                        np.max(
                            prediction
                        )
                    )

                probability = max(
                    0,
                    min(
                        1,
                        probability
                    )
                )

                defective = (
                    probability >= 0.5
                )

                return {
                    "success": True,
                    "prediction": (
                        "DEFECT DETECTED"
                        if defective
                        else "NO DEFECT DETECTED"
                    ),
                    "label": (
                        "Defective"
                        if defective
                        else "Normal"
                    ),
                    "probability": probability,
                    "confidence": max(
                        probability,
                        1 - probability
                    ),
                    "model_type": "CNN",
                }

            # ----------------------------------------------
            # sklearn image model
            # ----------------------------------------------

            if hasattr(
                model,
                "predict_proba"
            ):

                flat = arr.reshape(
                    1,
                    -1
                )

                probabilities = (
                    model.predict_proba(
                        flat
                    )
                )

                if probabilities.shape[1] >= 2:

                    probability = float(
                        probabilities[0][1]
                    )

                else:

                    probability = float(
                        probabilities[0][0]
                    )

                defective = (
                    probability >= 0.5
                )

                return {
                    "success": True,
                    "prediction": (
                        "DEFECT DETECTED"
                        if defective
                        else "NO DEFECT DETECTED"
                    ),
                    "label": (
                        "Defective"
                        if defective
                        else "Normal"
                    ),
                    "probability": probability,
                    "confidence": max(
                        probability,
                        1 - probability
                    ),
                    "model_type": "Scikit-learn",
                }

        except Exception as e:

            errors.append(
                str(e)
            )

    return {
        "success": False,
        "error": (
            "Existing CV model could not "
            "process the selected image."
        ),
        "details": errors[-1]
        if errors
        else "Unknown model input error."
    }


# ============================================================
# PREDICTIVE MAINTENANCE
# ============================================================

def run_maintenance_prediction(
    machine_type,
    air_temperature,
    process_temperature,
    rotational_speed,
    torque,
    tool_wear
):

    model, error = load_ml_model()

    if model is None:

        return {
            "success": False,
            "error": error
        }

    input_df = pd.DataFrame(
        [
            {
                "Type": machine_type,
                "Air temperature [K]":
                    air_temperature,
                "Process temperature [K]":
                    process_temperature,
                "Rotational speed [rpm]":
                    rotational_speed,
                "Torque [Nm]":
                    torque,
                "Tool wear [min]":
                    tool_wear,
            }
        ]
    )

    try:

        if hasattr(
            model,
            "predict_proba"
        ):

            probability = float(
                model.predict_proba(
                    input_df
                )[0][1]
            )

        else:

            prediction = int(
                model.predict(
                    input_df
                )[0]
            )

            probability = float(
                prediction
            )

        if probability >= 0.70:

            risk = "HIGH RISK"

        elif probability >= 0.40:

            risk = "MEDIUM RISK"

        else:

            risk = "LOW RISK"

        return {
            "success": True,
            "probability": probability,
            "prediction": risk,
            "confidence": max(
                probability,
                1 - probability
            ),
            "features": {
                "Machine Type":
                    machine_type,
                "Air Temperature":
                    air_temperature,
                "Process Temperature":
                    process_temperature,
                "Rotational Speed":
                    rotational_speed,
                "Torque":
                    torque,
                "Tool Wear":
                    tool_wear,
            },
        }

    except Exception as e:

        return {
            "success": False,
            "error": str(e)
        }


# ============================================================
# NLP URGENCY
# ============================================================

def rule_based_urgency(text):

    text_lower = text.lower()

    high_words = [
        "critical",
        "danger",
        "fire",
        "failure",
        "failed",
        "broken",
        "unsafe",
        "emergency",
        "severe",
        "immediately",
    ]

    medium_words = [
        "increasing",
        "abnormal",
        "inspection",
        "wear",
        "vibration",
        "warning",
        "maintenance",
    ]

    if any(
        word in text_lower
        for word in high_words
    ):

        return "HIGH"

    if any(
        word in text_lower
        for word in medium_words
    ):

        return "MEDIUM"

    return "LOW"


def run_nlp(text):

    if not text.strip():

        return {
            "urgency": "Prediction Unavailable",
            "confidence": None,
            "method": "No incident text provided",
        }

    model, error = load_nlp_model()

    # --------------------------------------------------------
    # Try existing model
    # --------------------------------------------------------

    if model is not None:

        try:

            prediction = model.predict(
                [text]
            )[0]

            confidence = None

            if hasattr(
                model,
                "predict_proba"
            ):

                probabilities = (
                    model.predict_proba(
                        [text]
                    )[0]
                )

                confidence = float(
                    np.max(
                        probabilities
                    )
                )

            return {
                "urgency": str(
                    prediction
                ).upper(),
                "confidence": confidence,
                "method": "Trained NLP model",
            }

        except Exception:
            pass

    # --------------------------------------------------------
    # Fallback
    # --------------------------------------------------------

    urgency = rule_based_urgency(
        text
    )

    return {
        "urgency": urgency,
        "confidence": None,
        "method": "Rule-based fallback",
    }


# ============================================================
# LOCAL RAG
# ============================================================

def load_knowledge_documents():

    documents = []

    if not os.path.exists(
        KNOWLEDGE_DIR
    ):
        return documents

    for root, _, files in os.walk(
        KNOWLEDGE_DIR
    ):

        for filename in files:

            if not filename.lower().endswith(
                (
                    ".txt",
                    ".md",
                    ".markdown",
                )
            ):
                continue

            path = os.path.join(
                root,
                filename
            )

            try:

                with open(
                    path,
                    "r",
                    encoding="utf-8",
                    errors="ignore"
                ) as f:

                    content = f.read()

                chunks = [
                    chunk.strip()
                    for chunk in content.split(
                        "\n\n"
                    )
                    if chunk.strip()
                ]

                for index, chunk in enumerate(
                    chunks
                ):

                    documents.append(
                        {
                            "source": path,
                            "section": f"Chunk {index + 1}",
                            "text": chunk,
                        }
                    )

            except Exception:
                continue

    return documents


def retrieve_knowledge(
    query,
    top_k=3
):

    documents = (
        load_knowledge_documents()
    )

    if not documents:

        return []

    query_words = set(
        query.lower().split()
    )

    scored = []

    for doc in documents:

        text_words = set(
            doc["text"].lower().split()
        )

        if not text_words:
            score = 0
        else:

            score = (
                len(
                    query_words
                    &
                    text_words
                )
                /
                max(
                    len(query_words),
                    1
                )
            )

        scored.append(
            (
                score,
                doc
            )
        )

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    results = []

    for score, doc in scored[:top_k]:

        result = doc.copy()

        result["retrieval_score"] = round(
            float(score),
            4
        )

        results.append(
            result
        )

    return results


# ============================================================
# LLM / OPENROUTER
# ============================================================

def call_openrouter(prompt):

    api_key = os.getenv(
        "OPENROUTER_API_KEY",
        ""
    ).strip()

    model = os.getenv(
        "OPENROUTER_MODEL",
        "openai/gpt-4o-mini"
    ).strip()

    if not api_key:

        return None, (
            "OPENROUTER_API_KEY is not configured."
        )

    try:

        import requests

        response = requests.post(
            "https://openrouter.ai/api/v1/chat/completions",
            headers={
                "Authorization":
                    f"Bearer {api_key}",
                "Content-Type":
                    "application/json",
            },
            json={
                "model": model,
                "messages": [
                    {
                        "role": "system",
                        "content":
                            (
                                "You are the supporting "
                                "intelligence layer of an "
                                "industrial factory AI system. "
                                "Do not make unsupported claims. "
                                "Use provided evidence only."
                            ),
                    },
                    {
                        "role": "user",
                        "content": prompt,
                    },
                ],
                "temperature": 0.2,
                "max_tokens": 500,
            },
            timeout=30,
        )

        if response.status_code != 200:

            return None, (
                f"OpenRouter error "
                f"{response.status_code}: "
                f"{response.text[:500]}"
            )

        data = response.json()

        answer = (
            data
            .get("choices", [{}])[0]
            .get("message", {})
            .get("content")
        )

        return answer, None

    except Exception as e:

        return None, str(e)


# ============================================================
# AGENTS
# ============================================================

def vision_agent(
    vision_result
):

    if not vision_result:

        return {
            "agent": "Vision Agent",
            "status": "unavailable",
        }

    return {
        "agent": "Vision Agent",
        "status": "success",
        "prediction":
            vision_result.get(
                "prediction"
            ),
        "confidence":
            vision_result.get(
                "confidence"
            ),
        "evidence":
            "Existing trained computer-vision model",
    }


def predictive_agent(
    maintenance_result
):

    if not maintenance_result:

        return {
            "agent":
                "Predictive Maintenance Agent",
            "status":
                "unavailable",
        }

    return {
        "agent":
            "Predictive Maintenance Agent",
        "status":
            "success",
        "prediction":
            maintenance_result.get(
                "prediction"
            ),
        "failure_probability":
            maintenance_result.get(
                "probability"
            ),
        "confidence":
            maintenance_result.get(
                "confidence"
            ),
    }


def knowledge_agent(
    rag_results
):

    return {
        "agent":
            "Knowledge Agent",
        "status":
            "success"
            if rag_results
            else "no evidence",
        "retrieved_evidence":
            rag_results,
    }


def planning_agent(
    vision_result,
    maintenance_result,
    nlp_result,
    rag_results
):

    vision_defect = False

    if vision_result:

        vision_defect = (
            vision_result.get(
                "label"
            ) == "Defective"
        )

    failure_probability = 0

    if maintenance_result:

        failure_probability = float(
            maintenance_result.get(
                "probability",
                0
            )
        )

    urgency = (
        nlp_result.get(
            "urgency",
            "LOW"
        )
        if nlp_result
        else "LOW"
    )

    if (
        failure_probability >= 0.70
        or urgency == "HIGH"
        or vision_defect
    ):

        recommendation = (
            "Inspect the equipment immediately "
            "and schedule preventive maintenance "
            "before continuing normal production."
        )

        severity = "HIGH"

    elif (
        failure_probability >= 0.40
        or urgency == "MEDIUM"
    ):

        recommendation = (
            "Reduce machine load, perform an "
            "additional inspection and monitor "
            "machine condition."
        )

        severity = "MEDIUM"

    else:

        recommendation = (
            "Continue operation with routine "
            "monitoring and scheduled maintenance."
        )

        severity = "LOW"

    return {
        "agent":
            "Planning / Decision Agent",
        "status":
            "success",
        "severity":
            severity,
        "recommendation":
            recommendation,
        "evidence_count":
            len(rag_results),
    }


# ============================================================
# DIGITAL TWIN
# ============================================================

def generate_digital_twin(
    probability,
    torque,
    speed,
    tool_wear
):

    probability = float(
        probability
    )

    scenarios = []

    # --------------------------------------------------------
    # Scenario 1
    # --------------------------------------------------------

    scenarios.append(
        {
            "scenario":
                "Continue Operation",
            "failure_probability":
                round(
                    probability,
                    4
                ),
            "downtime_hours":
                0,
            "estimated_production_loss_units":
                0,
            "estimated_operational_cost":
                100,
        }
    )

    # --------------------------------------------------------
    # Scenario 2
    # --------------------------------------------------------

    maintenance_probability = (
        probability * 0.45
    )

    scenarios.append(
        {
            "scenario":
                "Preventive Maintenance",
            "failure_probability":
                round(
                    maintenance_probability,
                    4
                ),
            "downtime_hours":
                2,
            "estimated_production_loss_units":
                2,
            "estimated_operational_cost":
                180,
        }
    )

    # --------------------------------------------------------
    # Scenario 3
    # --------------------------------------------------------

    reduced_load_probability = (
        probability * 0.70
    )

    scenarios.append(
        {
            "scenario":
                "Reduced Machine Load",
            "failure_probability":
                round(
                    reduced_load_probability,
                    4
                ),
            "downtime_hours":
                1,
            "estimated_production_loss_units":
                1,
            "estimated_operational_cost":
                130,
        }
    )

    return pd.DataFrame(
        scenarios
    )


# ============================================================
# REPORT GENERATION
# ============================================================

def generate_docx_report():

    try:

        from docx import Document

    except ImportError:

        return None, (
            "python-docx is not installed. "
            "Run: pip install python-docx"
        )

    document = Document()

    document.add_heading(
        "FactoryAI — Factory Incident & Decision Report",
        0
    )

    document.add_paragraph(
        f"Generated: "
        f"{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}"
    )

    document.add_heading(
        "1. Inspection Summary",
        level=1
    )

    vision = (
        st.session_state.vision_result
        or {}
    )

    maintenance = (
        st.session_state.maintenance_result
        or {}
    )

    nlp = (
        st.session_state.nlp_result
        or {}
    )

    document.add_paragraph(
        f"Vision Result: "
        f"{vision.get('prediction', 'Unavailable')}"
    )

    document.add_paragraph(
        f"Vision Confidence: "
        f"{percent(vision.get('confidence'))}"
    )

    document.add_paragraph(
        f"Failure Prediction: "
        f"{maintenance.get('prediction', 'Unavailable')}"
    )

    document.add_paragraph(
        f"Failure Probability: "
        f"{percent(maintenance.get('probability'))}"
    )

    document.add_paragraph(
        f"Maintenance Urgency: "
        f"{nlp.get('urgency', 'Unavailable')}"
    )

    document.add_heading(
        "2. AI Recommendation",
        level=1
    )

    document.add_paragraph(
        st.session_state.final_recommendation
        or "Unavailable"
    )

    document.add_heading(
        "3. RAG Evidence",
        level=1
    )

    rag = (
        st.session_state.rag_result
        or []
    )

    if rag:

        for item in rag:

            document.add_paragraph(
                f"Source: {item.get('source')}"
            )

            document.add_paragraph(
                f"Section: {item.get('section')}"
            )

            document.add_paragraph(
                item.get('text', '')
            )

    else:

        document.add_paragraph(
            "No RAG evidence available."
        )

    document.add_heading(
        "4. Human-in-the-Loop Decision",
        level=1
    )

    document.add_paragraph(
        f"Decision: "
        f"{st.session_state.human_decision or 'Not recorded'}"
    )

    document.add_paragraph(
        f"Reason: "
        f"{st.session_state.human_reason or 'Not provided'}"
    )

    document.add_heading(
        "5. Safety Note",
        level=1
    )

    document.add_paragraph(
        "This system provides decision support. "
        "The human supervisor remains responsible "
        "for the final operational decision."
    )

    output = io.BytesIO()

    document.save(
        output
    )

    output.seek(0)

    return (
        output.getvalue(),
        None
    )


# ============================================================
# SAVE HUMAN FEEDBACK
# ============================================================

def save_human_feedback(
    decision,
    reason
):

    row = pd.DataFrame(
        [
            {
                "timestamp":
                    datetime.now().isoformat(),
                "human_decision":
                    decision,
                "reason":
                    reason,
                "vision_prediction":
                    (
                        st.session_state
                        .vision_result
                        or {}
                    ).get(
                        "prediction"
                    ),
                "failure_probability":
                    (
                        st.session_state
                        .maintenance_result
                        or {}
                    ).get(
                        "probability"
                    ),
                "maintenance_urgency":
                    (
                        st.session_state
                        .nlp_result
                        or {}
                    ).get(
                        "urgency"
                    ),
            }
        ]
    )

    if os.path.exists(
        FEEDBACK_PATH
    ):

        row.to_csv(
            FEEDBACK_PATH,
            mode="a",
            header=False,
            index=False
        )

    else:

        row.to_csv(
            FEEDBACK_PATH,
            index=False
        )


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:

    st.markdown(
        "## 🏭 FactoryAI"
    )

    st.caption(
        "Multimodal Predictive Maintenance Platform"
    )

    st.divider()

    page = st.radio(
        "Navigation",
        [
            "🏠 Dashboard",
            "🔍 AI Inspection",
            "🤖 Multi-Agent Decision",
            "🧪 What-If Simulation",
            "🔬 Evidence & XAI",
            "👤 Human Decision",
            "📄 Final Report",
        ],
    )

    st.divider()

    # Status

    if os.path.exists(
        CV_MODEL_PATH
    ):

        st.success(
            "Vision model available"
        )

    else:

        st.warning(
            "Vision model not found"
        )

    if os.path.exists(
        ML_MODEL_PATH
    ):

        st.success(
            "Predictive model available"
        )

    else:

        st.warning(
            "Predictive model not found"
        )

    if os.path.exists(
        NLP_MODEL_PATH
    ):

        st.success(
            "NLP model available"
        )

    else:

        st.warning(
            "NLP model not found"
        )


# ============================================================
# HERO
# ============================================================

st.markdown(
    """
<div class="hero">

<div class="hero-title">
🏭 FactoryAI Intelligence Center
</div>

<div class="hero-subtitle">
Multimodal AI for predictive maintenance,
defect detection, maintenance intelligence
and human-supervised operational decisions.
</div>

</div>
""",
    unsafe_allow_html=True
)


# ============================================================
# DASHBOARD
# ============================================================

if page == "🏠 Dashboard":

    st.markdown(
        '<div class="section-title">Command Center</div>',
        unsafe_allow_html=True
    )

    c1, c2, c3, c4 = st.columns(4)

    c1.metric(
        "Vision AI",
        "READY"
        if os.path.exists(
            CV_MODEL_PATH
        )
        else "OFFLINE"
    )

    c2.metric(
        "Predictive AI",
        "READY"
        if os.path.exists(
            ML_MODEL_PATH
        )
        else "OFFLINE"
    )

    c3.metric(
        "Knowledge Base",
        str(
            len(
                load_knowledge_documents()
            )
        )
    )

    c4.metric(
        "Human Control",
        "ACTIVE"
    )

    st.markdown(
        '<div class="section-title">Factory Intelligence Pipeline</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="explanation-box">

### Integrated AI Workflow

**01 — Product Image**  
Computer Vision → defect classification

↓

**02 — Machine Sensors**  
Predictive Maintenance → failure probability

↓

**03 — Maintenance / Incident Text**  
NLP → urgency analysis

↓

**04 — Manuals / SOPs / Safety**  
RAG → supporting evidence

↓

**05 — Multi-Agent Layer**  
Vision Agent + Predictive Agent + Knowledge Agent

↓

**06 — Explainable AI**  
Confidence + feature importance + evidence

↓

**07 — Digital Twin**  
Continue / Maintenance / Reduced Load

↓

**08 — Human Supervisor**  
APPROVE / REJECT / MODIFY

↓

**09 — Final Report**  
Decision + evidence + feedback

</div>
""",
        unsafe_allow_html=True
    )

    st.info(
        "Start from AI Inspection to run the complete multimodal pipeline."
    )


# ============================================================
# AI INSPECTION
# ============================================================

elif page == "🔍 AI Inspection":

    st.markdown(
        '<div class="section-title">AI Factory Inspection</div>',
        unsafe_allow_html=True
    )

    st.markdown(
        """
<div class="explanation-box">

Upload a casting/product image, enter current machine
conditions and describe the maintenance incident.

The system combines these modalities into one
factory decision-support workflow.

</div>
""",
        unsafe_allow_html=True
    )

    st.markdown(
        "### 1. Product / Casting Image"
    )

    uploaded_image = st.file_uploader(
        "Select inspection image",
        type=[
            "jpg",
            "jpeg",
            "png",
            "webp",
        ],
        key="inspection_image",
    )

    image = None

    if uploaded_image:

        image = Image.open(
            uploaded_image
        ).convert("RGB")

        st.session_state.selected_image = image

        st.image(
            image,
            caption="Inspection Image",
            width=500
        )

    st.markdown(
        "### 2. Machine Conditions"
    )

    col1, col2, col3 = st.columns(3)

    with col1:

        machine_type = st.selectbox(
            "Machine Type",
            [
                "L",
                "M",
                "H",
            ]
        )

        air_temperature = st.number_input(
            "Air Temperature [K]",
            value=300.0
        )

    with col2:

        process_temperature = st.number_input(
            "Process Temperature [K]",
            value=310.0
        )

        rotational_speed = st.number_input(
            "Rotational Speed [rpm]",
            value=1500.0
        )

    with col3:

        torque = st.number_input(
            "Torque [Nm]",
            value=40.0
        )

        tool_wear = st.number_input(
            "Tool Wear [min]",
            value=100.0
        )

    st.markdown(
        "### 3. Maintenance / Incident Text"
    )

    incident_text = st.text_area(
        "Describe the maintenance issue",
        value=st.session_state.incident_text,
        height=130,
        placeholder=(
            "Example: Machine vibration is increasing "
            "and tool wear is high. The machine requires "
            "inspection and preventive maintenance."
        ),
    )

    st.session_state.incident_text = incident_text

    st.markdown("")

    if st.button(
        "🚀 Run Complete AI Inspection",
        type="primary",
        use_container_width=True,
    ):

        if image is None:

            st.error(
                "Please select a factory/casting image first."
            )

            st.stop()

        with st.spinner(
            "Running multimodal AI inspection..."
        ):

            # ------------------------------------------------
            # Vision
            # ------------------------------------------------

            cv_model, cv_error = (
                load_cv_model()
            )

            if cv_model is not None:

                vision_result = predict_image(
                    cv_model,
                    image
                )

            else:

                vision_result = {
                    "success": False,
                    "error": cv_error
                }

            # ------------------------------------------------
            # Predictive maintenance
            # ------------------------------------------------

            maintenance_result = (
                run_maintenance_prediction(
                    machine_type,
                    air_temperature,
                    process_temperature,
                    rotational_speed,
                    torque,
                    tool_wear,
                )
            )

            # ------------------------------------------------
            # NLP
            # ------------------------------------------------

            nlp_result = run_nlp(
                incident_text
            )

            # ------------------------------------------------
            # RAG
            # ------------------------------------------------

            query = (
                incident_text
                + " machine failure prevention "
                + "maintenance safety inspection"
            )

            rag_result = retrieve_knowledge(
                query,
                top_k=3
            )

            # ------------------------------------------------
            # Agents
            # ------------------------------------------------

            v_agent = vision_agent(
                vision_result
            )

            p_agent = predictive_agent(
                maintenance_result
            )

            k_agent = knowledge_agent(
                rag_result
            )

            decision_agent = planning_agent(
                vision_result,
                maintenance_result,
                nlp_result,
                rag_result
            )

            # ------------------------------------------------
            # Save session
            # ------------------------------------------------

            st.session_state.vision_result = (
                vision_result
            )

            st.session_state.maintenance_result = (
                maintenance_result
            )

            st.session_state.nlp_result = (
                nlp_result
            )

            st.session_state.rag_result = (
                rag_result
            )

            st.session_state.agent_result = {
                "vision_agent": v_agent,
                "predictive_agent": p_agent,
                "knowledge_agent": k_agent,
                "planning_agent": decision_agent,
            }

            st.session_state.final_recommendation = (
                decision_agent.get(
                    "recommendation"
                )
            )

            st.session_state.inspection_done = True

        st.success(
            "✓ AI inspection completed successfully. "
            "Results are ready for review."
        )

    # ========================================================
    # RESULTS
    # ========================================================

    if st.session_state.inspection_done:

        vision = (
            st.session_state.vision_result
            or {}
        )

        maintenance = (
            st.session_state.maintenance_result
            or {}
        )

        nlp = (
            st.session_state.nlp_result
            or {}
        )

        st.markdown(
            '<div class="section-title">AI Results</div>',
            unsafe_allow_html=True
        )

        # ----------------------------------------------------
        # THREE CARDS
        # ----------------------------------------------------

        card1, card2, card3 = st.columns(3)

        # ====================================================
        # VISION
        # ====================================================

        with card1:

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-label">'
                '👁️ Vision Result'
                '</div>',
                unsafe_allow_html=True
            )

            if vision.get("success"):

                label = clean_text(
                    vision.get(
                        "prediction"
                    )
                )

                confidence = percent(
                    vision.get(
                        "confidence"
                    )
                )

                st.markdown(
                    f'<div class="result-value">'
                    f'{label}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-detail">'
                    f'Confidence: <b>{confidence}</b>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "Possible abnormal condition "
                    "detected during visual inspection."
                )

            else:

                st.markdown(
                    '<div class="result-value">'
                    'Prediction Unavailable'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    clean_text(
                        vision.get(
                            "error"
                        )
                    )
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

        # ====================================================
        # FAILURE
        # ====================================================

        with card2:

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-label">'
                '⚙️ Failure Prediction'
                '</div>',
                unsafe_allow_html=True
            )

            if maintenance.get(
                "success"
            ):

                probability = float(
                    maintenance.get(
                        "probability",
                        0
                    )
                )

                prediction = clean_text(
                    maintenance.get(
                        "prediction"
                    )
                )

                st.markdown(
                    f'<div class="result-value">'
                    f'{prediction}'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.markdown(
                    f'<div class="result-detail">'
                    f'Probability: '
                    f'<b>{probability * 100:.1f}%</b>'
                    f'<br>'
                    f'Confidence: '
                    f'<b>{percent(maintenance.get("confidence"))}</b>'
                    f'</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    "Prediction is based on the trained "
                    "predictive-maintenance model."
                )

            else:

                st.markdown(
                    '<div class="result-value">'
                    'Prediction Unavailable'
                    '</div>',
                    unsafe_allow_html=True
                )

                st.caption(
                    clean_text(
                        maintenance.get(
                            "error"
                        )
                    )
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

        # ====================================================
        # URGENCY
        # ====================================================

        with card3:

            st.markdown(
                '<div class="result-card">',
                unsafe_allow_html=True
            )

            st.markdown(
                '<div class="result-label">'
                '🛠️ Maintenance Urgency'
                '</div>',
                unsafe_allow_html=True
            )

            urgency = clean_text(
                nlp.get(
                    "urgency"
                )
            ).upper()

            st.markdown(
                f'<div class="result-value">'
                f'{urgency}'
                f'</div>',
                unsafe_allow_html=True
            )

            urgency_action = (
                "Inspect within 24 hours"
                if urgency == "HIGH"
                else
                "Perform additional inspection"
                if urgency == "MEDIUM"
                else
                "Routine monitoring"
            )

            st.markdown(
                f'<div class="result-detail">'
                f'Recommended action: '
                f'<b>{urgency_action}</b>'
                f'</div>',
                unsafe_allow_html=True
            )

            confidence = percent(
                nlp.get(
                    "confidence"
                )
            )

            if confidence != "Unavailable":

                st.caption(
                    f"NLP confidence: {confidence}"
                )

            else:

                st.caption(
                    f"Analysis method: "
                    f"{nlp.get('method', 'N/A')}"
                )

            st.markdown(
                "</div>",
                unsafe_allow_html=True
            )

        # ----------------------------------------------------
        # RECOMMENDATION
        # ----------------------------------------------------

        st.markdown(
            '<div class="section-title">'
            'Recommended Action'
            '</div>',
            unsafe_allow_html=True
        )

        st.markdown(
            f"""
<div class="recommendation">

### AI Planning Recommendation

{st.session_state.final_recommendation}

<br>

**Human supervisor approval is required before
any operational action is taken.**

</div>
""",
            unsafe_allow_html=True
        )


# ============================================================
# MULTI AGENT
# ============================================================

elif page == "🤖 Multi-Agent Decision":

    st.markdown(
        '<div class="section-title">'
        'Multi-Agent Decision Layer'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.inspection_done:

        st.warning(
            "Run AI Inspection first."
        )

    else:

        agents = (
            st.session_state.agent_result
            or {}
        )

        a1, a2, a3 = st.columns(3)

        # Vision Agent

        with a1:

            agent = agents.get(
                "vision_agent",
                {}
            )

            st.markdown(
                f"""
<div class="agent-card">

### 👁️ Vision Agent

**Status:** {agent.get("status", "Unavailable")}

**Prediction:**  
{agent.get("prediction", "Unavailable")}

**Confidence:**  
{percent(agent.get("confidence"))}

**Evidence:**  
{agent.get("evidence", "N/A")}

</div>
""",
                unsafe_allow_html=True
            )

        # Predictive Agent

        with a2:

            agent = agents.get(
                "predictive_agent",
                {}
            )

            st.markdown(
                f"""
<div class="agent-card">

### ⚙️ Predictive Maintenance Agent

**Status:** {agent.get("status", "Unavailable")}

**Prediction:**  
{agent.get("prediction", "Unavailable")}

**Failure Probability:**  
{percent(agent.get("failure_probability"))}

**Confidence:**  
{percent(agent.get("confidence"))}

</div>
""",
                unsafe_allow_html=True
            )

        # Knowledge Agent

        with a3:

            agent = agents.get(
                "knowledge_agent",
                {}
            )

            evidence = agent.get(
                "retrieved_evidence",
                []
            )

            st.markdown(
                f"""
<div class="agent-card">

### 📚 Knowledge Agent

**Status:** {agent.get("status", "Unavailable")}

**Retrieved Sources:**  
{len(evidence)}

The agent retrieves relevant
maintenance/SOP evidence before
supporting the decision.

</div>
""",
                unsafe_allow_html=True
            )

        st.markdown(
            '<div class="section-title">'
            'Agent Coordination'
            '</div>',
            unsafe_allow_html=True
        )

        decision = agents.get(
            "planning_agent",
            {}
        )

        st.markdown(
            f"""
<div class="recommendation">

### 🧠 Planning / Decision Agent

**Severity:** {decision.get("severity", "Unavailable")}

**Evidence Count:** {decision.get("evidence_count", 0)}

**Final Recommendation:**

{decision.get("recommendation", "Unavailable")}

</div>
""",
            unsafe_allow_html=True
        )

        st.markdown(
            "### RAG Evidence"
        )

        rag = (
            st.session_state.rag_result
            or []
        )

        if rag:

            for index, item in enumerate(
                rag,
                start=1
            ):

                with st.expander(
                    f"Evidence {index} — "
                    f"{os.path.basename(item.get('source', 'Unknown'))}"
                ):

                    st.write(
                        f"**Section:** "
                        f"{item.get('section', 'N/A')}"
                    )

                    st.write(
                        f"**Retrieval score:** "
                        f"{item.get('retrieval_score', 0):.4f}"
                    )

                    st.write(
                        item.get(
                            "text",
                            ""
                        )
                    )

        else:

            st.info(
                "No local RAG evidence found."
            )


# ============================================================
# DIGITAL TWIN
# ============================================================

elif page == "🧪 What-If Simulation":

    st.markdown(
        '<div class="section-title">'
        'Digital Twin — What-If Simulation'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.inspection_done:

        st.warning(
            "Run AI Inspection first."
        )

    else:

        maintenance = (
            st.session_state
            .maintenance_result
            or {}
        )

        probability = maintenance.get(
            "probability"
        )

        if probability is None:

            st.warning(
                "Failure probability is unavailable."
            )

        else:

            st.markdown(
                """
<div class="explanation-box">

The digital twin represents the current machine state
and estimates how different operational decisions could
change failure risk, downtime and production loss.

</div>
""",
                unsafe_allow_html=True
            )

            features = maintenance.get(
                "features",
                {}
            )

            scenario_df = generate_digital_twin(
                probability,
                features.get(
                    "Torque",
                    40
                ),
                features.get(
                    "Rotational Speed",
                    1500
                ),
                features.get(
                    "Tool Wear",
                    100
                ),
            )

            scenario_df.to_csv(
                SCENARIO_PATH,
                index=False
            )

            st.dataframe(
                scenario_df,
                use_container_width=True,
                hide_index=True
            )

            st.markdown(
                "### Scenario Comparison"
            )

            for _, row in scenario_df.iterrows():

                st.markdown(
                    f"""
<div class="result-card">

### {row["scenario"]}

**Failure Probability:**  
{float(row["failure_probability"]) * 100:.1f}%

**Downtime:**  
{row["downtime_hours"]} hours

**Estimated Production Loss:**  
{row["estimated_production_loss_units"]} units

**Estimated Operational Cost:**  
{row["estimated_operational_cost"]}

</div>

<br>
""",
                    unsafe_allow_html=True
                )

            best = scenario_df.loc[
                scenario_df[
                    "failure_probability"
                ].idxmin()
            ]

            st.success(
                f"Lowest simulated failure risk: "
                f"{best['scenario']}"
            )


# ============================================================
# XAI
# ============================================================

elif page == "🔬 Evidence & XAI":

    st.markdown(
        '<div class="section-title">'
        'Explainable AI & Evidence'
        '</div>',
        unsafe_allow_html=True
    )

    # --------------------------------------------------------
    # Feature importance
    # --------------------------------------------------------

    feature_df = read_csv_if_exists(
        FEATURE_IMPORTANCE_PATH
    )

    if feature_df is not None:

        st.markdown(
            "### Feature Importance"
        )

        st.dataframe(
            feature_df.head(15),
            use_container_width=True,
            hide_index=True
        )

        plot_path = os.path.join(
            PLOTS_DIR,
            "part6_feature_importance.png"
        )

        if os.path.exists(
            plot_path
        ):

            st.image(
                plot_path,
                caption="Predictive Maintenance Feature Importance",
                use_container_width=True
            )

    else:

        st.info(
            "Feature importance artifact not found."
        )

    # --------------------------------------------------------
    # SHAP
    # --------------------------------------------------------

    shap_df = read_csv_if_exists(
        SHAP_PATH
    )

    if shap_df is not None:

        st.markdown(
            "### SHAP Explainability"
        )

        st.dataframe(
            shap_df.head(15),
            use_container_width=True,
            hide_index=True
        )

        shap_plot = os.path.join(
            PLOTS_DIR,
            "part6_shap_importance.png"
        )

        if os.path.exists(
            shap_plot
        ):

            st.image(
                shap_plot,
                caption="SHAP Feature Importance",
                use_container_width=True
            )

    else:

        st.info(
            "SHAP artifact not available. "
            "Feature importance is being used as XAI evidence."
        )

    # --------------------------------------------------------
    # Human-readable explanation
    # --------------------------------------------------------

    if st.session_state.inspection_done:

        maintenance = (
            st.session_state
            .maintenance_result
            or {}
        )

        probability = maintenance.get(
            "probability"
        )

        if probability is not None:

            if probability >= 0.70:

                explanation = (
                    "The predictive model indicates "
                    "a high failure probability. "
                    "The result should be reviewed together "
                    "with machine conditions, visual inspection "
                    "and maintenance evidence."
                )

            elif probability >= 0.40:

                explanation = (
                    "The predictive model indicates "
                    "a medium failure risk. Additional "
                    "inspection and controlled operation "
                    "are recommended."
                )

            else:

                explanation = (
                    "The predictive model indicates "
                    "a lower failure probability under "
                    "the provided machine conditions."
                )

            st.markdown(
                f"""
<div class="explanation-box">

### Human-Readable AI Explanation

{explanation}

</div>
""",
                unsafe_allow_html=True
            )


# ============================================================
# HUMAN DECISION
# ============================================================

elif page == "👤 Human Decision":

    st.markdown(
        '<div class="section-title">'
        'Human-in-the-Loop Decision'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.inspection_done:

        st.warning(
            "Run AI Inspection first."
        )

    else:

        st.markdown(
            f"""
<div class="recommendation">

### AI Recommendation

{st.session_state.final_recommendation}

</div>
""",
            unsafe_allow_html=True
        )

        st.markdown(
            "### Supervisor Decision"
        )

        decision = st.radio(
            "Select one:",
            [
                "APPROVE",
                "REJECT",
                "MODIFY",
            ],
            horizontal=True,
        )

        reason = st.text_area(
            "Supervisor reason / feedback",
            placeholder=(
                "Explain why the recommendation "
                "was approved, rejected or modified."
            ),
            value=st.session_state.human_reason,
        )

        if st.button(
            "Save Human Decision",
            type="primary",
            use_container_width=True,
        ):

            st.session_state.human_decision = (
                decision
            )

            st.session_state.human_reason = (
                reason
            )

            save_human_feedback(
                decision,
                reason
            )

            st.success(
                f"✓ Human decision **{decision}** "
                "recorded successfully."
            )

        if st.session_state.human_decision:

            st.info(
                f"Current recorded decision: "
                f"**{st.session_state.human_decision}**"
            )


# ============================================================
# FINAL REPORT
# ============================================================

elif page == "📄 Final Report":

    st.markdown(
        '<div class="section-title">'
        'Final Factory Incident & Decision Report'
        '</div>',
        unsafe_allow_html=True
    )

    if not st.session_state.inspection_done:

        st.info(
            "No live inspection is available in this session yet."
        )

        # ----------------------------------------------------
        # Still show saved project artifacts
        # ----------------------------------------------------

        saved_summary = load_json_file(
            SUMMARY_PATH
        )

        saved_recommendation = (
            load_json_file(
                RECOMMENDATION_PATH
            )
        )

        if saved_summary:

            st.markdown(
                "### Saved Part 6 Summary"
            )

            st.json(
                saved_summary
            )

        if saved_recommendation:

            st.markdown(
                "### Saved AI Recommendation"
            )

            st.json(
                saved_recommendation
            )

    else:

        vision = (
            st.session_state.vision_result
            or {}
        )

        maintenance = (
            st.session_state
            .maintenance_result
            or {}
        )

        nlp = (
            st.session_state
            .nlp_result
            or {}
        )

        st.markdown(
            "### Inspection Summary"
        )

        r1, r2, r3 = st.columns(3)

        r1.metric(
            "Vision",
            clean_text(
                vision.get(
                    "prediction"
                )
            )
        )

        r2.metric(
            "Failure Risk",
            clean_text(
                maintenance.get(
                    "prediction"
                )
            )
        )

        r3.metric(
            "Urgency",
            clean_text(
                nlp.get(
                    "urgency"
                )
            )
        )

        st.markdown(
            "### AI Recommendation"
        )

        st.info(
            st.session_state
            .final_recommendation
            or "Unavailable"
        )

        st.markdown(
            "### Human Decision"
        )

        st.write(
            st.session_state
            .human_decision
            or "Not recorded"
        )

        st.write(
            st.session_state
            .human_reason
            or "No supervisor reason provided."
        )

        st.markdown(
            "### RAG Sources"
        )

        rag = (
            st.session_state
            .rag_result
            or []
        )

        if rag:

            for item in rag:

                st.write(
                    f"**{item.get('source')}** — "
                    f"{item.get('section')}"
                )

        else:

            st.info(
                "No RAG sources available."
            )

        st.divider()

        # ----------------------------------------------------
        # DOCX
        # ----------------------------------------------------

        report_bytes, report_error = (
            generate_docx_report()
        )

        if report_bytes:

            st.download_button(
                "📄 Download Factory Decision Report",
                data=report_bytes,
                file_name=(
                    "FactoryAI_Incident_Decision_Report.docx"
                ),
                mime=(
                    "application/vnd.openxmlformats-officedocument."
                    "wordprocessingml.document"
                ),
                type="primary",
                use_container_width=True,
            )

        else:

            st.warning(
                report_error
            )


# ============================================================
# FOOTER
# ============================================================

st.divider()

st.caption(
    "FactoryAI • Multimodal Predictive Maintenance • "
    "AI Decision Support • Human Supervisor Required"
)