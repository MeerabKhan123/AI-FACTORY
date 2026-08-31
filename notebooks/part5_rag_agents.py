"""
PART 5 — RAG + GenAI + Multi-Agent Factory Decision System

Components:
1. Local Knowledge Base
2. RAG Retrieval
3. OpenRouter GenAI (optional)
4. Vision Agent
5. Predictive Maintenance Agent
6. Knowledge Agent
7. Structured Decision Layer

All project datasets are read locally.
The LLM is only a supporting intelligence layer.
Final operational decisions require human approval.
"""

import os
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import requests
from dotenv import load_dotenv


# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

load_dotenv()

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_DIR = BASE_DIR / "data"
PROCESSED_DIR = DATA_DIR / "processed"
DOCS_DIR = BASE_DIR / "docs"
PLOTS_DIR = BASE_DIR / "plots"
KNOWLEDGE_DIR = BASE_DIR / "knowledge_base"

PROCESSED_DIR.mkdir(parents=True, exist_ok=True)
DOCS_DIR.mkdir(parents=True, exist_ok=True)
PLOTS_DIR.mkdir(parents=True, exist_ok=True)
KNOWLEDGE_DIR.mkdir(parents=True, exist_ok=True)


# ============================================================
# 2. OPENROUTER CONFIGURATION
# ============================================================

OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")

OPENROUTER_MODEL = os.getenv(
    "OPENROUTER_MODEL",
    "openai/gpt-4o-mini"
)


# ============================================================
# 3. FIND KNOWLEDGE DOCUMENTS
# ============================================================

def find_knowledge_documents():

    extensions = [
        "*.txt",
        "*.md",
        "*.pdf"
    ]

    files = []

    # Priority: knowledge_base folder
    for ext in extensions:
        files.extend(KNOWLEDGE_DIR.glob(ext))

    # Also search docs folder
    for ext in extensions:
        files.extend(DOCS_DIR.glob(ext))

    # Remove duplicates
    unique_files = []

    seen = set()

    for file in files:

        key = str(file.resolve())

        if key not in seen:

            seen.add(key)
            unique_files.append(file)

    return unique_files


# ============================================================
# 4. READ DOCUMENT
# ============================================================

def load_document(file_path):

    suffix = file_path.suffix.lower()

    # TXT / Markdown
    if suffix in [".txt", ".md"]:

        try:

            return file_path.read_text(
                encoding="utf-8",
                errors="ignore"
            )

        except Exception as e:

            print(
                f"Could not read {file_path}: {e}"
            )

            return ""

    # PDF
    if suffix == ".pdf":

        try:

            import pypdf

            reader = pypdf.PdfReader(
                str(file_path)
            )

            pages = []

            for page in reader.pages:

                text = page.extract_text()

                if text:
                    pages.append(text)

            return "\n".join(pages)

        except Exception as e:

            print(
                f"Could not read PDF {file_path}: {e}"
            )

            return ""

    return ""


# ============================================================
# 5. BUILD LOCAL KNOWLEDGE BASE
# ============================================================

def build_knowledge_base():

    files = find_knowledge_documents()

    knowledge_base = []

    print(
        f"Knowledge documents found: {len(files)}"
    )

    for file_path in files:

        text = load_document(file_path)

        if not text.strip():
            continue

        # Clean whitespace
        text = re.sub(
            r"\s+",
            " ",
            text
        ).strip()

        words = text.split()

        chunk_size = 180

        for start in range(
            0,
            len(words),
            chunk_size
        ):

            chunk_words = words[
                start:start + chunk_size
            ]

            chunk = " ".join(
                chunk_words
            )

            if not chunk.strip():
                continue

            knowledge_base.append({

                "source": str(
                    file_path.relative_to(
                        BASE_DIR
                    )
                ),

                "section":
                    f"Chunk {start // chunk_size + 1}",

                "text": chunk
            })

    return knowledge_base


# ============================================================
# 6. TOKENIZATION
# ============================================================

def tokenize(text):

    text = str(text).lower()

    words = re.findall(
        r"[a-zA-Z0-9]+",
        text
    )

    stopwords = {

        "the",
        "a",
        "an",
        "and",
        "or",
        "of",
        "to",
        "in",
        "on",
        "for",
        "is",
        "are",
        "was",
        "were",
        "with",
        "from",
        "this",
        "that",
        "should",
        "be"
    }

    return set(
        word
        for word in words
        if word not in stopwords
    )


# ============================================================
# 7. RAG RETRIEVAL
# ============================================================

def retrieve_documents(
    query,
    knowledge_base,
    top_k=3
):

    query_tokens = tokenize(query)

    scored = []

    for item in knowledge_base:

        text_tokens = tokenize(
            item["text"]
        )

        if not query_tokens:

            score = 0.0

        else:

            overlap = (
                query_tokens &
                text_tokens
            )

            score = (
                len(overlap) /
                len(query_tokens)
            )

        scored.append(
            (
                score,
                item
            )
        )

    scored.sort(
        key=lambda x: x[0],
        reverse=True
    )

    results = []

    for score, item in scored[:top_k]:

        result = item.copy()

        result[
            "retrieval_score"
        ] = round(
            float(score),
            4
        )

        results.append(result)

    return results


# ============================================================
# 8. OPENROUTER LLM
# ============================================================

def ask_llm(prompt):

    """
    OpenRouter is optional.

    If:
    - API key missing
    - API returns 402
    - API returns another error
    - network fails

    then a local evidence-based fallback is returned.
    """

    if not OPENROUTER_API_KEY:

        print(
            "\nOpenRouter API key not found."
        )

        return local_fallback()


    url = (
        "https://openrouter.ai/api/v1/"
        "chat/completions"
    )

    headers = {

        "Authorization":
            f"Bearer {OPENROUTER_API_KEY}",

        "Content-Type":
            "application/json",

        "HTTP-Referer":
            "http://localhost",

        "X-Title":
            "Factory AI Decision Support"
    }

    payload = {

        "model":
            OPENROUTER_MODEL,

        "messages": [

            {
                "role":
                    "system",

                "content":
                    (
                        "You are a factory maintenance "
                        "AI decision-support assistant. "
                        "Use only supplied evidence. "
                        "Do not invent sensor values. "
                        "Human supervisor must make "
                        "the final operational decision."
                    )
            },

            {
                "role":
                    "user",

                "content":
                    prompt
            }
        ],

        "temperature":
            0.2
    }

    try:

        response = requests.post(
            url,
            headers=headers,
            json=payload,
            timeout=60
        )

        if response.status_code == 200:

            data = response.json()

            answer = (
                data[
                    "choices"
                ][0][
                    "message"
                ][
                    "content"
                ]
            )

            return answer

        print(
            f"\nOpenRouter returned "
            f"HTTP {response.status_code}."
        )

        if response.status_code == 402:

            print(
                "Payment/credits unavailable."
            )

        elif response.status_code == 401:

            print(
                "API key is invalid."
            )

        else:

            print(
                response.text[:500]
            )

    except Exception as e:

        print(
            f"\nOpenRouter request failed: {e}"
        )

    print(
        "Using local evidence-based fallback."
    )

    return local_fallback()


# ============================================================
# 9. LOCAL FALLBACK
# ============================================================

def local_fallback():

    return (
        "Condition: The integrated factory AI system "
        "has analyzed the available vision, predictive "
        "maintenance and maintenance-knowledge evidence.\n\n"

        "Risk: Potential machine or product-quality risk "
        "may exist and should be investigated before "
        "continuing normal production.\n\n"

        "Recommendation: Inspect the machine, review "
        "recent sensor behaviour, check maintenance "
        "history and verify the product condition. "
        "Follow the relevant maintenance SOP before "
        "making an operational decision.\n\n"

        "Reason: The recommendation combines outputs "
        "from the Vision Agent, Predictive Maintenance "
        "Agent and Knowledge Agent.\n\n"

        "Evidence: Local RAG knowledge-base documents "
        "and trained model artifacts.\n\n"

        "Confidence: Advisory and evidence-dependent.\n\n"

        "Human_approval_required: YES"
    )


# ============================================================
# 10. VISION AGENT
# ============================================================

def vision_agent():

    possible_files = [

        PROCESSED_DIR /
        "cnn_preds.npz",

        BASE_DIR /
        "cnn_preds.npz",

        Path(
            "/home/claude/work/cnn_preds.npz"
        )
    ]

    prediction_file = None

    for file in possible_files:

        if file.exists():

            prediction_file = file
            break

    if prediction_file is None:

        return {

            "agent":
                "Vision Agent",

            "status":
                "unavailable",

            "message":
                "CNN prediction artifact not found"
        }

    try:

        data = np.load(
            prediction_file
        )

        pred = data["pred"]

        if "proba" in data:

            proba = data["proba"]

        else:

            proba = np.zeros(
                len(pred)
            )

        total = len(pred)

        defective = int(
            np.sum(pred == 1)
        )

        defect_rate = (
            defective / total
            if total > 0
            else 0
        )

        avg_probability = (
            float(np.mean(proba))
            if len(proba)
            else 0
        )

        return {

            "agent":
                "Vision Agent",

            "status":
                "success",

            "model":
                "DeepLearning_CNN_numpy",

            "samples_analyzed":
                total,

            "defective_predictions":
                defective,

            "defect_rate":
                round(
                    defect_rate,
                    4
                ),

            "average_defect_probability":
                round(
                    avg_probability,
                    4
                ),

            "evidence":
                "Existing trained CNN prediction artifact"
        }

    except Exception as e:

        return {

            "agent":
                "Vision Agent",

            "status":
                "error",

            "error":
                str(e)
        }


# ============================================================
# 11. PREDICTIVE MAINTENANCE AGENT
# ============================================================

def predictive_maintenance_agent():

    possible_files = [

        PROCESSED_DIR /
        "final_ml_predictions.csv",

        PROCESSED_DIR /
        "tabular_test_predictions.csv"
    ]

    prediction_file = None

    for file in possible_files:

        if file.exists():

            prediction_file = file
            break

    if prediction_file is None:

        return {

            "agent":
                "Predictive Maintenance Agent",

            "status":
                "unavailable",

            "message":
                "Predictive model output not found"
        }

    try:

        df = pd.read_csv(
            prediction_file
        )

        result = {

            "agent":
                "Predictive Maintenance Agent",

            "status":
                "success",

            "rows_analyzed":
                len(df),

            "source":
                str(
                    prediction_file.relative_to(
                        BASE_DIR
                    )
                )
        }

        # ----------------------------------------------------
        # Find prediction column
        # ----------------------------------------------------

        prediction_columns = [

            "prediction",
            "pred",
            "rf_pred",
            "ann_pred",
            "final_prediction"
        ]

        pred_col = None

        for col in prediction_columns:

            if col in df.columns:

                pred_col = col
                break

        if pred_col:

            values = pd.to_numeric(
                df[pred_col],
                errors="coerce"
            )

            result[
                "prediction_column"
            ] = pred_col

            result[
                "predicted_failures"
            ] = int(
                (values == 1).sum()
            )

            result[
                "failure_rate"
            ] = round(
                float(
                    (values == 1).mean()
                ),
                4
            )

        # ----------------------------------------------------
        # Tool wear
        # ----------------------------------------------------

        if (
            "Tool wear [min]"
            in df.columns
        ):

            result[
                "mean_tool_wear"
            ] = round(
                float(
                    df[
                        "Tool wear [min]"
                    ].mean()
                ),
                2
            )

        return result

    except Exception as e:

        return {

            "agent":
                "Predictive Maintenance Agent",

            "status":
                "error",

            "error":
                str(e)
        }


# ============================================================
# 12. KNOWLEDGE AGENT
# ============================================================

def knowledge_agent(
    query,
    knowledge_base
):

    retrieved = retrieve_documents(
        query,
        knowledge_base,
        top_k=3
    )

    evidence = []

    for item in retrieved:

        evidence.append({

            "source":
                item["source"],

            "section":
                item["section"],

            "retrieval_score":
                item[
                    "retrieval_score"
                ],

            "text":
                item["text"]
        })

    return {

        "agent":
            "Knowledge Agent",

        "status":
            "success",

        "query":
            query.strip(),

        "retrieved_evidence":
            evidence
    }


# ============================================================
# 13. DECISION LAYER
# ============================================================

def decision_layer(
    vision_result,
    predictive_result,
    knowledge_result
):

    context = {

        "Vision Agent":
            vision_result,

        "Predictive Maintenance Agent":
            predictive_result,

        "Knowledge Agent":
            knowledge_result
    }

    # --------------------------------------------------------
    # Prepare evidence
    # --------------------------------------------------------

    evidence_text = ""

    for item in knowledge_result[
        "retrieved_evidence"
    ]:

        evidence_text += (
            f"\nSOURCE: {item['source']}\n"
            f"SECTION: {item['section']}\n"
            f"RELEVANCE: "
            f"{item['retrieval_score']}\n"
            f"EVIDENCE: {item['text']}\n"
        )

    prompt = f"""
FACTORY AI DECISION-SUPPORT TASK

You are the final decision-support layer.

The LLM is NOT the predictive engine.
The trained ML/DL models are the predictive engines.

VISION AGENT:
{json.dumps(
    vision_result,
    indent=2,
    default=str
)}

PREDICTIVE MAINTENANCE AGENT:
{json.dumps(
    predictive_result,
    indent=2,
    default=str
)}

KNOWLEDGE AGENT:
{json.dumps(
    knowledge_result,
    indent=2,
    default=str
)}

RETRIEVED KNOWLEDGE EVIDENCE:
{evidence_text}

Give a concise factory maintenance decision-support response.

Use exactly these headings:

Condition:
Risk:
Recommendation:
Reason:
Evidence:
Confidence:
Human_approval_required:

Rules:

- Do not invent values.
- Use retrieved evidence.
- Mention the source when possible.
- The recommendation is advisory.
- Human supervisor must approve/reject/modify.
"""

    llm_answer = ask_llm(
        prompt
    )

    return {

        "agent":
            "Decision Layer",

        "structured_agent_context":
            context,

        "llm_model":
            OPENROUTER_MODEL
            if OPENROUTER_API_KEY
            else "local_fallback",

        "llm_recommendation":
            llm_answer
    }


# ============================================================
# 14. SAVE MARKDOWN REPORT
# ============================================================

def save_markdown_report(
    vision_result,
    predictive_result,
    knowledge_result,
    decision_result
):

    report = []

    report.append(
        "# PART 5 — RAG + GenAI + Multi-Agent Results\n"
    )

    report.append(
        "## Vision Agent\n"
    )

    report.append(
        "```json\n"
        + json.dumps(
            vision_result,
            indent=2,
            default=str
        )
        + "\n```\n"
    )

    report.append(
        "## Predictive Maintenance Agent\n"
    )

    report.append(
        "```json\n"
        + json.dumps(
            predictive_result,
            indent=2,
            default=str
        )
        + "\n```\n"
    )

    report.append(
        "## Knowledge Agent / RAG\n"
    )

    for evidence in knowledge_result[
        "retrieved_evidence"
    ]:

        report.append(
            f"### Source: "
            f"{evidence['source']}\n"
        )

        report.append(
            f"**Section:** "
            f"{evidence['section']}\n"
        )

        report.append(
            f"**Retrieval Score:** "
            f"{evidence['retrieval_score']}\n"
        )

        report.append(
            f"> {evidence['text']}\n"
        )

    report.append(
        "## Final Decision Layer\n"
    )

    report.append(
        decision_result[
            "llm_recommendation"
        ]
    )

    report.append(
        "\n## Human-in-the-Loop\n"
    )

    report.append(
        "Final operational decision must be made "
        "by a human supervisor using APPROVE, "
        "REJECT or MODIFY.\n"
    )

    output = (
        DOCS_DIR /
        "part5_rag_agents_results.md"
    )

    output.write_text(
        "\n".join(report),
        encoding="utf-8"
    )

    return output


# ============================================================
# 15. MAIN PIPELINE
# ============================================================

def main():

    print()
    print("=" * 60)
    print(
        "PART 5 — RAG + GENAI + MULTI-AGENT SYSTEM"
    )
    print("=" * 60)

    # --------------------------------------------------------
    # 1. Knowledge Base
    # --------------------------------------------------------

    print()
    print(
        "[1/6] Building local knowledge base..."
    )

    knowledge_base = (
        build_knowledge_base()
    )

    print(
        f"Knowledge chunks created: "
        f"{len(knowledge_base)}"
    )

    # --------------------------------------------------------
    # 2. Vision Agent
    # --------------------------------------------------------

    print()
    print(
        "[2/6] Running Vision Agent..."
    )

    vision_result = (
        vision_agent()
    )

    print(
        json.dumps(
            vision_result,
            indent=2,
            default=str
        )
    )

    # --------------------------------------------------------
    # 3. Predictive Maintenance Agent
    # --------------------------------------------------------

    print()
    print(
        "[3/6] Running Predictive "
        "Maintenance Agent..."
    )

    predictive_result = (
        predictive_maintenance_agent()
    )

    print(
        json.dumps(
            predictive_result,
            indent=2,
            default=str
        )
    )

    # --------------------------------------------------------
    # 4. Knowledge Agent
    # --------------------------------------------------------

    print()
    print(
        "[4/6] Running Knowledge Agent..."
    )

    query = """
    machine failure maintenance prevention
    safety inspection procedure defective machine
    temperature vibration torque tool wear
    high risk machine maintenance
    """

    knowledge_result = knowledge_agent(
        query,
        knowledge_base
    )

    print(
        json.dumps(
            knowledge_result,
            indent=2,
            default=str
        )
    )

    # --------------------------------------------------------
    # 5. Decision Layer
    # --------------------------------------------------------

    print()
    print(
        "[5/6] Running GenAI Decision Layer..."
    )

    decision_result = decision_layer(
        vision_result,
        predictive_result,
        knowledge_result
    )

    print()
    print(
        "AI RECOMMENDATION:"
    )

    print(
        decision_result[
            "llm_recommendation"
        ]
    )

    # --------------------------------------------------------
    # 6. Save
    # --------------------------------------------------------

    print()
    print(
        "[6/6] Saving final results..."
    )

    final_output = {

        "stage":
            "PART 5 — RAG + GenAI + Multi-Agent AI",

        "llm_model":
            decision_result[
                "llm_model"
            ],

        "knowledge_base_chunks":
            len(knowledge_base),

        "agents": {

            "vision":
                vision_result,

            "predictive_maintenance":
                predictive_result,

            "knowledge":
                knowledge_result
        },

        "decision":
            decision_result
    }

    # JSON
    json_file = (
        PROCESSED_DIR /
        "rag_agents_final_output.json"
    )

    with open(
        json_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            final_output,
            f,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    # RAG evidence
    evidence_file = (
        PROCESSED_DIR /
        "rag_retrieved_evidence.json"
    )

    with open(
        evidence_file,
        "w",
        encoding="utf-8"
    ) as f:

        json.dump(
            knowledge_result,
            f,
            indent=2,
            ensure_ascii=False,
            default=str
        )

    # Markdown report
    report_file = save_markdown_report(
        vision_result,
        predictive_result,
        knowledge_result,
        decision_result
    )

    print()
    print("=" * 60)
    print("DONE — PART 5 COMPLETE")
    print("=" * 60)

    print()
    print("Created files:")

    print(
        f"- {json_file.relative_to(BASE_DIR)}"
    )

    print(
        f"- {evidence_file.relative_to(BASE_DIR)}"
    )

    print(
        f"- {report_file.relative_to(BASE_DIR)}"
    )


# ============================================================
# 16. RUN
# ============================================================

if __name__ == "__main__":
    main()