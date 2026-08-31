# PART 5 — RAG + GenAI + Multi-Agent Workflow

## Overview

This stage integrates computer vision, predictive maintenance,
NLP, retrieval-augmented generation and cooperating AI agents.

The LLM is used as a supporting intelligence layer and is NOT the
primary predictive engine.

---

## 1. Vision Agent

Prediction:
OK

Confidence:
0.9394

Model:
DeepLearning_CNN_numpy

Evidence:
Existing CNN prediction artifact

---

## 2. Predictive Maintenance Agent

Prediction:
None

Failure probability:
0.0092

Model:
best_predictive_maintenance_model.pkl

Important features:
['num__Torque [Nm]', 'num__Rotational speed [rpm]', 'num__Tool wear [min]', 'num__Air temperature [K]', 'num__Process temperature [K]', 'cat__Type_L', 'cat__Type_M']

---

## 3. NLP Analysis

Urgency:
MEDIUM

Text length:
66

Word count:
6

---

## 4. Knowledge Agent / RAG

Query:

failure probability OK Machine vibration is increasing and tool wear requires inspection.

Retrieved evidence:


### Source: stage1_part3_eda_outliers_documentation.md

Chunk:
stage1_part3_eda_outliers_documentation_0

Relevance:
0.375

Evidence:
# Stage I - Part 3: Detailed EDA & Outlier Handling - Documentation Input: `data/processed/*_cleaned.csv` (PART 2 output, untouched by this script). Output: `data/processed/*_outliers_handled.csv`. Method: IQR-based winsorization (capping), never row deletion, so no gaps are introduced before the leakage-free split in PART 5. ## Tabular - **Finding:** Failure rate varies by Type: {'H': 0.0209, 'L': 0.0392, 'M': 0.0277}. **Method:** Reported for awareness -- Type is a candidate feature for later modeling. - **Finding:** Tool wear and torque show the strongest correlation with Machine failure among sensors (Torque [Nm] = 0.191). **Method:** Reported for feature-importance context; no action taken in this part. - **Finding:** 418 statistically extreme values in 'Rotational speed [rpm]' (outside 1.5xIQR fence). **Method:** Capped/winsorized to the fence bounds [1139.50, 1895.50] -- values ar


### Source: final_results.md

Chunk:
final_results_2

Relevance:
0.25

Evidence:
on The failure-mode columns were excluded from the model. Preprocessing was performed through a pipeline so that scaling and encoding are fitted using training data. The validation set was used for threshold/model selection. The test set was reserved for final evaluation. ## 11. Limitations The public benchmark dataset may not represent every real manufacturing environment. The failure class is highly imbalanced. The system is decision support and should not replace human maintenance expertise. ## 12. Conclusion The final predictive-maintenance model provides machine failure probability, classification and explainability evidence that can be integrated into the broader Factory AI decision-support workflow.


### Source: part5_rag_agents.md

Chunk:
part5_rag_agents_0

Relevance:
0.25

Evidence:
# Part 5 — RAG + Multi-Agent Factory Intelligence ## Agents ### 1. Vision Agent Analyses casting images and provides defect classification and confidence. ### 2. Predictive Maintenance Agent Uses the trained predictive-maintenance model to estimate machine failure probability and classify machine risk. ### 3. Knowledge Agent Retrieves relevant evidence from the local maintenance/SOP/safety knowledge base. ## RAG The system uses local Markdown documents and TF-IDF similarity retrieval. Retrieved results include the document, section and relevance score. ## Decision Layer The structured outputs of the three agents plus maintenance-text urgency are combined into a final factory recommendation. ## Human-in-the-Loop The AI system does not make an autonomous operational decision. A qualified human supervisor must approve the final action. ## Limitations The current local RAG implementation use



---

## 5. Decision Layer

Risk level:
LOW

Risk score:
1

Recommendation:
Continue monitoring under normal factory procedures.

Human decision required:
YES

Allowed human decisions:

- APPROVE
- REJECT
- MODIFY

---

## 6. GenAI Explanation

OpenRouter explanation was not available. The structured agent outputs remain available.

---

## Architecture

USER INPUT
    |
    v
DATA INGESTION
    |
    +-------------------+
    |                   |
    v                   v
VISION AGENT      PREDICTIVE AGENT
    |                   |
    +---------+---------+
              |
              v
       KNOWLEDGE AGENT
              |
              v
             RAG
              |
              v
       DECISION LAYER
              |
              v
        OPENROUTER LLM
              |
              v
    HUMAN SUPERVISOR
              |
       APPROVE / REJECT / MODIFY

---

## Important Safety Principle

The system is decision support.

The AI must not independently perform safety-critical operational
actions. A qualified human supervisor must review the recommendation.

---

## Limitations

- The predictive model is dependent on the quality of its training data.
- Vision predictions depend on image quality and model performance.
- RAG quality depends on the available local documentation.
- Synthetic demo documentation is not an official industrial SOP.
- OpenRouter availability depends on API/model availability.
- Human supervision remains necessary for operational decisions.