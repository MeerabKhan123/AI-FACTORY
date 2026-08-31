# PART 5 — RAG + GenAI + Multi-Agent Results

## Vision Agent

```json
{
  "agent": "Vision Agent",
  "status": "success",
  "model": "DeepLearning_CNN_numpy",
  "samples_analyzed": 715,
  "defective_predictions": 421,
  "defect_rate": 0.5888,
  "average_defect_probability": 0.5808,
  "evidence": "Existing trained CNN prediction artifact"
}
```

## Predictive Maintenance Agent

```json
{
  "agent": "Predictive Maintenance Agent",
  "status": "success",
  "rows_analyzed": 1500,
  "source": "data\\processed\\final_ml_predictions.csv",
  "mean_tool_wear": 109.31
}
```

## Knowledge Agent / RAG

### Source: knowledge_base\Machine_Maintenance_SOP.md

**Section:** Chunk 1

**Retrieval Score:** 0.8

> # Machine Maintenance SOP ## Preventive Maintenance Machines should be inspected regularly according to their operating conditions. Inspect temperature, vibration, torque, rotational speed and tool wear. Abnormal sensor behaviour should trigger additional inspection. ## High Risk Machine When a machine shows a high probability of failure, the operator should notify the maintenance supervisor and inspect the machine before continuing normal production. ## Tool Wear High tool wear can increase the probability of equipment problems. Tools approaching their operational limit should be inspected or replaced. ## Inspection Procedure 1. Review machine sensor readings. 2. Check recent machine behaviour. 3. Inspect mechanical components. 4. Review maintenance history. 5. Decide whether continued operation is appropriate.

### Source: docs\part5_rag_agents.md

**Section:** Chunk 1

**Retrieval Score:** 0.6

> # PART 5 — RAG + GenAI + Multi-Agent Workflow ## Overview This stage integrates computer vision, predictive maintenance, NLP, retrieval-augmented generation and cooperating AI agents. The LLM is used as a supporting intelligence layer and is NOT the primary predictive engine. --- ## 1. Vision Agent Prediction: OK Confidence: 0.9394 Model: DeepLearning_CNN_numpy Evidence: Existing CNN prediction artifact --- ## 2. Predictive Maintenance Agent Prediction: None Failure probability: 0.0092 Model: best_predictive_maintenance_model.pkl Important features: ['num__Torque [Nm]', 'num__Rotational speed [rpm]', 'num__Tool wear [min]', 'num__Air temperature [K]', 'num__Process temperature [K]', 'cat__Type_L', 'cat__Type_M'] --- ## 3. NLP Analysis Urgency: MEDIUM Text length: 66 Word count: 6 --- ## 4. Knowledge Agent / RAG Query: failure probability OK Machine vibration is increasing and tool wear requires inspection. Retrieved evidence: ### Source: stage1_part3_eda_outliers_documentation.md Chunk: stage1_part3_eda_outliers_documentation_0 Relevance: 0.375 Evidence: # Stage I - Part 3: Detailed EDA & Outlier Handling - Documentation Input: `data/processed/*_cleaned.csv` (PART 2 output, untouched by this script). Output: `data/processed/*_outliers_handled.csv`. Method: IQR-based winsorization (capping), never row deletion, so no gaps are introduced before the leakage-free split in PART 5. ## Tabular - **Finding:** Failure

### Source: knowledge_base\Preventive_Maintenance_Guide.md

**Section:** Chunk 1

**Retrieval Score:** 0.5333

> # Preventive Maintenance Guide ## Sensor Monitoring Monitor temperature, vibration, humidity, pressure and energy consumption. ## Failure Prevention Increasing vibration, unusual temperature behaviour and excessive tool wear may indicate the need for maintenance. ## Maintenance Planning Preventive maintenance should be scheduled based on machine condition, operating history and maintenance requirements. ## Record Keeping All maintenance decisions and supervisor feedback should be recorded.

## Final Decision Layer

Condition: The integrated factory AI system has analyzed the available vision, predictive maintenance and maintenance-knowledge evidence.

Risk: Potential machine or product-quality risk may exist and should be investigated before continuing normal production.

Recommendation: Inspect the machine, review recent sensor behaviour, check maintenance history and verify the product condition. Follow the relevant maintenance SOP before making an operational decision.

Reason: The recommendation combines outputs from the Vision Agent, Predictive Maintenance Agent and Knowledge Agent.

Evidence: Local RAG knowledge-base documents and trained model artifacts.

Confidence: Advisory and evidence-dependent.

Human_approval_required: YES

## Human-in-the-Loop

Final operational decision must be made by a human supervisor using APPROVE, REJECT or MODIFY.
