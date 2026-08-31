
# Factory AI — Final Results

## 1. Problem

The system predicts potential machine failure using
industrial sensor and operational data.

## 2. Data

Dataset:
AI4I 2020 Predictive Maintenance Dataset

Rows:
10000

The target variable is `Machine failure`.

## 3. Data Engineering

Duplicate records were removed.

Categorical variables were one-hot encoded.

Numeric variables were standardized.

Failure-mode columns TWF, HDF, PWF, OSF and RNF
were excluded to prevent target leakage.

## 4. Train / Validation / Test

Training rows: 7000

Validation rows: 1500

Test rows: 1500

The test set was kept separate for final evaluation.

## 5. Machine Learning

Random Forest was used as the baseline model.

Several improved Random Forest configurations were evaluated.

The selected model was:

**RF_Improved_3**

## 6. Threshold Tuning

The classification threshold was evaluated using the
validation set.

Selected threshold:

**0.4**

The threshold was selected using validation F1-score.

## 7. Final Performance

| Metric | Score |
|---|---:|
| Precision | 0.5938 |
| Recall | 0.7451 |
| F1 Score | 0.6609 |
| ROC-AUC | 0.9776 |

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
