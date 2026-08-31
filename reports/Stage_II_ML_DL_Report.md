python notebooks/part4a_load_images.py
# Stage II — Machine Learning & Deep Learning

## 0. Environment note (important assumption)
This sandbox has **no internet access**, so `tensorflow`, `torch`/`torchvision`, and `xgboost`
could not be installed (only `scikit-learn`, `numpy`, `pandas`, `matplotlib` are available).
To still satisfy every requirement honestly:
- **ANN** → implemented with `sklearn.neural_network.MLPClassifier` (a real multi-layer
  feed-forward network trained by backprop/Adam).
- **CNN** → implemented **from scratch in NumPy** (`numpy_cnn.py`): conv layers via im2col,
  ReLU, max-pooling, dense layers, manual backprop, mini-batch Adam optimizer. This is a
  genuine convolutional network, just without a DL framework.
- Transfer learning (ImageNet-pretrained weights) was **not possible** since it requires
  downloading weights from the internet — noted as a limitation below.

Two tasks were modeled, one per data type available:

| Task | Data | Target |
|---|---|---|
| A. Tabular classification | `Predictive Maintenance Dataset.csv` (AI4I 2020, 10,000 rows) | `Machine failure` (binary) |
| B. Image classification | Casting product images (`casting_data/train`, `casting_data/test`) | Defective vs OK casting |

The time-series (`smart_manufacturing_data.csv`) and text notes (`synthetic_maintenance_notes.csv`)
datasets were provided but **not modeled in this stage** — scope was kept to one tabular + one
image pipeline per the "at least one baseline + one DL model" requirement. Happy to extend to an
LSTM/GRU model on the sensor time series next if you want it (would also be implemented in NumPy
for the same environment reason).

---

## A. Tabular — Predictive Maintenance (AI4I 2020)

### Setup
- Dropped `UDI`, `Product ID` (identifiers, no predictive value).
- **Dropped `TWF, HDF, PWF, OSF, RNF`** from the features — these are failure-*mode* flags that
  are sub-components of `Machine failure` (i.e. `Machine failure = 1` whenever any of them is 1).
  Keeping them would leak the target and produce artificially perfect scores.
- Features used: `Type` (one-hot), `Air temperature [K]`, `Process temperature [K]`,
  `Rotational speed [rpm]`, `Torque [Nm]`, `Tool wear [min]` (standardized).
- Stratified 80/20 train-test split. Target is imbalanced (**3.39% failures**), so
  `class_weight="balanced_subsample"` was used for the Random Forest.

### Models
| Model | Type | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| Random Forest (300 trees) | Baseline ML | **0.914** | **0.471** | **0.621** | **0.959** |
| MLP / ANN (64→32, ReLU, Adam) | Deep Learning | 0.735 | 0.368 | 0.490 | 0.944 |

Confusion matrices: `tabular_confusion_matrices.png`

### Comparison & error analysis
- The **Random Forest baseline outperformed the ANN** on every metric here. This is a common
  and expected pattern on small (10k-row), low-dimensional tabular data with severe class
  imbalance — tree ensembles handle these conditions better than a fully-connected network,
  which has more parameters to fit with far fewer positive examples (only 68 failures in the
  full test set).
- Both models have **recall well below precision** — they miss more failures than they falsely
  flag. Of 68 actual failures in the test set, RF missed 36 and ANN missed 43 (false negatives),
  the more costly error type in a maintenance context (a missed failure = unplanned downtime).
- Missed failures had a *higher* average tool wear (167.5 min) than the average failure case
  (153.3 min) — i.e. errors weren't concentrated among "borderline" low-wear cases, suggesting
  the models under-weight rare failure *modes* (e.g. random failures, RNF, which are inherently
  hard to predict from these five sensor features alone) rather than simply mis-ranking wear.
- **Limitation:** with such a small positive class, evaluation metrics have high variance;
  cross-validation or SMOTE-based resampling would give a more robust picture than a single split.

---

## B. Image — Casting Defect Detection

### Setup
- Images resized to 64×64 grayscale, pixel values scaled to [0,1].
- Used the dataset's existing train/test split: 6,633 train images (2,875 OK / 3,758 defective),
  715 test images (262 OK / 453 defective).
- **Baseline:** flattened pixels → PCA (100 components, 94.8% variance retained) → Logistic
  Regression (`class_weight="balanced"`).
- **CNN (from scratch, NumPy):** Conv(8, 3×3)-ReLU-MaxPool → Conv(16, 3×3)-ReLU-MaxPool →
  Dense(64)-ReLU → Dense(1)-Sigmoid, trained with mini-batch Adam, 12 epochs, batch size 32,
  on a class-balanced subsample of 1,600 training images (800/class) for feasible CPU-only
  runtime (~41s); evaluated on the **full** 715-image test set.

### Models
| Model | Type | Precision | Recall | F1 | ROC-AUC |
|---|---|---|---|---|---|
| PCA(100) + Logistic Regression | Baseline ML | 0.921 | 0.923 | 0.922 | 0.958 |
| CNN (NumPy, from scratch) | Deep Learning | **0.976** | 0.883 | **0.927** | **0.978** |

Confusion matrices: `image_confusion_matrices.png` · Training curve: `cnn_training_curve.png`

### Comparison & error analysis
- The CNN achieved a **higher F1 and ROC-AUC**, and notably fewer false alarms (10 vs 36 for the
  baseline) — its learned spatial filters distinguish surface defects more precisely than raw
  pixel/PCA features, at the cost of slightly lower recall (0.883 vs 0.923): it misses a few more
  true defects than the baseline does.
- Visual inspection of the CNN's misclassified images (`cnn_misclassified_examples.png`) shows:
  - **False negatives (missed defects):** subtle, small-area defects (hairline marks, faint
    surface irregularities near the casting edge) that closely resemble normal texture variation.
  - **False positives (false alarms):** OK castings with unusual lighting/glare or minor
    surface reflections that visually mimic defect patterns.
- **Limitation:** the CNN was trained on a 1,600-image subsample (not the full 6,633) for runtime
  feasibility without GPU acceleration; a full-dataset run, more epochs, data augmentation
  (rotation/flip — castings have no fixed orientation), and a deeper network or real
  ImageNet-pretrained transfer learning (blocked here by no internet access) would likely close
  the recall gap further.

---

## Overall Summary

| Task | Baseline F1 | DL F1 | Winner |
|---|---|---|---|
| Tabular failure prediction | 0.621 (RF) | 0.490 (ANN) | Baseline (Random Forest) |
| Image defect detection | 0.922 (LogReg) | 0.927 (CNN) | Deep Learning (CNN), marginal |

**Takeaway:** deep learning is not automatically better — on small, tabular, imbalanced data the
Random Forest baseline won clearly; on image data (where CNNs' spatial inductive bias is a real
advantage) the from-scratch CNN edged out the baseline despite reduced training data and no
GPU/transfer learning.

## Files produced
- `tabular_models.py`, `image_baseline.py`, `load_images.py`, `numpy_cnn.py` — full code
- `tabular_confusion_matrices.png`, `image_confusion_matrices.png`
- `cnn_training_curve.png`, `cnn_misclassified_examples.png`
- `tabular_results.json`, `image_baseline_results.json`, `cnn_results.json` — raw metrics
