import numpy as np
from sklearn.decomposition import PCA
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (precision_score, recall_score, f1_score,
                              roc_auc_score, confusion_matrix)
import json

data = np.load("/home/claude/work/casting_images.npz")
Xtr, ytr, Xte, yte = data["Xtr"], data["ytr"], data["Xte"], data["yte"]

Xtr_flat = Xtr.reshape(len(Xtr), -1)
Xte_flat = Xte.reshape(len(Xte), -1)

pca = PCA(n_components=100, random_state=42)
Xtr_p = pca.fit_transform(Xtr_flat)
Xte_p = pca.transform(Xte_flat)
print("explained variance (100 comps):", round(pca.explained_variance_ratio_.sum(), 3))

clf = LogisticRegression(max_iter=2000, class_weight="balanced", random_state=42)
clf.fit(Xtr_p, ytr)
proba = clf.predict_proba(Xte_p)[:, 1]
pred = clf.predict(Xte_p)

result = {
    "model": "Baseline_PCA_LogReg",
    "precision": round(precision_score(yte, pred), 4),
    "recall": round(recall_score(yte, pred), 4),
    "f1": round(f1_score(yte, pred), 4),
    "roc_auc": round(roc_auc_score(yte, proba), 4),
    "confusion_matrix": confusion_matrix(yte, pred).tolist(),
}
print(result)

with open("/home/claude/work/image_baseline_results.json", "w") as f:
    json.dump(result, f, indent=2)

np.savez("/home/claude/work/image_baseline_preds.npz", pred=pred, proba=proba)
print("DONE")
