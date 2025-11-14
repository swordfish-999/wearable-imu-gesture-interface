from collections import Counter

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import GroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

df = pd.read_csv("dataset.csv")
groups = df["session_id"] if "session_id" in df.columns else pd.Series([0] * len(df))

X = df.drop(columns=["label", "session_id"], errors="ignore").values
y = df["label"].values
label_order = np.unique(y)
print("Label distribution:", Counter(y))

models = {
    "logreg": Pipeline(
        [("scaler", StandardScaler()), ("clf", LogisticRegression(max_iter=500))]
    ),
    "svm_rbf": Pipeline(
        [
            ("scaler", StandardScaler()),
            ("clf", SVC(kernel="rbf", C=3, gamma="scale", probability=False)),
        ]
    ),
}

unique_groups = groups.nunique()
use_group_cv = unique_groups >= 2

if use_group_cv:
    n_splits = min(5, unique_groups)
    cv = GroupKFold(n_splits=n_splits)
    splits = list(cv.split(X, y, groups.values))
    cv_label = "group-CV"
else:
    # Not enough sessions to form meaningful groups; fallback to stratified CV.
    n_classes = np.unique(y).size
    n_splits = max(2, min(5, n_classes if n_classes > 1 else len(y)))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    splits = list(cv.split(X, y))
    cv_label = "stratified-CV"

results = {}
cv_predictions = {}
for name, pipe in models.items():
    scores = []
    preds = np.empty_like(y, dtype=object)
    for train_idx, test_idx in splits:
        model_cv = clone(pipe)
        model_cv.fit(X[train_idx], y[train_idx])
        y_fold_pred = model_cv.predict(X[test_idx])
        preds[test_idx] = y_fold_pred
        scores.append((y_fold_pred == y[test_idx]).mean())
    scores = np.array(scores)
    results[name] = scores
    cv_predictions[name] = np.array(preds)
    print(f"{name} {cv_label}: {scores.mean():.3f} ± {scores.std():.3f}")

best_name = max(results, key=lambda k: results[k].mean())
best_model = clone(models[best_name])
best_model.fit(X, y)

print("\nFinal model:", best_name)
if splits:
    # Aggregate per-fold predictions for the best model to report leak-free metrics.
    y_cv_pred = cv_predictions[best_name]
    print(confusion_matrix(y, y_cv_pred, labels=label_order))
    print(
        classification_report(
            y, y_cv_pred, labels=label_order, digits=3, zero_division=0
        )
    )
else:
    y_pred = best_model.predict(X)
    print("Insufficient data for cross-validation; reporting training metrics.")
    print(confusion_matrix(y, y_pred, labels=label_order))
    print(
        classification_report(
            y, y_pred, labels=label_order, digits=3, zero_division=0
        )
    )

joblib.dump(best_model, "gesture_model.joblib")
print("Saved gesture_model.joblib")
