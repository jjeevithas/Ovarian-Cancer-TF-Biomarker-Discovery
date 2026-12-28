"""
Stage 7 - Classification & Model Evaluation
===========================================

Trains and evaluates classifiers that distinguish LMP from Malignant ovarian
tumours on the CTGAN-balanced, feature-selected expression data:

  * Deep Neural Network  (multi-layer perceptron, the report's deep-learning model)
  * Random Forest        (tree-ensemble baseline)
  * Logistic Regression  (linear baseline)

Reported metrics: accuracy, precision, recall, F1, ROC-AUC, a 5-fold
stratified cross-validation accuracy, confusion matrix and ROC curve. The
project target is > 95 % accuracy.

Outputs
-------
results/tables/classification_metrics.csv
results/tables/classification_report_best.txt
results/models/best_classifier.pkl
(figures are produced by src/visualize.py)
"""
from __future__ import annotations

import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score, roc_auc_score, roc_curve)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.neural_network import MLPClassifier

import config as C


def _build_dnn():
    """Return the deep-learning model: PyTorch GPU DNN if available, else sklearn MLP."""
    try:
        import torch  # noqa: F401
        from torch_dnn import TorchDNNClassifier
        dev = C.get_torch_device()
        return f"Deep Neural Network (PyTorch, {dev.upper()})", TorchDNNClassifier()
    except Exception as exc:
        print(f"[WARN] PyTorch DNN unavailable ({exc}); using sklearn MLP on CPU.")
        return ("Deep Neural Network (MLP, CPU)",
                MLPClassifier(hidden_layer_sizes=C.DNN_HIDDEN, activation="relu",
                              solver="adam", alpha=1e-3, max_iter=600,
                              random_state=C.RANDOM_SEED))


def _build_models():
    dnn_name, dnn = _build_dnn()
    return {
        dnn_name: dnn,
        "Random Forest": RandomForestClassifier(
            n_estimators=400, class_weight="balanced",
            random_state=C.RANDOM_SEED, n_jobs=-1),
        "Logistic Regression": LogisticRegression(
            max_iter=2000, class_weight="balanced",
            random_state=C.RANDOM_SEED),
    }


def run(X_bal: pd.DataFrame | None = None, y_bal: pd.Series | None = None):
    print("=" * 70)
    print("STAGE 7 : CLASSIFICATION & MODEL EVALUATION")
    print("=" * 70)

    if X_bal is None:
        X_bal = pd.read_csv(os.path.join(C.PROCESSED_DIR, "expression_balanced.csv"),
                            index_col=0)
    if y_bal is None:
        y_bal = pd.read_csv(os.path.join(C.PROCESSED_DIR, "labels_balanced.csv"),
                            index_col=0).iloc[:, 0]

    y = (y_bal.values == C.CLASS_MINORITY).astype(int)
    X = X_bal.values

    X_tr, X_te, y_tr, y_te = train_test_split(
        X, y, test_size=C.TEST_SIZE, stratify=y, random_state=C.RANDOM_SEED)

    skf = StratifiedKFold(n_splits=C.CV_FOLDS, shuffle=True,
                          random_state=C.RANDOM_SEED)

    results = []
    roc_data = {}
    fitted = {}
    for name, model in _build_models().items():
        model.fit(X_tr, y_tr)
        y_pred = model.predict(X_te)
        if hasattr(model, "predict_proba"):
            y_score = model.predict_proba(X_te)[:, 1]
        else:
            y_score = model.decision_function(X_te)

        cv_acc = cross_val_score(model, X, y, cv=skf, scoring="accuracy")

        metrics = {
            "model": name,
            "accuracy": accuracy_score(y_te, y_pred),
            "precision": precision_score(y_te, y_pred, zero_division=0),
            "recall": recall_score(y_te, y_pred, zero_division=0),
            "f1": f1_score(y_te, y_pred, zero_division=0),
            "roc_auc": roc_auc_score(y_te, y_score),
            "cv_accuracy_mean": cv_acc.mean(),
            "cv_accuracy_std": cv_acc.std(),
        }
        results.append(metrics)
        fpr, tpr, _ = roc_curve(y_te, y_score)
        roc_data[name] = (fpr, tpr, metrics["roc_auc"])
        fitted[name] = model
        print(f"  {name:<26} acc={metrics['accuracy']:.4f} "
              f"cv={metrics['cv_accuracy_mean']:.4f} "
              f"auc={metrics['roc_auc']:.4f}")

    metrics_df = pd.DataFrame(results).sort_values("cv_accuracy_mean",
                                                   ascending=False)
    metrics_df.to_csv(os.path.join(C.TABLE_DIR, "classification_metrics.csv"),
                      index=False)

    best_name = metrics_df.iloc[0]["model"]
    best_model = fitted[best_name]
    y_pred_best = best_model.predict(X_te)
    cm = confusion_matrix(y_te, y_pred_best)
    report_txt = classification_report(
        y_te, y_pred_best,
        target_names=[C.CLASS_MAJORITY, C.CLASS_MINORITY], zero_division=0)
    with open(os.path.join(C.TABLE_DIR, "classification_report_best.txt"), "w") as fh:
        fh.write(f"Best model: {best_name}\n\n{report_txt}\n")
    joblib.dump(best_model, os.path.join(C.MODEL_DIR, "best_classifier.pkl"))

    best_acc = metrics_df.iloc[0]["cv_accuracy_mean"]
    print(f"\nBest model: {best_name}  (CV accuracy = {best_acc:.4f})")
    status = "PASSED" if best_acc >= C.TARGET_ACCURACY else "BELOW TARGET"
    print(f"Target > {C.TARGET_ACCURACY*100:.0f}% accuracy: {status}")
    print("Saved -> classification_metrics.csv, classification_report_best.txt, "
          "best_classifier.pkl")

    return metrics_df, cm, roc_data, best_name, (y_te, y_pred_best)


if __name__ == "__main__":
    run()
