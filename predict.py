"""
predict.py — Prediction-only entry point
=========================================

Uses the **already-trained** classifier (results/models/best_classifier.pkl) to
predict LMP vs Malignant for one or more samples, WITHOUT re-running the full
training pipeline. This is fast and portable — ideal for a different / slower
computer where running the whole pipeline is impractical.

What it needs (all produced by a previous `run_pipeline.py`):
  * results/models/best_classifier.pkl      — the trained model
  * data/processed/expression_balanced.csv  — defines the exact feature genes
                                               (and column order) the model expects

Usage
-----
    # 1) Demo: predict on the real GSE9891 samples already on disk
    python predict.py

    # 2) Predict on your own expression matrix (samples x genes, CSV)
    python predict.py --input my_samples.csv --output my_predictions.csv

    # 3) If your CSV is already log2 + z-score normalised, skip normalisation
    python predict.py --input my_samples.csv --no-normalize

Input CSV format
----------------
Rows = samples, columns = gene symbols, first column = sample IDs. Genes the
model needs but that are missing are filled with 0 (the normalised mean);
extra genes are ignored. A label column (label/class/type/subtype) is optional
and, if present, is used only to report accuracy.
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import pandas as pd

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import config as C                       # noqa: E402
import s1_data_loader as s1              # noqa: E402  (reuse the training preprocess)

MODEL_PATH = os.path.join(C.MODEL_DIR, "best_classifier.pkl")
FEATURE_REF = os.path.join(C.PROCESSED_DIR, "expression_balanced.csv")
LABEL_COL_CANDIDATES = ("label", "class", "type", "subtype", "target", "y")


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def load_model():
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"Trained model not found at {MODEL_PATH}. Run `python run_pipeline.py` "
            f"once to train and save it.")
    import joblib
    return joblib.load(MODEL_PATH)


def load_feature_genes() -> list[str]:
    if not os.path.exists(FEATURE_REF):
        raise FileNotFoundError(
            f"Feature reference not found at {FEATURE_REF}. Run `python "
            f"run_pipeline.py` once to create it.")
    # only need the header row to know the feature genes and their order
    return list(pd.read_csv(FEATURE_REF, index_col=0, nrows=1).columns)


# --------------------------------------------------------------------------- #
# Input handling
# --------------------------------------------------------------------------- #
def _split_labels(df: pd.DataFrame):
    """Separate an optional label column from the feature columns."""
    for col in df.columns:
        if str(col).strip().lower() in LABEL_COL_CANDIDATES:
            labels = df[col]
            return df.drop(columns=[col]), labels
    return df, None


def _auto_orient(df: pd.DataFrame, feature_genes) -> pd.DataFrame:
    """Ensure rows = samples, columns = genes by checking which axis matches
    the known feature-gene vocabulary; transpose if the matrix is genes x samples."""
    feat = set(feature_genes)
    col_hits = len(feat.intersection(map(str, df.columns)))
    row_hits = len(feat.intersection(map(str, df.index)))
    if row_hits > col_hits:
        return df.T
    return df


def prepare_input(df: pd.DataFrame, feature_genes, normalize: bool = True):
    """Align an arbitrary expression matrix to the model's feature space.

    Returns (X_aligned_df, labels_or_None, info_dict).
    """
    df = _auto_orient(df, feature_genes)
    df, labels = _split_labels(df)
    df = df.apply(pd.to_numeric, errors="coerce")

    n_samples = df.shape[0]
    if normalize:
        if n_samples < 2:
            print("[WARN] Only one sample supplied — per-gene z-scoring is not "
                  "meaningful on a single sample. Assuming the input is already "
                  "normalised (use --no-normalize to silence this).")
        else:
            # identical transform to training: impute -> log2 (if raw) -> z-score
            df = s1.preprocess(df)

    present = [g for g in feature_genes if g in df.columns]
    missing = [g for g in feature_genes if g not in df.columns]
    # reindex to the exact training feature order; missing genes -> 0 (norm mean)
    X = df.reindex(columns=feature_genes).fillna(0.0)

    info = {
        "n_samples": int(n_samples),
        "n_features_expected": len(feature_genes),
        "n_features_matched": len(present),
        "n_features_missing": len(missing),
        "missing_examples": missing[:10],
    }
    return X, labels, info


# --------------------------------------------------------------------------- #
# Prediction
# --------------------------------------------------------------------------- #
def predict(model, X: pd.DataFrame) -> pd.DataFrame:
    """Return a per-sample prediction table with class probabilities.

    The classifier was trained with y = 1 for the minority class (LMP) and
    y = 0 for the majority class (Malignant).
    """
    classes = list(getattr(model, "classes_", [0, 1]))
    lmp_col = classes.index(1) if 1 in classes else len(classes) - 1
    mal_col = classes.index(0) if 0 in classes else 0

    if hasattr(model, "predict_proba"):
        proba = np.asarray(model.predict_proba(X.values))
    else:                                                    # pragma: no cover
        score = np.asarray(model.decision_function(X.values)).reshape(-1)
        p1 = 1.0 / (1.0 + np.exp(-score))
        proba = np.column_stack([1 - p1, p1])

    prob_lmp = proba[:, lmp_col]
    prob_mal = proba[:, mal_col]
    pred_is_lmp = prob_lmp >= 0.5

    out = pd.DataFrame({
        "sample": X.index,
        "predicted_class": np.where(pred_is_lmp, C.CLASS_MINORITY, C.CLASS_MAJORITY),
        f"prob_{C.CLASS_MINORITY}": np.round(prob_lmp, 4),
        f"prob_{C.CLASS_MAJORITY}": np.round(prob_mal, 4),
        "confidence": np.round(np.maximum(prob_lmp, prob_mal), 4),
    })
    return out


def run(input_path: str | None = None, output_path: str | None = None,
        normalize: bool = True):
    print("=" * 70)
    print("PREDICTION (using the already-trained model)")
    print("=" * 70)

    model = load_model()
    feature_genes = load_feature_genes()
    model_name = type(model).__name__
    print(f"Model                : {model_name}  ({os.path.basename(MODEL_PATH)})")
    print(f"Expected features    : {len(feature_genes)} genes")

    true_labels = None
    if input_path:
        print(f"Input                : {input_path}")
        df = pd.read_csv(input_path, index_col=0)
        X, true_labels, info = prepare_input(df, feature_genes, normalize=normalize)
        print(f"Samples              : {info['n_samples']}")
        print(f"Feature match        : {info['n_features_matched']}/"
              f"{info['n_features_expected']} matched, "
              f"{info['n_features_missing']} missing (filled with 0)")
    else:
        # demo mode: predict on the real, already-preprocessed samples on disk
        sel = os.path.join(C.PROCESSED_DIR, "expression_selected.csv")
        if not os.path.exists(sel):
            raise FileNotFoundError(
                f"No --input given and demo data {sel} is absent. "
                f"Run `python run_pipeline.py` once, or pass --input.")
        print("Input                : (demo) real GSE9891 samples on disk")
        df = pd.read_csv(sel, index_col=0)
        # already selected + normalised during training -> no re-normalisation
        X = df.reindex(columns=feature_genes).fillna(0.0)
        lab_path = os.path.join(C.PROCESSED_DIR, "labels.csv")
        if os.path.exists(lab_path):
            true_labels = pd.read_csv(lab_path, index_col=0).iloc[:, 0]

    preds = predict(model, X)

    # optional accuracy if ground-truth labels were provided
    if true_labels is not None:
        tl = true_labels.reindex(preds["sample"].values)
        norm = tl.astype(str).str.upper().str.startswith("LMP")
        truth = np.where(norm, C.CLASS_MINORITY, C.CLASS_MAJORITY)
        mask = tl.notna().values
        if mask.any():
            acc = float((preds["predicted_class"].values[mask] == truth[mask]).mean())
            preds["true_class"] = truth
            print(f"Accuracy vs labels   : {acc*100:.2f}%  "
                  f"({int(mask.sum())} labelled samples)")

    counts = preds["predicted_class"].value_counts().to_dict()
    print(f"Predicted class dist : {counts}")

    if output_path is None:
        output_path = os.path.join(C.TABLE_DIR, "predictions.csv")
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    preds.to_csv(output_path, index=False)
    print(f"Saved -> {output_path}")
    return preds


def main():
    ap = argparse.ArgumentParser(
        description="Predict LMP vs Malignant with the pre-trained model "
                    "(no full-pipeline run).")
    ap.add_argument("--input", "-i", default=None,
                    help="CSV of samples x genes. Omit for a demo on the real "
                         "samples already on disk.")
    ap.add_argument("--output", "-o", default=None,
                    help="Where to write predictions (default: "
                         "results/tables/predictions.csv).")
    ap.add_argument("--no-normalize", dest="normalize", action="store_false",
                    help="Skip normalisation (use if your CSV is already "
                         "log2 + z-score normalised).")
    args = ap.parse_args()
    run(input_path=args.input, output_path=args.output, normalize=args.normalize)


if __name__ == "__main__":
    main()
