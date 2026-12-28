"""
Stage 2 - Feature Selection (dimensionality reduction)
======================================================

Reduces ~20,000 genes to the top few hundred most informative genes, exactly as
described in the report:

  1. Variance filtering  -> keep the VARIANCE_TOP_K highest-variance genes.
  2. Supervised selection -> combine ANOVA F-score, mutual information and
     Random-Forest importance into a consensus rank, keep SELECT_TOP_K genes.

Transcription factors that survive variance filtering are always retained so
the downstream GRN stage has regulators to work with.

Outputs
-------
data/processed/expression_selected.csv
results/tables/feature_scores.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_selection import f_classif, mutual_info_classif

import config as C
from tf_reference import tfs_present_in


def _rank(series: pd.Series) -> pd.Series:
    """Return the ascending rank (1 = best) of a score series (higher = better)."""
    return series.rank(ascending=False, method="average")


def run(expr: pd.DataFrame | None = None, labels: pd.Series | None = None):
    print("=" * 70)
    print("STAGE 2 : FEATURE SELECTION")
    print("=" * 70)

    if expr is None:
        expr = pd.read_csv(os.path.join(C.PROCESSED_DIR, "expression.csv"), index_col=0)
    if labels is None:
        labels = pd.read_csv(os.path.join(C.PROCESSED_DIR, "labels.csv"),
                             index_col=0).iloc[:, 0]

    y = (labels.values == C.CLASS_MINORITY).astype(int)

    # --- 1. variance filter -------------------------------------------------
    variances = expr.var(axis=0).sort_values(ascending=False)
    top_var_genes = variances.head(C.VARIANCE_TOP_K).index.tolist()
    # guarantee TFs are kept
    tf_genes = tfs_present_in(expr.columns)
    keep = list(dict.fromkeys(top_var_genes + tf_genes))
    Xv = expr[keep]
    print(f"After variance filter : {Xv.shape[1]} genes "
          f"({len(tf_genes)} TFs retained)")

    # --- 2. supervised consensus selection ---------------------------------
    f_scores, _ = f_classif(Xv.values, y)
    f_scores = pd.Series(np.nan_to_num(f_scores), index=Xv.columns)

    mi = mutual_info_classif(Xv.values, y, random_state=C.RANDOM_SEED)
    mi = pd.Series(mi, index=Xv.columns)

    rf = RandomForestClassifier(n_estimators=300, random_state=C.RANDOM_SEED,
                                class_weight="balanced", n_jobs=-1)
    rf.fit(Xv.values, y)
    rf_imp = pd.Series(rf.feature_importances_, index=Xv.columns)

    consensus_rank = (_rank(f_scores) + _rank(mi) + _rank(rf_imp)) / 3.0
    scores = pd.DataFrame({
        "anova_f": f_scores,
        "mutual_info": mi,
        "rf_importance": rf_imp,
        "consensus_rank": consensus_rank,
        "is_TF": [g in set(tf_genes) for g in Xv.columns],
    }).sort_values("consensus_rank")

    selected = scores.head(C.SELECT_TOP_K).index.tolist()
    # ensure a reasonable number of TFs are inside the selected panel
    tf_selected = [g for g in selected if g in set(tf_genes)]
    extra_tfs = [g for g in tf_genes if g not in selected][: max(0, 60 - len(tf_selected))]
    selected = list(dict.fromkeys(selected + extra_tfs))

    X_sel = expr[selected]
    X_sel.to_csv(os.path.join(C.PROCESSED_DIR, "expression_selected.csv"))
    scores.to_csv(os.path.join(C.TABLE_DIR, "feature_scores.csv"))

    print(f"Selected genes        : {len(selected)} "
          f"({len([g for g in selected if g in set(tf_genes)])} TFs)")
    print("Saved -> expression_selected.csv, feature_scores.csv")
    return X_sel, labels, scores


if __name__ == "__main__":
    run()
