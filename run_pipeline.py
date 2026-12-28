"""
End-to-end runner for the Ovarian-Cancer Transcription-Factor Biomarker
Discovery pipeline (no front end).

Executes all six methodology stages from the project report plus a classification
/ evaluation stage, saves every intermediate table, trained model and figure,
and writes a machine-readable results summary.

Usage
-----
    python run_pipeline.py
"""
from __future__ import annotations

import json
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

import config as C
import s1_data_loader as s1
import s2_feature_selection as s2
import s3_ctgan_augmentation as s3
import s4_grn_reconstruction as s4
import trrust_validation as s4b
import s5_tf_ranking as s5
import s6_pubmed_validation as s6
import s7_classification_eval as s7
import visualize as viz


def main():
    t0 = time.time()
    print("\n" + "#" * 70)
    print("#  OVARIAN-CANCER TF-BIOMARKER DISCOVERY  —  FULL PIPELINE")
    print("#" * 70)
    device = C.get_torch_device()
    if device == "cuda":
        try:
            import torch
            name = torch.cuda.get_device_name(0)
        except Exception:
            name = "unknown GPU"
        print(f"#  Compute device: GPU ({name})")
        print("#  GPU-accelerated stages: CTGAN, GRN (XGBoost), DNN classifier")
    else:
        print("#  Compute device: CPU (no CUDA GPU detected)")
    print("#" * 70 + "\n")

    # Stage 1 -----------------------------------------------------------------
    expr, labels, meta = s1.run()
    labels_before = labels.copy()

    # Stage 2 -----------------------------------------------------------------
    X_sel, labels, scores = s2.run(expr, labels)

    # Stage 3 -----------------------------------------------------------------
    X_bal, y_bal, minority, synth, ks_report = s3.run(X_sel, labels)

    # Stage 4 -----------------------------------------------------------------
    edge_df, top_edges, G, tf_genes = s4.run(X_bal, y_bal)

    # Stage 4b : independent TRRUST v2 edge validation -------------------------
    trrust_df, trrust_summary = s4b.run(top_edges)

    # Stage 5 -----------------------------------------------------------------
    ranking = s5.run(G, X_bal, y_bal, tf_genes)

    # Stage 6 -----------------------------------------------------------------
    pubmed = s6.run(ranking)

    # Stage 7 -----------------------------------------------------------------
    metrics_df, cm, roc_data, best_name, _ = s7.run(X_bal, y_bal)

    # Figures -----------------------------------------------------------------
    print("\n" + "=" * 70)
    print("GENERATING FIGURES")
    print("=" * 70)
    figure_calls = [
        ("class_distribution", lambda: viz.plot_class_distribution(labels_before, y_bal)),
        ("feature_scores", lambda: viz.plot_feature_scores(scores)),
        ("pca", lambda: viz.plot_pca(X_bal, y_bal)),
        ("ctgan_quality", lambda: viz.plot_ctgan_quality(minority, synth, ks_report)),
        ("grn", lambda: viz.plot_grn(G, tf_genes)),
        ("tf_ranking", lambda: viz.plot_tf_ranking(ranking)),
        ("pubmed", lambda: viz.plot_pubmed(pubmed)),
        ("trrust", lambda: viz.plot_trrust(trrust_df, trrust_summary)),
        ("confusion", lambda: viz.plot_confusion(cm, best_name)),
        ("roc", lambda: viz.plot_roc(roc_data)),
        ("model_comparison", lambda: viz.plot_model_comparison(metrics_df)),
        ("biomarker_heatmap", lambda: viz.plot_biomarker_heatmap(X_bal, y_bal, ranking)),
    ]
    for fig_name, fn in figure_calls:
        try:
            fn()
        except Exception as exc:
            print(f"  [WARN] figure '{fig_name}' failed: {exc}")

    # Summary -----------------------------------------------------------------
    best_row = metrics_df.iloc[0]
    summary = {
        "data_source": meta["source"],
        "n_samples_raw": meta["n_samples"],
        "n_genes_raw": meta["n_genes"],
        "class_counts_raw": meta["class_counts"],
        "n_genes_selected": int(X_sel.shape[1]),
        "n_synthetic_LMP": int(len(synth)),
        "class_counts_balanced": {k: int(v) for k, v in y_bal.value_counts().items()},
        "ctgan_ks_fraction_similar": float((ks_report["ks_pvalue"] > 0.05).mean()),
        "n_tf_regulators": int(len(tf_genes)),
        "grn_consensus": bool(getattr(C, "GRN_USE_CONSENSUS", False)),
        "grn_methods": list(C.GRN_METHODS) if getattr(C, "GRN_USE_CONSENSUS", False)
        else ["tree"],
        "n_grn_edges_total": int(len(edge_df)),
        "n_grn_edges_network": int(G.number_of_edges()),
        "trrust_available": bool(trrust_summary.get("available", False)),
        "trrust_edges_validated": int(trrust_summary.get("n_validated_edges", 0)),
        "trrust_checkable_edges": int(trrust_summary.get("n_checkable_edges", 0)),
        "trrust_validation_precision":
            float(trrust_summary.get("validation_precision", 0.0)),
        "top_tf_biomarkers": ranking.head(C.TOP_TF_BIOMARKERS).index.tolist(),
        "pubmed_supported": int((pubmed["evidence"] == "literature-supported").sum())
        if not pubmed.empty else 0,
        "best_model": best_name,
        "best_accuracy": float(best_row["accuracy"]),
        "best_cv_accuracy": float(best_row["cv_accuracy_mean"]),
        "best_roc_auc": float(best_row["roc_auc"]),
        "target_accuracy": C.TARGET_ACCURACY,
        "target_met": bool(best_row["cv_accuracy_mean"] >= C.TARGET_ACCURACY),
        "runtime_seconds": round(time.time() - t0, 1),
    }
    with open(os.path.join(C.RESULTS_DIR, "results_summary.json"), "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n" + "#" * 70)
    print("#  PIPELINE COMPLETE")
    print("#" * 70)
    print(f"Data source        : {summary['data_source']}")
    print(f"Best model         : {summary['best_model']}")
    print(f"Best CV accuracy   : {summary['best_cv_accuracy']*100:.2f}%  "
          f"(target {C.TARGET_ACCURACY*100:.0f}% -> "
          f"{'MET' if summary['target_met'] else 'NOT MET'})")
    print(f"Runtime            : {summary['runtime_seconds']} s")
    print(f"Results summary    : results/results_summary.json")
    return summary


if __name__ == "__main__":
    main()
