"""
Visualisation utilities
=======================

Produces every chart / graph the project saves as an image in results/figures/.
Each function is defensive: a failure in one plot never aborts the pipeline.
"""
from __future__ import annotations

import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import networkx as nx
from sklearn.decomposition import PCA

import config as C

sns.set_theme(style="whitegrid", context="talk")
FIG = C.FIG_DIR


def _save(fig, name):
    path = os.path.join(FIG, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  figure -> {name}")


def plot_class_distribution(labels_before: pd.Series, labels_after: pd.Series):
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    for ax, lab, title in zip(
            axes, [labels_before, labels_after],
            ["Before CTGAN augmentation", "After CTGAN augmentation"]):
        vc = lab.value_counts().reindex(C.CLASSES)
        bars = ax.bar(vc.index, vc.values,
                      color=["#e15759", "#4e79a7"])
        ax.set_title(title)
        ax.set_ylabel("Number of samples")
        for b, v in zip(bars, vc.values):
            ax.text(b.get_x() + b.get_width() / 2, v + 2, str(int(v)),
                    ha="center", fontweight="bold")
    fig.suptitle("Class balance: LMP vs Malignant", fontweight="bold")
    _save(fig, "01_class_distribution.png")


def plot_feature_scores(scores: pd.DataFrame, top=25):
    top_genes = scores.sort_values("consensus_rank").head(top)[::-1]
    fig, ax = plt.subplots(figsize=(10, 9))
    colors = ["#59a14f" if t else "#bab0ac" for t in top_genes["is_TF"]]
    ax.barh(top_genes.index, top_genes["rf_importance"], color=colors)
    ax.set_xlabel("Random-Forest importance")
    ax.set_title(f"Top {top} informative genes\n(green = transcription factor)")
    _save(fig, "02_feature_importance.png")


def plot_pca(X_bal: pd.DataFrame, y_bal: pd.Series):
    real_mask = np.array([not str(i).startswith("SYN_") for i in X_bal.index])
    y_arr = np.asarray(y_bal)
    p = PCA(n_components=2, random_state=C.RANDOM_SEED)
    comp = p.fit_transform(X_bal.values)
    comp = pd.DataFrame(comp, columns=["PC1", "PC2"], index=X_bal.index)
    fig, ax = plt.subplots(figsize=(10, 8))
    palette = {C.CLASS_MINORITY: "#e15759", C.CLASS_MAJORITY: "#4e79a7"}
    for cls in C.CLASSES:
        m = (y_arr == cls) & real_mask
        ax.scatter(comp.loc[m, "PC1"], comp.loc[m, "PC2"],
                   c=palette[cls], label=f"{cls} (real)", s=45, alpha=0.8)
    synth_m = ~real_mask
    ax.scatter(comp.loc[synth_m, "PC1"], comp.loc[synth_m, "PC2"],
               facecolors="none", edgecolors="#e15759",
               label="LMP (synthetic)", s=55, linewidths=1.4)
    ax.set_xlabel(f"PC1 ({p.explained_variance_ratio_[0]*100:.1f}%)")
    ax.set_ylabel(f"PC2 ({p.explained_variance_ratio_[1]*100:.1f}%)")
    ax.set_title("PCA of samples (real + CTGAN-synthetic)")
    ax.legend()
    _save(fig, "03_pca_samples.png")


def plot_ctgan_quality(minority: pd.DataFrame, synth: pd.DataFrame,
                       ks_report: pd.DataFrame):
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    # KS p-value distribution
    axes[0].hist(ks_report["ks_pvalue"], bins=20, color="#4e79a7",
                 edgecolor="white")
    axes[0].axvline(0.05, color="#e15759", ls="--", label="p = 0.05")
    frac = (ks_report["ks_pvalue"] > 0.05).mean() * 100
    axes[0].set_title(f"CTGAN quality: KS-test p-values\n"
                      f"{frac:.0f}% features indistinguishable")
    axes[0].set_xlabel("KS p-value")
    axes[0].set_ylabel("Feature count")
    axes[0].legend()
    # distribution overlay for the single best-matched gene
    best_gene = ks_report.sort_values("ks_pvalue", ascending=False).iloc[0]["gene"]
    axes[1].hist(minority[best_gene], bins=12, alpha=0.6, density=True,
                 label="real LMP", color="#e15759")
    axes[1].hist(synth[best_gene], bins=12, alpha=0.6, density=True,
                 label="synthetic LMP", color="#4e79a7")
    axes[1].set_title(f"Real vs synthetic distribution\n(gene: {best_gene})")
    axes[1].set_xlabel("Normalised expression")
    axes[1].legend()
    _save(fig, "04_ctgan_quality.png")


def plot_grn(G: nx.DiGraph, tf_genes, top_n_tf=15):
    # keep a readable subgraph: top TFs by out-degree and their targets
    tf_out = sorted(((n, G.out_degree(n)) for n in G.nodes()
                     if n in set(tf_genes) and G.out_degree(n) > 0),
                    key=lambda x: x[1], reverse=True)[:top_n_tf]
    keep_tfs = [n for n, _ in tf_out]
    nodes = set(keep_tfs)
    for tf in keep_tfs:
        nodes.update(list(G.successors(tf))[:8])
    H = G.subgraph(nodes).copy()

    fig, ax = plt.subplots(figsize=(14, 11))
    pos = nx.spring_layout(H, k=0.6, seed=C.RANDOM_SEED)
    tf_nodes = [n for n in H.nodes() if n in set(tf_genes)]
    tgt_nodes = [n for n in H.nodes() if n not in set(tf_genes)]
    nx.draw_networkx_nodes(H, pos, nodelist=tgt_nodes, node_color="#bab0ac",
                           node_size=200, alpha=0.7, ax=ax)
    sizes = [300 + 120 * H.out_degree(n) for n in tf_nodes]
    nx.draw_networkx_nodes(H, pos, nodelist=tf_nodes, node_color="#e15759",
                           node_size=sizes, ax=ax)
    weights = [H[u][v]["weight"] for u, v in H.edges()]
    wmax = max(weights) if weights else 1
    nx.draw_networkx_edges(H, pos, alpha=0.4, edge_color="#4e79a7",
                           width=[0.5 + 3 * w / wmax for w in weights],
                           arrowsize=8, ax=ax)
    nx.draw_networkx_labels(H, pos, labels={n: n for n in tf_nodes},
                            font_size=9, font_weight="bold", ax=ax)
    ax.set_title("Reconstructed Gene Regulatory Network\n"
                 "(red = transcription factor, grey = target gene)",
                 fontweight="bold")
    ax.axis("off")
    _save(fig, "05_gene_regulatory_network.png")


def plot_tf_ranking(ranking: pd.DataFrame, top=20):
    top_tf = ranking.head(top)[::-1]
    fig, ax = plt.subplots(figsize=(10, 9))
    ax.barh(top_tf.index, top_tf["biomarker_score"], color="#af7aa1")
    ax.set_xlabel("Composite biomarker score")
    ax.set_title(f"Top {top} candidate TF biomarkers")
    _save(fig, "06_tf_biomarker_ranking.png")


def plot_pubmed(report: pd.DataFrame):
    if report.empty or report["pubmed_hits"].sum() == 0:
        return
    r = report.sort_values("pubmed_hits")
    fig, ax = plt.subplots(figsize=(10, 7))
    colors = ["#59a14f" if e == "literature-supported" else "#bab0ac"
              for e in r["evidence"]]
    ax.barh(r["TF"], r["pubmed_hits"], color=colors)
    ax.set_xlabel("PubMed articles ( '<TF>' AND 'ovarian cancer' )")
    ax.set_title("Automated literature validation of top TF biomarkers")
    _save(fig, "07_pubmed_validation.png")


def plot_confusion(cm, best_name):
    fig, ax = plt.subplots(figsize=(7, 6))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", cbar=False,
                xticklabels=[C.CLASS_MAJORITY, C.CLASS_MINORITY],
                yticklabels=[C.CLASS_MAJORITY, C.CLASS_MINORITY], ax=ax)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(f"Confusion matrix — {best_name}")
    _save(fig, "08_confusion_matrix.png")


def plot_roc(roc_data):
    fig, ax = plt.subplots(figsize=(8, 7))
    for name, (fpr, tpr, auc) in roc_data.items():
        ax.plot(fpr, tpr, lw=2.2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.5)
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves — LMP vs Malignant")
    ax.legend(loc="lower right", fontsize=11)
    _save(fig, "09_roc_curves.png")


def plot_model_comparison(metrics_df: pd.DataFrame):
    fig, ax = plt.subplots(figsize=(11, 6))
    m = metrics_df.set_index("model")[["accuracy", "cv_accuracy_mean", "f1", "roc_auc"]]
    m.plot(kind="bar", ax=ax, colormap="viridis", edgecolor="white")
    ax.axhline(C.TARGET_ACCURACY, color="#e15759", ls="--",
               label=f"target {C.TARGET_ACCURACY*100:.0f}%")
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("Score")
    ax.set_title("Classifier performance comparison")
    ax.set_xticklabels(m.index, rotation=15, ha="right")
    ax.legend(loc="lower right", fontsize=10)
    _save(fig, "10_model_comparison.png")


def plot_trrust(trrust_df: pd.DataFrame, summary: dict | None = None):
    """Visualise how many predicted GRN edges are confirmed by TRRUST v2."""
    if trrust_df is None or trrust_df.empty or not (summary or {}).get("available"):
        return
    n_checkable = int(trrust_df["tf_in_trrust"].sum())
    n_validated = int(trrust_df["in_trrust"].sum())
    n_unconfirmed = max(n_checkable - n_validated, 0)
    n_notcheckable = len(trrust_df) - n_checkable

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # left: breakdown of predicted edges vs TRRUST
    labels = ["Confirmed\nby TRRUST", "Checkable,\nnot in TRRUST",
              "TF not in\nTRRUST"]
    vals = [n_validated, n_unconfirmed, n_notcheckable]
    colors = ["#59a14f", "#f28e2b", "#bab0ac"]
    bars = axes[0].bar(labels, vals, color=colors)
    for b, v in zip(bars, vals):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 0.5, str(int(v)),
                     ha="center", fontweight="bold")
    prec = (summary or {}).get("validation_precision", 0.0) * 100
    axes[0].set_ylabel("Predicted TF→target edges")
    axes[0].set_title(f"TRRUST v2 validation of GRN edges\n"
                      f"precision = {prec:.1f}% of checkable edges")

    # right: regulation mode of the confirmed edges
    confirmed = trrust_df[trrust_df["in_trrust"]]
    if not confirmed.empty:
        mode_counts = confirmed["mode"].replace("", "Unknown").value_counts()
        axes[1].bar(mode_counts.index, mode_counts.values,
                    color=["#4e79a7", "#e15759", "#9c755f"][:len(mode_counts)])
        for i, v in enumerate(mode_counts.values):
            axes[1].text(i, v + 0.1, str(int(v)), ha="center", fontweight="bold")
        axes[1].set_ylabel("Confirmed edges")
        axes[1].set_title("Regulation mode of confirmed edges")
    else:
        axes[1].axis("off")
        axes[1].text(0.5, 0.5, "No predicted edges\nfound in TRRUST",
                     ha="center", va="center")
    _save(fig, "12_trrust_validation.png")


def plot_biomarker_heatmap(X_bal: pd.DataFrame, y_bal: pd.Series,
                           ranking: pd.DataFrame, top=15):
    genes = [g for g in ranking.head(top).index if g in X_bal.columns]
    if len(genes) < 2:
        return
    order = y_bal.sort_values().index
    data = X_bal.loc[order, genes].T
    fig, ax = plt.subplots(figsize=(14, 8))
    sns.heatmap(data, cmap="vlag", center=0, ax=ax,
                cbar_kws={"label": "normalised expression"})
    n_lmp = (y_bal == C.CLASS_MINORITY).sum()
    ax.axvline(len(order) - n_lmp, color="black", lw=2)
    ax.set_xticks([])
    ax.set_xlabel(f"Samples  (left: {C.CLASS_MAJORITY}  |  right: {C.CLASS_MINORITY})")
    ax.set_title(f"Expression heatmap of top {len(genes)} TF biomarkers")
    _save(fig, "11_biomarker_heatmap.png")
