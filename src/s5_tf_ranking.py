"""
Stage 5 - TF Biomarker Ranking
==============================

Scores every transcription factor by combining:
  * network out-degree            (how many targets it regulates)
  * total outgoing edge weight     (regulatory strength)
  * betweenness centrality         (position in the regulatory hierarchy)
  * differential activity          |mean_LMP - mean_Malignant| (effect size)

The four components are min-max normalised and averaged into a single
biomarker score, producing a ranked shortlist of candidate TF biomarkers.

Outputs
-------
results/tables/tf_biomarker_ranking.csv
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import networkx as nx

import config as C


def _minmax(s: pd.Series) -> pd.Series:
    rng = s.max() - s.min()
    return (s - s.min()) / rng if rng > 0 else s * 0.0


def run(G: nx.DiGraph | None = None,
        X_bal: pd.DataFrame | None = None,
        y_bal: pd.Series | None = None,
        tf_genes=None):
    print("=" * 70)
    print("STAGE 5 : TF BIOMARKER RANKING")
    print("=" * 70)

    if G is None:
        G = nx.read_graphml(os.path.join(C.MODEL_DIR, "grn_graph.graphml"))
    if X_bal is None:
        X_bal = pd.read_csv(os.path.join(C.PROCESSED_DIR, "expression_balanced.csv"),
                            index_col=0)
    if y_bal is None:
        y_bal = pd.read_csv(os.path.join(C.PROCESSED_DIR, "labels_balanced.csv"),
                            index_col=0).iloc[:, 0]

    tf_nodes = [n for n in G.nodes() if G.out_degree(n) > 0]

    out_degree = pd.Series({n: G.out_degree(n) for n in tf_nodes})
    out_weight = pd.Series({
        n: sum(d["weight"] for _, _, d in G.out_edges(n, data=True))
        for n in tf_nodes
    })
    try:
        betw = pd.Series(nx.betweenness_centrality(G, weight="weight"))
    except Exception:
        betw = pd.Series({n: 0.0 for n in tf_nodes})
    betw = betw.reindex(tf_nodes).fillna(0.0)

    lmp_idx = y_bal[y_bal == C.CLASS_MINORITY].index
    mal_idx = y_bal[y_bal == C.CLASS_MAJORITY].index
    diff_activity = {}
    for n in tf_nodes:
        if n in X_bal.columns:
            diff_activity[n] = abs(X_bal.loc[lmp_idx, n].mean()
                                   - X_bal.loc[mal_idx, n].mean())
        else:
            diff_activity[n] = 0.0
    diff_activity = pd.Series(diff_activity)

    ranking = pd.DataFrame({
        "TF": tf_nodes,
        "out_degree": out_degree.values,
        "total_edge_weight": out_weight.values,
        "betweenness": betw.values,
        "diff_activity": diff_activity.reindex(tf_nodes).values,
    }).set_index("TF")

    ranking["biomarker_score"] = (
        _minmax(ranking["out_degree"])
        + _minmax(ranking["total_edge_weight"])
        + _minmax(ranking["betweenness"])
        + _minmax(ranking["diff_activity"])
    ) / 4.0

    ranking = ranking.sort_values("biomarker_score", ascending=False)
    ranking.insert(0, "rank", range(1, len(ranking) + 1))
    ranking.to_csv(os.path.join(C.TABLE_DIR, "tf_biomarker_ranking.csv"))

    print(f"Ranked {len(ranking)} transcription factors.")
    print("Top biomarkers:",
          ", ".join(ranking.head(C.TOP_TF_BIOMARKERS).index.tolist()))
    print("Saved -> tf_biomarker_ranking.csv")
    return ranking


if __name__ == "__main__":
    run()
