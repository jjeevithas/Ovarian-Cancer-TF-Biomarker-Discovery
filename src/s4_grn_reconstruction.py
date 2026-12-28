"""
Stage 4 - Gene Regulatory Network (GRN) Reconstruction
======================================================

For every target gene, its expression is regressed / associated against the
panel of candidate transcription factors, and the resulting importance scores
become the weights of the directed TF -> target edges.

The project PPT calls for "four independent computational pipelines".  We
implement four complementary edge-scoring methods and combine them by consensus
(global rank / min-max averaging), which makes the inferred network far more
robust than any single method:

    1. tree        - GENIE3-style tree-ensemble feature importance
                     (XGBoost random-forest on GPU, or scikit-learn RF on CPU)
    2. correlation - |Pearson correlation| between TF and target
    3. mutual_info - mutual information (captures non-linear dependence)
    4. elasticnet  - |ElasticNet regression coefficient| (sparse linear model)

Candidate regulators are restricted to the curated human-TF reference list, as
required by the report.  The strongest consensus edges are assembled into a
weighted directed network with NetworkX and exported (edge list + GraphML for
Cytoscape).  Set ``config.GRN_USE_CONSENSUS = False`` to fall back to the
tree-only GENIE3 behaviour.

Outputs
-------
results/tables/grn_edges.csv
results/models/grn_graph.graphml
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd
import networkx as nx
from sklearn.ensemble import RandomForestRegressor
from sklearn.feature_selection import mutual_info_regression
from sklearn.linear_model import ElasticNet
from sklearn.preprocessing import StandardScaler

import config as C
from tf_reference import tfs_present_in


def _make_tree_regressor():
    """Return (regressor_factory, backend_name) for the tree-ensemble method.

    Prefers an XGBoost random-forest regressor on the GPU (GENIE3 is defined for
    any tree ensemble with feature importances); falls back to a scikit-learn
    RandomForestRegressor on the CPU.
    """
    if C.gpu_available():
        try:
            from xgboost import XGBRFRegressor

            def factory():
                return XGBRFRegressor(
                    n_estimators=C.GRN_N_ESTIMATORS,
                    tree_method="hist", device="cuda",
                    subsample=0.8, colsample_bynode=0.8,
                    random_state=C.RANDOM_SEED, n_jobs=-1)

            return factory, "XGBoost-RF [GPU]"
        except Exception as exc:                             # pragma: no cover
            print(f"[WARN] XGBoost GPU unavailable ({exc}); using sklearn RF (CPU).")

    def factory():
        return RandomForestRegressor(n_estimators=C.GRN_N_ESTIMATORS,
                                     random_state=C.RANDOM_SEED, n_jobs=-1)

    return factory, "sklearn-RF [CPU]"


def _tree_importance(tree_factory, Xr, yr):
    model = tree_factory()
    model.fit(Xr, yr)
    imp = np.asarray(model.feature_importances_, dtype=float)
    return np.nan_to_num(imp, nan=0.0)


def _correlation_importance(Xr, yr):
    """Absolute Pearson correlation of each regulator column with the target."""
    yc = yr - yr.mean()
    Xc = Xr - Xr.mean(axis=0, keepdims=True)
    denom = (np.sqrt((Xc ** 2).sum(axis=0)) * np.sqrt((yc ** 2).sum()))
    denom[denom == 0] = np.nan
    corr = (Xc * yc[:, None]).sum(axis=0) / denom
    return np.nan_to_num(np.abs(corr), nan=0.0)


def _mutual_info_importance(Xr, yr):
    mi = mutual_info_regression(Xr, yr, random_state=C.RANDOM_SEED)
    return np.nan_to_num(np.asarray(mi, dtype=float), nan=0.0)


def _elasticnet_importance(Xr_scaled, yr):
    model = ElasticNet(alpha=0.01, l1_ratio=0.5, max_iter=5000,
                       random_state=C.RANDOM_SEED)
    model.fit(Xr_scaled, yr)
    return np.nan_to_num(np.abs(model.coef_), nan=0.0)


def _minmax_col(a: np.ndarray) -> np.ndarray:
    lo, hi = np.nanmin(a), np.nanmax(a)
    if not np.isfinite(hi - lo) or hi - lo == 0:
        return np.zeros_like(a)
    return (a - lo) / (hi - lo)


def run(X_bal: pd.DataFrame | None = None, labels: pd.Series | None = None):
    print("=" * 70)
    print("STAGE 4 : GENE REGULATORY NETWORK (GRN) RECONSTRUCTION")
    print("=" * 70)

    if X_bal is None:
        X_bal = pd.read_csv(os.path.join(C.PROCESSED_DIR, "expression_balanced.csv"),
                            index_col=0)

    genes = list(X_bal.columns)
    tf_genes = tfs_present_in(genes)
    if len(tf_genes) < 2:
        raise ValueError("Not enough transcription factors present for GRN inference.")

    # choose target genes: most variable genes, PLUS every candidate TF.
    # Including TFs as targets lets the network model TF->TF regulation, which is
    # central to a real GRN and is what curated references (e.g. TRRUST) mostly
    # document -- giving the independent validation stage a fair chance to match.
    variances = X_bal.var(axis=0).sort_values(ascending=False)
    target_genes = variances.head(C.GRN_TOP_TARGETS).index.tolist()
    for tf in tf_genes:
        if tf not in target_genes:
            target_genes.append(tf)

    tree_factory, tree_backend = _make_tree_regressor()
    use_consensus = getattr(C, "GRN_USE_CONSENSUS", True)
    methods = list(C.GRN_METHODS) if use_consensus else ["tree"]

    print(f"Candidate TF regulators : {len(tf_genes)}")
    print(f"Target genes            : {len(target_genes)}")
    print(f"Inference backend       : {tree_backend}")
    print(f"Edge-scoring methods    : {', '.join(methods)}"
          f"{'  (consensus)' if use_consensus else ''}")

    # pre-scale the whole matrix once for the linear (elasticnet) method
    need_enet = "elasticnet" in methods
    X_scaled_df = None
    if need_enet:
        scaler = StandardScaler()
        X_scaled_df = pd.DataFrame(scaler.fit_transform(X_bal.values),
                                   index=X_bal.index, columns=X_bal.columns)

    records = []            # one dict per (TF, target) edge
    for target in target_genes:
        regulators = [tf for tf in tf_genes if tf != target]
        Xr = X_bal[regulators].values
        yr = X_bal[target].values

        scores = {}
        if "tree" in methods:
            scores["w_tree"] = _tree_importance(tree_factory, Xr, yr)
        if "correlation" in methods:
            scores["w_corr"] = _correlation_importance(Xr, yr)
        if "mutual_info" in methods:
            scores["w_mi"] = _mutual_info_importance(Xr, yr)
        if "elasticnet" in methods:
            Xr_scaled = X_scaled_df[regulators].values
            scores["w_enet"] = _elasticnet_importance(Xr_scaled, yr)

        for i, reg in enumerate(regulators):
            rec = {"TF": reg, "target": target}
            for col, arr in scores.items():
                rec[col] = float(arr[i])
            records.append(rec)

    edge_df = pd.DataFrame.from_records(records)

    # ---- consensus weight = mean of globally min-max-normalised method scores
    method_cols = [c for c in ("w_tree", "w_corr", "w_mi", "w_enet")
                   if c in edge_df.columns]
    norm_cols = []
    for col in method_cols:
        ncol = col + "_norm"
        edge_df[ncol] = _minmax_col(edge_df[col].values)
        norm_cols.append(ncol)
    edge_df["weight"] = edge_df[norm_cols].mean(axis=1)

    # keep tidy column order and drop the intermediate *_norm helpers
    edge_df = edge_df[["TF", "target", "weight"] + method_cols]
    edge_df = edge_df.sort_values("weight", ascending=False).reset_index(drop=True)

    # only edges with a positive consensus weight are meaningful
    positive = edge_df[edge_df["weight"] > 0]
    top_edges = positive.head(C.GRN_EDGE_TOP_K).copy()

    # build directed weighted graph
    G = nx.DiGraph()
    for _, r in top_edges.iterrows():
        G.add_edge(r["TF"], r["target"], weight=float(r["weight"]))
    tf_set = set(tf_genes)
    for n in G.nodes():
        G.nodes[n]["is_TF"] = n in tf_set

    edge_df.to_csv(os.path.join(C.TABLE_DIR, "grn_edges.csv"), index=False)
    nx.write_graphml(G, os.path.join(C.MODEL_DIR, "grn_graph.graphml"))

    print(f"Inferred edges (total)  : {len(edge_df)}")
    print(f"Network kept (top edges): {G.number_of_edges()} edges, "
          f"{G.number_of_nodes()} nodes")
    print("Saved -> grn_edges.csv, grn_graph.graphml")
    return edge_df, top_edges, G, tf_genes


if __name__ == "__main__":
    run()
