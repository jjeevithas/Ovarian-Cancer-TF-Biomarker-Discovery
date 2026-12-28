"""
Streamlit Web Application
=========================

Interactive front end for the Deep-Learning Transcription-Factor Biomarker
Discovery pipeline (the Streamlit app specified in the project report).

It lets a user:
  * inspect the dataset, feature selection and CTGAN augmentation,
  * explore the reconstructed gene-regulatory network interactively,
  * browse the ranked TF biomarkers with PubMed + TRRUST evidence,
  * review classifier performance,
  * **predict** LMP vs Malignant on new samples using the already-trained model
    (no full pipeline re-run), and
  * (re)run the whole pipeline with custom settings and download every artefact.

Run with:
    streamlit run app.py
(from the project root, inside the virtual environment).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

SRC = os.path.join(os.path.dirname(os.path.abspath(__file__)), "src")
if SRC not in sys.path:
    sys.path.insert(0, SRC)

import config as C  # noqa: E402

st.set_page_config(
    page_title="Ovarian-Cancer TF Biomarker Discovery",
    page_icon="🧬",
    layout="wide",
)

FIG = C.FIG_DIR
TBL = C.TABLE_DIR
SUMMARY_PATH = os.path.join(C.RESULTS_DIR, "results_summary.json")


# --------------------------------------------------------------------------- #
# Small cached loaders
# --------------------------------------------------------------------------- #
@st.cache_data(show_spinner=False)
def load_summary(_mtime: float):
    if os.path.exists(SUMMARY_PATH):
        with open(SUMMARY_PATH) as fh:
            return json.load(fh)
    return None


@st.cache_data(show_spinner=False)
def load_table(name: str, _mtime: float):
    p = os.path.join(TBL, f"{name}.csv")
    if os.path.exists(p):
        return pd.read_csv(p)
    return None


def _mtime(path):
    return os.path.getmtime(path) if os.path.exists(path) else 0.0


def fig_path(name):
    p = os.path.join(FIG, name)
    return p if os.path.exists(p) else None


def show_fig(name, caption=None):
    p = fig_path(name)
    if p:
        st.image(p, caption=caption, use_container_width=True)
    else:
        st.info(f"Figure `{name}` not found — run the pipeline first.")


def download_if_exists(path, label, mime="application/octet-stream"):
    if os.path.exists(path):
        with open(path, "rb") as fh:
            st.download_button(label, fh.read(), file_name=os.path.basename(path),
                               mime=mime, use_container_width=True)
    else:
        st.caption(f"— {os.path.basename(path)} not available yet")


def interactive_grn(max_edges=200):
    """Render the GRN as an interactive pyvis network; fall back to the PNG."""
    graphml = os.path.join(C.MODEL_DIR, "grn_graph.graphml")
    if not os.path.exists(graphml):
        show_fig("05_gene_regulatory_network.png")
        return
    try:
        import networkx as nx
        from pyvis.network import Network
        import tempfile

        G = nx.read_graphml(graphml)
        # keep the strongest edges for a responsive layout
        edges = sorted(G.edges(data=True),
                       key=lambda e: e[2].get("weight", 0), reverse=True)[:max_edges]
        H = nx.DiGraph()
        H.add_edges_from((u, v, d) for u, v, d in edges)
        for n in H.nodes():
            H.nodes[n]["is_TF"] = G.nodes.get(n, {}).get("is_TF", False)

        net = Network(height="620px", width="100%", directed=True,
                      bgcolor="#ffffff", font_color="#222222")
        for n in H.nodes():
            is_tf = str(H.nodes[n].get("is_TF")).lower() in ("true", "1")
            net.add_node(
                n, label=n,
                color="#e15759" if is_tf else "#9fb4c7",
                size=10 + 3 * H.out_degree(n) if is_tf else 8,
                title=f"{'TF' if is_tf else 'target'}: {n}")
        for u, v, d in H.edges(data=True):
            net.add_edge(u, v, value=float(d.get("weight", 0.1)))
        net.barnes_hut(gravity=-8000, spring_length=110)

        with tempfile.NamedTemporaryFile("w", suffix=".html", delete=False,
                                         encoding="utf-8") as tmp:
            net.save_graph(tmp.name)
            html = open(tmp.name, encoding="utf-8").read()
        os.unlink(tmp.name)
        components.html(html, height=640, scrolling=True)
        st.caption("Red = transcription factor (size ∝ out-degree), "
                   "blue = target gene. Drag nodes to explore.")
    except Exception as exc:                                 # pragma: no cover
        st.warning(f"Interactive network unavailable ({exc}); showing static image.")
        show_fig("05_gene_regulatory_network.png")


# --------------------------------------------------------------------------- #
# Sidebar — device, run controls
# --------------------------------------------------------------------------- #
def sidebar():
    st.sidebar.title("🧬 TF Biomarker Discovery")
    device = C.get_torch_device()
    if device == "cuda":
        try:
            import torch
            gpu = torch.cuda.get_device_name(0)
        except Exception:
            gpu = "CUDA GPU"
        st.sidebar.success(f"Compute device: **GPU**\n\n{gpu}")
    else:
        st.sidebar.info("Compute device: **CPU** (no CUDA GPU detected)")

    st.sidebar.markdown("---")
    st.sidebar.subheader("Run the pipeline")
    st.sidebar.caption("Adjust settings, then run end-to-end. Uses the real "
                       "GSE9891 data in `data/raw/` (synthetic fallback if absent).")

    cfg = {}
    cfg["SELECT_TOP_K"] = st.sidebar.slider("Selected genes", 100, 1000,
                                            int(C.SELECT_TOP_K), 50)
    cfg["CTGAN_N_SYNTHETIC"] = st.sidebar.slider("Synthetic LMP profiles", 100, 400,
                                                 int(C.CTGAN_N_SYNTHETIC), 25)
    cfg["CTGAN_EPOCHS"] = st.sidebar.slider("CTGAN epochs", 50, 500,
                                            int(C.CTGAN_EPOCHS), 50)
    cfg["GRN_TOP_TARGETS"] = st.sidebar.slider("GRN target genes", 50, 300,
                                               int(C.GRN_TOP_TARGETS), 25)
    cfg["GRN_EDGE_TOP_K"] = st.sidebar.slider("GRN edges kept", 100, 500,
                                              int(C.GRN_EDGE_TOP_K), 50)
    cfg["TOP_TF_BIOMARKERS"] = st.sidebar.slider("Top TF biomarkers", 10, 30,
                                                 int(C.TOP_TF_BIOMARKERS), 1)
    cfg["GRN_USE_CONSENSUS"] = st.sidebar.checkbox(
        "Consensus GRN (4 methods)", value=bool(C.GRN_USE_CONSENSUS))

    run = st.sidebar.button("▶ Run full pipeline", type="primary",
                            use_container_width=True)
    st.sidebar.markdown("---")
    st.sidebar.caption("A full GPU run takes a few minutes. The page shows the "
                       "most recent saved results until a new run finishes.")
    return cfg, run


def run_pipeline(cfg):
    for k, v in cfg.items():
        setattr(C, k, v)
    import importlib
    import run_pipeline as rp
    importlib.reload(rp)
    with st.spinner("Running the full pipeline… this can take a few minutes."):
        rp.main()
    load_summary.clear()
    load_table.clear()
    st.success("Pipeline complete — results refreshed below.")


# --------------------------------------------------------------------------- #
# Tabs
# --------------------------------------------------------------------------- #
def tab_overview(summary):
    st.subheader("Project overview")
    st.markdown(
        "An interpretable **deep-learning pipeline** that discovers "
        "**transcription-factor (TF) biomarkers** for ovarian cancer from the "
        "public **GSE9891** gene-expression dataset: preprocessing → feature "
        "selection → **CTGAN** class rebalancing → **consensus gene-regulatory-"
        "network** reconstruction → **TRRUST** + **PubMed** validation → "
        "deep-neural-network classification.")
    if not summary:
        st.warning("No results yet. Click **Run full pipeline** in the sidebar.")
        return
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Best model", summary["best_model"])
    c2.metric("Best CV accuracy", f"{summary['best_cv_accuracy']*100:.2f}%",
              delta=f"target {summary['target_accuracy']*100:.0f}%")
    c3.metric("ROC-AUC", f"{summary['best_roc_auc']:.3f}")
    c4.metric(">95% target", "MET ✅" if summary["target_met"] else "NOT MET ❌")

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Data source", "GSE9891" if "GSE9891" in summary["data_source"]
              else "Synthetic")
    c2.metric("Genes selected", summary["n_genes_selected"])
    c3.metric("GRN edges", summary["n_grn_edges_network"])
    c4.metric("TRRUST-validated",
              f"{summary.get('trrust_edges_validated', 0)}/"
              f"{summary.get('trrust_checkable_edges', 0)}")
    st.markdown("**Top TF biomarkers:** " +
                ", ".join(f"`{t}`" for t in summary["top_tf_biomarkers"][:12]))


def tab_data(summary):
    st.subheader("Data & preprocessing")
    if summary:
        st.write(f"**Source:** {summary['data_source']} — "
                 f"{summary['n_samples_raw']} samples × "
                 f"{summary['n_genes_raw']} genes. "
                 f"Raw class counts: {summary['class_counts_raw']} → "
                 f"balanced: {summary['class_counts_balanced']}.")
    show_fig("01_class_distribution.png",
             "Class balance before and after CTGAN augmentation")


def tab_features(summary):
    st.subheader("Feature selection")
    show_fig("02_feature_importance.png",
             "Top informative genes (green = transcription factor)")
    df = load_table("feature_scores", _mtime(os.path.join(TBL, "feature_scores.csv")))
    if df is not None:
        st.dataframe(df.head(50), use_container_width=True, height=300)


def tab_ctgan(summary):
    st.subheader("CTGAN synthetic augmentation")
    if summary:
        st.write(f"Generated **{summary['n_synthetic_LMP']}** synthetic LMP "
                 f"profiles; **{summary['ctgan_ks_fraction_similar']*100:.1f}%** of "
                 f"features are statistically indistinguishable from real LMP "
                 f"(KS-test p>0.05).")
    c1, c2 = st.columns(2)
    with c1:
        show_fig("04_ctgan_quality.png", "CTGAN quality (KS-test)")
    with c2:
        show_fig("03_pca_samples.png", "PCA: real + synthetic samples")


def tab_grn(summary):
    st.subheader("Gene regulatory network")
    if summary and summary.get("grn_consensus"):
        st.caption("Edges scored by a **consensus** of: " +
                   ", ".join(summary.get("grn_methods", [])))
    interactive_grn()
    df = load_table("grn_edges", _mtime(os.path.join(TBL, "grn_edges.csv")))
    if df is not None:
        with st.expander("Show inferred edge table (top 500)"):
            st.dataframe(df.head(500), use_container_width=True, height=350)


def tab_ranking(summary):
    st.subheader("Ranked TF biomarkers")
    c1, c2 = st.columns([1, 1])
    with c1:
        show_fig("06_tf_biomarker_ranking.png", "Composite biomarker score")
    with c2:
        show_fig("11_biomarker_heatmap.png", "Expression heatmap of top TFs")
    df = load_table("tf_biomarker_ranking",
                    _mtime(os.path.join(TBL, "tf_biomarker_ranking.csv")))
    if df is not None:
        st.dataframe(df, use_container_width=True, height=350)


def tab_validation(summary):
    st.subheader("Biological validation")
    st.markdown("**PubMed literature evidence** — "
                "`\"<TF>\" AND \"ovarian cancer\"`")
    c1, c2 = st.columns([1, 1])
    with c1:
        show_fig("07_pubmed_validation.png", "PubMed hits per TF")
    pub = load_table("pubmed_validation",
                     _mtime(os.path.join(TBL, "pubmed_validation.csv")))
    with c2:
        if pub is not None:
            st.dataframe(pub, use_container_width=True, height=320)
    st.markdown("---")
    st.markdown("**TRRUST v2 edge validation** — predicted TF→target edges "
                "cross-checked against a curated regulatory database")
    if summary:
        st.write(f"Confirmed **{summary.get('trrust_edges_validated', 0)}** of "
                 f"**{summary.get('trrust_checkable_edges', 0)}** checkable edges "
                 f"({summary.get('trrust_validation_precision', 0)*100:.1f}% "
                 f"precision).")
    c1, c2 = st.columns([1, 1])
    with c1:
        show_fig("12_trrust_validation.png", "TRRUST validation of GRN edges")
    tr = load_table("trrust_validation",
                    _mtime(os.path.join(TBL, "trrust_validation.csv")))
    with c2:
        if tr is not None and not tr.empty:
            confirmed = tr[tr["in_trrust"]] if "in_trrust" in tr.columns else tr
            st.write("Confirmed edges:")
            st.dataframe(confirmed if not confirmed.empty else tr,
                         use_container_width=True, height=320)


def tab_classification(summary):
    st.subheader("Classification & evaluation")
    df = load_table("classification_metrics",
                    _mtime(os.path.join(TBL, "classification_metrics.csv")))
    if df is not None:
        st.dataframe(df.style.format(precision=4), use_container_width=True)
    c1, c2, c3 = st.columns(3)
    with c1:
        show_fig("08_confusion_matrix.png", "Confusion matrix")
    with c2:
        show_fig("09_roc_curves.png", "ROC curves")
    with c3:
        show_fig("10_model_comparison.png", "Model comparison")


def _accuracy_block(preds, true_labels):
    """Attach true_class + show accuracy metrics when ground truth is available."""
    tl = true_labels.reindex(preds["sample"].values)
    truth = np.where(tl.astype(str).str.upper().str.startswith("LMP"),
                     C.CLASS_MINORITY, C.CLASS_MAJORITY)
    mask = tl.notna().values
    if mask.any():
        preds["true_class"] = truth
        acc = float((preds["predicted_class"].values[mask] == truth[mask]).mean())
        c1, c2 = st.columns(2)
        c1.metric("Labelled samples", int(mask.sum()))
        c2.metric("Accuracy vs labels", f"{acc*100:.2f}%")


def tab_predict(summary):
    st.subheader("Predict — use the trained model (no full run)")
    import predict as P

    if not os.path.exists(os.path.join(C.MODEL_DIR, "best_classifier.pkl")):
        st.warning("No trained model found yet. Run the pipeline once "
                   "(sidebar ▶) to create `best_classifier.pkl`, then predict here.")
        return

    st.caption("Loads `results/models/best_classifier.pkl` and classifies samples "
               "as **LMP** or **Malignant** — fast, no pipeline re-run.")
    mode = st.radio("Input source",
                    ["Real samples on disk (demo)", "Upload expression CSV"],
                    horizontal=True)

    df_in, normalize = None, True
    if mode.startswith("Upload"):
        st.markdown("CSV format: **rows = samples, columns = gene symbols, "
                    "first column = sample IDs**. A `label`/`class`/`type` column "
                    "is optional (used only to score accuracy).")
        up = st.file_uploader("Expression CSV", type=["csv"])
        normalize = not st.checkbox(
            "My CSV is already log2 + z-score normalised", value=False)
        if up is not None:
            df_in = pd.read_csv(up, index_col=0)
            st.caption(f"Loaded {df_in.shape[0]} rows × {df_in.shape[1]} columns.")

    if not st.button("🔮 Predict", type="primary"):
        return

    try:
        model = P.load_model()
        feats = P.load_feature_genes()
    except Exception as exc:
        st.error(str(exc))
        return

    true_labels = None
    if mode.startswith("Upload"):
        if df_in is None:
            st.warning("Please upload a CSV first.")
            return
        X, true_labels, info = P.prepare_input(df_in, feats, normalize=normalize)
        st.info(f"{info['n_features_matched']}/{info['n_features_expected']} model "
                f"genes matched · {info['n_features_missing']} missing (filled with 0)"
                + (f" · examples: {', '.join(info['missing_examples'])}"
                   if info['n_features_missing'] else ""))
    else:
        sel = os.path.join(C.PROCESSED_DIR, "expression_selected.csv")
        if not os.path.exists(sel):
            st.warning("Demo data not found — run the pipeline once.")
            return
        X = pd.read_csv(sel, index_col=0).reindex(columns=feats).fillna(0.0)
        lab = os.path.join(C.PROCESSED_DIR, "labels.csv")
        if os.path.exists(lab):
            true_labels = pd.read_csv(lab, index_col=0).iloc[:, 0]

    preds = P.predict(model, X)
    st.success(f"Predicted {len(preds)} samples with "
               f"{type(model).__name__}.")
    if true_labels is not None:
        _accuracy_block(preds, true_labels)

    c1, c2 = st.columns([1, 2])
    with c1:
        st.markdown("**Predicted class distribution**")
        st.bar_chart(preds["predicted_class"].value_counts())
    with c2:
        st.markdown("**Per-sample predictions**")
        st.dataframe(preds, use_container_width=True, height=360)
    st.download_button("⬇ Download predictions (.csv)",
                       preds.to_csv(index=False).encode("utf-8"),
                       file_name="predictions.csv", mime="text/csv")


def tab_downloads():
    st.subheader("Downloads")
    st.markdown("**Result tables & network**")
    c1, c2, c3 = st.columns(3)
    with c1:
        download_if_exists(os.path.join(TBL, "tf_biomarker_ranking.csv"),
                           "⬇ TF ranking (.csv)", "text/csv")
        download_if_exists(os.path.join(TBL, "classification_metrics.csv"),
                           "⬇ Metrics (.csv)", "text/csv")
    with c2:
        download_if_exists(os.path.join(TBL, "grn_edges.csv"),
                           "⬇ GRN edges (.csv)", "text/csv")
        download_if_exists(os.path.join(TBL, "trrust_validation.csv"),
                           "⬇ TRRUST validation (.csv)", "text/csv")
    with c3:
        download_if_exists(os.path.join(C.MODEL_DIR, "grn_graph.graphml"),
                           "⬇ Network (.graphml)", "application/xml")
        download_if_exists(os.path.join(TBL, "pubmed_validation.csv"),
                           "⬇ PubMed (.csv)", "text/csv")
        download_if_exists(os.path.join(TBL, "predictions.csv"),
                           "⬇ Predictions (.csv)", "text/csv")


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
def main():
    cfg, run = sidebar()
    if run:
        run_pipeline(cfg)

    summary = load_summary(_mtime(SUMMARY_PATH))

    st.title("Deep-Learning TF-Based Ovarian-Cancer Biomarker Discovery")
    st.caption("GSE9891 · CTGAN · Consensus GRN · TRRUST + PubMed validation · "
               "Deep neural network")

    tabs = st.tabs([
        "Overview", "Data", "Feature selection", "CTGAN", "GRN",
        "TF ranking", "Validation", "Classification", "Predict", "Downloads"])
    with tabs[0]:
        tab_overview(summary)
    with tabs[1]:
        tab_data(summary)
    with tabs[2]:
        tab_features(summary)
    with tabs[3]:
        tab_ctgan(summary)
    with tabs[4]:
        tab_grn(summary)
    with tabs[5]:
        tab_ranking(summary)
    with tabs[6]:
        tab_validation(summary)
    with tabs[7]:
        tab_classification(summary)
    with tabs[8]:
        tab_predict(summary)
    with tabs[9]:
        tab_downloads()


if __name__ == "__main__":
    main()
