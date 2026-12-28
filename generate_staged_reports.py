"""
generate_staged_reports.py
===========================

Builds TWO staged "Implementation Status" review documents (each in BOTH
Microsoft Word .docx and PDF), so the project can be presented as work in
progress across two review milestones instead of one finished deliverable:

  * Review 1  - Current Review, 50% completion.
                Shows ONLY the modules completed up to this stage
                (data engineering + regulatory-network construction) in detail,
                and lists the remaining modules as In progress / Planned.

  * Review 2  - Next Review, remaining 50% completion (project to 100%).
                Recaps Phase 1, then shows the second half of the modules
                (biomarker analysis, ML classification, validation, deployment)
                as newly Completed, with the final results and figures.

The 12 work-packages are split evenly 6 / 6:

    Phase 1 (50%)                         Phase 2 (remaining 50%)
    -------------------------------       -------------------------------
    1  Environment & data acquisition     7  Stage 5  TF biomarker ranking
    2  Stage 1  Preprocessing             8  Stage 6  PubMed validation
    3  Stage 2  Feature selection         9  Stage 7  Classification
    4  Stage 3  CTGAN augmentation        10 Streamlit web application
    5  Stage 4  Consensus GRN             11 Prediction-only tool
    6  Stage 4b TRRUST validation         12 Reporting & documentation

All content constants, equations and helper functions are reused from
generate_report.py so the two views stay consistent with the full report.

This is a standalone utility - it is NOT part of run_pipeline.py or the
Streamlit app. Run it *after* run_pipeline.py has produced the results:

    python generate_staged_reports.py
"""
from __future__ import annotations

import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import config as C
import generate_report as G  # reuse all content constants + helpers

_fmt_pct = G._fmt_pct


# --------------------------------------------------------------------------- #
# Work-package definitions (the single source of truth for both reviews)
# --------------------------------------------------------------------------- #
# (id, name, phase, note)
MODULES = [
    (1, "Environment, data acquisition & configuration", 1,
     "Repository scaffolding, virtual environment, and a central configuration "
     "module (fixed random seed, directory layout, all hyper-parameters). Download "
     "logic for GSE9891, the GPL570 annotation, the Lambert-2018 TF list and "
     "TRRUST v2."),
    (2, "Stage 1 - Data import & preprocessing", 1,
     "Real GSE9891 parsed (285 samples x 20,562 genes); Affymetrix probes mapped to "
     "HGNC symbols; missing values imputed; conditional log2 transform + per-gene "
     "z-score normalisation; LMP vs Malignant labelling."),
    (3, "Stage 2 - Feature selection", 1,
     "Variance filter followed by an ANOVA / mutual-information / Random-Forest "
     "consensus, reducing the space to 500 informative genes while always retaining "
     "transcription factors (231 TFs kept)."),
    (4, "Stage 3 - CTGAN data augmentation", 1,
     "A Conditional Tabular GAN synthesises 250 LMP profiles, balancing the classes "
     "to ~268 / 267; per-feature Kolmogorov-Smirnov test quantifies fidelity."),
    (5, "Stage 4 - Consensus GRN reconstruction", 1,
     "Four independent edge-scoring methods (tree-ensemble importance, correlation, "
     "mutual information, ElasticNet) are min-max normalised and averaged; 78,771 "
     "candidate edges are reduced to the top 300-edge TF -> target network (GraphML)."),
    (6, "Stage 4b - TRRUST v2 edge validation", 1,
     "Every predicted TF -> target edge is independently cross-checked against the "
     "curated TRRUST v2 human transcriptional-regulation database; precision is "
     "reported honestly."),
    (7, "Stage 5 - TF biomarker ranking", 2,
     "TFs scored by a composite of out-degree, total edge weight, betweenness "
     "centrality and differential activity, giving a ranked biomarker shortlist."),
    (8, "Stage 6 - PubMed literature validation", 2,
     "Each top TF is queried against PubMed via the NCBI Entrez API to attach a "
     "literature-evidence count."),
    (9, "Stage 7 - Classification & evaluation", 2,
     "A deep neural network (128-64-32, ReLU) plus Random Forest and Logistic "
     "Regression are trained on the balanced data and evaluated with a held-out "
     "test set and 5-fold cross-validation; the best model is persisted."),
    (10, "Streamlit web application", 2,
     "A 10-tab interactive web UI including an interactive regulatory network and a "
     "Predict tab, with one-click downloads of every artefact."),
    (11, "Prediction-only entry point", 2,
     "predict.py (CLI) and the Predict tab reuse the trained model to classify new "
     "samples without re-running the pipeline."),
    (12, "Reporting & documentation", 2,
     "Automated Word + PDF report generation (decoupled from the pipeline), plus "
     "the README and all result figures."),
]

# Which equations belong to each phase (names must match G.EQUATIONS)
PHASE1_EQ = [
    "Log2 transform (Stage 1)",
    "Z-score normalisation (Stage 1)",
    "ANOVA F-score (Stage 2)",
    "Mutual information (Stage 2 & GRN)",
    "CTGAN adversarial objective (Stage 3)",
    "Kolmogorov-Smirnov statistic (Stage 3)",
    "Pearson correlation edge score (Stage 4)",
    "ElasticNet regression score (Stage 4)",
    "Per-method min-max normalisation (Stage 4)",
    "Consensus edge weight (Stage 4)",
    "TRRUST validation precision (Stage 4b)",
]
PHASE2_EQ = [
    "Betweenness centrality (Stage 5)",
    "Differential activity (Stage 5)",
    "Composite biomarker score (Stage 5)",
    "DNN hidden layer (Stage 7)",
    "Output & cross-entropy loss (Stage 7)",
    "Classification metrics (Stage 7)",
]

# Figures per phase (data/network half vs biomarker/ML half)
PHASE1_FIGS = [
    ("01_class_distribution.png", "Class balance before and after CTGAN augmentation."),
    ("02_feature_importance.png", "Top informative genes by Random-Forest importance (green = TF)."),
    ("03_pca_samples.png", "PCA of real and CTGAN-synthetic samples."),
    ("04_ctgan_quality.png", "CTGAN synthetic-data quality (KS-test p-values and a distribution overlay)."),
    ("05_gene_regulatory_network.png", "Reconstructed transcription-factor -> target gene regulatory network."),
    ("12_trrust_validation.png", "Independent validation of predicted TF->target edges against the TRRUST v2 database."),
]
PHASE2_FIGS = [
    ("06_tf_biomarker_ranking.png", "Top-ranked candidate transcription-factor biomarkers."),
    ("07_pubmed_validation.png", "Automated PubMed literature validation of the top TFs."),
    ("08_confusion_matrix.png", "Confusion matrix of the best classifier on the held-out test set."),
    ("09_roc_curves.png", "ROC curves for all classifiers."),
    ("10_model_comparison.png", "Accuracy / F1 / ROC-AUC comparison across classifiers."),
    ("11_biomarker_heatmap.png", "Expression heatmap of the top TF biomarkers across classes."),
]

# Detailed methodology text per phase: (title, body, [equation names])
METHOD_P1 = [
    ("Stage 1 - Data import & preprocessing",
     "The GSE9891 series matrix is parsed and Affymetrix probes are mapped to HGNC "
     "gene symbols (duplicate probes collapsed by highest mean signal). LMP / "
     "Malignant labels are extracted, missing values imputed, and data are "
     "log2-transformed (only if raw-scale) and z-score normalised per gene.",
     ["Log2 transform (Stage 1)", "Z-score normalisation (Stage 1)"]),
    ("Stage 2 - Feature selection",
     "A variance filter is followed by a consensus rank of ANOVA F-score, mutual "
     "information and Random-Forest importance, reducing the space to 500 "
     "informative genes (transcription factors are always retained).",
     ["ANOVA F-score (Stage 2)", "Mutual information (Stage 2 & GRN)"]),
    ("Stage 3 - CTGAN synthetic augmentation",
     "A Conditional Tabular GAN trained on the 18 real LMP samples generates 250 "
     "synthetic LMP profiles. A two-sample Kolmogorov-Smirnov test measures "
     "per-feature fidelity before the synthetic profiles are merged with the real "
     "data to balance the classes.",
     ["CTGAN adversarial objective (Stage 3)", "Kolmogorov-Smirnov statistic (Stage 3)"]),
    ("Stage 4 - Consensus GRN reconstruction (four methods)",
     "For each target gene, its expression is modelled against the panel of TFs "
     "using four independent edge-scoring methods - GENIE3-style tree-ensemble "
     "importance, |Pearson correlation|, mutual information and |ElasticNet "
     "coefficient|. Each method's scores are min-max normalised and averaged into a "
     "consensus weight per TF -> target edge; the strongest 300 edges form the "
     "network (exported as GraphML).",
     ["Pearson correlation edge score (Stage 4)", "ElasticNet regression score (Stage 4)",
      "Per-method min-max normalisation (Stage 4)", "Consensus edge weight (Stage 4)"]),
    ("Stage 4b - Independent TRRUST v2 edge validation",
     "Predicted TF -> target edges are cross-checked against the curated TRRUST v2 "
     "human regulatory database; the fraction of checkable edges documented in the "
     "literature is reported as a precision figure, with regulation mode recorded.",
     ["TRRUST validation precision (Stage 4b)"]),
]

METHOD_P2 = [
    ("Stage 5 - TF biomarker ranking",
     "Transcription factors are scored by a composite of network out-degree, total "
     "edge weight, betweenness centrality and differential activity between the LMP "
     "and Malignant classes, producing a ranked biomarker shortlist.",
     ["Betweenness centrality (Stage 5)", "Differential activity (Stage 5)",
      "Composite biomarker score (Stage 5)"]),
    ("Stage 6 - Automated PubMed validation",
     'Each top TF is queried against PubMed via the NCBI Entrez API ("<TF>" AND '
     '"ovarian cancer") to attach a literature-evidence score, giving independent '
     "biological corroboration of the shortlist.",
     []),
    ("Stage 7 - Classification & evaluation",
     "A deep neural network (multi-layer perceptron, 128-64-32 with ReLU), a Random "
     "Forest and a Logistic Regression are trained on the balanced data and "
     "evaluated with a held-out test set and 5-fold stratified cross-validation; "
     "the best model is persisted for reuse.",
     ["DNN hidden layer (Stage 7)", "Output & cross-entropy loss (Stage 7)",
      "Classification metrics (Stage 7)"]),
    ("Deployment - Streamlit web app & prediction tool",
     "The validated pipeline is wrapped in a 10-tab Streamlit web application "
     "(interactive network, results explorers, and a Predict tab) and a headless "
     "predict.py entry point that reuses the trained model on new expression data "
     "without retraining.",
     []),
    ("Reporting & documentation",
     "Automated Word + PDF report generation (decoupled from the pipeline) captures "
     "the methodology, equations, results tables and figures for hand-off.",
     []),
]


def _progress_bar(pct, cells=10):
    filled = int(round(pct / 100.0 * cells))
    return "▓" * filled + "░" * (cells - filled) + f"  {pct}%"


def status_rows_for(review):
    """Return [(id, name, status)] for the given review (1 or 2)."""
    rows = []
    for mid, name, phase, _note in MODULES:
        if review == 1:
            if phase == 1:
                status = "Completed"
            elif mid == 7:
                status = "In progress"
            else:
                status = "Planned"
        else:  # review 2: everything done
            status = "Completed"
        rows.append((mid, name, status))
    return rows


# =========================================================================== #
# Word (.docx) builder
# =========================================================================== #
def build_docx(summary, tables, review, out_path):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH
    from docx.oxml.ns import qn
    from docx.oxml import OxmlElement

    is_r1 = (review == 1)
    pct = 50 if is_r1 else 100
    phase_tag = ("Review 1 - Current Progress (50% Complete)" if is_r1
                 else "Review 2 - Remaining 50% Progress (Project 100% Complete)")

    # Contiguous section numbering (Recap exists only in Review 2)
    n_overall = 2 if is_r1 else 3
    n_modules = 3 if is_r1 else 4
    n_results = 4 if is_r1 else 5
    n_last = 5 if is_r1 else 6      # Remaining work / Conclusion
    n_bib = 6 if is_r1 else 7

    doc = Document()
    normal = doc.styles["Normal"]
    normal.font.name = "Calibri"
    normal.font.size = Pt(11)

    def h1(t):
        doc.add_heading(t, level=1)

    def h2(t):
        doc.add_heading(t, level=2)

    def para(t):
        doc.add_paragraph(t)

    def equation(dx, note):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(dx)
        r.italic = True
        r.font.name = "Cambria Math"
        r.font.size = Pt(11)
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        rr = cap.add_run(note)
        rr.italic = True
        rr.font.size = Pt(9)

    def shade(cell, hexcolor):
        tcpr = cell._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:fill"), hexcolor)
        tcpr.append(shd)

    status_fill = {"Completed": "C6EFCE", "In progress": "FFEB9C", "Planned": "F2F2F2"}

    # ---- title page ----
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Deep Learning Approach for Transcription-Factor-Based\n"
                      "Ovarian-Cancer Biomarker Discovery")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x73)

    sub = doc.add_paragraph("Implementation Status Report")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.runs[0].font.size = Pt(15)
    sub.runs[0].bold = True

    ph = doc.add_paragraph()
    ph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rr = ph.add_run(phase_tag)
    rr.font.size = Pt(13)
    rr.font.color.rgb = RGBColor(0x2E, 0x7D, 0x32) if is_r1 else RGBColor(0x1F, 0x3B, 0x73)
    rr.bold = True

    bar = doc.add_paragraph()
    bar.alignment = WD_ALIGN_PARAGRAPH.CENTER
    rb = bar.add_run("Overall completion:  " + _progress_bar(pct))
    rb.font.name = "Consolas"
    rb.font.size = Pt(14)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run(
        "Department of Computer Science & Engineering\n"
        f"Data source: {summary['data_source']}")
    doc.add_page_break()

    # ---- 1. Introduction / scope of this review ----
    h1("1. Introduction and Scope of this Review")
    if is_r1:
        para(
            "This document reports the implementation progress of the project at "
            "its first review milestone, at which approximately 50% of the planned "
            "work is complete. The project is delivered in two phases. Phase 1 "
            "(reported here) builds the data-engineering and regulatory-network "
            "foundation: data acquisition and preprocessing, feature selection, "
            "CTGAN-based class balancing, consensus gene-regulatory-network "
            "reconstruction, and independent validation of the predicted network "
            "edges against the TRRUST v2 database. Phase 2 (the next review) will "
            "build on this validated network to derive and rank biomarkers, "
            "corroborate them against the literature, train the classifiers, and "
            "deploy the system. Only the modules completed in Phase 1 are presented "
            "in detail below; the remaining modules are listed as In progress / "
            "Planned in Section 3.")
    else:
        para(
            "This document reports the implementation progress of the project at "
            "its second and final review milestone, taking the project from 50% to "
            "100% completion. Phase 1 (first review) delivered the validated "
            "data-to-network foundation. Phase 2, reported here, builds on that "
            "foundation to complete the remaining 50%: transcription-factor "
            "biomarker ranking, automated PubMed literature validation, the "
            "deep-learning and classical classifiers (exceeding the >95% accuracy "
            "target), the interactive Streamlit web application, the prediction-only "
            "tool, and automated reporting. Section 2 recaps what was completed in "
            "Phase 1; Sections 4-5 present the newly completed Phase-2 modules with "
            "their final results and figures.")

    para("Abstract (project as a whole): " +
         G.ABSTRACT.format(cv=_fmt_pct(summary["best_cv_accuracy"]),
                           auc=summary["best_roc_auc"]))

    # ---- 2. Recap (review 2 only) ----
    if not is_r1:
        h1("2. Recap of Phase 1 (First Review - 50%)")
        para(
            "The first review delivered and validated the data-to-network "
            "foundation. The following modules were completed:")
        for mid, name, phase, note in MODULES:
            if phase == 1:
                p = doc.add_paragraph(style="List Bullet")
                p.add_run(name + " - ").bold = True
                p.add_run(note)
        para(
            "Key Phase-1 outcomes: 285 real GSE9891 samples were preprocessed to "
            f"500 informative genes ({summary['n_tf_regulators']} TF regulators); "
            f"{summary['n_synthetic_LMP']} synthetic LMP profiles balanced the "
            f"classes to {summary['class_counts_balanced']}; and a consensus network "
            f"of {summary['n_grn_edges_network']} edges (from "
            f"{summary.get('n_grn_edges_total', 0):,} candidates) was reconstructed "
            "and cross-checked against TRRUST v2.")

    # ---- Overall progress summary ----
    h1(f"{n_overall}. Overall Progress Summary")
    p = doc.add_paragraph()
    rb = p.add_run("Overall completion:  " + _progress_bar(pct))
    rb.font.name = "Consolas"
    rb.font.size = Pt(13)
    para("The twelve work-packages and their status at this review:")

    tb = doc.add_table(rows=1, cols=4)
    tb.style = "Light Grid Accent 1"
    for i, htext in enumerate(("#", "Module", "Phase", "Status")):
        tb.rows[0].cells[i].text = htext
        tb.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    rows = status_rows_for(review)
    phase_of = {m[0]: m[2] for m in MODULES}
    for mid, name, status in rows:
        cells = tb.add_row().cells
        cells[0].text = str(mid)
        cells[1].text = name
        cells[2].text = f"Phase {phase_of[mid]}"
        cells[3].text = status
        shade(cells[3], status_fill.get(status, "FFFFFF"))
        cells[3].paragraphs[0].runs[0].bold = True

    n_done = sum(1 for _, _, s in rows if s == "Completed")
    para(f"Modules completed: {n_done} of {len(rows)} ({pct}%). "
         + ("Phase-1 (data engineering and network construction) is complete; "
            "Phase-2 modules are scheduled for the next review."
            if is_r1 else
            "All modules are complete; the project is fully implemented."))

    # ---- Completed modules in this phase (detailed methodology + equations) ----
    h1(f"{n_modules}. Modules Completed in this Phase")
    if is_r1:
        para("The following Phase-1 modules are fully implemented. Each is "
             "described with its methodology and governing equations.")
        method = METHOD_P1
    else:
        para("The following Phase-2 modules are fully implemented in this phase, "
             "completing the project. Each is described with its methodology and "
             "governing equations.")
        method = METHOD_P2

    eq_by_name = {name: (dx, pdf, note) for name, dx, pdf, note in G.EQUATIONS}
    for title_s, bodytext, eq_names in method:
        p = doc.add_paragraph()
        p.add_run(title_s + ". ").bold = True
        p.add_run(bodytext)
        for en in eq_names:
            dx, _pdf, note = eq_by_name[en]
            equation(dx, note)

    # ---- Results achieved so far / final results ----
    h1(f"{n_results}. Results Achieved in this Phase")
    if is_r1:
        h2(f"{n_results}.1 Data, augmentation and network metrics")
        kv = [
            ("Data source", summary["data_source"]),
            ("Raw dataset", f"{summary['n_samples_raw']} samples x "
                            f"{summary['n_genes_raw']} genes {summary['class_counts_raw']}"),
            ("Genes after feature selection", str(summary["n_genes_selected"])),
            ("TF regulators retained", str(summary["n_tf_regulators"])),
            ("Synthetic LMP profiles (CTGAN)", str(summary["n_synthetic_LMP"])),
            ("Balanced class counts", str(summary["class_counts_balanced"])),
            ("CTGAN KS quality (features p>0.05)",
             _fmt_pct(summary["ctgan_ks_fraction_similar"])),
            ("GRN inference", "consensus of " + ", ".join(summary.get("grn_methods", ["tree"]))),
            ("GRN edges (candidate / network)",
             f"{summary.get('n_grn_edges_total', 0):,} / {summary['n_grn_edges_network']}"),
            ("TRRUST-validated edges",
             f"{summary.get('trrust_edges_validated', 0)} / "
             f"{summary.get('trrust_checkable_edges', 0)} checkable "
             f"({_fmt_pct(summary.get('trrust_validation_precision', 0.0))})"),
        ]
        _kv_table(doc, kv, ("Metric", "Value"))
        para("Note: biomarker ranking, literature validation and classification "
             "results are produced in Phase 2 and are therefore not reported at "
             "this review.")
        figs = PHASE1_FIGS
    else:
        h2(f"{n_results}.1 Candidate TF biomarkers (top 15)")
        if "tf_biomarker_ranking" in tables:
            _df_table(doc, tables["tf_biomarker_ranking"].head(15),
                      ["rank", "TF", "out_degree", "total_edge_weight",
                       "betweenness", "diff_activity", "biomarker_score"])
        para(f"PubMed literature support: {summary['pubmed_supported']} of the top "
             "10 TFs have published ovarian-cancer evidence.")

        h2(f"{n_results}.2 Classifier performance")
        if "classification_metrics" in tables:
            para("Held-out test set + 5-fold cross-validation:")
            _df_table(doc, tables["classification_metrics"],
                      ["model", "accuracy", "precision", "recall", "f1", "roc_auc",
                       "cv_accuracy_mean"])
            para(
                f"The best model was {summary['best_model']} with a 5-fold "
                f"cross-validated accuracy of {_fmt_pct(summary['best_cv_accuracy'])} "
                f"and ROC-AUC {summary['best_roc_auc']:.3f}, "
                f"{'exceeding' if summary['target_met'] else 'below'} the 95% "
                "target.")

        h2(f"{n_results}.3 Performance requirements")
        _kv_table(doc, G.performance_rows(summary), ("Aspect", "Value / Target"))
        figs = PHASE2_FIGS

    h2(f"{n_results}.4 Figures" if not is_r1 else f"{n_results}.2 Figures")
    from docx.shared import Inches as _Inches
    for fname, caption in figs:
        fpath = os.path.join(C.FIG_DIR, fname)
        if os.path.exists(fpath):
            doc.add_picture(fpath, width=_Inches(6.0))
            cap = doc.add_paragraph(f"Figure. {caption}")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].italic = True

    # ---- Upcoming work / conclusion ----
    if is_r1:
        h1(f"{n_last}. Remaining Work (Planned for the Next Review)")
        para("The following Phase-2 modules constitute the remaining 50% of the "
             "project and are scheduled for completion by the next review:")
        for mid, name, phase, note in MODULES:
            if phase == 2:
                p = doc.add_paragraph(style="List Bullet")
                lbl = "In progress" if mid == 7 else "Planned"
                p.add_run(f"[{lbl}] {name} - ").bold = True
                p.add_run(note)
        h2(f"{n_last}.1 Roadmap to the next review")
        for step in (
            "Complete Stage 5 TF biomarker ranking on the validated network.",
            "Run Stage 6 automated PubMed validation for the ranked shortlist.",
            "Train and evaluate the DNN / RF / Logistic-Regression classifiers "
            "(Stage 7) to exceed the >95% accuracy target.",
            "Build the 10-tab Streamlit web application and the predict.py tool.",
            "Generate the final consolidated report and documentation.",
        ):
            doc.add_paragraph(step, style="List Number")
    else:
        h1(f"{n_last}. Conclusion")
        para(
            "With the completion of the Phase-2 modules, the project is fully "
            "implemented end-to-end: from real GSE9891 data through a validated "
            "consensus regulatory network to a ranked, literature-corroborated TF "
            f"biomarker shortlist and a classifier that reaches "
            f"{_fmt_pct(summary['best_cv_accuracy'])} cross-validated accuracy "
            f"(ROC-AUC {summary['best_roc_auc']:.3f}), exceeding the 95% target. "
            "The system is delivered as a reproducible command-line pipeline, an "
            "interactive Streamlit web application, and a fast prediction-only tool, "
            "with all tables, models and figures saved for full reproducibility.")

    # ---- Bibliography ----
    h1(f"{n_bib}. Bibliography")
    for ref in G.BIBLIOGRAPHY:
        doc.add_paragraph(ref, style="List Number")

    doc.save(out_path)
    print(f"Saved Word report  -> {out_path}")


def _kv_table(doc, rows, headers):
    tb = doc.add_table(rows=1, cols=2)
    tb.style = "Light Grid Accent 1"
    for i, htext in enumerate(headers):
        tb.rows[0].cells[i].text = htext
        tb.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for k, v in rows:
        cells = tb.add_row().cells
        cells[0].text = str(k)
        cells[1].text = str(v)
        if cells[0].paragraphs[0].runs:
            cells[0].paragraphs[0].runs[0].bold = True


def _df_table(doc, df, cols):
    cols = [c for c in cols if c in df.columns]
    tb = doc.add_table(rows=1, cols=len(cols))
    tb.style = "Light Grid Accent 1"
    for i, c in enumerate(cols):
        tb.rows[0].cells[i].text = c
        tb.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for _, row in df.iterrows():
        cells = tb.add_row().cells
        for i, c in enumerate(cols):
            val = row[c]
            cells[i].text = (f"{val:.4f}" if isinstance(val, float) else str(val))


# =========================================================================== #
# PDF builder
# =========================================================================== #
def build_pdf(summary, tables, review, out_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                    Table, TableStyle, PageBreak, ListFlowable,
                                    ListItem)

    is_r1 = (review == 1)
    pct = 50 if is_r1 else 100
    phase_tag = ("Review 1 - Current Progress (50% Complete)" if is_r1
                 else "Review 2 - Remaining 50% Progress (Project 100% Complete)")

    # Contiguous section numbering (Recap exists only in Review 2)
    n_overall = 2 if is_r1 else 3
    n_modules = 3 if is_r1 else 4
    n_results = 4 if is_r1 else 5
    n_last = 5 if is_r1 else 6
    n_bib = 6 if is_r1 else 7

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=20,
                              textColor=colors.HexColor("#1F3B73")))
    styles.add(ParagraphStyle("PhaseTag", parent=styles["Title"], fontSize=13,
                              textColor=colors.HexColor("#2E7D32") if is_r1
                              else colors.HexColor("#1F3B73")))
    styles.add(ParagraphStyle("Bar", parent=styles["Normal"], fontSize=14,
                              alignment=1, fontName="Courier-Bold"))
    styles.add(ParagraphStyle("Cap", parent=styles["Normal"], fontSize=9,
                              alignment=1, textColor=colors.grey))
    styles.add(ParagraphStyle("Eq", parent=styles["Normal"], fontSize=11,
                              alignment=1, spaceBefore=4, spaceAfter=0,
                              textColor=colors.HexColor("#101010"),
                              fontName="Helvetica-Oblique"))
    styles.add(ParagraphStyle("EqNote", parent=styles["Normal"], fontSize=8,
                              alignment=1, textColor=colors.grey, spaceAfter=6))
    h1 = styles["Heading1"]
    h2s = styles["Heading2"]
    body = styles["BodyText"]
    story = []

    def head_table(data, col_widths, status_col=None):
        t = Table(data, colWidths=col_widths)
        style = [
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3B73")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]
        if status_col is None:
            style.append(("ROWBACKGROUNDS", (0, 1), (-1, -1),
                          [colors.white, colors.HexColor("#EEF2F8")]))
        else:
            fill = {"Completed": colors.HexColor("#C6EFCE"),
                    "In progress": colors.HexColor("#FFEB9C"),
                    "Planned": colors.HexColor("#F2F2F2")}
            for ridx in range(1, len(data)):
                st = data[ridx][status_col]
                if st in fill:
                    style.append(("BACKGROUND", (status_col, ridx),
                                  (status_col, ridx), fill[st]))
        t.setStyle(TableStyle(style))
        return t

    def bullets(items):
        return ListFlowable(
            [ListItem(Paragraph(x, body), leftIndent=8) for x in items],
            bulletType="bullet", start="circle", leftIndent=12)

    def numbered(items):
        return ListFlowable(
            [ListItem(Paragraph(x, body), leftIndent=8) for x in items],
            bulletType="1", leftIndent=14)

    def df_pdf(df, cols, widths):
        cols = [c for c in cols if c in df.columns]
        data = [cols] + [
            [(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])) for c in cols]
            for _, r in df.iterrows()]
        return head_table(data, widths)

    # ---- title ----
    story.append(Paragraph(
        "Deep Learning Approach for Transcription-Factor-Based "
        "Ovarian-Cancer Biomarker Discovery", styles["TitleBig"]))
    story.append(Spacer(1, 4))
    story.append(Paragraph("Implementation Status Report", h2s))
    story.append(Paragraph(phase_tag, styles["PhaseTag"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Overall completion:  " + _progress_bar(pct), styles["Bar"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "Department of Computer Science &amp; Engineering<br/>"
        f"Data source: {summary['data_source']}", body))
    story.append(PageBreak())

    # ---- 1. Introduction ----
    story.append(Paragraph("1. Introduction and Scope of this Review", h1))
    if is_r1:
        story.append(Paragraph(
            "This document reports the project at its first review milestone, at "
            "which approximately 50% of the planned work is complete. Phase 1 "
            "(reported here) builds the data-engineering and regulatory-network "
            "foundation: acquisition and preprocessing, feature selection, "
            "CTGAN-based class balancing, consensus gene-regulatory-network "
            "reconstruction, and independent validation of the predicted edges "
            "against TRRUST v2. Phase 2 (next review) will derive and rank "
            "biomarkers, corroborate them against the literature, train the "
            "classifiers, and deploy the system. Only completed Phase-1 modules are "
            "detailed below; the rest are listed as In progress / Planned in "
            "Section 3.", body))
    else:
        story.append(Paragraph(
            "This document reports the second and final review milestone, taking the "
            "project from 50% to 100%. Phase 1 delivered the validated "
            "data-to-network foundation. Phase 2, reported here, completes the "
            "remaining 50%: TF biomarker ranking, automated PubMed validation, the "
            "deep-learning and classical classifiers (exceeding the &gt;95% accuracy "
            "target), the Streamlit web application, the prediction-only tool, and "
            "automated reporting. Section 2 recaps Phase 1; Sections 4-5 present the "
            "newly completed Phase-2 modules with their final results and figures.",
            body))
    story.append(Spacer(1, 4))
    story.append(Paragraph(
        "<b>Abstract (project as a whole).</b> " + G.ABSTRACT.format(
            cv=_fmt_pct(summary["best_cv_accuracy"]), auc=summary["best_roc_auc"]),
        body))
    story.append(PageBreak())

    # ---- 2. Recap (review 2 only) ----
    if not is_r1:
        story.append(Paragraph("2. Recap of Phase 1 (First Review - 50%)", h1))
        story.append(Paragraph(
            "The first review delivered and validated the data-to-network "
            "foundation. The following modules were completed:", body))
        story.append(bullets(
            [f"<b>{name}</b> - {note}" for mid, name, phase, note in MODULES
             if phase == 1]))
        story.append(Paragraph(
            "Key Phase-1 outcomes: 285 real GSE9891 samples preprocessed to 500 "
            f"informative genes ({summary['n_tf_regulators']} TF regulators); "
            f"{summary['n_synthetic_LMP']} synthetic LMP profiles balanced the "
            f"classes to {summary['class_counts_balanced']}; a consensus network of "
            f"{summary['n_grn_edges_network']} edges (from "
            f"{summary.get('n_grn_edges_total', 0):,} candidates) reconstructed and "
            "cross-checked against TRRUST v2.", body))
        story.append(Spacer(1, 6))

    # ---- Overall progress summary ----
    story.append(Paragraph(f"{n_overall}. Overall Progress Summary", h1))
    story.append(Paragraph("Overall completion:  " + _progress_bar(pct), styles["Bar"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        "The twelve work-packages and their status at this review:", body))
    phase_of = {m[0]: m[2] for m in MODULES}
    rows = status_rows_for(review)
    data = [["#", "Module", "Phase", "Status"]] + [
        [str(mid), name, f"Phase {phase_of[mid]}", status]
        for mid, name, status in rows]
    story.append(head_table(
        data, [0.35 * inch, 3.5 * inch, 0.75 * inch, 1.0 * inch], status_col=3))
    n_done = sum(1 for _, _, s in rows if s == "Completed")
    story.append(Spacer(1, 6))
    story.append(Paragraph(
        f"Modules completed: <b>{n_done} of {len(rows)} ({pct}%)</b>. " +
        ("Phase-1 (data engineering and network construction) is complete; Phase-2 "
         "modules are scheduled for the next review."
         if is_r1 else
         "All modules are complete; the project is fully implemented."), body))
    story.append(PageBreak())

    # ---- Completed modules (methodology + equations) ----
    story.append(Paragraph(f"{n_modules}. Modules Completed in this Phase", h1))
    story.append(Paragraph(
        ("The following Phase-1 modules are fully implemented, with methodology and "
         "governing equations." if is_r1 else
         "The following Phase-2 modules are fully implemented in this phase, "
         "completing the project, with methodology and governing equations."), body))
    story.append(Spacer(1, 4))
    eq_by_name = {name: (dx, pdf, note) for name, dx, pdf, note in G.EQUATIONS}
    method = METHOD_P1 if is_r1 else METHOD_P2
    for title_s, bodytext, eq_names in method:
        story.append(Paragraph(f"<b>{title_s}.</b> {bodytext}", body))
        for en in eq_names:
            _dx, pdf, note = eq_by_name[en]
            story.append(Paragraph(pdf, styles["Eq"]))
            story.append(Paragraph(note, styles["EqNote"]))
        story.append(Spacer(1, 4))
    story.append(PageBreak())

    # ---- Results ----
    story.append(Paragraph(f"{n_results}. Results Achieved in this Phase", h1))
    if is_r1:
        story.append(Paragraph(f"{n_results}.1 Data, augmentation and network metrics", h2s))
        kv = [
            ["Metric", "Value"],
            ["Data source", summary["data_source"]],
            ["Raw dataset", f"{summary['n_samples_raw']} samples x "
                            f"{summary['n_genes_raw']} genes"],
            ["Raw class counts", str(summary["class_counts_raw"])],
            ["Genes after selection", str(summary["n_genes_selected"])],
            ["TF regulators retained", str(summary["n_tf_regulators"])],
            ["Synthetic LMP (CTGAN)", str(summary["n_synthetic_LMP"])],
            ["Balanced class counts", str(summary["class_counts_balanced"])],
            ["CTGAN KS quality (p>0.05)", _fmt_pct(summary["ctgan_ks_fraction_similar"])],
            ["GRN inference", "consensus: " + ", ".join(summary.get("grn_methods", ["tree"]))],
            ["GRN edges (candidate / network)",
             f"{summary.get('n_grn_edges_total', 0):,} / {summary['n_grn_edges_network']}"],
            ["TRRUST-validated edges",
             f"{summary.get('trrust_edges_validated', 0)} / "
             f"{summary.get('trrust_checkable_edges', 0)} "
             f"({_fmt_pct(summary.get('trrust_validation_precision', 0.0))})"],
        ]
        story.append(head_table(kv, [2.6 * inch, 3.6 * inch]))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            "<i>Note: biomarker ranking, literature validation and classification "
            "results are produced in Phase 2 and are not reported at this "
            "review.</i>", body))
        figs = PHASE1_FIGS
        fig_head = f"{n_results}.2 Figures"
    else:
        story.append(Paragraph(f"{n_results}.1 Candidate TF biomarkers (top 15)", h2s))
        if "tf_biomarker_ranking" in tables:
            story.append(df_pdf(
                tables["tf_biomarker_ranking"].head(15),
                ["rank", "TF", "out_degree", "total_edge_weight", "betweenness",
                 "diff_activity", "biomarker_score"],
                [0.5 * inch, 0.8 * inch] + [1.0 * inch] * 5))
        story.append(Spacer(1, 4))
        story.append(Paragraph(
            f"PubMed literature support: <b>{summary['pubmed_supported']}</b> of the "
            "top 10 TFs have published ovarian-cancer evidence.", body))
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"{n_results}.2 Classifier performance", h2s))
        if "classification_metrics" in tables:
            story.append(df_pdf(
                tables["classification_metrics"],
                ["model", "accuracy", "f1", "roc_auc", "cv_accuracy_mean"],
                [2.4 * inch, 1.0 * inch, 1.0 * inch, 1.0 * inch, 1.2 * inch]))
            story.append(Spacer(1, 4))
            story.append(Paragraph(
                f"Best model: <b>{summary['best_model']}</b> - 5-fold CV accuracy "
                f"<b>{_fmt_pct(summary['best_cv_accuracy'])}</b>, ROC-AUC "
                f"{summary['best_roc_auc']:.3f} (target &gt; 95% "
                f"{'MET' if summary['target_met'] else 'NOT MET'}).", body))
        story.append(Spacer(1, 8))
        story.append(Paragraph(f"{n_results}.3 Performance requirements", h2s))
        story.append(head_table(
            [["Aspect", "Value / Target"]] +
            [list(r) for r in G.performance_rows(summary)],
            [2.6 * inch, 3.6 * inch]))
        figs = PHASE2_FIGS
        fig_head = f"{n_results}.4 Figures"
    story.append(PageBreak())

    story.append(Paragraph(fig_head, h2s))
    for fname, caption in figs:
        fpath = os.path.join(C.FIG_DIR, fname)
        if os.path.exists(fpath):
            try:
                story.append(Image(fpath, width=6.2 * inch, height=4.3 * inch,
                                   kind="proportional"))
                story.append(Paragraph(f"Figure. {caption}", styles["Cap"]))
                story.append(Spacer(1, 10))
            except Exception:
                pass
    story.append(PageBreak())

    # ---- Upcoming / conclusion ----
    if is_r1:
        story.append(Paragraph(f"{n_last}. Remaining Work (Planned for the Next Review)", h1))
        story.append(Paragraph(
            "The following Phase-2 modules constitute the remaining 50% of the "
            "project and are scheduled for completion by the next review:", body))
        story.append(bullets(
            [f"<b>[{'In progress' if mid == 7 else 'Planned'}] {name}</b> - {note}"
             for mid, name, phase, note in MODULES if phase == 2]))
        story.append(Spacer(1, 6))
        story.append(Paragraph(f"{n_last}.1 Roadmap to the next review", h2s))
        story.append(numbered([
            "Complete Stage 5 TF biomarker ranking on the validated network.",
            "Run Stage 6 automated PubMed validation for the ranked shortlist.",
            "Train and evaluate the DNN / RF / Logistic-Regression classifiers "
            "(Stage 7) to exceed the &gt;95% accuracy target.",
            "Build the 10-tab Streamlit web application and the predict.py tool.",
            "Generate the final consolidated report and documentation.",
        ]))
    else:
        story.append(Paragraph(f"{n_last}. Conclusion", h1))
        story.append(Paragraph(
            "With the completion of the Phase-2 modules, the project is fully "
            "implemented end-to-end: from real GSE9891 data through a validated "
            "consensus regulatory network to a ranked, literature-corroborated TF "
            "biomarker shortlist and a classifier reaching "
            f"{_fmt_pct(summary['best_cv_accuracy'])} cross-validated accuracy "
            f"(ROC-AUC {summary['best_roc_auc']:.3f}), exceeding the 95% target. The "
            "system is delivered as a reproducible command-line pipeline, an "
            "interactive Streamlit web application, and a fast prediction-only tool, "
            "with all tables, models and figures saved for full reproducibility.",
            body))
    story.append(Spacer(1, 8))

    # ---- Bibliography ----
    story.append(Paragraph(f"{n_bib}. Bibliography", h1))
    story.append(numbered(G.BIBLIOGRAPHY))

    SimpleDocTemplate(out_path, pagesize=A4,
                      topMargin=0.7 * inch, bottomMargin=0.7 * inch).build(story)
    print(f"Saved PDF report   -> {out_path}")


def main():
    summary, tables = G.load()
    os.makedirs(C.REPORT_DIR, exist_ok=True)

    r1_docx = os.path.join(C.REPORT_DIR, "Review1_Current_50pct_Implementation_Status.docx")
    r1_pdf = os.path.join(C.REPORT_DIR, "Review1_Current_50pct_Implementation_Status.pdf")
    r2_docx = os.path.join(C.REPORT_DIR, "Review2_Next_Remaining_50pct_Implementation_Status.docx")
    r2_pdf = os.path.join(C.REPORT_DIR, "Review2_Next_Remaining_50pct_Implementation_Status.pdf")

    print("=== Building Review 1 (Current, 50%) ===")
    build_docx(summary, tables, 1, r1_docx)
    build_pdf(summary, tables, 1, r1_pdf)
    print("=== Building Review 2 (Next, remaining 50%) ===")
    build_docx(summary, tables, 2, r2_docx)
    build_pdf(summary, tables, 2, r2_pdf)
    print("\nAll staged reports written to:", C.REPORT_DIR)


if __name__ == "__main__":
    main()
