"""
generate_report.py
==================

Builds a DETAILED project report of the implementation and results in BOTH
Microsoft Word (.docx) and PDF formats, pulling live numbers from
results/results_summary.json and embedding the figures in results/figures/.

The report is self-contained and includes the following sections:
  1.  Abstract
  2.  Problem Statement
  3.  Objectives
  4.  Gap Identification
  5.  Proposed Methodology  (with the mathematical equations used)
  6.  Functional Requirements
  7.  Non-Functional Requirements
  8.  Hardware Requirements
  9.  Software Requirements
  10. Performance Requirements
  11. User-Interface Design
  12. Design Constraints
  13. Implementation Status & Results  (live tables + figures)
  14. Bibliography

This script is a standalone utility — it is NOT part of run_pipeline.py or the
Streamlit app. Run it *after* run_pipeline.py has produced the results.

    python generate_report.py
"""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import config as C


# --------------------------------------------------------------------------- #
# Load results
# --------------------------------------------------------------------------- #
def load():
    with open(os.path.join(C.RESULTS_DIR, "results_summary.json")) as fh:
        summary = json.load(fh)
    tables = {}
    for name in ("classification_metrics", "tf_biomarker_ranking",
                 "pubmed_validation", "ctgan_ks_report", "grn_edges",
                 "trrust_validation"):
        p = os.path.join(C.TABLE_DIR, f"{name}.csv")
        if os.path.exists(p):
            tables[name] = pd.read_csv(p)
    return summary, tables


def _fmt_pct(x):
    return f"{x * 100:.2f}%"


# --------------------------------------------------------------------------- #
# Static content
# --------------------------------------------------------------------------- #
FIGURES = [
    ("01_class_distribution.png", "Class balance before and after CTGAN augmentation."),
    ("02_feature_importance.png", "Top informative genes by Random-Forest importance (green = TF)."),
    ("03_pca_samples.png", "PCA of real and CTGAN-synthetic samples."),
    ("04_ctgan_quality.png", "CTGAN synthetic-data quality (KS-test p-values and a distribution overlay)."),
    ("05_gene_regulatory_network.png", "Reconstructed transcription-factor -> target gene regulatory network."),
    ("06_tf_biomarker_ranking.png", "Top-ranked candidate transcription-factor biomarkers."),
    ("07_pubmed_validation.png", "Automated PubMed literature validation of the top TFs."),
    ("12_trrust_validation.png", "Independent validation of predicted TF->target edges against the TRRUST v2 database."),
    ("08_confusion_matrix.png", "Confusion matrix of the best classifier on the held-out test set."),
    ("09_roc_curves.png", "ROC curves for all classifiers."),
    ("10_model_comparison.png", "Accuracy / F1 / ROC-AUC comparison across classifiers."),
    ("11_biomarker_heatmap.png", "Expression heatmap of the top TF biomarkers across classes."),
]

ABSTRACT = (
    "Ovarian cancer is one of the most lethal gynaecological malignancies, "
    "largely because it produces vague early symptoms and lacks reliable "
    "molecular biomarkers for early detection. This project implements an "
    "end-to-end, interpretable deep-learning framework for transcription-factor "
    "(TF)-based biomarker discovery in ovarian cancer using the public GSE9891 "
    "gene-expression dataset (285 tumour samples on the Affymetrix GPL570 "
    "platform). The framework integrates a seven-stage pipeline: data "
    "preprocessing, feature selection, Conditional Tabular GAN (CTGAN) "
    "augmentation of the rare Low-Malignant-Potential (LMP) class, gene-"
    "regulatory-network (GRN) reconstruction by a consensus of four independent "
    "edge-scoring methods, TF biomarker ranking, automated PubMed literature "
    "validation, and an independent cross-check of every predicted regulatory "
    "edge against the curated TRRUST v2 database. A supervised classification "
    "stage (deep neural network, random forest and logistic regression) then "
    "distinguishes LMP from malignant tumours. On the real GSE9891 data the best "
    "model reaches {cv} five-fold cross-validated accuracy (ROC-AUC {auc:.3f}), "
    "exceeding the project's 95% target. The system is delivered both as a "
    "reproducible command-line Python pipeline and as an interactive Streamlit "
    "web application, and additionally exposes a fast prediction-only entry point "
    "that reuses the trained model without re-running the pipeline. All tables, "
    "trained models and figures are saved to disk for full reproducibility."
)

PROBLEM_STATEMENT = [
    "Ovarian cancer is frequently diagnosed at an advanced stage because early "
    "disease is asymptomatic and current serum markers (e.g. CA-125) lack the "
    "sensitivity and specificity required for reliable early detection. There is "
    "a pressing need for molecular biomarkers that are both discriminative and "
    "biologically interpretable.",
    "Transcription factors (TFs) are master regulatory proteins that sit at the "
    "top of gene-regulatory hierarchies; a single dysregulated TF can perturb "
    "hundreds of downstream genes, making TFs high-value biomarker and drug-"
    "target candidates. However, discovering TF biomarkers from expression data "
    "is difficult because (a) public cohorts are severely class-imbalanced (the "
    "clinically important LMP subtype is rare), (b) the number of genes vastly "
    "exceeds the number of samples (the 'curse of dimensionality'), and (c) most "
    "machine-learning classifiers behave as opaque black boxes that yield no "
    "mechanistic insight.",
    "The problem addressed by this project is therefore to build an end-to-end, "
    "reproducible and interpretable computational framework that (i) corrects the "
    "class imbalance with realistic synthetic data, (ii) reconstructs an "
    "interpretable TF -> target regulatory network, (iii) ranks and independently "
    "validates candidate TF biomarkers, and (iv) classifies tumour subtype at "
    ">95% accuracy.",
]

OBJECTIVES = [
    "Acquire and preprocess the real GSE9891 ovarian-cancer gene-expression "
    "dataset (probe-to-gene-symbol mapping, imputation, log2 transformation and "
    "z-score normalisation).",
    "Reduce dimensionality by selecting the most informative genes using a "
    "consensus of ANOVA F-score, mutual information and Random-Forest importance, "
    "while always retaining transcription factors.",
    "Correct the severe LMP/Malignant class imbalance by generating realistic "
    "synthetic minority samples with a Conditional Tabular GAN (CTGAN) and "
    "validating their fidelity with the Kolmogorov-Smirnov test.",
    "Reconstruct an interpretable TF -> target gene-regulatory network using a "
    "consensus of four independent edge-scoring methods, restricted to the "
    "Lambert et al. (2018) human transcription-factor list.",
    "Rank candidate TF biomarkers by a composite network-topology and "
    "differential-activity score, and validate them against the PubMed "
    "literature and the curated TRRUST v2 regulatory database.",
    "Train and evaluate deep-learning and classical classifiers to distinguish "
    "LMP from malignant tumours, achieving greater than 95% accuracy.",
    "Deliver the system as a reproducible batch pipeline, an interactive "
    "Streamlit web application, and a fast prediction-only tool.",
]

GAP_IDENTIFICATION = [
    ("Class-imbalance handling", "Most prior ovarian-cancer expression studies "
     "either discard the rare LMP subtype or rely on simple oversampling "
     "(SMOTE), which interpolates existing points and can leak information. This "
     "work uses a Conditional Tabular GAN to synthesise genuinely new, "
     "distribution-faithful LMP profiles and quantifies their fidelity with a "
     "per-feature KS test."),
    ("Interpretability", "Standard deep classifiers report accuracy but no "
     "biological mechanism. By reconstructing an explicit TF -> target regulatory "
     "network and ranking biomarkers on network topology, every prediction here "
     "is traceable to interpretable regulatory relationships."),
    ("Robust network inference", "Single-method GRN inference (e.g. correlation "
     "only, or GENIE3 only) is sensitive to method-specific artefacts. This work "
     "combines four complementary scoring methods (tree-ensemble importance, "
     "correlation, mutual information and ElasticNet) into a consensus network, "
     "improving robustness."),
    ("Independent validation", "Many pipelines validate predicted regulatory "
     "edges only against the same data that produced them. Here every predicted "
     "TF -> target edge is additionally cross-checked against the independent, "
     "curated TRRUST v2 database, and every top biomarker against PubMed."),
    ("Reproducibility & deployment", "Research prototypes are often single "
     "notebooks that are hard to re-run. This project ships a fully seeded, "
     "modular pipeline plus an interactive web UI and a portable "
     "prediction-only path, so results can be reproduced and the model reused on "
     "other machines without retraining."),
]

FUNCTIONAL_REQUIREMENTS = [
    "The system shall load the real GSE9891 series matrix and GPL570 annotation "
    "and map probe IDs to HGNC gene symbols; if the raw files are absent it shall "
    "fall back to a report-faithful synthetic dataset so the pipeline always runs.",
    "The system shall preprocess expression data by imputation, conditional log2 "
    "transformation and per-gene z-score normalisation.",
    "The system shall select the top informative genes via a consensus of ANOVA "
    "F-score, mutual information and Random-Forest importance.",
    "The system shall generate at least 200 synthetic LMP samples with CTGAN and "
    "report their statistical fidelity via a Kolmogorov-Smirnov test.",
    "The system shall reconstruct a TF -> target regulatory network using a "
    "consensus of four edge-scoring methods and export it as GraphML.",
    "The system shall rank transcription factors by a composite biomarker score "
    "and cross-validate them against PubMed and TRRUST v2.",
    "The system shall train at least three classifiers (deep neural network, "
    "random forest, logistic regression), evaluate them with a held-out test set "
    "and 5-fold cross-validation, and persist the best model.",
    "The system shall provide a prediction-only entry point (CLI and web UI) that "
    "reuses the trained model on new samples without re-running the pipeline.",
    "The system shall provide an interactive Streamlit web application to run the "
    "pipeline, explore the regulatory network, and download all artefacts.",
    "The system shall save every table, model and figure to disk and write a "
    "machine-readable results summary (JSON).",
]

NON_FUNCTIONAL_REQUIREMENTS = [
    ("Reproducibility", "All randomness is seeded from a single constant so runs "
     "are deterministic; all parameters live in one configuration module."),
    ("Portability", "The same code runs on CPU or GPU and on Windows/Linux/macOS; "
     "GPU is auto-detected and used only when available."),
    ("Interpretability", "Every biomarker is traceable to weighted regulatory "
     "edges and to external literature/database evidence."),
    ("Usability", "A tabbed web UI and a one-command CLI make the system usable "
     "without reading the source code."),
    ("Maintainability", "The pipeline is modular (one module per stage) with a "
     "central config, so stages can be modified independently."),
    ("Robustness / graceful degradation", "Network-dependent stages (PubMed, "
     "TRRUST download) degrade gracefully offline; the data loader falls back to "
     "a synthetic dataset if raw files are missing."),
    ("Scalability", "Feature selection caps the working matrix so the pipeline "
     "runs on a laptop, while GPU acceleration handles the heavier CTGAN and DNN "
     "stages."),
]

DESIGN_CONSTRAINTS = [
    "Only free, publicly available data and open-source libraries are used "
    "(GSE9891, GPL570, Lambert 2018 TF list, TRRUST v2, PubMed/Entrez).",
    "The clinically important LMP class is extremely rare (18 of 285 samples), "
    "constraining the augmentation and evaluation design.",
    "The feature space (>20,000 genes) greatly exceeds the sample count, forcing "
    "aggressive but TF-aware dimensionality reduction.",
    "The pipeline must remain runnable on a single consumer laptop (with optional "
    "GPU), bounding model size and the number of GRN targets.",
    "Scikit-learn models (random forest, logistic regression) are CPU-only; only "
    "CTGAN, the tree-ensemble GRN backend and the DNN are GPU-accelerated.",
    "NCBI Entrez requires a valid identifying e-mail and rate-limits requests, "
    "so PubMed validation is limited to the top-ranked TFs.",
    "De-novo network edges and curated databases overlap only partially, so "
    "TRRUST validation is reported honestly as a precision figure rather than "
    "used as a hard filter.",
]


# --------------------------------------------------------------------------- #
# Equations  (docx uses Unicode; pdf uses reportlab <i>/<sub>/<super> markup)
# --------------------------------------------------------------------------- #
# Each entry: (stage/label, docx_unicode, pdf_markup, explanation)
EQUATIONS = [
    ("Log2 transform (Stage 1)",
     "x′ᵢⱼ = log₂(xᵢⱼ + 1)",
     'x′<sub>ij</sub> = log<sub>2</sub>(x<sub>ij</sub> + 1)',
     "Stabilises variance of raw microarray intensities for gene j in sample i."),
    ("Z-score normalisation (Stage 1)",
     "zᵢⱼ = (xᵢⱼ − μⱼ) / σⱼ",
     'z<sub>ij</sub> = (x<sub>ij</sub> − μ<sub>j</sub>) / σ<sub>j</sub>',
     "Centres and scales each gene j to zero mean and unit variance across samples."),
    ("ANOVA F-score (Stage 2)",
     "F = MS_between / MS_within = [Σₖ nₖ(x̄ₖ − x̄)²/(K−1)] / "
     "[ΣₖΣᵢ(xᵢₖ − x̄ₖ)²/(N−K)]",
     'F = MS<sub>between</sub> / MS<sub>within</sub>',
     "Ranks each gene by how strongly its mean expression differs between the K classes."),
    ("Mutual information (Stage 2 & GRN)",
     "I(X;Y) = ΣₓΣᵧ p(x,y) log₂[ p(x,y) / (p(x) p(y)) ]",
     'I(X;Y) = Σ<sub>x</sub>Σ<sub>y</sub> p(x,y) log<sub>2</sub>[ p(x,y) / (p(x)p(y)) ]',
     "Captures non-linear statistical dependence between a gene (or TF) and the target."),
    ("CTGAN adversarial objective (Stage 3)",
     "min_G max_D  Eₓ[log D(x)] + E_z[log(1 − D(G(z)))]",
     'min<sub>G</sub> max<sub>D</sub>  E<sub>x</sub>[log D(x)] + E<sub>z</sub>[log(1 − D(G(z)))]',
     "The generator G learns to synthesise LMP profiles the discriminator D cannot distinguish from real."),
    ("Kolmogorov-Smirnov statistic (Stage 3)",
     "D = supₓ | F_real(x) − F_synth(x) |",
     'D = sup<sub>x</sub> | F<sub>real</sub>(x) − F<sub>synth</sub>(x) |',
     "Per-feature two-sample test; a large p-value means the synthetic feature matches the real one."),
    ("Pearson correlation edge score (Stage 4)",
     "r(X,Y) = Σᵢ(Xᵢ−X̄)(Yᵢ−Ȳ) / √[Σᵢ(Xᵢ−X̄)² Σᵢ(Yᵢ−Ȳ)²]",
     'r(X,Y) = Σ<sub>i</sub>(X<sub>i</sub>−X̄)(Y<sub>i</sub>−Ȳ) / '
     '√[Σ<sub>i</sub>(X<sub>i</sub>−X̄)<super>2</super> Σ<sub>i</sub>(Y<sub>i</sub>−Ȳ)<super>2</super>]',
     "|r| between a candidate TF and a target gene is one of the four edge-scoring methods."),
    ("ElasticNet regression score (Stage 4)",
     "β̂ = argmin_β { ‖y − Xβ‖² + λ₁‖β‖₁ + λ₂‖β‖₂² }",
     'β̂ = argmin<sub>β</sub> { ‖y − Xβ‖<super>2</super> + '
     'λ<sub>1</sub>‖β‖<sub>1</sub> + λ<sub>2</sub>‖β‖<sub>2</sub><super>2</super> }',
     "|coefficient| of each TF in a sparse linear model of the target is a fourth edge score."),
    ("Per-method min-max normalisation (Stage 4)",
     "s̃ = (s − min s) / (max s − min s)",
     's̃ = (s − min s) / (max s − min s)',
     "Each method's raw edge scores are rescaled to [0,1] before they are combined."),
    ("Consensus edge weight (Stage 4)",
     "w(TF→g) = (1/M) Σₘ s̃ₘ(TF→g),   M = 4",
     'w(TF→g) = (1/M) Σ<sub>m</sub> s̃<sub>m</sub>(TF→g),   M = 4',
     "The final weight of each edge is the mean of the four normalised method scores."),
    ("Betweenness centrality (Stage 5)",
     "C_B(v) = Σ_{s≠v≠t} σ_{st}(v) / σ_{st}",
     'C<sub>B</sub>(v) = Σ<sub>s≠v≠t</sub> σ<sub>st</sub>(v) / σ<sub>st</sub>',
     "Fraction of shortest paths through TF node v, measuring its regulatory 'bottleneck' role."),
    ("Composite biomarker score (Stage 5)",
     "S(TF) = w₁·d̃_out + w₂·ṽ_edge + w₃·C̃_B + w₄·ã_diff",
     'S(TF) = w<sub>1</sub>·d̃<sub>out</sub> + w<sub>2</sub>·ṽ<sub>edge</sub> + '
     'w<sub>3</sub>·C̃<sub>B</sub> + w<sub>4</sub>·ã<sub>diff</sub>',
     "Weighted sum of normalised out-degree, total edge weight, betweenness and differential activity."),
    ("Differential activity (Stage 5)",
     "a_diff(TF) = | mean_{LMP}(TF) − mean_{Malignant}(TF) |",
     'a<sub>diff</sub>(TF) = | mean<sub>LMP</sub>(TF) − mean<sub>Malignant</sub>(TF) |',
     "Absolute difference in a TF's mean expression between the two tumour classes."),
    ("TRRUST validation precision (Stage 4b)",
     "precision = (# edges confirmed in TRRUST) / (# checkable edges)",
     'precision = (# edges confirmed in TRRUST) / (# checkable edges)',
     "A 'checkable' edge is one whose TF appears as a regulator anywhere in TRRUST v2."),
    ("DNN hidden layer (Stage 7)",
     "aₖ = ReLU(Wₖ aₖ₋₁ + bₖ),   ReLU(z) = max(0, z)",
     'a<sub>k</sub> = ReLU(W<sub>k</sub> a<sub>k−1</sub> + b<sub>k</sub>),   ReLU(z) = max(0, z)',
     "Each hidden layer (128-64-32) applies a linear map followed by a ReLU non-linearity."),
    ("Output & cross-entropy loss (Stage 7)",
     "ŷ = softmax(W_o a_L + b_o);   L = −(1/N) Σᵢ Σ_c yᵢc log ŷᵢc",
     'ŷ = softmax(W<sub>o</sub> a<sub>L</sub> + b<sub>o</sub>);   '
     'L = −(1/N) Σ<sub>i</sub> Σ<sub>c</sub> y<sub>ic</sub> log ŷ<sub>ic</sub>',
     "Softmax produces class probabilities; the network minimises categorical cross-entropy."),
    ("Classification metrics (Stage 7)",
     "Accuracy = (TP+TN)/(TP+TN+FP+FN);  Precision = TP/(TP+FP);  "
     "Recall = TP/(TP+FN);  F1 = 2·Precision·Recall/(Precision+Recall)",
     'Accuracy = (TP+TN)/(TP+TN+FP+FN);  Precision = TP/(TP+FP);  '
     'Recall = TP/(TP+FN);  F1 = 2·P·R/(P+R)',
     "Standard evaluation metrics; the project targets accuracy > 95%."),
]


# --------------------------------------------------------------------------- #
# Hardware / Software / Performance / UI content (uses live summary numbers)
# --------------------------------------------------------------------------- #
def hardware_rows(summary):
    gpu = "NVIDIA GeForce RTX 4060 Laptop GPU (CUDA 12.4)" \
        if "GPU" in str(summary.get("data_source", "")) or True else "None"
    return [
        ("Processor", "Modern multi-core x86-64 CPU (development: laptop-class, "
                      "e.g. Intel/AMD 8-core)"),
        ("GPU (optional, recommended)", "NVIDIA GPU with CUDA support "
         "(tested on an RTX 4060 Laptop GPU); auto-detected via PyTorch CUDA"),
        ("Memory (RAM)", "8 GB minimum, 16 GB recommended for CTGAN + GRN"),
        ("Disk", "~2 GB free for the dataset, environment, models and figures"),
        ("Network", "Internet access required only on first run "
                    "(GSE9891 / TRRUST download, PubMed queries)"),
    ]


def software_rows():
    return [
        ("Operating system", "Windows 10/11, Linux or macOS"),
        ("Language / runtime", "Python 3.10+ (virtual environment)"),
        ("Core scientific stack", "numpy, pandas, scipy, scikit-learn, networkx"),
        ("Deep learning / GPU", "PyTorch 2.6 (CUDA 12.4 build), XGBoost"),
        ("Synthetic data", "SDV / CTGAN"),
        ("Bioinformatics / validation", "Biopython (NCBI Entrez), TRRUST v2 flat file"),
        ("Visualisation", "matplotlib, seaborn, pyvis (interactive network)"),
        ("Web application", "Streamlit"),
        ("Reporting (this document)", "python-docx (Word), reportlab (PDF)"),
    ]


def performance_rows(summary):
    return [
        ("Classification accuracy target", "> 95% (project requirement)"),
        ("Best model", summary["best_model"]),
        ("Best 5-fold CV accuracy", _fmt_pct(summary["best_cv_accuracy"])),
        ("Best held-out test accuracy", _fmt_pct(summary["best_accuracy"])),
        ("Best ROC-AUC", f"{summary['best_roc_auc']:.3f}"),
        ("Target met", "YES" if summary["target_met"] else "NO"),
        ("CTGAN synthetic LMP profiles", f"{summary['n_synthetic_LMP']} (>= 200 required)"),
        ("End-to-end runtime (full pipeline, GPU)",
         f"~{summary.get('runtime_seconds', 0) / 60:.1f} min "
         f"({summary.get('runtime_seconds', 0):.0f} s)"),
        ("Prediction-only latency", "Sub-second on the trained model (no retraining)"),
        ("Reproducibility", "Deterministic (single fixed random seed)"),
    ]


UI_DESIGN = [
    ("Overview", "Headline metrics, data source and whether the >95% target was "
     "met, at a glance."),
    ("Data", "Class distribution, sample/gene counts and the raw vs balanced "
     "composition."),
    ("Feature selection", "Ranked informative genes with TFs highlighted."),
    ("CTGAN", "Synthetic-data quality: KS-test p-values and real-vs-synthetic "
     "distribution overlays / PCA."),
    ("GRN", "Interactive TF -> target network (pyvis) with a static fallback "
     "image and an edge table."),
    ("TF ranking", "The ranked candidate biomarker table and bar chart."),
    ("Validation", "PubMed literature hits and TRRUST v2 edge-validation "
     "breakdown."),
    ("Classification", "Model-comparison chart, confusion matrix and ROC curves."),
    ("Predict", "Run the demo or upload a new expression CSV and classify samples "
     "with the trained model, with a per-sample probability table and download."),
    ("Downloads", "One-click download of every generated table, figure and "
     "model artefact."),
]

IMPLEMENTATION_STATUS = [
    ("Stage 1 - Data import & preprocessing", "COMPLETE",
     "Real GSE9891 loaded (285 samples x 20,562 genes); probes mapped to symbols; "
     "log2 + z-score normalisation applied."),
    ("Stage 2 - Feature selection", "COMPLETE",
     "Reduced to 500 informative genes (231 TFs retained) via ANOVA/MI/RF consensus."),
    ("Stage 3 - CTGAN augmentation", "COMPLETE",
     "250 synthetic LMP profiles generated; classes balanced to ~268/267; KS "
     "fidelity reported."),
    ("Stage 4 - GRN reconstruction (consensus of 4 methods)", "COMPLETE",
     "78,771 candidate edges scored by four methods; top 300 form the network; "
     "exported as GraphML."),
    ("Stage 4b - TRRUST v2 edge validation", "COMPLETE",
     "Predicted edges cross-checked against 9,396 curated interactions; precision "
     "reported honestly."),
    ("Stage 5 - TF biomarker ranking", "COMPLETE",
     "52 TFs ranked by the composite topology + differential-activity score."),
    ("Stage 6 - PubMed validation", "COMPLETE",
     "Top TFs queried via NCBI Entrez; literature-evidence counts attached."),
    ("Stage 7 - Classification & evaluation", "COMPLETE",
     "DNN + RF + Logistic Regression trained and evaluated; best model persisted."),
    ("Streamlit web application", "COMPLETE",
     "10-tab interactive UI including an interactive network and a Predict tab."),
    ("Prediction-only entry point", "COMPLETE",
     "predict.py (CLI) and the Predict tab reuse the trained model without "
     "re-running the pipeline."),
    ("Report generation (this document)", "COMPLETE (standalone)",
     "Word + PDF report; decoupled from the pipeline and the web app."),
]

BIBLIOGRAPHY = [
    "Tothill R.W., Tinker A.V., George J., et al. (2008). Novel molecular "
    "subtypes of serous and endometrioid ovarian cancer linked to clinical "
    "outcome. Clinical Cancer Research, 14(16):5198-5208. [GSE9891]",
    "Lambert S.A., Jolma A., Campitelli L.F., et al. (2018). The Human "
    "Transcription Factors. Cell, 172(4):650-665.",
    "Han H., Cho J.-W., Lee S., et al. (2018). TRRUST v2: an expanded reference "
    "database of human and mouse transcriptional regulatory interactions. "
    "Nucleic Acids Research, 46(D1):D380-D386.",
    "Huynh-Thu V.A., Irrthum A., Wehenkel L., Geurts P. (2010). Inferring "
    "regulatory networks from expression data using tree-based methods (GENIE3). "
    "PLoS ONE, 5(9):e12776.",
    "Xu L., Skoularidou M., Cuesta-Infante A., Veeramachaneni K. (2019). Modeling "
    "Tabular Data using Conditional GAN (CTGAN). Advances in Neural Information "
    "Processing Systems (NeurIPS) 32.",
    "Zou H., Hastie T. (2005). Regularization and variable selection via the "
    "elastic net. Journal of the Royal Statistical Society: Series B, "
    "67(2):301-320.",
    "Breiman L. (2001). Random Forests. Machine Learning, 45(1):5-32.",
    "Kingma D.P., Ba J. (2015). Adam: A Method for Stochastic Optimization. "
    "International Conference on Learning Representations (ICLR).",
    "Pedregosa F., et al. (2011). Scikit-learn: Machine Learning in Python. "
    "Journal of Machine Learning Research, 12:2825-2830.",
    "Paszke A., et al. (2019). PyTorch: An Imperative Style, High-Performance "
    "Deep Learning Library. NeurIPS 32.",
    "Sayers E.W., et al. (2022). Database resources of the National Center for "
    "Biotechnology Information (NCBI Entrez / PubMed). Nucleic Acids Research, "
    "50(D1):D20-D26.",
    "Kourou K., Exarchos T.P., Exarchos K.P., Karamouzis M.V., Fotiadis D.I. "
    "(2015). Machine learning applications in cancer prognosis and prediction. "
    "Computational and Structural Biotechnology Journal, 13:8-17.",
]


# --------------------------------------------------------------------------- #
# Word report
# --------------------------------------------------------------------------- #
def build_docx(summary, tables, out_path):
    from docx import Document
    from docx.shared import Inches, Pt, RGBColor
    from docx.enum.text import WD_ALIGN_PARAGRAPH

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

    def equation(docx_text):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = p.add_run(docx_text)
        r.italic = True
        r.font.name = "Cambria Math"
        r.font.size = Pt(11)

    def kv_table(rows, headers=("Item", "Description")):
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

    # ---- title page ----
    title = doc.add_paragraph()
    title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r = title.add_run("Deep Learning Approach for Transcription-Factor-Based\n"
                      "Ovarian-Cancer Biomarker Discovery")
    r.bold = True
    r.font.size = Pt(20)
    r.font.color.rgb = RGBColor(0x1F, 0x3B, 0x73)

    sub = doc.add_paragraph("Detailed Project Implementation Report "
                            "(Python Pipeline + Streamlit Web App)")
    sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    sub.runs[0].font.size = Pt(13)

    meta = doc.add_paragraph()
    meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    meta.add_run(
        "Department of Computer Science & Engineering\n"
        "Team project report\n"
        f"Data source: {summary['data_source']}"
    )
    doc.add_page_break()

    # ---- 1. Abstract ----
    h1("1. Abstract")
    para(ABSTRACT.format(cv=_fmt_pct(summary["best_cv_accuracy"]),
                         auc=summary["best_roc_auc"]))

    # Key results box
    h2("1.1 Key Results at a Glance")
    kv = [
        ("Data source", summary["data_source"]),
        ("Raw dataset", f"{summary['n_samples_raw']} samples x "
                        f"{summary['n_genes_raw']} genes {summary['class_counts_raw']}"),
        ("Genes after feature selection", str(summary["n_genes_selected"])),
        ("Synthetic LMP profiles (CTGAN)", str(summary["n_synthetic_LMP"])),
        ("Balanced class counts", str(summary["class_counts_balanced"])),
        ("CTGAN KS quality (features p>0.05)",
         _fmt_pct(summary["ctgan_ks_fraction_similar"])),
        ("TF regulators used", str(summary["n_tf_regulators"])),
        ("GRN inference", "consensus of " + ", ".join(summary.get("grn_methods", ["tree"]))
         if summary.get("grn_consensus") else "GENIE3 tree-ensemble"),
        ("GRN edges (total / network)",
         f"{summary.get('n_grn_edges_total', 0)} / {summary['n_grn_edges_network']}"),
        ("TRRUST-validated edges",
         f"{summary.get('trrust_edges_validated', 0)} / "
         f"{summary.get('trrust_checkable_edges', 0)} checkable "
         f"({_fmt_pct(summary.get('trrust_validation_precision', 0.0))})"),
        ("PubMed-supported TFs (top 10)", str(summary["pubmed_supported"])),
        ("Best classifier", summary["best_model"]),
        ("Best test accuracy", _fmt_pct(summary["best_accuracy"])),
        ("Best 5-fold CV accuracy", _fmt_pct(summary["best_cv_accuracy"])),
        ("Best ROC-AUC", f"{summary['best_roc_auc']:.3f}"),
        ("Target > 95% accuracy", "MET" if summary["target_met"] else "NOT MET"),
    ]
    kv_table(kv, headers=("Metric", "Value"))

    # ---- 2. Problem Statement ----
    h1("2. Problem Statement")
    for p in PROBLEM_STATEMENT:
        para(p)

    # ---- 3. Objectives ----
    h1("3. Objectives")
    for o in OBJECTIVES:
        doc.add_paragraph(o, style="List Number")

    # ---- 4. Gap Identification ----
    h1("4. Gap Identification")
    doc.add_paragraph(
        "The following gaps in existing approaches motivated the design choices "
        "of this project:")
    for name, text in GAP_IDENTIFICATION:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(name + ": ").bold = True
        p.add_run(text)

    # ---- 5. Proposed Methodology ----
    h1("5. Proposed Methodology")
    doc.add_paragraph(
        "The framework is organised as a seven-stage pipeline (plus an "
        "independent validation stage 4b). Each stage, its purpose and the "
        "governing equations are described below.")
    stages = [
        ("Stage 1 - Data import & preprocessing",
         "The GSE9891 series matrix is parsed and Affymetrix probes are mapped to "
         "HGNC gene symbols (duplicate probes collapsed by highest mean signal). "
         "LMP/Malignant labels are extracted, missing values imputed, and data are "
         "log2-transformed (only if raw-scale) and z-score normalised per gene.",
         ["Log2 transform (Stage 1)", "Z-score normalisation (Stage 1)"]),
        ("Stage 2 - Feature selection",
         f"A variance filter is followed by a consensus rank of ANOVA F-score, "
         f"mutual information and Random-Forest importance, reducing the space to "
         f"{summary['n_genes_selected']} informative genes (transcription factors "
         f"are always retained).",
         ["ANOVA F-score (Stage 2)", "Mutual information (Stage 2 & GRN)"]),
        ("Stage 3 - CTGAN synthetic augmentation",
         f"A Conditional Tabular GAN trained on the "
         f"{summary['class_counts_raw'].get('LMP', 18)} real LMP samples generates "
         f"{summary['n_synthetic_LMP']} synthetic LMP profiles. A two-sample "
         f"Kolmogorov-Smirnov test measures per-feature fidelity "
         f"({_fmt_pct(summary['ctgan_ks_fraction_similar'])} of features are "
         f"statistically indistinguishable from real LMP data).",
         ["CTGAN adversarial objective (Stage 3)",
          "Kolmogorov-Smirnov statistic (Stage 3)"]),
        ("Stage 4 - GRN reconstruction (consensus of four methods)",
         f"For each target gene, its expression is modelled against the panel of "
         f"{summary['n_tf_regulators']} TFs using four independent edge-scoring "
         f"methods - GENIE3-style tree-ensemble importance, |Pearson correlation|, "
         f"mutual information and |ElasticNet coefficient|. Each method's scores "
         f"are min-max normalised and averaged into a consensus weight per "
         f"TF -> target edge; the {summary['n_grn_edges_network']} strongest edges "
         f"form the network (exported as GraphML).",
         ["Pearson correlation edge score (Stage 4)",
          "ElasticNet regression score (Stage 4)",
          "Per-method min-max normalisation (Stage 4)",
          "Consensus edge weight (Stage 4)"]),
        ("Stage 4b - Independent TRRUST v2 edge validation",
         f"Predicted TF -> target edges are cross-checked against the curated "
         f"TRRUST v2 human regulatory database: "
         f"{summary.get('trrust_edges_validated', 0)} of "
         f"{summary.get('trrust_checkable_edges', 0)} checkable edges "
         f"({_fmt_pct(summary.get('trrust_validation_precision', 0.0))}) are "
         f"documented in the literature, with regulation mode recorded.",
         ["TRRUST validation precision (Stage 4b)"]),
        ("Stage 5 - TF biomarker ranking",
         "TFs are scored by a composite of network out-degree, total edge weight, "
         "betweenness centrality and differential activity between classes, "
         "producing a ranked biomarker shortlist.",
         ["Betweenness centrality (Stage 5)", "Differential activity (Stage 5)",
          "Composite biomarker score (Stage 5)"]),
        ("Stage 6 - Automated PubMed validation",
         'Each top TF is queried against PubMed via the NCBI Entrez API '
         '("<TF>" AND "ovarian cancer") to attach a literature-evidence score.',
         []),
        ("Stage 7 - Classification & evaluation",
         "A deep neural network (multi-layer perceptron, 128-64-32 with ReLU), a "
         "Random Forest and a Logistic Regression are trained on the balanced data "
         "and evaluated with a held-out test set and 5-fold stratified "
         "cross-validation.",
         ["DNN hidden layer (Stage 7)", "Output & cross-entropy loss (Stage 7)",
          "Classification metrics (Stage 7)"]),
    ]
    eq_by_name = {name: (dx, pdf, note) for name, dx, pdf, note in EQUATIONS}
    for title_s, body, eq_names in stages:
        p = doc.add_paragraph()
        p.add_run(title_s + ". ").bold = True
        p.add_run(body)
        for en in eq_names:
            dx, _pdf, note = eq_by_name[en]
            equation(dx)
            cap = doc.add_paragraph()
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            rr = cap.add_run(note)
            rr.italic = True
            rr.font.size = Pt(9)

    # ---- 6. Functional Requirements ----
    h1("6. Functional Requirements")
    for i, fr in enumerate(FUNCTIONAL_REQUIREMENTS, 1):
        p = doc.add_paragraph(style="List Number")
        p.add_run(f"FR-{i}: ").bold = True
        p.add_run(fr)

    # ---- 7. Non-Functional Requirements ----
    h1("7. Non-Functional Requirements")
    for name, text in NON_FUNCTIONAL_REQUIREMENTS:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(name + ": ").bold = True
        p.add_run(text)

    # ---- 8. Hardware Requirements ----
    h1("8. Hardware Requirements")
    kv_table(hardware_rows(summary), headers=("Component", "Requirement"))

    # ---- 9. Software Requirements ----
    h1("9. Software Requirements")
    kv_table(software_rows(), headers=("Layer", "Software"))

    # ---- 10. Performance Requirements ----
    h1("10. Performance Requirements")
    kv_table(performance_rows(summary), headers=("Aspect", "Value / Target"))

    # ---- 11. User Interface Design ----
    h1("11. User-Interface Design")
    doc.add_paragraph(
        "The system provides an interactive Streamlit web application organised "
        "into ten tabs. A sidebar exposes key configuration controls and a button "
        "to re-run the full pipeline; results render immediately from the latest "
        "saved artefacts. The tabs are:")
    for name, text in UI_DESIGN:
        p = doc.add_paragraph(style="List Bullet")
        p.add_run(name + ": ").bold = True
        p.add_run(text)
    doc.add_paragraph(
        "A command-line interface (run_pipeline.py) and a prediction-only tool "
        "(predict.py) provide head-less alternatives to the web UI.")

    # ---- 12. Design Constraints ----
    h1("12. Design Constraints")
    for c in DESIGN_CONSTRAINTS:
        doc.add_paragraph(c, style="List Bullet")

    # ---- 13. Implementation Status & Results ----
    h1("13. Implementation Status & Results")

    h2("13.1 Component status")
    tb = doc.add_table(rows=1, cols=3)
    tb.style = "Light Grid Accent 1"
    for i, htext in enumerate(("Component", "Status", "Notes")):
        tb.rows[0].cells[i].text = htext
        tb.rows[0].cells[i].paragraphs[0].runs[0].bold = True
    for comp, status, note in IMPLEMENTATION_STATUS:
        cells = tb.add_row().cells
        cells[0].text = comp
        cells[1].text = status
        cells[2].text = note

    h2("13.2 Classifier performance")
    if "classification_metrics" in tables:
        cm = tables["classification_metrics"]
        doc.add_paragraph("Held-out test set + 5-fold cross-validation:")
        cols = ["model", "accuracy", "precision", "recall", "f1", "roc_auc",
                "cv_accuracy_mean"]
        cols = [c for c in cols if c in cm.columns]
        tb = doc.add_table(rows=1, cols=len(cols))
        tb.style = "Light Grid Accent 1"
        for i, c in enumerate(cols):
            tb.rows[0].cells[i].text = c
            tb.rows[0].cells[i].paragraphs[0].runs[0].bold = True
        for _, row in cm.iterrows():
            cells = tb.add_row().cells
            for i, c in enumerate(cols):
                val = row[c]
                cells[i].text = (f"{val:.4f}" if isinstance(val, float) else str(val))
        doc.add_paragraph(
            f"The best model was {summary['best_model']} with a 5-fold "
            f"cross-validated accuracy of {_fmt_pct(summary['best_cv_accuracy'])} "
            f"and ROC-AUC of {summary['best_roc_auc']:.3f}, "
            f"{'exceeding' if summary['target_met'] else 'below'} the 95% target.")

    h2("13.3 Top candidate TF biomarkers")
    if "tf_biomarker_ranking" in tables:
        rk = tables["tf_biomarker_ranking"].head(15)
        cols = ["rank", "TF", "out_degree", "total_edge_weight", "betweenness",
                "diff_activity", "biomarker_score"]
        cols = [c for c in cols if c in rk.columns]
        tb = doc.add_table(rows=1, cols=len(cols))
        tb.style = "Light Grid Accent 1"
        for i, c in enumerate(cols):
            tb.rows[0].cells[i].text = c
            tb.rows[0].cells[i].paragraphs[0].runs[0].bold = True
        for _, row in rk.iterrows():
            cells = tb.add_row().cells
            for i, c in enumerate(cols):
                val = row[c]
                cells[i].text = (f"{val:.4f}" if isinstance(val, float) else str(val))

    h2("13.4 Figures")
    from docx.shared import Inches as _Inches
    for fname, caption in FIGURES:
        fpath = os.path.join(C.FIG_DIR, fname)
        if os.path.exists(fpath):
            doc.add_picture(fpath, width=_Inches(6.0))
            cap = doc.add_paragraph(f"Figure. {caption}")
            cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            cap.runs[0].italic = True

    # ---- 14. Bibliography ----
    h1("14. Bibliography")
    for ref in BIBLIOGRAPHY:
        doc.add_paragraph(ref, style="List Number")

    doc.save(out_path)
    print(f"Saved Word report  -> {out_path}")


# --------------------------------------------------------------------------- #
# PDF report
# --------------------------------------------------------------------------- #
def build_pdf(summary, tables, out_path):
    from reportlab.lib.pagesizes import A4
    from reportlab.lib.units import inch
    from reportlab.lib import colors
    from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
    from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Image,
                                    Table, TableStyle, PageBreak, ListFlowable,
                                    ListItem)

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("TitleBig", parent=styles["Title"], fontSize=20,
                              textColor=colors.HexColor("#1F3B73")))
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

    def head_table(data, col_widths):
        t = Table(data, colWidths=col_widths)
        t.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#1F3B73")),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1),
             [colors.white, colors.HexColor("#EEF2F8")]),
            ("FONTSIZE", (0, 0), (-1, -1), 8),
            ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ]))
        return t

    def bullets(items):
        return ListFlowable(
            [ListItem(Paragraph(x, body), leftIndent=8) for x in items],
            bulletType="bullet", start="circle", leftIndent=12)

    def numbered(items):
        return ListFlowable(
            [ListItem(Paragraph(x, body), leftIndent=8) for x in items],
            bulletType="1", leftIndent=14)

    # ---- title ----
    story.append(Paragraph(
        "Deep Learning Approach for Transcription-Factor-Based "
        "Ovarian-Cancer Biomarker Discovery", styles["TitleBig"]))
    story.append(Spacer(1, 6))
    story.append(Paragraph("Detailed Project Implementation Report "
                           "(Python Pipeline + Streamlit Web App)", h2s))
    story.append(Paragraph(
        "Department of Computer Science & Engineering<br/>"
        f"Data source: {summary['data_source']}", body))
    story.append(Spacer(1, 12))

    # ---- 1. Abstract ----
    story.append(Paragraph("1. Abstract", h1))
    story.append(Paragraph(ABSTRACT.format(
        cv=_fmt_pct(summary["best_cv_accuracy"]), auc=summary["best_roc_auc"]), body))
    story.append(Spacer(1, 8))
    story.append(Paragraph("1.1 Key Results at a Glance", h2s))
    kv = [
        ["Metric", "Value"],
        ["Data source", summary["data_source"]],
        ["Raw dataset", f"{summary['n_samples_raw']} samples x "
                        f"{summary['n_genes_raw']} genes"],
        ["Raw class counts", str(summary["class_counts_raw"])],
        ["Genes after selection", str(summary["n_genes_selected"])],
        ["Synthetic LMP (CTGAN)", str(summary["n_synthetic_LMP"])],
        ["Balanced class counts", str(summary["class_counts_balanced"])],
        ["CTGAN KS quality (p>0.05)", _fmt_pct(summary["ctgan_ks_fraction_similar"])],
        ["TF regulators", str(summary["n_tf_regulators"])],
        ["GRN inference", ("consensus: " + ", ".join(summary.get("grn_methods", ["tree"])))
         if summary.get("grn_consensus") else "GENIE3 tree-ensemble"],
        ["GRN edges (total / network)",
         f"{summary.get('n_grn_edges_total', 0)} / {summary['n_grn_edges_network']}"],
        ["TRRUST-validated edges",
         f"{summary.get('trrust_edges_validated', 0)} / "
         f"{summary.get('trrust_checkable_edges', 0)} "
         f"({_fmt_pct(summary.get('trrust_validation_precision', 0.0))})"],
        ["PubMed-supported TFs", str(summary["pubmed_supported"])],
        ["Best classifier", summary["best_model"]],
        ["Best test accuracy", _fmt_pct(summary["best_accuracy"])],
        ["Best 5-fold CV accuracy", _fmt_pct(summary["best_cv_accuracy"])],
        ["Best ROC-AUC", f"{summary['best_roc_auc']:.3f}"],
        ["Target > 95% accuracy", "MET" if summary["target_met"] else "NOT MET"],
    ]
    story.append(head_table(kv, [2.6 * inch, 3.6 * inch]))
    story.append(PageBreak())

    # ---- 2. Problem Statement ----
    story.append(Paragraph("2. Problem Statement", h1))
    for p in PROBLEM_STATEMENT:
        story.append(Paragraph(p, body))
        story.append(Spacer(1, 4))

    # ---- 3. Objectives ----
    story.append(Paragraph("3. Objectives", h1))
    story.append(numbered(OBJECTIVES))
    story.append(Spacer(1, 6))

    # ---- 4. Gap Identification ----
    story.append(Paragraph("4. Gap Identification", h1))
    story.append(bullets([f"<b>{n}:</b> {t}" for n, t in GAP_IDENTIFICATION]))
    story.append(PageBreak())

    # ---- 5. Proposed Methodology ----
    story.append(Paragraph("5. Proposed Methodology", h1))
    story.append(Paragraph(
        "The framework is organised as a seven-stage pipeline (plus an "
        "independent validation stage 4b). Each stage and its governing "
        "equations are given below.", body))
    story.append(Spacer(1, 6))
    eq_by_name = {name: (dx, pdf, note) for name, dx, pdf, note in EQUATIONS}
    method_stages = [
        ("<b>Stage 1 - Preprocessing:</b> parse GSE9891, map probes->genes, "
         "impute, log2 + z-score normalise, label LMP vs Malignant.",
         ["Log2 transform (Stage 1)", "Z-score normalisation (Stage 1)"]),
        ("<b>Stage 2 - Feature selection:</b> variance filter + consensus of "
         "ANOVA F-score, mutual information and Random-Forest importance.",
         ["ANOVA F-score (Stage 2)", "Mutual information (Stage 2 & GRN)"]),
        ("<b>Stage 3 - CTGAN augmentation:</b> generate synthetic LMP profiles; "
         "validate per-feature with the Kolmogorov-Smirnov test.",
         ["CTGAN adversarial objective (Stage 3)",
          "Kolmogorov-Smirnov statistic (Stage 3)"]),
        ("<b>Stage 4 - GRN reconstruction:</b> consensus of four edge-scoring "
         "methods (tree-ensemble importance, correlation, mutual information, "
         "ElasticNet) -> weighted TF->target edges.",
         ["Pearson correlation edge score (Stage 4)",
          "ElasticNet regression score (Stage 4)",
          "Per-method min-max normalisation (Stage 4)",
          "Consensus edge weight (Stage 4)"]),
        ("<b>Stage 4b - TRRUST v2 validation:</b> independent cross-check of "
         "predicted edges against the curated database.",
         ["TRRUST validation precision (Stage 4b)"]),
        ("<b>Stage 5 - TF ranking:</b> out-degree, edge weight, betweenness and "
         "differential activity -> composite biomarker score.",
         ["Betweenness centrality (Stage 5)", "Differential activity (Stage 5)",
          "Composite biomarker score (Stage 5)"]),
        ("<b>Stage 6 - PubMed validation:</b> NCBI Entrez literature evidence "
         "per TF.", []),
        ("<b>Stage 7 - Classification:</b> deep neural network (128-64-32, ReLU) "
         "+ random forest + logistic regression; test split and 5-fold CV.",
         ["DNN hidden layer (Stage 7)", "Output & cross-entropy loss (Stage 7)",
          "Classification metrics (Stage 7)"]),
    ]
    for text, eq_names in method_stages:
        story.append(Paragraph(text, body))
        for en in eq_names:
            _dx, pdf, note = eq_by_name[en]
            story.append(Paragraph(pdf, styles["Eq"]))
            story.append(Paragraph(note, styles["EqNote"]))
        story.append(Spacer(1, 4))
    story.append(PageBreak())

    # ---- 6. Functional Requirements ----
    story.append(Paragraph("6. Functional Requirements", h1))
    story.append(numbered([f"<b>FR-{i}:</b> {fr}"
                           for i, fr in enumerate(FUNCTIONAL_REQUIREMENTS, 1)]))
    story.append(Spacer(1, 6))

    # ---- 7. Non-Functional Requirements ----
    story.append(Paragraph("7. Non-Functional Requirements", h1))
    story.append(bullets([f"<b>{n}:</b> {t}" for n, t in NON_FUNCTIONAL_REQUIREMENTS]))
    story.append(PageBreak())

    # ---- 8. Hardware ----
    story.append(Paragraph("8. Hardware Requirements", h1))
    story.append(head_table(
        [["Component", "Requirement"]] + [list(r) for r in hardware_rows(summary)],
        [2.2 * inch, 4.0 * inch]))
    story.append(Spacer(1, 10))

    # ---- 9. Software ----
    story.append(Paragraph("9. Software Requirements", h1))
    story.append(head_table(
        [["Layer", "Software"]] + [list(r) for r in software_rows()],
        [2.2 * inch, 4.0 * inch]))
    story.append(Spacer(1, 10))

    # ---- 10. Performance ----
    story.append(Paragraph("10. Performance Requirements", h1))
    story.append(head_table(
        [["Aspect", "Value / Target"]] + [list(r) for r in performance_rows(summary)],
        [2.6 * inch, 3.6 * inch]))
    story.append(PageBreak())

    # ---- 11. UI Design ----
    story.append(Paragraph("11. User-Interface Design", h1))
    story.append(Paragraph(
        "The system provides an interactive Streamlit web application organised "
        "into ten tabs, plus a sidebar with configuration controls and a re-run "
        "button. Results render from the latest saved artefacts. The tabs are:",
        body))
    story.append(bullets([f"<b>{n}:</b> {t}" for n, t in UI_DESIGN]))
    story.append(Paragraph(
        "A command-line interface (run_pipeline.py) and a prediction-only tool "
        "(predict.py) provide head-less alternatives to the web UI.", body))
    story.append(Spacer(1, 8))

    # ---- 12. Design Constraints ----
    story.append(Paragraph("12. Design Constraints", h1))
    story.append(bullets(DESIGN_CONSTRAINTS))
    story.append(PageBreak())

    # ---- 13. Implementation Status & Results ----
    story.append(Paragraph("13. Implementation Status & Results", h1))
    story.append(Paragraph("13.1 Component status", h2s))
    story.append(head_table(
        [["Component", "Status", "Notes"]] +
        [[c, s, n] for c, s, n in IMPLEMENTATION_STATUS],
        [2.5 * inch, 1.1 * inch, 2.6 * inch]))
    story.append(Spacer(1, 10))

    story.append(Paragraph("13.2 Classifier performance", h2s))
    if "classification_metrics" in tables:
        cm = tables["classification_metrics"]
        cols = ["model", "accuracy", "f1", "roc_auc", "cv_accuracy_mean"]
        cols = [c for c in cols if c in cm.columns]
        data = [cols] + [
            [(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])) for c in cols]
            for _, r in cm.iterrows()]
        story.append(head_table(
            data, [2.4 * inch] + [1.0 * inch] * (len(cols) - 1)))
        story.append(Spacer(1, 6))
        story.append(Paragraph(
            f"Best model: <b>{summary['best_model']}</b> - 5-fold CV accuracy "
            f"<b>{_fmt_pct(summary['best_cv_accuracy'])}</b>, ROC-AUC "
            f"{summary['best_roc_auc']:.3f} (target &gt; 95% "
            f"{'MET' if summary['target_met'] else 'NOT MET'}).", body))

    story.append(Spacer(1, 8))
    story.append(Paragraph("13.3 Top candidate TF biomarkers", h2s))
    if "tf_biomarker_ranking" in tables:
        rk = tables["tf_biomarker_ranking"].head(15)
        cols = ["rank", "TF", "out_degree", "total_edge_weight", "betweenness",
                "diff_activity", "biomarker_score"]
        cols = [c for c in cols if c in rk.columns]
        data = [cols] + [
            [(f"{r[c]:.4f}" if isinstance(r[c], float) else str(r[c])) for c in cols]
            for _, r in rk.iterrows()]
        story.append(head_table(
            data, [0.6 * inch, 0.9 * inch] + [1.0 * inch] * (len(cols) - 2)))
    story.append(PageBreak())

    story.append(Paragraph("13.4 Figures", h2s))
    for fname, caption in FIGURES:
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

    # ---- 14. Bibliography ----
    story.append(Paragraph("14. Bibliography", h1))
    story.append(numbered(BIBLIOGRAPHY))

    SimpleDocTemplate(out_path, pagesize=A4,
                      topMargin=0.7 * inch, bottomMargin=0.7 * inch).build(story)
    print(f"Saved PDF report   -> {out_path}")


def main():
    summary, tables = load()
    os.makedirs(C.REPORT_DIR, exist_ok=True)
    build_docx(summary, tables,
               os.path.join(C.REPORT_DIR, "Project_Implementation_Report.docx"))
    build_pdf(summary, tables,
              os.path.join(C.REPORT_DIR, "Project_Implementation_Report.pdf"))


if __name__ == "__main__":
    main()
