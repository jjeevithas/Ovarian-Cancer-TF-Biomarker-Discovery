# Deep Learning Approach for Transcription-Factor–Based Ovarian-Cancer Biomarker Discovery

A full Python implementation of the project described in `Project_Report.pdf`. It
runs the complete biomarker-discovery pipeline and saves every result (tables,
trained models, figures) **and** ships an interactive **Streamlit web
application** for exploring the results.

Two ways to use it:

1. **Batch pipeline** — `python run_pipeline.py` runs everything head-less and
   writes all artefacts to `results/`.
2. **Streamlit web app** — `streamlit run app.py` gives an interactive UI to run
   the pipeline, explore the regulatory network, and download every artefact.

An optional standalone script (`generate_report.py`) can build a Word + PDF
summary from the latest results — it is **not** part of the pipeline or the app.

---

## Pipeline stages (as per the report)

| Stage | Module | What it does |
|-------|--------|--------------|
| 1. Data import & preprocessing | `src/s1_data_loader.py` | Loads real **GSE9891** (285 samples, GPL570), maps probes→gene symbols, extracts LMP/Malignant labels, log2 + z-score normalises. Falls back to a report-faithful synthetic dataset if the raw files are missing. |
| 2. Feature selection | `src/s2_feature_selection.py` | Variance filter + consensus of ANOVA F-score, mutual information and Random-Forest importance → top informative genes (TFs always retained). |
| 3. CTGAN augmentation | `src/s3_ctgan_augmentation.py` | Conditional Tabular GAN generates ≥250 synthetic LMP profiles to rebalance the minority class; KS-test quality check. |
| 4. GRN reconstruction (**consensus of 4 methods**) | `src/s4_grn_reconstruction.py` | Infers TF→target edges with **four independent scoring methods** — tree-ensemble importance (GENIE3), correlation, mutual information and ElasticNet — combined by consensus. Builds a NetworkX graph (+ GraphML for Cytoscape). |
| 4b. **TRRUST v2 validation** | `src/trrust_validation.py` | Independently cross-checks the predicted TF→target edges against the curated **TRRUST v2** database and reports overlap precision + regulation mode. |
| 5. TF biomarker ranking | `src/s5_tf_ranking.py` | Ranks TFs by out-degree, edge weight, betweenness and differential activity. |
| 6. PubMed validation | `src/s6_pubmed_validation.py` | Queries NCBI Entrez (Biopython) `"<TF>" AND "ovarian cancer"` for literature evidence. |
| 7. Classification & evaluation | `src/s7_classification_eval.py` | Deep Neural Network (PyTorch/GPU) + Random Forest + Logistic Regression; accuracy, F1, ROC-AUC, 5-fold CV, confusion matrix. Target **> 95 %** accuracy. |

Figures are produced by `src/visualize.py`; the run is orchestrated by
`run_pipeline.py`; the report by `generate_report.py`; the UI by `app.py`.

---

## Datasets (all public & free)

| Resource | Purpose | Link |
|----------|---------|------|
| **GSE9891** series matrix | Primary expression data (18 LMP + 267 Malignant) | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE9891 |
| **GPL570** annotation | Probe → gene-symbol mapping | https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GPL570 |
| **Lambert et al. 2018** human TF list | Regulator filter (1,639 TFs) | https://humantfs.ccbr.utoronto.ca/ |
| **TRRUST v2** | Independent validation of predicted TF→target edges | https://www.grnpedia.org/trrust/ |
| NCBI PubMed / Entrez | Literature validation | https://www.ncbi.nlm.nih.gov/pubmed/ |

All raw files are already downloaded into `data/raw/` (including
`trrust_rawdata.human.tsv`). A Kaggle/refine.bio alternative for the same
expression data works too — drop any `samples × genes` CSV + label column in and
the loader will use it.

---

## Step-by-step instructions

### 1. Create & activate the virtual environment
The environment already exists as `./venv`. To recreate it from scratch:

```bash
python -m venv venv
venv\Scripts\activate           # Windows (PowerShell/CMD)
# source venv/bin/activate      # Linux / macOS
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

For **GPU acceleration** (optional but recommended), install the CUDA build of
PyTorch instead of the default one (see the *GPU acceleration* section below):

```bash
pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu124
pip install xgboost
```

### 3. Run the full pipeline (head-less)

```bash
python run_pipeline.py
```

This executes all stages and writes tables, models, figures and
`results/results_summary.json`. A console banner shows whether it is running on
GPU or CPU.

> **Only need predictions?** Once the model has been trained *once*, you can skip
> the whole pipeline on other/slower machines and just predict (see below).

### 3b. Predict only (no full pipeline run)

`predict.py` reuses the already-trained model
(`results/models/best_classifier.pkl`) to classify samples as **LMP** vs
**Malignant** — fast and portable.

```bash
# Demo: predict on the real GSE9891 samples already on disk
python predict.py

# Predict on your own expression matrix (rows = samples, columns = gene symbols)
python predict.py --input my_samples.csv --output my_predictions.csv

# If your CSV is already log2 + z-score normalised, skip normalisation
python predict.py --input my_samples.csv --no-normalize
```

Genes the model needs but that are missing are filled with 0; extra genes are
ignored; an optional `label`/`class`/`type` column is used only to report
accuracy. Output defaults to `results/tables/predictions.csv`. The same feature
is available in the web app's **Predict** tab (upload a CSV or run the demo).

### 4. Launch the interactive web app

```bash
streamlit run app.py
```

Then open the URL it prints (default http://localhost:8501). The app has tabs for
Overview, Data, Feature selection, CTGAN, GRN (interactive network), TF ranking,
Validation (PubMed + TRRUST), Classification, **Predict** and Downloads. Use the
sidebar to tune settings and **re-run the whole pipeline**; use the **Predict**
tab to classify new samples with the trained model, and download every artefact.

### (Optional) Generate a Word + PDF report

Report generation is **separate** from the pipeline and the app. If you want a
formatted summary document, run the standalone script after a pipeline run:

```bash
python generate_report.py
```

It writes `reports/Project_Implementation_Report.docx` and `.pdf` from the latest
results.

> The app displays the most recent saved results immediately; you only need to
> run `run_pipeline.py` (or the sidebar button) when you want to recompute.

---

## Outputs

```
results/
├── figures/     01..12 PNG charts (class balance, PCA, CTGAN quality, GRN,
│                TF ranking, PubMed, TRRUST validation, confusion, ROC, ...)
├── tables/      feature_scores, ctgan_ks_report, grn_edges,
│                trrust_validation, tf_biomarker_ranking, pubmed_validation,
│                classification_metrics, ...
├── models/      grn_graph.graphml, best_classifier.pkl
└── results_summary.json

reports/                         # only if you run the optional generate_report.py
├── Project_Implementation_Report.docx
└── Project_Implementation_Report.pdf
```

---

## GPU acceleration

The pipeline auto-detects an NVIDIA GPU (via PyTorch CUDA) and uses it for the
stages that benefit; it falls back to CPU automatically when no GPU is present,
so the exact same code runs everywhere.

| Stage | GPU backend | GPU-capable? |
|-------|-------------|--------------|
| Stage 3 – CTGAN augmentation | PyTorch CUDA | ✅ |
| Stage 4 – GRN (tree-ensemble method) | XGBoost (`device="cuda"`) | ✅ |
| Stage 7 – Deep Neural Network classifier | PyTorch CUDA (`src/torch_dnn.py`) | ✅ |
| Stage 2 / RF & Logistic-Regression baselines | scikit-learn | ❌ CPU only (no GPU support in sklearn) |

Control it in `src/config.py`:

```python
USE_GPU = True             # set False to force CPU everywhere
GRN_USE_CONSENSUS = True   # False → tree-only GENIE3 (faster)
```

The run banner prints the active device, e.g.
`Compute device: GPU (NVIDIA GeForce RTX 4060 Laptop GPU)`.

---

## Notes
- Fully reproducible via the fixed random seed in `src/config.py`.
- The consensus GRN adds correlation, mutual-information and ElasticNet scoring
  to the tree-ensemble baseline; set `GRN_USE_CONSENSUS = False` for a faster
  tree-only run.
- Stage 4b (TRRUST) and Stage 6 (PubMed) need internet on first use; both degrade
  gracefully offline (TRRUST is cached in `data/raw/`).
- For this small dataset (~535 × 500) the GPU mainly accelerates CTGAN and the
  DNN; per-target GRN fits are tiny, so GPU vs CPU timing there is similar.
