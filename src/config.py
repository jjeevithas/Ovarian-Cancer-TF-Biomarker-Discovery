"""
Central configuration for the Ovarian-Cancer Transcription-Factor Biomarker
Discovery pipeline.

All tunable constants, paths and random seeds live here so that every stage of
the pipeline is reproducible and easy to adjust.
"""
from __future__ import annotations

import os
import random

import numpy as np

# --------------------------------------------------------------------------- #
# Reproducibility
# --------------------------------------------------------------------------- #
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

# --------------------------------------------------------------------------- #
# Directory layout
# --------------------------------------------------------------------------- #
SRC_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SRC_DIR)

DATA_DIR = os.path.join(PROJECT_DIR, "data")
RAW_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DIR = os.path.join(DATA_DIR, "processed")

RESULTS_DIR = os.path.join(PROJECT_DIR, "results")
FIG_DIR = os.path.join(RESULTS_DIR, "figures")
TABLE_DIR = os.path.join(RESULTS_DIR, "tables")
MODEL_DIR = os.path.join(RESULTS_DIR, "models")

REPORT_DIR = os.path.join(PROJECT_DIR, "reports")

for _d in (RAW_DIR, PROCESSED_DIR, FIG_DIR, TABLE_DIR, MODEL_DIR, REPORT_DIR):
    os.makedirs(_d, exist_ok=True)

# --------------------------------------------------------------------------- #
# Dataset parameters (mirrors the GSE9891 study described in the report)
# --------------------------------------------------------------------------- #
GSE_ACCESSION = "GSE9891"
GEO_MATRIX_URL = (
    "https://ftp.ncbi.nlm.nih.gov/geo/series/GSE9nnn/"
    "GSE9891/matrix/GSE9891_series_matrix.txt.gz"
)
GEO_MATRIX_GZ = os.path.join(RAW_DIR, "GSE9891_series_matrix.txt.gz")

# Class labels used throughout the project
CLASS_MINORITY = "LMP"          # Low Malignant Potential (under-represented)
CLASS_MAJORITY = "Malignant"    # invasive / high-grade tumours
CLASSES = [CLASS_MINORITY, CLASS_MAJORITY]

# Synthetic-dataset geometry (used when the real matrix is unavailable).
# Numbers deliberately follow the GSE9891 description in the report:
# 285 samples (18 LMP + 267 malignant), ~22,878 gene features.
SYN_N_LMP = 18
SYN_N_MALIGNANT = 267
SYN_N_GENES = 3000          # reduced from 22,878 for a laptop-friendly demo
SYN_N_TF = 300              # transcription factors seeded into the feature space

# --------------------------------------------------------------------------- #
# Feature selection
# --------------------------------------------------------------------------- #
VARIANCE_TOP_K = 1500       # keep the K highest-variance genes first
SELECT_TOP_K = 500          # final number of informative genes (report: 500-1000)

# --------------------------------------------------------------------------- #
# CTGAN synthetic augmentation
# --------------------------------------------------------------------------- #
CTGAN_EPOCHS = 300
CTGAN_BATCH_SIZE = 50       # must be divisible by 10 (pac) and small for LMP set
CTGAN_N_SYNTHETIC = 250     # >= 200 synthetic LMP profiles (report requirement)

# --------------------------------------------------------------------------- #
# GRN reconstruction (GENIE3 / tree-ensemble)
# --------------------------------------------------------------------------- #
GRN_N_ESTIMATORS = 200
GRN_TOP_TARGETS = 200       # target genes to regress against the TF panel
GRN_EDGE_TOP_K = 300        # strongest TF -> target edges kept in the network

# The report's PPT specifies "four independent computational pipelines" for GRN
# inference.  We implement four complementary TF->target scoring methods and
# combine them by consensus (rank-averaging) to make the network robust:
#   1. tree        - GENIE3-style tree-ensemble feature importance
#   2. correlation - |Pearson correlation| between TF and target
#   3. mutual_info - mutual information (captures non-linear dependence)
#   4. elasticnet  - |ElasticNet regression coefficient| (sparse linear model)
GRN_USE_CONSENSUS = True
GRN_METHODS = ["tree", "correlation", "mutual_info", "elasticnet"]

# --------------------------------------------------------------------------- #
# TRRUST v2 edge validation
# --------------------------------------------------------------------------- #
# Independent validation of the predicted TF->target edges against the curated
# TRRUST v2 human transcriptional-regulation database (Han et al. 2018).
TRRUST_HUMAN_URL = "https://www.grnpedia.org/trrust/data/trrust_rawdata.human.tsv"
TRRUST_FILE = os.path.join(RAW_DIR, "trrust_rawdata.human.tsv")

# --------------------------------------------------------------------------- #
# TF biomarker ranking
# --------------------------------------------------------------------------- #
TOP_TF_BIOMARKERS = 20      # final ranked biomarker shortlist

# --------------------------------------------------------------------------- #
# PubMed / NCBI Entrez validation
# --------------------------------------------------------------------------- #
ENTREZ_EMAIL = "ieeeprojectsbengaluru@gmail.com"
PUBMED_QUERY_TEMPLATE = '"{tf}" AND "ovarian cancer"'
PUBMED_TOP_N = 10           # number of top TFs to validate against the literature

# --------------------------------------------------------------------------- #
# Classification / evaluation
# --------------------------------------------------------------------------- #
TEST_SIZE = 0.25
CV_FOLDS = 5
TARGET_ACCURACY = 0.95      # project requirement: > 95 % accuracy

# Deep-neural-network (PyTorch) hyper-parameters
DNN_HIDDEN = (128, 64, 32)
DNN_EPOCHS = 300
DNN_LR = 1e-3
DNN_BATCH_SIZE = 32

# --------------------------------------------------------------------------- #
# Hardware acceleration (GPU)
# --------------------------------------------------------------------------- #
USE_GPU = True              # set False to force CPU everywhere


def get_torch_device():
    """Return 'cuda' when a GPU is available and USE_GPU is on, else 'cpu'."""
    if USE_GPU:
        try:
            import torch
            if torch.cuda.is_available():
                return "cuda"
        except Exception:
            pass
    return "cpu"


def gpu_available() -> bool:
    return get_torch_device() == "cuda"
