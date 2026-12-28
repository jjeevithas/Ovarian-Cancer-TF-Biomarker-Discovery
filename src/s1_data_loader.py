"""
Stage 1 - Data Import & Preprocessing
=====================================

Loads the GSE9891 ovarian-tumour microarray dataset (285 samples,
GPL570 platform), maps Affymetrix probe IDs to HGNC gene symbols, extracts the
LMP (Low Malignant Potential) vs Malignant class labels, and performs
log2 transformation + z-score normalisation.

If the real GEO/GPL570 files are not present, a high-fidelity *synthetic*
gene-expression matrix that reproduces the geometry described in the project
report (18 LMP + 267 Malignant, real human gene/TF symbols) is generated
instead, so the full pipeline always runs end-to-end.

Outputs
-------
data/processed/expression.csv   samples x genes (normalised)
data/processed/labels.csv       sample -> class
data/processed/meta.json        provenance / summary
"""
from __future__ import annotations

import gzip
import json
import os
from collections import defaultdict

import numpy as np
import pandas as pd

import config as C
from tf_reference import load_tf_list


# --------------------------------------------------------------------------- #
# Real-data loaders
# --------------------------------------------------------------------------- #
def _read_series_matrix(path: str):
    """Parse a GEO *_series_matrix.txt(.gz) file.

    Returns
    -------
    expr : DataFrame (probes x samples)
    types : dict {GSM id -> 'LMP'/'Malignant'}
    """
    opener = gzip.open if path.endswith(".gz") else open
    sample_ids = None
    type_row = None
    data_lines = []
    in_table = False

    with opener(path, "rt", encoding="utf-8", errors="ignore") as fh:
        for line in fh:
            if line.startswith("!Sample_geo_accession"):
                sample_ids = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
            elif line.startswith("!Sample_characteristics_ch1") and "Type :" in line:
                parts = [x.strip().strip('"') for x in line.rstrip("\n").split("\t")[1:]]
                # keep only the row that actually holds the Type characteristic
                if any(p.startswith("Type :") for p in parts):
                    type_row = [p.split(":", 1)[1].strip() if ":" in p else p for p in parts]
            elif line.startswith("!series_matrix_table_begin"):
                in_table = True
            elif line.startswith("!series_matrix_table_end"):
                in_table = False
            elif in_table:
                data_lines.append(line.rstrip("\n"))

    if not data_lines or sample_ids is None:
        raise ValueError("Series matrix could not be parsed.")

    header = [x.strip().strip('"') for x in data_lines[0].split("\t")]
    probe_ids, matrix = [], []
    for row in data_lines[1:]:
        cells = row.split("\t")
        if len(cells) < 2:
            continue
        probe_ids.append(cells[0].strip().strip('"'))
        vals = []
        for c in cells[1:]:
            c = c.strip().strip('"')
            vals.append(np.nan if c in ("", "null", "NA") else float(c))
        matrix.append(vals)

    expr = pd.DataFrame(matrix, index=probe_ids, columns=header[1:])
    types = dict(zip(sample_ids, type_row)) if type_row else {}
    return expr, types


def _load_gpl570_map(path: str) -> dict:
    """Return {probe_id -> gene_symbol} from the GPL570 annotation table."""
    mapping = {}
    with open(path, "rt", encoding="utf-8", errors="ignore") as fh:
        in_table = False
        header = None
        sym_idx = None
        id_idx = None
        for line in fh:
            if line.startswith("!platform_table_begin"):
                in_table = True
                continue
            if line.startswith("!platform_table_end"):
                break
            if in_table:
                cells = line.rstrip("\n").split("\t")
                if header is None:
                    header = cells
                    id_idx = header.index("ID")
                    sym_idx = header.index("Gene Symbol")
                    continue
                if len(cells) <= sym_idx:
                    continue
                sym = cells[sym_idx].strip()
                # multi-symbol fields look like "A /// B"; take the first
                if sym and sym != "":
                    mapping[cells[id_idx].strip()] = sym.split("///")[0].strip()
    return mapping


def _collapse_to_genes(expr: pd.DataFrame, probe2gene: dict) -> pd.DataFrame:
    """Map probes -> gene symbols, collapsing duplicate probes by max mean."""
    genes = expr.index.map(lambda p: probe2gene.get(p))
    expr = expr.copy()
    expr["__gene__"] = genes
    expr = expr.dropna(subset=["__gene__"])
    # For duplicate probes of the same gene, keep the probe with highest mean signal.
    expr["__mean__"] = expr.drop(columns=["__gene__"]).mean(axis=1)
    expr = expr.sort_values("__mean__", ascending=False)
    expr = expr.drop_duplicates(subset="__gene__", keep="first")
    expr = expr.set_index("__gene__").drop(columns="__mean__")
    expr.index.name = "gene"
    return expr


def load_real_dataset():
    """Attempt to build the real GSE9891 gene-level matrix. Returns
    (expr_samples_by_genes, labels) or None on failure."""
    matrix_path = C.GEO_MATRIX_GZ
    gpl_path = os.path.join(C.RAW_DIR, "GPL570_annot.txt")
    if not (os.path.exists(matrix_path) and os.path.exists(gpl_path)):
        return None
    try:
        expr, types = _read_series_matrix(matrix_path)
        probe2gene = _load_gpl570_map(gpl_path)
        expr = _collapse_to_genes(expr, probe2gene)          # genes x samples

        # class labels
        labels = pd.Series(
            {gsm: (C.CLASS_MINORITY if str(t).upper().startswith("LMP")
                   else C.CLASS_MAJORITY)
             for gsm, t in types.items() if gsm in expr.columns},
            name="label",
        )
        expr = expr[labels.index]                            # align order
        expr = expr.T                                        # samples x genes
        return expr, labels
    except Exception as exc:                                 # pragma: no cover
        print(f"[WARN] Real-data load failed ({exc}); using synthetic fallback.")
        return None


# --------------------------------------------------------------------------- #
# Synthetic fallback (report-faithful geometry, real gene symbols)
# --------------------------------------------------------------------------- #
def generate_synthetic_dataset():
    """Create a GSE9891-like expression matrix using real human gene/TF symbols.

    A subset of TFs is designated 'driver' TFs whose activity differs between
    LMP and Malignant classes; their downstream target genes inherit a
    correlated signal, so a genuine TF -> target regulatory structure exists
    for the GRN stage to recover.
    """
    rng = np.random.default_rng(C.RANDOM_SEED)
    tf_all = load_tf_list()
    tf_genes = tf_all[: C.SYN_N_TF]
    n_other = C.SYN_N_GENES - len(tf_genes)
    other_genes = [f"GENE{i:05d}" for i in range(n_other)]
    genes = list(tf_genes) + other_genes

    n = C.SYN_N_LMP + C.SYN_N_MALIGNANT
    labels = np.array([C.CLASS_MINORITY] * C.SYN_N_LMP +
                      [C.CLASS_MAJORITY] * C.SYN_N_MALIGNANT)

    # baseline log2 expression ~ N(7, 2)
    X = rng.normal(7.0, 2.0, size=(n, C.SYN_N_GENES))

    # designate 30 driver TFs and give each a set of downstream targets
    n_drivers = 30
    driver_idx = rng.choice(len(tf_genes), size=n_drivers, replace=False)
    is_lmp = labels == C.CLASS_MINORITY

    for d in driver_idx:
        # class-specific shift for the TF itself
        shift = rng.uniform(2.0, 4.0) * rng.choice([-1, 1])
        X[is_lmp, d] += shift
        # 8-20 downstream targets among the 'other' genes
        n_targets = rng.integers(8, 20)
        targets = rng.choice(range(len(tf_genes), C.SYN_N_GENES),
                             size=n_targets, replace=False)
        for t in targets:
            # target = weighted TF signal + noise  -> recoverable regulation
            w = rng.uniform(0.5, 1.2)
            X[:, t] += w * (X[:, d] - X[:, d].mean())

    X += rng.normal(0, 0.4, size=X.shape)                    # measurement noise
    expr = pd.DataFrame(X, columns=genes,
                        index=[f"S{i:04d}" for i in range(n)])
    labels = pd.Series(labels, index=expr.index, name="label")
    return expr, labels


# --------------------------------------------------------------------------- #
# Preprocessing shared by both paths
# --------------------------------------------------------------------------- #
def preprocess(expr: pd.DataFrame) -> pd.DataFrame:
    """Impute, log2-transform (if needed) and z-score normalise per gene."""
    expr = expr.apply(pd.to_numeric, errors="coerce")
    expr = expr.fillna(expr.mean())                          # mean imputation
    # log2 transform only if data look like raw linear intensities
    if np.nanmax(expr.values) > 100:
        expr = np.log2(expr.clip(lower=1) + 1)
    # z-score per gene (column)
    mu = expr.mean(axis=0)
    sd = expr.std(axis=0).replace(0, 1.0)
    expr = (expr - mu) / sd
    return expr


def run():
    print("=" * 70)
    print("STAGE 1 : DATA IMPORT & PREPROCESSING")
    print("=" * 70)

    real = load_real_dataset()
    if real is not None:
        expr, labels = real
        source = "REAL GSE9891 (NCBI GEO, GPL570)"
    else:
        expr, labels = generate_synthetic_dataset()
        source = "SYNTHETIC (GSE9891-like, real gene/TF symbols)"

    print(f"Data source        : {source}")
    print(f"Raw matrix shape   : {expr.shape[0]} samples x {expr.shape[1]} genes")
    print(f"Class distribution : {labels.value_counts().to_dict()}")

    expr = preprocess(expr)

    expr.to_csv(os.path.join(C.PROCESSED_DIR, "expression.csv"))
    labels.to_csv(os.path.join(C.PROCESSED_DIR, "labels.csv"))
    meta = {
        "source": source,
        "n_samples": int(expr.shape[0]),
        "n_genes": int(expr.shape[1]),
        "class_counts": {k: int(v) for k, v in labels.value_counts().items()},
    }
    with open(os.path.join(C.PROCESSED_DIR, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)

    print(f"Saved -> expression.csv, labels.csv, meta.json")
    return expr, labels, meta


if __name__ == "__main__":
    run()
