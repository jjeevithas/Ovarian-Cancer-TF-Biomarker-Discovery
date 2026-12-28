"""
Stage 3 - Synthetic Data Generation (CTGAN)
===========================================

Trains a Conditional Tabular GAN (CTGAN) on the minority LMP samples in the
reduced feature space and generates >= CTGAN_N_SYNTHETIC synthetic LMP
expression profiles to rebalance the dataset.

Synthetic quality is validated by comparing per-feature distributions between
real and synthetic LMP data with the two-sample Kolmogorov-Smirnov (KS) test.

Outputs
-------
data/processed/expression_balanced.csv
data/processed/labels_balanced.csv
results/tables/ctgan_ks_report.csv
results/models/ctgan_model.pkl
"""
from __future__ import annotations

import os
import warnings

import numpy as np
import pandas as pd
from scipy.stats import ks_2samp

import config as C

warnings.filterwarnings("ignore")


def _train_ctgan(real_minority: pd.DataFrame):
    """Train CTGAN; fall back to a Gaussian sampler if CTGAN is unavailable."""
    try:
        from ctgan import CTGAN

        use_cuda = C.gpu_available()
        batch = min(C.CTGAN_BATCH_SIZE, (len(real_minority) // 10) * 10 or 10)
        model = CTGAN(epochs=C.CTGAN_EPOCHS, batch_size=batch,
                      verbose=False, cuda=use_cuda)
        model.fit(real_minority)
        return model, f"CTGAN [{'GPU' if use_cuda else 'CPU'}]"
    except Exception as exc:                                  # pragma: no cover
        print(f"[WARN] CTGAN unavailable ({exc}); using multivariate Gaussian.")

        class _GaussianSampler:
            def __init__(self, data):
                self.mu = data.mean().values
                self.cov = np.cov(data.values, rowvar=False)
                self.cols = data.columns

            def sample(self, n):
                s = np.random.default_rng(C.RANDOM_SEED).multivariate_normal(
                    self.mu, self.cov, size=n)
                return pd.DataFrame(s, columns=self.cols)

        return _GaussianSampler(real_minority), "Gaussian-fallback"


def run(X_sel: pd.DataFrame | None = None, labels: pd.Series | None = None):
    print("=" * 70)
    print("STAGE 3 : CTGAN SYNTHETIC DATA GENERATION")
    print("=" * 70)

    if X_sel is None:
        X_sel = pd.read_csv(os.path.join(C.PROCESSED_DIR, "expression_selected.csv"),
                            index_col=0)
    if labels is None:
        labels = pd.read_csv(os.path.join(C.PROCESSED_DIR, "labels_balanced.csv")
                             if False else
                             os.path.join(C.PROCESSED_DIR, "labels.csv"),
                             index_col=0).iloc[:, 0]

    minority = X_sel.loc[labels[labels == C.CLASS_MINORITY].index]
    print(f"Real minority ({C.CLASS_MINORITY}) samples : {len(minority)}")

    model, method = _train_ctgan(minority)
    print(f"Generator used : {method}")

    synth = model.sample(C.CTGAN_N_SYNTHETIC)
    synth.index = [f"SYN_LMP_{i:04d}" for i in range(len(synth))]
    synth = synth[X_sel.columns]                             # keep column order

    # --- KS-test synthetic-quality validation ------------------------------
    ks_rows = []
    for col in X_sel.columns:
        stat, p = ks_2samp(minority[col].values, synth[col].values)
        ks_rows.append({"gene": col, "ks_stat": stat, "ks_pvalue": p})
    ks_report = pd.DataFrame(ks_rows)
    frac_similar = (ks_report["ks_pvalue"] > 0.05).mean()
    print(f"KS-test: {frac_similar*100:.1f}% of features statistically "
          f"indistinguishable (p>0.05) from real LMP")

    # --- assemble balanced dataset -----------------------------------------
    X_bal = pd.concat([X_sel, synth], axis=0)
    y_bal = pd.concat([
        labels,
        pd.Series([C.CLASS_MINORITY] * len(synth), index=synth.index, name="label"),
    ])

    X_bal.to_csv(os.path.join(C.PROCESSED_DIR, "expression_balanced.csv"))
    y_bal.to_csv(os.path.join(C.PROCESSED_DIR, "labels_balanced.csv"))
    ks_report.to_csv(os.path.join(C.TABLE_DIR, "ctgan_ks_report.csv"), index=False)

    print(f"Balanced dataset : {y_bal.value_counts().to_dict()}")
    print("Saved -> expression_balanced.csv, labels_balanced.csv, ctgan_ks_report.csv")
    return X_bal, y_bal, minority, synth, ks_report


if __name__ == "__main__":
    run()
