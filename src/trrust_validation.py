"""
Stage 4b - Independent TF->target Edge Validation against TRRUST v2
==================================================================

The report lists **TRRUST v2** (Han et al. 2018) as the reference database for
"independent validation of predicted TF->target edges".  This module checks
which of the GRN's predicted regulatory edges are documented in TRRUST, records
the regulation mode (Activation / Repression / Unknown) and the supporting
PubMed IDs, and reports an overlap "precision".

Only edges whose TF is itself catalogued as a regulator in TRRUST are counted
as *checkable* -- for those edges, absence from TRRUST is genuinely informative
(the pair is either novel or unsupported), whereas for a TF that TRRUST does not
cover at all we simply cannot say.  Precision is therefore reported over the
checkable edges.

Data file: data/raw/trrust_rawdata.human.tsv
  columns (tab-separated, no header): TF, target, mode, PMIDs

Outputs
-------
results/tables/trrust_validation.csv
"""
from __future__ import annotations

import os

import pandas as pd

import config as C


def load_trrust(download_if_missing: bool = True) -> pd.DataFrame:
    """Load the TRRUST human reference as a DataFrame (TF, target, mode, pmids).

    Returns an empty DataFrame (with the right columns) if the file is missing
    and cannot be downloaded, so callers degrade gracefully offline.
    """
    cols = ["TF", "target", "mode", "pmids"]
    path = C.TRRUST_FILE
    if not os.path.exists(path) and download_if_missing:
        try:
            import urllib.request
            import socket
            socket.setdefaulttimeout(60)
            urllib.request.urlretrieve(C.TRRUST_HUMAN_URL, path)
        except Exception as exc:                             # pragma: no cover
            print(f"[WARN] Could not download TRRUST reference ({exc}).")
    if not os.path.exists(path):
        return pd.DataFrame(columns=cols)
    df = pd.read_csv(path, sep="\t", header=None, names=cols,
                     dtype=str, keep_default_na=False)
    df["TF"] = df["TF"].str.strip().str.upper()
    df["target"] = df["target"].str.strip().str.upper()
    return df


def run(top_edges: pd.DataFrame | None = None):
    print("=" * 70)
    print("STAGE 4b : TRRUST v2 EDGE VALIDATION")
    print("=" * 70)

    if top_edges is None:
        edges = pd.read_csv(os.path.join(C.TABLE_DIR, "grn_edges.csv"))
        top_edges = edges.head(C.GRN_EDGE_TOP_K).copy()

    trrust = load_trrust()
    if trrust.empty:
        print("[WARN] TRRUST reference unavailable - skipping edge validation.")
        empty = pd.DataFrame(columns=["TF", "target", "weight", "in_trrust",
                                      "mode", "pmids"])
        empty.to_csv(os.path.join(C.TABLE_DIR, "trrust_validation.csv"),
                     index=False)
        return empty, {"available": False}

    # index of documented directed pairs and the set of catalogued regulators
    pair_lookup = {(r.TF, r.target): (r.mode, r.pmids)
                   for r in trrust.itertuples(index=False)}
    trrust_regulators = set(trrust["TF"])

    rows = []
    for r in top_edges.itertuples(index=False):
        tf = str(r.TF).upper()
        target = str(r.target).upper()
        hit = pair_lookup.get((tf, target))
        rows.append({
            "TF": r.TF,
            "target": r.target,
            "weight": float(r.weight),
            "tf_in_trrust": tf in trrust_regulators,
            "in_trrust": hit is not None,
            "mode": hit[0] if hit else "",
            "pmids": hit[1] if hit else "",
        })

    result = pd.DataFrame(rows)
    result.to_csv(os.path.join(C.TABLE_DIR, "trrust_validation.csv"), index=False)

    n_edges = len(result)
    n_checkable = int(result["tf_in_trrust"].sum())
    n_validated = int(result["in_trrust"].sum())
    precision = (n_validated / n_checkable) if n_checkable else 0.0

    summary = {
        "available": True,
        "n_trrust_interactions": int(len(trrust)),
        "n_edges_checked": n_edges,
        "n_checkable_edges": n_checkable,
        "n_validated_edges": n_validated,
        "validation_precision": precision,
    }

    print(f"TRRUST interactions loaded : {len(trrust)}")
    print(f"Predicted edges checked    : {n_edges}")
    print(f"Edges whose TF is in TRRUST: {n_checkable} (checkable)")
    print(f"Edges confirmed by TRRUST  : {n_validated}")
    print(f"Validation precision       : {precision*100:.1f}% of checkable edges")
    print("Saved -> trrust_validation.csv")
    return result, summary


if __name__ == "__main__":
    run()
