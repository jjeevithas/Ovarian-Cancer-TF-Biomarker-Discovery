"""
Stage 6 - Automated Biological Validation (PubMed / NCBI Entrez)
================================================================

For each top-ranked transcription factor, PubMed is queried through the NCBI
Entrez E-utilities (via Biopython) with a term such as

    "STAT3" AND "ovarian cancer"

The number of matching articles becomes an *evidence score*, and the top
article PMIDs/titles are recorded. TFs with literature support are flagged as
"literature-supported"; those without as "potentially novel".

If the network / Entrez service is unreachable, the stage degrades gracefully
and records the failure rather than crashing the pipeline.

Outputs
-------
results/tables/pubmed_validation.csv
"""
from __future__ import annotations

import os
import time

import pandas as pd

import config as C


def _query_pubmed(tf: str):
    """Return (hit_count, [pmids]) for '<tf> AND ovarian cancer'."""
    from Bio import Entrez

    Entrez.email = C.ENTREZ_EMAIL
    term = C.PUBMED_QUERY_TEMPLATE.format(tf=tf)
    handle = Entrez.esearch(db="pubmed", term=term, retmax=5)
    record = Entrez.read(handle)
    handle.close()
    return int(record["Count"]), list(record.get("IdList", []))


def run(ranking: pd.DataFrame | None = None):
    print("=" * 70)
    print("STAGE 6 : AUTOMATED PUBMED VALIDATION")
    print("=" * 70)

    if ranking is None:
        ranking = pd.read_csv(os.path.join(C.TABLE_DIR, "tf_biomarker_ranking.csv"),
                              index_col=0)

    top = ranking.head(C.PUBMED_TOP_N)
    rows = []
    online = True
    for tf in top.index:
        hits, pmids = 0, []
        status = "offline"
        if online:
            try:
                hits, pmids = _query_pubmed(tf)
                status = "ok"
                time.sleep(0.4)                              # be polite to NCBI
            except Exception as exc:
                print(f"  [WARN] PubMed query failed for {tf}: {exc}")
                online = False                               # stop hammering
                status = "offline"
        rows.append({
            "TF": tf,
            "pubmed_hits": hits,
            "evidence": "literature-supported" if hits > 0 else
                        ("potentially-novel" if status == "ok" else "not-checked"),
            "top_pmids": ";".join(pmids),
            "query_status": status,
        })
        print(f"  {tf:<12} hits={hits:<6} status={status}")

    report = pd.DataFrame(rows)
    report.to_csv(os.path.join(C.TABLE_DIR, "pubmed_validation.csv"), index=False)
    n_supported = (report["evidence"] == "literature-supported").sum()
    print(f"Literature-supported TFs: {n_supported}/{len(report)}")
    print("Saved -> pubmed_validation.csv")
    return report


if __name__ == "__main__":
    run()
