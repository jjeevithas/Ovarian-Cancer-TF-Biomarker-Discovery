"""
Human transcription-factor reference list.

Primary source: Lambert et al. (2018) "The Human Transcription Factors"
(1,639 curated human TFs) downloaded to data/raw/TF_names_v_1.01.txt.

A compact built-in fallback list of well-known human TFs is provided so the
pipeline still restricts candidate regulators to genuine TFs even without the
downloaded file.
"""
from __future__ import annotations

import os

import config as C

# Curated fallback: widely studied human transcription factors, several with
# documented roles in ovarian cancer (e.g. STAT3, TP53, MYC, WT1, FOXM1, PAX8).
_FALLBACK_TFS = [
    "TP53", "MYC", "STAT3", "STAT1", "JUN", "FOS", "FOSB", "FOXM1", "FOXO1",
    "FOXO3", "FOXA1", "FOXA2", "FOXP3", "GATA1", "GATA2", "GATA3", "GATA4",
    "GATA6", "SOX2", "SOX9", "SOX17", "NANOG", "POU5F1", "KLF4", "KLF5",
    "KLF6", "SP1", "SP3", "E2F1", "E2F3", "RB1", "NFKB1", "RELA", "RELB",
    "ESR1", "ESR2", "AR", "PGR", "PPARG", "HIF1A", "EPAS1", "SMAD2", "SMAD3",
    "SMAD4", "SNAI1", "SNAI2", "TWIST1", "ZEB1", "ZEB2", "TCF3", "TCF4",
    "TCF7", "LEF1", "CTNNB1", "MYB", "MYCN", "ETS1", "ETS2", "ELK1", "ELF3",
    "ERG", "ETV1", "ETV4", "SPI1", "RUNX1", "RUNX2", "RUNX3", "CEBPA",
    "CEBPB", "CEBPD", "ATF3", "ATF4", "CREB1", "XBP1", "IRF1", "IRF3",
    "IRF4", "IRF8", "STAT5A", "STAT5B", "STAT6", "NR3C1", "NR5A1", "WT1",
    "PAX2", "PAX8", "HNF1A", "HNF1B", "HNF4A", "MEIS1", "HOXA9", "HOXA10",
    "HOXB13", "CDX2", "TBX2", "TBX3", "TBX21", "EOMES", "GLI1", "GLI2",
    "GLI3", "NOTCH1", "HES1", "HEY1", "ID1", "ID2", "MITF", "TFAP2A",
    "TFAP2C", "YY1", "MAX", "MXI1", "MNT", "USF1", "USF2", "SREBF1",
    "SREBF2", "NFE2L2", "BACH1", "MAF", "MAFB", "NFATC1", "NFATC2",
    "EGR1", "EGR2", "WT1", "ZNF217", "ZNF750", "OVOL1", "OVOL2", "GRHL2",
    "ELF5", "SPDEF", "AR", "MECOM", "SALL4", "LIN28B", "HMGA2", "EZH2",
    "BRCA1", "STAT2", "STAT4", "NR2F2", "ESRRA", "ESRRG", "THRA", "THRB",
    "RARA", "RARB", "RXRA", "VDR", "NR4A1", "PBX1", "TEAD1", "TEAD4",
]


def load_tf_list() -> list[str]:
    """Return the list of human transcription-factor gene symbols."""
    path = os.path.join(C.RAW_DIR, "TF_names_v_1.01.txt")
    if os.path.exists(path):
        with open(path, "rt", encoding="utf-8", errors="ignore") as fh:
            tfs = [ln.strip() for ln in fh if ln.strip() and not ln.startswith("<")]
        # keep plausible gene symbols only
        tfs = [t for t in tfs if t and not t[0].isdigit()]
        if len(tfs) > 200:
            return tfs
    return list(dict.fromkeys(_FALLBACK_TFS))


def tfs_present_in(genes) -> list[str]:
    """Intersection of the TF reference list with the genes available in data."""
    tf_set = set(load_tf_list())
    return [g for g in genes if g in tf_set]
