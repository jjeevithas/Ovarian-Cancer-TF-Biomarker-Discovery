"""
generate_diagrams.py
====================

Generates the nine standard project diagrams as standalone PNG image files
using matplotlib (no external Graphviz/PlantUML dependency required):

  1. Architecture diagram          -> 01_architecture_diagram.png
  2. Proposed system (block)       -> 02_proposed_system.png
  3. Modular design diagram        -> 03_modular_design.png
  4. Sequence diagram              -> 04_sequence_diagram.png
  5. Use-case diagram              -> 05_use_case_diagram.png
  6. Activity diagram              -> 06_activity_diagram.png
  7. Zero-level DFD (context)      -> 07_dfd_level0.png
  8. First-level DFD               -> 08_dfd_level1.png
  9. Second-level DFD (GRN)        -> 09_dfd_level2.png

Standalone utility - not part of run_pipeline.py or the web app.

    python generate_diagrams.py
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import (FancyBboxPatch, Rectangle, FancyArrowPatch,
                                Circle, Ellipse, Polygon)

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))
import config as C

OUT_DIR = os.path.join(C.RESULTS_DIR, "diagrams")
os.makedirs(OUT_DIR, exist_ok=True)

# Palette
CL = dict(
    data="#5B9BD5", proc="#70AD47", model="#ED7D31", ui="#7030A0",
    store="#FFC000", ext="#7F7F7F", dec="#C00000", accent="#1F3B73",
    light="#DEEBF7", band="#EEF2F8",
)
EDGE = "#2A2A2A"


# --------------------------------------------------------------------------- #
# Primitive drawing helpers
# --------------------------------------------------------------------------- #
def box(ax, cx, cy, w, h, text, fc, tc="white", fs=9, ec=EDGE, rounded=True,
        bold=True, lw=1.3, z=3):
    if rounded:
        p = FancyBboxPatch((cx - w / 2, cy - h / 2), w, h,
                           boxstyle="round,pad=0.02,rounding_size=0.10",
                           linewidth=lw, edgecolor=ec, facecolor=fc, zorder=z)
    else:
        p = Rectangle((cx - w / 2, cy - h / 2), w, h, linewidth=lw,
                      edgecolor=ec, facecolor=fc, zorder=z)
    ax.add_patch(p)
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, color=tc,
            weight="bold" if bold else "normal", zorder=z + 1, wrap=True)
    return dict(cx=cx, cy=cy, w=w, h=h,
                top=(cx, cy + h / 2), bot=(cx, cy - h / 2),
                left=(cx - w / 2, cy), right=(cx + w / 2, cy))


def cyl(ax, cx, cy, w, h, text, fc=CL["store"], tc="black", fs=8.5, z=3):
    """Data-store cylinder."""
    ell_h = h * 0.18
    body = Rectangle((cx - w / 2, cy - h / 2 + ell_h / 2), w, h - ell_h,
                     facecolor=fc, edgecolor=EDGE, lw=1.3, zorder=z)
    ax.add_patch(body)
    ax.add_patch(Ellipse((cx, cy + h / 2 - ell_h / 2), w, ell_h, facecolor=fc,
                         edgecolor=EDGE, lw=1.3, zorder=z + 1))
    ax.add_patch(Ellipse((cx, cy - h / 2 + ell_h / 2), w, ell_h, facecolor=fc,
                         edgecolor=EDGE, lw=1.3, zorder=z))
    # cover the top line of the body rectangle
    ax.add_patch(Rectangle((cx - w / 2, cy - h / 2 + ell_h / 2), w, h - ell_h,
                           facecolor=fc, edgecolor="none", zorder=z))
    ax.add_patch(Ellipse((cx, cy + h / 2 - ell_h / 2), w, ell_h, facecolor=fc,
                         edgecolor=EDGE, lw=1.3, zorder=z + 1))
    ax.text(cx, cy - ell_h / 2, text, ha="center", va="center", fontsize=fs,
            color=tc, weight="bold", zorder=z + 2)
    return dict(cx=cx, cy=cy, w=w, h=h, top=(cx, cy + h / 2),
                bot=(cx, cy - h / 2), left=(cx - w / 2, cy),
                right=(cx + w / 2, cy))


def arrow(ax, p1, p2, color=EDGE, lw=1.5, style="-|>", rad=0.0, ls="-", z=2,
          ms=13):
    a = FancyArrowPatch(p1, p2, arrowstyle=style, mutation_scale=ms, lw=lw,
                        color=color, linestyle=ls, zorder=z,
                        connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(a)


def label_arrow(ax, p1, p2, text, color=EDGE, lw=1.5, dy=0.15, fs=8,
                rad=0.0, ls="-"):
    arrow(ax, p1, p2, color=color, lw=lw, rad=rad, ls=ls)
    mx, my = (p1[0] + p2[0]) / 2, (p1[1] + p2[1]) / 2
    ax.text(mx, my + dy, text, ha="center", va="bottom", fontsize=fs,
            color="#222", zorder=6,
            bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none",
                      alpha=0.85))


def actor(ax, cx, cy, label, s=1.0, fs=9):
    ax.add_patch(Circle((cx, cy + 0.42 * s), 0.16 * s, fill=False, lw=1.7,
                        zorder=4))
    ax.plot([cx, cx], [cy + 0.26 * s, cy - 0.22 * s], "k-", lw=1.7, zorder=4)
    ax.plot([cx - 0.26 * s, cx + 0.26 * s], [cy + 0.08 * s, cy + 0.08 * s],
            "k-", lw=1.7, zorder=4)
    ax.plot([cx, cx - 0.2 * s], [cy - 0.22 * s, cy - 0.6 * s], "k-", lw=1.7,
            zorder=4)
    ax.plot([cx, cx + 0.2 * s], [cy - 0.22 * s, cy - 0.6 * s], "k-", lw=1.7,
            zorder=4)
    ax.text(cx, cy - 0.78 * s, label, ha="center", va="top", fontsize=fs,
            weight="bold", zorder=4)


def ellipse_uc(ax, cx, cy, w, h, text, fc=CL["light"], fs=8.5):
    ax.add_patch(Ellipse((cx, cy), w, h, facecolor=fc, edgecolor=CL["accent"],
                         lw=1.3, zorder=3))
    ax.text(cx, cy, text, ha="center", va="center", fontsize=fs, zorder=4,
            weight="bold", color="#1a1a1a")
    return dict(cx=cx, cy=cy, w=w, h=h, left=(cx - w / 2, cy),
                right=(cx + w / 2, cy))


def new_ax(w=13, h=9, title=""):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 100)
    ax.axis("off")
    if title:
        ax.text(50, 97.5, title, ha="center", va="top", fontsize=15,
                weight="bold", color=CL["accent"])
    return fig, ax


def save(fig, name):
    path = os.path.join(OUT_DIR, name)
    fig.savefig(path, dpi=180, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("saved ->", path)


def legend(ax, items, x=2, y=4, dx=17):
    for i, (color, lab) in enumerate(items):
        ax.add_patch(Rectangle((x + i * dx, y), 1.6, 1.6, facecolor=color,
                               edgecolor=EDGE, lw=1))
        ax.text(x + i * dx + 2.1, y + 0.8, lab, ha="left", va="center",
                fontsize=8.5)


# =========================================================================== #
# 1. Architecture diagram (layered)
# =========================================================================== #
def d1_architecture():
    fig, ax = new_ax(title="System Architecture - TF-Based Ovarian-Cancer Biomarker Discovery")

    bands = [
        (86, "Presentation Layer", CL["band"]),
        (68, "Application / Pipeline Layer", CL["band"]),
        (46, "Model & Analytics Layer", CL["band"]),
        (26, "Data & External-Resource Layer", CL["band"]),
    ]
    for cy, name, fc in bands:
        ax.add_patch(Rectangle((4, cy - 8.5), 92, 17, facecolor=fc,
                               edgecolor="#C9D4E6", lw=1, zorder=0))
        ax.text(5.5, cy + 6.7, name, ha="left", va="top", fontsize=10.5,
                style="italic", color=CL["accent"], weight="bold")

    # Presentation
    ui1 = box(ax, 22, 85, 24, 8, "Streamlit Web App\n(10 tabs)", CL["ui"], fs=9)
    ui2 = box(ax, 50, 85, 20, 8, "CLI\nrun_pipeline.py", CL["ui"], fs=9)
    ui3 = box(ax, 76, 85, 22, 8, "Prediction Tool\npredict.py", CL["ui"], fs=9)

    # Application / pipeline
    ctrl = box(ax, 50, 72.5, 26, 6, "Pipeline Controller / Orchestrator", CL["accent"], fs=9.5)
    stages = box(ax, 50, 63, 84, 7.5,
                 "Stage 1 Preprocess  ->  Stage 2 Feature Select  ->  Stage 3 CTGAN  ->  Stage 4 GRN\n"
                 "Stage 4b TRRUST  ->  Stage 5 Rank  ->  Stage 6 PubMed  ->  Stage 7 Classify",
                 CL["proc"], fs=8.5, rounded=True)

    # Model & analytics
    m1 = box(ax, 16, 46, 20, 8, "Deep Neural Net\n(PyTorch/CUDA)", CL["model"], fs=8.5)
    m2 = box(ax, 39, 46, 18, 8, "Random Forest\n+ Logistic Reg.", CL["model"], fs=8.5)
    m3 = box(ax, 61, 46, 18, 8, "Consensus GRN\n(4 methods)", CL["model"], fs=8.5)
    m4 = box(ax, 83, 46, 18, 8, "Biomarker Ranker\n+ Validators", CL["model"], fs=8.5)

    # Data & external
    d1 = cyl(ax, 14, 23.5, 15, 11, "GSE9891\n+ GPL570")
    d2 = cyl(ax, 33, 23.5, 14, 11, "Lambert TF\nlist")
    d3 = cyl(ax, 51, 23.5, 14, 11, "TRRUST v2\nDB")
    d4 = cyl(ax, 69, 23.5, 14, 11, "PubMed /\nNCBI Entrez")
    d5 = cyl(ax, 87, 23.5, 15, 11, "Artifacts:\nfigures/tables/\nmodels/JSON")

    # vertical connections between layers
    for a, b in [(ui1["bot"], (22, 75.5)), (ui2["bot"], ctrl["top"]),
                 (ui3["bot"], (76, 75.5))]:
        arrow(ax, a, b, color="#555", lw=1.4)
    arrow(ax, ctrl["bot"], stages["top"], color="#555", lw=1.4, style="<|-|>")
    for m in (m1, m2, m3, m4):
        arrow(ax, (m["cx"], 59), m["top"], color="#555", lw=1.3, style="<|-|>")
    for d in (d1, d2, d3, d4, d5):
        arrow(ax, d["top"], (d["cx"], 42), color="#555", lw=1.3, style="<|-|>")

    legend(ax, [(CL["ui"], "UI"), (CL["proc"], "Pipeline"),
                (CL["model"], "Model"), (CL["store"], "Data store")], x=6, y=6.5)
    save(fig, "01_architecture_diagram.png")


# =========================================================================== #
# 2. Proposed system (block flow)
# =========================================================================== #
def d2_proposed_system():
    fig, ax = new_ax(w=13, h=8.5, title="Proposed System - Overview Block Diagram")

    inp = box(ax, 13, 62, 18, 12,
              "INPUT\nGSE9891 gene-\nexpression matrix\n(285 samples)",
              CL["data"], fs=9)

    # central engine band
    ax.add_patch(FancyBboxPatch((27, 40), 46, 44,
                                boxstyle="round,pad=0.3,rounding_size=1.2",
                                facecolor=CL["band"], edgecolor=CL["accent"],
                                lw=1.6, zorder=1))
    ax.text(50, 81, "TF Biomarker Discovery Engine", ha="center", va="top",
            fontsize=10.5, weight="bold", color=CL["accent"])

    steps = [
        (50, 74, "1. Preprocessing & normalisation"),
        (50, 67, "2. Feature selection (ANOVA/MI/RF)"),
        (50, 60, "3. CTGAN class balancing"),
        (50, 53, "4. Consensus GRN + 4b TRRUST validation"),
        (50, 46, "5-6. TF ranking + PubMed validation"),
    ]
    prev = None
    for cx, cy, t in steps:
        b = box(ax, cx, cy, 40, 5, t, CL["proc"], fs=8.5)
        if prev is not None:
            arrow(ax, prev["bot"], b["top"], color="#3B6E28", lw=1.4)
        prev = b

    clf = box(ax, 87, 62, 20, 12,
              "CLASSIFIER\nDNN / RF / LogReg\n(>95% accuracy)",
              CL["model"], fs=8.5)

    out = box(ax, 87, 30, 22, 14,
              "OUTPUT\nRanked TF biomarkers\nSubtype prediction\nNetwork + Reports",
              CL["accent"], fs=8.5)

    arrow(ax, inp["right"], (27, 62), color=EDGE, lw=1.7)
    arrow(ax, (73, 55), clf["left"], color=EDGE, lw=1.7)
    arrow(ax, clf["bot"], out["top"], color=EDGE, lw=1.7)

    # feedback / delivery
    ui = box(ax, 50, 30, 32, 8, "Delivery: Streamlit web app  +  CLI  +  predict.py",
             CL["ui"], fs=8.5)
    arrow(ax, (50, 40), ui["top"], color="#555", lw=1.3)
    arrow(ax, ui["right"], out["left"], color="#555", lw=1.3)
    save(fig, "02_proposed_system.png")


# =========================================================================== #
# 3. Modular design diagram
# =========================================================================== #
def d3_modular_design():
    fig, ax = new_ax(title="Modular Design Diagram")

    root = box(ax, 50, 90, 30, 7, "run_pipeline.py\n(entry / orchestrator)",
               CL["accent"], fs=9.5)
    cfg = box(ax, 86, 90, 20, 7, "config.py\n(central settings)", CL["ext"], fs=8.5)
    arrow(ax, root["right"], cfg["left"], color="#666", lw=1.2, style="-|>", ls="--")

    mods = [
        ("s1_data_loader", "Load GSE9891,\nprobe->symbol,\nnormalise", CL["proc"]),
        ("s2_feature_select", "ANOVA / MI / RF\nconsensus, keep TFs", CL["proc"]),
        ("s3_ctgan_augment", "CTGAN synthetic\nLMP + KS test", CL["proc"]),
        ("s4_grn_build", "4-method consensus\nTF->target network", CL["proc"]),
        ("s4b_trrust", "TRRUST v2 edge\nvalidation", CL["proc"]),
        ("s5_tf_ranking", "Composite biomarker\nscore + ranking", CL["proc"]),
        ("s6_pubmed", "NCBI Entrez\nliterature check", CL["proc"]),
        ("s7_classify", "DNN + RF + LogReg\ntrain / evaluate", CL["proc"]),
    ]
    xs = [15.5, 34, 52.5, 71, 15.5, 34, 52.5, 71]
    ys = [70, 70, 70, 70, 52, 52, 52, 52]
    boxes = []
    for (name, desc, col), x, y in zip(mods, xs, ys):
        b = box(ax, x, y, 17, 12, name + "\n\n" + desc, col, fs=7.6)
        boxes.append(b)
        arrow(ax, (x, 86.5), (x, y + 6), color="#8A8A8A", lw=1.0, ls="--",
              style="-|>")

    # shared utilities row
    util = box(ax, 88, 61, 18, 30,
               "utils / viz\n\n- plotting\n- metrics\n- IO helpers\n- graph export",
               CL["data"], fs=8)
    for b in boxes:
        arrow(ax, b["right"], (util["cx"] - 9, b["cy"]), color="#B0C4DE",
              lw=0.8, ls=":", style="-|>")

    # delivery modules
    app = box(ax, 25, 30, 22, 9, "app.py\nStreamlit web UI (10 tabs)", CL["ui"], fs=8.5)
    pred = box(ax, 52, 30, 20, 9, "predict.py\nprediction-only path", CL["ui"], fs=8.5)
    rep = box(ax, 77, 30, 22, 9, "generate_report.py /\ngenerate_diagrams.py", CL["ui"], fs=8)
    for b in (app, pred, rep):
        arrow(ax, (b["cx"], 46), b["top"], color="#8A8A8A", lw=1.0, ls="--",
              style="-|>")

    store = cyl(ax, 50, 14, 60, 9, "results/  (figures - tables - models - JSON - GraphML - diagrams)",
                fc=CL["store"], fs=8.5)
    for b in (app, pred, rep):
        arrow(ax, b["bot"], (b["cx"], 18.5), color="#666", lw=1.1)
    save(fig, "03_modular_design.png")


# =========================================================================== #
# 4. Sequence diagram
# =========================================================================== #
def d4_sequence():
    fig, ax = new_ax(w=15, h=9.5, title="Sequence Diagram - Full Pipeline Run")

    lanes = [
        ("User /\nResearcher", 8, CL["accent"]),
        ("UI / CLI", 20, CL["ui"]),
        ("Pipeline\nController", 33, CL["accent"]),
        ("Data &\nStages 1-3", 47, CL["proc"]),
        ("GRN &\nValidators", 62, CL["model"]),
        ("Classifier", 77, CL["model"]),
        ("Storage /\nresults", 91, CL["store"]),
    ]
    top, bot = 88, 10
    xpos = {}
    for name, x, col in lanes:
        box(ax, x, top, 12, 6, name, col, fs=8.2,
            tc="black" if col == CL["store"] else "white")
        ax.plot([x, x], [top - 3.2, bot], color="#9AA6B2", lw=1.2, ls="--",
                zorder=0)
        xpos[name] = x

    U, UI, PC, DS, GV, CLF, ST = (l[1] for l in lanes)
    msgs = [
        (U, UI, "run pipeline", 82, "-|>"),
        (UI, PC, "start()", 78, "-|>"),
        (PC, DS, "load + preprocess + select + CTGAN", 73, "-|>"),
        (DS, ST, "save processed data / figures", 68, "-|>"),
        (DS, PC, "balanced matrix", 63, "--|>"),
        (PC, GV, "build consensus GRN", 58, "-|>"),
        (GV, GV, "score 4 methods + average", 53, "self"),
        (GV, ST, "save GraphML + edges", 48, "-|>"),
        (PC, GV, "validate edges (TRRUST) + rank + PubMed", 43, "-|>"),
        (GV, PC, "ranked biomarkers", 38, "--|>"),
        (PC, CLF, "train + 5-fold CV (DNN/RF/LogReg)", 33, "-|>"),
        (CLF, ST, "persist best model + metrics", 28, "-|>"),
        (CLF, PC, "metrics (acc > 95%)", 23, "--|>"),
        (PC, UI, "results summary", 18, "--|>"),
        (UI, U, "figures, tables, prediction", 14, "--|>"),
    ]
    for a, b, t, y, style in msgs:
        if style == "self":
            ax.add_patch(FancyArrowPatch((a, y), (a, y - 2.4),
                         connectionstyle="arc3,rad=-1.6", arrowstyle="-|>",
                         mutation_scale=12, lw=1.4, color="#B25E00", zorder=2))
            ax.text(a + 3.5, y - 0.4, t, ha="left", va="center", fontsize=7.8,
                    color="#7a3d00")
        else:
            dashed = (style == "--|>")
            color = "#7a7a7a" if dashed else "#3a3a3a"
            arrow(ax, (a, y), (b, y), color=color, lw=1.4, style="-|>",
                  ls="--" if dashed else "-")
            mx = (a + b) / 2
            ax.text(mx, y + 0.7, t, ha="center", va="bottom", fontsize=7.8,
                    color="#222",
                    bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="none",
                              alpha=0.85))
    ax.text(50, 6.5, "solid = call / request      dashed = return / response",
            ha="center", fontsize=8.5, style="italic", color="#555")
    save(fig, "04_sequence_diagram.png")


# =========================================================================== #
# 5. Use-case diagram
# =========================================================================== #
def d5_use_case():
    fig, ax = new_ax(title="Use-Case Diagram")

    actor(ax, 8, 55, "Researcher /\nUser", s=6, fs=9)
    actor(ax, 92, 55, "External DBs\n(GEO/TRRUST/\nPubMed)", s=6, fs=8.5)

    # system boundary
    ax.add_patch(FancyBboxPatch((24, 12), 52, 76,
                                boxstyle="round,pad=0.4,rounding_size=1.5",
                                facecolor="#FBFCFE", edgecolor=CL["accent"],
                                lw=1.8, zorder=0))
    ax.text(50, 85.5, "TF Biomarker Discovery System", ha="center", va="top",
            fontsize=10.5, weight="bold", color=CL["accent"])

    ucs = [
        (39, 78, "Run full\npipeline"),
        (62, 78, "Preprocess\ndata"),
        (39, 69, "Select\nfeatures"),
        (62, 69, "Augment data\n(CTGAN)"),
        (39, 60, "Build\nGRN"),
        (62, 60, "Validate edges\n(TRRUST)"),
        (39, 51, "Rank TF\nbiomarkers"),
        (62, 51, "Validate lit.\n(PubMed)"),
        (39, 42, "Train / eval\nclassifier"),
        (62, 42, "Predict new\nsamples"),
        (39, 33, "View results\n& network"),
        (62, 33, "Download\nartifacts"),
        (50, 23, "Generate\nreport"),
    ]
    made = {}
    for cx, cy, t in ucs:
        made[t] = ellipse_uc(ax, cx, cy, 15.5, 7, t, fs=7.8)

    user_uses = ["Run full\npipeline", "Predict new\nsamples",
                 "View results\n& network", "Download\nartifacts",
                 "Generate\nreport"]
    for t in user_uses:
        arrow(ax, (11, 55), made[t]["left"], color="#444", lw=1.2, style="-")

    ext_uses = ["Preprocess\ndata", "Validate edges\n(TRRUST)",
                "Validate lit.\n(PubMed)"]
    for t in ext_uses:
        arrow(ax, (89, 55), made[t]["right"], color="#444", lw=1.2, style="-")

    # <<include>> arrows from "Run full pipeline" to core stages
    src = made["Run full\npipeline"]
    for t in ["Select\nfeatures", "Build\nGRN", "Rank TF\nbiomarkers",
              "Train / eval\nclassifier"]:
        arrow(ax, (src["cx"], src["cy"] - 3.5), (made[t]["cx"], made[t]["cy"] + 3.5),
              color="#8A8A8A", lw=1.0, ls="--", style="-|>")
        mx = (src["cx"] + made[t]["cx"]) / 2
        my = (src["cy"] + made[t]["cy"]) / 2
        ax.text(mx, my, "<<include>>", fontsize=6.5, color="#777", ha="center",
                style="italic")
    save(fig, "05_use_case_diagram.png")


# =========================================================================== #
# 6. Activity diagram
# =========================================================================== #
def d6_activity():
    fig, ax = new_ax(w=9.5, h=13, title="Activity Diagram - Pipeline Execution")

    def pill(cx, cy, text, fc, w=34, h=5.2, fs=9):
        return box(ax, cx, cy, w, h, text, fc, fs=fs)

    # start
    ax.add_patch(Circle((50, 94.5), 1.8, color="black", zorder=4))
    y = 89
    flow = []

    def step(text, fc=CL["proc"], w=40, fs=8.6):
        nonlocal y
        b = pill(50, y, text, fc, w=w, fs=fs)
        flow.append(b)
        y -= 6.7
        return b

    def connect(a, b, text=""):
        arrow(ax, a["bot"], b["top"], color="#444", lw=1.4)
        if text:
            ax.text(a["bot"][0] + 1.5, (a["bot"][1] + b["top"][1]) / 2, text,
                    fontsize=7.6, ha="left", color="#333")

    prev = None
    arrow(ax, (50, 92.7), (50, 91.7), color="#444", lw=1.4)

    # decision: raw data available?
    dec1 = None
    s0 = step("Initialise config & seeds")
    s1 = step("Load GSE9891 series matrix")
    # decision diamond
    dy = y
    diamond = Polygon([(50, dy + 4), (60, dy), (50, dy - 4), (40, dy)],
                      closed=True, facecolor=CL["dec"], edgecolor=EDGE, lw=1.3,
                      zorder=3)
    ax.add_patch(diamond)
    ax.text(50, dy, "Raw files\navailable?", ha="center", va="center",
            fontsize=7.8, color="white", weight="bold", zorder=4)
    dnode = dict(top=(50, dy + 4), bot=(50, dy - 4), left=(40, dy),
                 right=(60, dy), cx=50, cy=dy)
    y = dy - 7.0
    arrow(ax, s1["bot"], dnode["top"], color="#444", lw=1.4)

    # yes path (down), no path (side to synthetic fallback)
    fb = box(ax, 84, dy, 24, 6, "Use synthetic\nfallback dataset", CL["ext"], fs=7.8)
    arrow(ax, dnode["right"], fb["left"], color="#444", lw=1.3)
    ax.text(72, dy + 1.2, "No", fontsize=8, color=CL["dec"], weight="bold")

    s2 = step("Preprocess: impute, log2, z-score")
    ax.text(52, s2["top"][1] + 1.6, "Yes", fontsize=8, color="#2E7D32",
            weight="bold")
    arrow(ax, fb["bot"], (84, s2["cy"]), color="#444", lw=1.2, rad=-0.2)
    arrow(ax, (84, s2["cy"]), s2["right"], color="#444", lw=1.2)

    s3 = step("Feature selection (ANOVA/MI/RF, keep TFs)")
    s4 = step("CTGAN augmentation + KS fidelity", fc=CL["model"])
    s5 = step("Build consensus GRN (4 methods)")
    s6 = step("Validate edges vs TRRUST v2")
    s7 = step("Rank TFs + PubMed validation")
    s8 = step("Train DNN / RF / LogReg + 5-fold CV", fc=CL["model"])

    for a, b in zip([s2, s3, s4, s5, s6, s7], [s3, s4, s5, s6, s7, s8]):
        connect(a, b)
    arrow(ax, dnode["bot"], s2["top"], color="#444", lw=1.4)

    # decision accuracy
    y -= 0.6
    dy2 = y
    diamond2 = Polygon([(50, dy2 + 4), (61, dy2), (50, dy2 - 4), (39, dy2)],
                       closed=True, facecolor=CL["dec"], edgecolor=EDGE, lw=1.3,
                       zorder=3)
    ax.add_patch(diamond2)
    ax.text(50, dy2, "Accuracy\n> 95% ?", ha="center", va="center", fontsize=7.8,
            color="white", weight="bold", zorder=4)
    d2 = dict(top=(50, dy2 + 4), bot=(50, dy2 - 4), left=(39, dy2),
              right=(61, dy2))
    arrow(ax, s8["bot"], d2["top"], color="#444", lw=1.4)

    # No -> retrain loop back to classifier
    ax.text(64, dy2 + 1, "No", fontsize=8, color=CL["dec"], weight="bold")
    arrow(ax, d2["right"], (86, dy2), color="#888", lw=1.2)
    arrow(ax, (86, dy2), (86, s8["cy"]), color="#888", lw=1.2, ls="--")
    arrow(ax, (86, s8["cy"]), s8["right"], color="#888", lw=1.2, ls="--")
    ax.text(88, (dy2 + s8["cy"]) / 2, "tune &\nretrain", fontsize=7,
            color="#888", ha="center")

    y = dy2 - 9
    fin = step("Save models, tables, figures, report", fc=CL["ui"], w=40)
    ax.text(52, fin["top"][1] + 1.4, "Yes", fontsize=8, color="#2E7D32",
            weight="bold")
    arrow(ax, d2["bot"], fin["top"], color="#444", lw=1.4)

    # end node
    ax.add_patch(Circle((50, y - 1.5), 2.1, fill=False, lw=1.8, zorder=4))
    ax.add_patch(Circle((50, y - 1.5), 1.1, color="black", zorder=4))
    arrow(ax, fin["bot"], (50, y + 0.7), color="#444", lw=1.4)
    save(fig, "06_activity_diagram.png")


# =========================================================================== #
# 7. Zero-level DFD (context)
# =========================================================================== #
def d7_dfd0():
    fig, ax = new_ax(w=13, h=8.5, title="Data-Flow Diagram - Level 0 (Context)")

    center = box(ax, 50, 50, 30, 16,
                 "0\n\nTF Biomarker\nDiscovery System", CL["proc"], fs=11)

    user = box(ax, 12, 50, 17, 10, "Researcher /\nUser", CL["ext"], fs=9,
               rounded=False)
    geo = box(ax, 50, 86, 20, 9, "GEO\n(GSE9891 / GPL570)", CL["ext"], fs=8.5,
              rounded=False)
    trrust = box(ax, 88, 50, 17, 10, "TRRUST v2\nDatabase", CL["ext"], fs=8.5,
                 rounded=False)
    pubmed = box(ax, 50, 14, 20, 9, "PubMed /\nNCBI Entrez", CL["ext"], fs=8.5,
                 rounded=False)

    label_arrow(ax, user["right"], (35, 52), "run request / new samples",
                dy=1.0, fs=8)
    label_arrow(ax, (35, 48), user["right"], "results, biomarkers,\nprediction",
                dy=-2.2, fs=8, rad=0.0)
    label_arrow(ax, geo["bot"], (50, 58), "expression matrix", dy=0.4, fs=8)
    label_arrow(ax, trrust["left"], (65, 50), "curated\nedges", dy=0.5, fs=8)
    label_arrow(ax, (50, 42), pubmed["top"], "TF queries", dy=-1.6, fs=8)
    label_arrow(ax, pubmed["top"], (46, 42), "literature\nhits", dy=0.4, fs=8,
                rad=0.25)
    save(fig, "07_dfd_level0.png")


# =========================================================================== #
# 8. First-level DFD
# =========================================================================== #
def d8_dfd1():
    fig, ax = new_ax(w=15, h=9, title="Data-Flow Diagram - Level 1")

    # main process row (left -> right)
    p1 = box(ax, 12, 60, 13, 9, "1\nPreprocess\ndata", CL["proc"], fs=8)
    p2 = box(ax, 28, 60, 13, 9, "2\nSelect\nfeatures", CL["proc"], fs=8)
    p3 = box(ax, 44, 60, 13, 9, "3\nCTGAN\naugment", CL["proc"], fs=8)
    p4 = box(ax, 60, 60, 13, 9, "4\nBuild GRN\n+4b TRRUST", CL["proc"], fs=7.8)
    p5 = box(ax, 76, 60, 13, 9, "5\nRank TF\nbiomarkers", CL["proc"], fs=8)
    p6 = box(ax, 92, 60, 13, 9, "6\nPubMed\nvalidate", CL["proc"], fs=8)
    p7 = box(ax, 58, 30, 16, 9, "7\nTrain &\nclassify", CL["model"], fs=8.5)

    # external entities
    geo = box(ax, 12, 91, 14, 6, "GEO\n(GSE9891)", CL["ext"], fs=7.6, rounded=False)
    trrust = box(ax, 60, 91, 14, 6, "TRRUST v2", CL["ext"], fs=8, rounded=False)
    pubmed = box(ax, 92, 91, 14, 6, "PubMed /\nNCBI", CL["ext"], fs=7.6, rounded=False)
    user = box(ax, 7, 40, 11, 7, "User /\nResearcher", CL["ext"], fs=7.8, rounded=False)

    # data stores
    ds1 = cyl(ax, 12, 78, 13, 7.5, "D1 Raw data", fs=7.6)
    ds2 = cyl(ax, 30, 16, 15, 8, "D2 Model store", fs=7.6)
    ds3 = cyl(ax, 80, 16, 16, 8, "D3 Results/tables", fs=7.6)

    def flow(a, b, t, dy=0.5, fs=7.4, rad=0.0, color=EDGE, ls="-"):
        label_arrow(ax, a, b, t, dy=dy, fs=fs, rad=rad, color=color, ls=ls)

    # vertical inputs
    arrow(ax, geo["bot"], ds1["top"], color=EDGE, lw=1.3)
    flow(ds1["bot"], p1["top"], "raw matrix")
    flow(trrust["bot"], p4["top"], "curated edges")
    flow(pubmed["bot"], p6["top"], "literature hits")

    # main chain
    flow(p1["right"], p2["left"], "clean expr.")
    flow(p2["right"], p3["left"], "500 genes")
    flow(p3["right"], p4["left"], "balanced\nmatrix")
    flow(p4["right"], p5["left"], "network")
    flow(p5["right"], p6["left"], "top TFs")

    # classifier
    flow(p3["bot"], (p7["cx"] - 6, p7["top"][1]), "balanced\nfeatures", dy=0.2)
    flow(p7["bot"], ds2["top"], "best model", rad=0.15)
    flow(p7["right"], (ds3["cx"] - 6, ds3["top"][1]), "metrics", dy=0.2)
    flow(p6["bot"], ds3["top"], "validated TFs", rad=-0.15)

    # user
    flow((9.5, 44), (8.5, 56), "run /\nnew samples", dy=0.2, fs=7.2, rad=-0.15)
    arrow(ax, ds3["left"], user["bot"], color="#444", lw=1.2, rad=-0.3)
    ax.text(40, 8.5, "results & reports", fontsize=7.4, ha="center", color="#333")
    save(fig, "08_dfd_level1.png")


# =========================================================================== #
# 9. Second-level DFD (explode process 4: GRN construction)
# =========================================================================== #
def d9_dfd2():
    fig, ax = new_ax(title="Data-Flow Diagram - Level 2 (Process 4: Consensus GRN + Validation)")

    src = cyl(ax, 12, 78, 16, 9, "D2 Balanced\nexpression", fs=7.8)
    tflist = cyl(ax, 12, 50, 16, 9, "TF panel\n(Lambert)", fs=7.8)
    trrust = box(ax, 12, 22, 16, 8, "TRRUST v2", CL["ext"], fs=8, rounded=False)

    p41 = box(ax, 37, 82, 17, 8, "4.1 Tree-ensemble\nimportance", CL["proc"], fs=7.6)
    p42 = box(ax, 37, 68, 17, 8, "4.2 |Pearson\ncorrelation|", CL["proc"], fs=7.6)
    p43 = box(ax, 37, 54, 17, 8, "4.3 Mutual\ninformation", CL["proc"], fs=7.6)
    p44 = box(ax, 37, 40, 17, 8, "4.4 |ElasticNet\ncoefficient|", CL["proc"], fs=7.6)

    p45 = box(ax, 62, 61, 17, 9, "4.5 Min-max\nnormalise each\nmethod", CL["proc"], fs=7.6)
    p46 = box(ax, 62, 44, 17, 9, "4.6 Consensus\naverage +\nthreshold top-K", CL["proc"], fs=7.6)
    p47 = box(ax, 85, 44, 15, 9, "4.7 Validate\nvs TRRUST", CL["model"], fs=7.6)

    out1 = cyl(ax, 85, 66, 16, 9, "GraphML +\nedge table", fs=7.6)
    out2 = cyl(ax, 85, 24, 16, 8, "Validation\nprecision", fs=7.6)

    for p in (p41, p42, p43, p44):
        arrow(ax, src["right"] if p["cy"] > 64 else (20, p["cy"]), p["left"],
              color="#888", lw=1.0, ls="--")
        arrow(ax, tflist["right"] if p["cy"] < 64 else (20, p["cy"]), p["left"],
              color="#888", lw=1.0, ls=":")
        arrow(ax, p["right"], (p45["cx"] - 8.5, p45["cy"] + (p["cy"] - 61) * 0.15),
              color="#3B6E28", lw=1.1)
    ax.text(20, 90, "expression + TF panel feed all 4 scorers", fontsize=7.6,
            style="italic", color="#555")

    arrow(ax, p45["bot"], p46["top"]); ax.text(64.5, 52.5, "scaled\nscores", fontsize=7.2, ha="center")
    arrow(ax, p46["top"], out1["bot"], rad=0.0); ax.text(74, 60, "network", fontsize=7.2, ha="center")
    arrow(ax, p46["right"], p47["left"]); ax.text(76, 45.5, "edges", fontsize=7.2, ha="center")
    arrow(ax, trrust["right"], (p47["cx"], p47["cy"] - 3), rad=-0.25); ax.text(55, 22, "curated edges", fontsize=7.2, ha="center")
    arrow(ax, p47["bot"], out2["top"]); ax.text(90, 34, "precision", fontsize=7.2, ha="center")
    save(fig, "09_dfd_level2.png")


def main():
    d1_architecture()
    d2_proposed_system()
    d3_modular_design()
    d4_sequence()
    d5_use_case()
    d6_activity()
    d7_dfd0()
    d8_dfd1()
    d9_dfd2()
    print("\nAll diagrams written to:", OUT_DIR)


if __name__ == "__main__":
    main()
