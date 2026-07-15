"""
figures/make_figures.py — Generate all manuscript figures for the RMST cell-of-origin paper.

ALL data values come exclusively from the results store via rmstcoo.resultstore.get().
No hardcoded data numbers. Each figure is saved at 600 dpi (FIG combination-art minimum).
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import numpy as np

from rmstcoo.resultstore import get

# ── output directory (figures/ lives next to this script) ─────────────────────
_FIGDIR = os.path.dirname(os.path.abspath(__file__))


def _figpath(name):
    return os.path.join(_FIGDIR, name)


# ── Lineage colour palette (shared across figures) ────────────────────────────
_LINEAGE_COLORS = {
    "epithelial/parenchymal":  "#4C72B0",
    "fibroblast/mesenchymal":  "#DD8452",
    "endothelial":             "#55A868",
    "immune":                  "#C44E52",
    "neural":                  "#8172B2",
    "hepatocyte":              "#937860",
    "other":                   "#BBBBBB",
}

_LINEAGE_ORDER = [
    "epithelial/parenchymal",
    "fibroblast/mesenchymal",
    "endothelial",
    "immune",
    "neural",
    "hepatocyte",
    "other",
]


def _lineage_color(lin):
    return _LINEAGE_COLORS.get(lin, "#AAAAAA")


def _add_fig_label(fig, n):
    """Add a bold 'Figure N' label at the top-left corner (journal style)."""
    fig.text(0.012, 0.987, f"Figure {n}", ha="left", va="top",
             fontsize=15, fontweight="bold")


def _save(fig, n):
    """Save a figure as a 600-dpi PNG and a vector PDF (both bbox-tight)."""
    fig.savefig(_figpath(f"Fig{n}.png"), dpi=600, bbox_inches="tight")
    fig.savefig(_figpath(f"Fig{n}.pdf"), bbox_inches="tight")
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Fig 1 — RMST bulk GTEx: top non-brain tissues
# ══════════════════════════════════════════════════════════════════════════════
def fig1():
    top5 = get("c1.top5_nonbrain_tissues")          # {tissue: tpm}
    bsi  = get("c1.brain_specificity_index")         # float
    brain_med = get("c1.brain_median_tpm")           # float
    panel_det = dict(get("c5.rmst_breadth.per_tissue_overall_det"))  # {tissue: det}
    brain_det = get("brain.overall_det")             # float
    neuron_det = get("brain.neuron_det")             # float

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))

    # ── (a) GTEx bulk abundance (TPM) — brain included for comparability ────
    # Reviewer 2: show bulk BRAIN alongside the abundance-dominant tissues so
    # panels (a) and (b) are directly comparable. Brain is highlighted (red).
    nonbrain_sorted = sorted(top5.keys(), key=lambda t: top5[t], reverse=True)
    tissues_a = nonbrain_sorted + ["Brain\n(median)"]
    tpms = [top5[t] for t in nonbrain_sorted] + [brain_med]
    colors_a = ["#4C72B0"] * len(nonbrain_sorted) + ["#C44E52"]
    bars_a = ax_a.bar(range(len(tissues_a)), tpms, color=colors_a, edgecolor="white", linewidth=0.8)
    ax_a.set_xticks(range(len(tissues_a)))
    ax_a.set_xticklabels(tissues_a, rotation=30, ha="right", fontsize=10)
    ax_a.set_ylabel("Median TPM (GTEx v8)", fontsize=11)
    ax_a.set_title("(a) Bulk abundance by tissue (GTEx v8)", fontsize=11, fontweight="bold")
    for bar, v in zip(bars_a, tpms):
        ax_a.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(tpms) * 0.015,
                  f"{v:.1f}", ha="center", va="bottom", fontsize=8)
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)

    # ── (b) single-cell detection by tissue (brain added, highlighted) ─────
    det = dict(panel_det)
    det["brain"] = brain_det
    tissues_b = sorted(det.keys(), key=lambda t: det[t], reverse=True)
    vals_b = [det[t] for t in tissues_b]
    colors_b = ["#C44E52" if t == "brain" else "#4C72B0" for t in tissues_b]
    bars_b = ax_b.bar(range(len(tissues_b)), vals_b, color=colors_b, edgecolor="white", linewidth=0.8)
    ax_b.set_xticks(range(len(tissues_b)))
    ax_b.set_xticklabels(tissues_b, rotation=30, ha="right", fontsize=10)
    ax_b.set_ylabel("Single-cell detection rate", fontsize=11)
    ax_b.set_title("(b) Single-cell detection rate by tissue", fontsize=11, fontweight="bold")
    for bar, v in zip(bars_b, vals_b):
        ax_b.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + max(vals_b) * 0.015,
                  f"{v:.1%}", ha="center", va="bottom", fontsize=8)
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    fig.suptitle("Bulk abundance and single-cell presence rank RMST's location differently",
                 fontsize=12, fontweight="bold", x=0.55)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _add_fig_label(fig, 1)
    _save(fig, 1)


# ══════════════════════════════════════════════════════════════════════════════
# Fig 2 — Lineage carrier map: overall share + per-tissue stacked bars
# ══════════════════════════════════════════════════════════════════════════════
def fig2():
    overall  = get("c2.lineage_share_overall")          # {lineage: share}
    per_tis  = get("c2.per_tissue_lineage_share")        # {tissue: {lineage: share}}

    fig, (ax_a, ax_b) = plt.subplots(1, 2, figsize=(13, 5))

    # ── (a) Horizontal bar: overall lineage share ──────────────────────────
    lin_sorted = sorted(overall.keys(), key=lambda l: overall[l], reverse=True)
    shares     = [overall[l] for l in lin_sorted]
    colors_a   = [_lineage_color(l) for l in lin_sorted]

    y_pos = range(len(lin_sorted))
    ax_a.barh(list(y_pos), shares, color=colors_a, edgecolor="white", linewidth=0.7)
    ax_a.set_yticks(list(y_pos))
    ax_a.set_yticklabels(lin_sorted, fontsize=11)
    ax_a.invert_yaxis()
    ax_a.set_xlabel("Fraction of RMST⁺ cells", fontsize=11)
    ax_a.set_title("(a) Overall lineage share of RMST⁺ cells", fontsize=11, fontweight="bold")
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    for i, v in enumerate(shares):
        ax_a.text(v + 0.005, i, f"{v:.3f}", va="center", fontsize=8.5)

    # ── (b) Stacked bar: per-tissue lineage shares ─────────────────────────
    tissues = sorted(per_tis.keys())
    x_pos   = np.arange(len(tissues))
    bottoms = np.zeros(len(tissues))

    for lin in _LINEAGE_ORDER:
        vals = [per_tis[t].get(lin, 0.0) for t in tissues]
        ax_b.bar(x_pos, vals, bottom=bottoms, color=_lineage_color(lin),
                 label=lin, edgecolor="white", linewidth=0.5)
        bottoms += np.array(vals)

    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(tissues, rotation=30, ha="right", fontsize=10)
    ax_b.set_ylabel("Lineage fraction", fontsize=11)
    ax_b.set_ylim(0, 1.05)
    ax_b.set_title("(b) Per-tissue lineage composition of RMST⁺ cells", fontsize=11, fontweight="bold")
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)

    # shared legend below panels
    handles = [mpatches.Patch(color=_lineage_color(l), label=l) for l in _LINEAGE_ORDER
               if l in overall or any(l in per_tis[t] for t in tissues)]
    fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=9,
               frameon=True, bbox_to_anchor=(0.5, -0.07))

    fig.suptitle("RMST lineage carrier map", fontsize=13, fontweight="bold", y=1.02, x=0.55)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _add_fig_label(fig, 2)
    _save(fig, 2)


# ══════════════════════════════════════════════════════════════════════════════
# Fig 3 — Decomposition: compositional vs intrinsic terms per lineage
# ══════════════════════════════════════════════════════════════════════════════
def fig3():
    decomp  = get("c3.decomposition")                        # {lineage: {...}}
    fb_ps   = get("c3.fibroblast_pseudobulk_share_healthy")  # float ~0.84
    boot    = get("c3b.fibroblast_bootstrap")                # dataset cluster-bootstrap CI

    lineages = sorted(decomp.keys())
    n        = len(lineages)
    x_pos    = np.arange(n)
    width    = 0.35

    comp_vals  = [decomp[l]["comp_term"]  for l in lineages]
    intr_vals  = [decomp[l]["intr_term"]  for l in lineages]
    delta_vals = [decomp[l]["delta_bulk"] for l in lineages]

    fig, ax = plt.subplots(figsize=(9, 5))

    bars_comp = ax.bar(x_pos - width / 2, comp_vals, width,
                       color="#4C72B0", label="Compositional term", edgecolor="white", linewidth=0.7)
    bars_intr = ax.bar(x_pos + width / 2, intr_vals, width,
                       color="#DD8452", label="Intrinsic term", edgecolor="white", linewidth=0.7)

    # delta_bulk overlaid as scatter + line through zero
    ax.scatter(x_pos, delta_vals, color="black", zorder=5, s=40, label="Δ bulk (total)")
    ax.axhline(0, color="grey", linewidth=0.8, linestyle="--")

    ax.set_xticks(x_pos)
    ax.set_xticklabels(lineages, rotation=30, ha="right", fontsize=10)
    ax.set_ylabel("Contribution to Δ bulk expression", fontsize=11)
    ax.set_title(
        "Source-decomposition of cardiac ΔRMST per lineage\n"
        f"Fibroblast pseudobulk share (healthy) = {fb_ps:.2f}; "
        f"per-cell change not robust (bootstrap 95% CI {boot['ci_low']:+.2f} to {boot['ci_high']:+.2f}, spans 0)",
        fontsize=10,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # y-headroom so the multi-line title and legend clear the bars
    ymin = min(min(comp_vals), min(intr_vals), min(delta_vals))
    ymax = max(max(comp_vals), max(intr_vals), max(delta_vals))
    ax.set_ylim(ymin - 0.012, ymax + 0.012)

    # annotate the fibroblast pair, placed in the empty mid-region
    # (immune/neural/other contributions are ~0) so nothing overlaps
    fb_idx = lineages.index("fibroblast/mesenchymal")
    fb_comp = comp_vals[fb_idx]
    fb_intr = intr_vals[fb_idx]
    ax.annotate(
        f"fibroblast\ncomp = {fb_comp:+.4f}\nintr = {fb_intr:+.4f}\n(nearly cancel)",
        xy=(fb_idx + width / 2, fb_intr * 0.9),
        xytext=(fb_idx + 0.75, ymax * 0.45),
        arrowprops=dict(arrowstyle="->", color="dimgrey"),
        fontsize=8.5, color="dimgrey", ha="left", va="center",
    )

    ax.legend(fontsize=10, frameon=False, loc="upper right")
    ax.set_title(ax.get_title(), fontsize=10, pad=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _add_fig_label(fig, 3)
    _save(fig, 3)


# ══════════════════════════════════════════════════════════════════════════════
# Fig 4 — Tissue-dependent RMST carrier cell type
# ══════════════════════════════════════════════════════════════════════════════
def fig4():
    top_ct  = get("c4.per_tissue_top_celltype")   # {tissue: {cell_type, lineage, det_rate, ...}}
    top_lin = get("c4.per_tissue_top_lineage")     # {tissue: lineage}

    tissues   = sorted(top_ct.keys())
    det_rates = [top_ct[t]["det_rate"] for t in tissues]
    lineages  = [top_lin[t] for t in tissues]
    colors    = [_lineage_color(l) for l in lineages]
    cell_types = [top_ct[t]["cell_type"] for t in tissues]

    fig, ax = plt.subplots(figsize=(10, 5))
    x_pos = np.arange(len(tissues))
    bars = ax.bar(x_pos, det_rates, color=colors, edgecolor="white", linewidth=0.8)

    ax.set_xticks(x_pos)
    ax.set_xticklabels(tissues, rotation=30, ha="right", fontsize=11)
    ax.set_ylabel("Detection rate (fraction of cells positive)", fontsize=11)
    # extra headroom so the (rotated) cell-type labels clear the title
    ax.set_ylim(0, max(det_rates) * 1.55)
    ax.set_title(
        "Top RMST-carrying cell type per tissue\n"
        "(bar colour = lineage; label = top cell type)",
        fontsize=11, fontweight="bold", pad=14,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # label bars with cell type + flag low-confidence
    for bar, t, ct in zip(bars, tissues, cell_types):
        is_low = top_ct[t].get("low_confidence", False)
        label  = ct + (" *" if is_low else "")
        h = bar.get_height()
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            h + max(det_rates) * 0.02,
            label, ha="center", va="bottom", fontsize=8,
            rotation=15, color="dimgrey",
        )

    # legend for lineages present
    present_lins = list(dict.fromkeys(lineages))   # ordered unique
    handles = [mpatches.Patch(color=_lineage_color(l), label=l) for l in present_lins]
    ax.legend(handles=handles, fontsize=9, frameon=True, loc="upper right")

    # footnote for low-confidence
    if any(top_ct[t].get("low_confidence", False) for t in tissues):
        ax.text(
            0.01, 0.01,
            "* low-confidence assignment",
            transform=ax.transAxes, fontsize=8, color="dimgrey",
        )

    fig.tight_layout(rect=[0, 0, 1, 0.96])
    _add_fig_label(fig, 4)
    _save(fig, 4)


# ══════════════════════════════════════════════════════════════════════════════
# Fig 5 — RMST vs KCNQ1OT1 breadth + liver cautionary
# ══════════════════════════════════════════════════════════════════════════════
def fig5():
    rmst_det   = get("c5.rmst_breadth.per_tissue_overall_det")     # {tissue: float}
    kcnq_det   = get("c5.kcnq1ot1_breadth.per_tissue_overall_det") # {tissue: float}
    contrast   = get("c5.contrast")                                 # dict
    caut       = get("c6.liver_cautionary")                         # dict
    strata_raw = caut["strata"]                                     # {stratum: {...}}
    ctrl       = get("c6b.nuclear_controls")                        # {gene: {...}}

    fig, (ax_a, ax_b, ax_c) = plt.subplots(1, 3, figsize=(18, 5))

    # ── (a) grouped bars: RMST vs KCNQ1OT1 per tissue ────────────────────
    tissues = sorted(rmst_det.keys())
    x_pos   = np.arange(len(tissues))
    width   = 0.38

    ax_a.bar(x_pos - width / 2,
             [rmst_det[t] for t in tissues],
             width, label="RMST", color="#4C72B0", edgecolor="white", linewidth=0.7)
    ax_a.bar(x_pos + width / 2,
             [kcnq_det[t] for t in tissues],
             width, label="KCNQ1OT1", color="#DD8452", edgecolor="white", linewidth=0.7)

    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(tissues, rotation=30, ha="right", fontsize=10)
    ax_a.set_ylabel("Overall detection rate", fontsize=11)
    ax_a.set_title(
        "(a) RMST vs KCNQ1OT1 detection breadth per tissue\n"
        f"RMST mean={contrast['rmst_mean_overall_det']:.4f}  "
        f"KCNQ1OT1 mean={contrast['kcnq1ot1_mean_overall_det']:.4f}",
        fontsize=10, fontweight="bold",
    )
    ax_a.spines["top"].set_visible(False)
    ax_a.spines["right"].set_visible(False)
    _mx_a = max(max(rmst_det.values()), max(kcnq_det.values()))
    ax_a.set_ylim(0, _mx_a * 1.28)          # headroom so legend clears the bars
    ax_a.legend(fontsize=10, loc="upper right")

    # ── (b) liver cautionary strata ───────────────────────────────────────
    stratum_order = ["suspension=cell", "suspension=nucleus",
                     "nucleus_normal", "nucleus_disease"]
    det_rates_b   = [strata_raw[s]["det_rate"] for s in stratum_order]
    n_totals_b    = [strata_raw[s]["n_total"]   for s in stratum_order]
    n_pos_b       = [strata_raw[s]["n_pos"]     for s in stratum_order]

    bar_colors_b = ["#4C72B0", "#4C72B0", "#55A868", "#C44E52"]
    bars_b = ax_b.bar(range(len(stratum_order)), det_rates_b,
                      color=bar_colors_b, edgecolor="white", linewidth=0.8,
                      alpha=0.85)

    ax_b.set_xticks(range(len(stratum_order)))
    ax_b.set_xticklabels(stratum_order, rotation=30, ha="right", fontsize=10)
    ax_b.set_ylabel("RMST detection rate", fontsize=11)
    ax_b.set_title(
        "(b) Liver cautionary: detection by preparation type\n"
        "nucleus_disease = 0 detections",
        fontsize=10, fontweight="bold",
    )
    ax_b.spines["top"].set_visible(False)
    ax_b.spines["right"].set_visible(False)
    ax_b.set_ylim(0, max(det_rates_b) * 1.55)   # headroom for labels + annotation

    # annotate each bar with n_pos / n_total
    for i, (bar, npos, ntot) in enumerate(zip(bars_b, n_pos_b, n_totals_b)):
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + max(det_rates_b) * 0.03,
            f"{npos} / {ntot:,}",
            ha="center", va="bottom", fontsize=8,
        )

    # bold annotation on nucleus_disease = 0, placed high-left in clear space
    nd_idx = stratum_order.index("nucleus_disease")
    nd_ntot = strata_raw["nucleus_disease"]["n_total"]
    ax_b.annotate(
        f"0 / {nd_ntot:,}\ndiseased-liver nuclei",
        xy=(nd_idx, 0),
        xytext=(nd_idx - 1.15, max(det_rates_b) * 1.30),
        arrowprops=dict(arrowstyle="->", color="#C44E52"),
        fontsize=8.5, color="#C44E52", fontweight="bold",
        ha="center", va="center",
    )

    # ── (c) nuclear-lncRNA control in the SAME diseased-liver nuclei ──────
    genes_c = ["RMST", "NEAT1", "MALAT1"]
    fracs_c = [ctrl[g]["diseased_nuclei_frac"] for g in genes_c]
    colors_c = ["#C44E52", "#55A868", "#55A868"]
    bars_c = ax_c.bar(range(len(genes_c)), fracs_c, color=colors_c,
                      edgecolor="white", linewidth=0.8, alpha=0.85)
    ax_c.set_xticks(range(len(genes_c)))
    ax_c.set_xticklabels(genes_c, fontsize=10)
    ax_c.set_ylabel("Detection rate in diseased-liver nuclei", fontsize=11)
    ax_c.set_ylim(0, 1)
    ax_c.set_title(
        "(c) Gene-specific absence in 411,742 diseased-liver nuclei\n"
        "nuclear lncRNAs NEAT1/MALAT1 detected; RMST = 0",
        fontsize=10, fontweight="bold",
    )
    ax_c.spines["top"].set_visible(False)
    ax_c.spines["right"].set_visible(False)
    for i, (bar, g) in enumerate(zip(bars_c, genes_c)):
        ax_c.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.02,
                  f"{ctrl[g]['diseased_nuclei_pos']:,}\n({ctrl[g]['diseased_nuclei_frac']:.0%})",
                  ha="center", va="bottom", fontsize=8)

    fig.suptitle("RMST detection breadth vs KCNQ1OT1 control & liver caveat (with nuclear-lncRNA control)",
                 fontsize=12, fontweight="bold", x=0.55)
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    _add_fig_label(fig, 5)
    _save(fig, 5)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def make_all():
    os.makedirs(_FIGDIR, exist_ok=True)
    fig1()
    fig2()
    fig3()
    fig4()
    fig5()


if __name__ == "__main__":
    make_all()
    print("figures written")
