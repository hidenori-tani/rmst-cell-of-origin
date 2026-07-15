# rmstcoo/c5_kcnq_control.py
"""
Task C5 – KCNQ1OT1 broad-expression specificity control.

Compares the expression breadth of RMST (carrier-restricted) against
KCNQ1OT1 (broadly/imprint-expressed) to demonstrate specificity.

Public API
----------
expression_breadth(df, det_threshold=0.05)
    Pure function; takes one gene's detection DataFrame and returns a dict
    with per-tissue breadth metrics.

run()
    Loads the two cached CSVs, calls expression_breadth for each gene, stores
    results via resultstore, prints a side-by-side summary, and returns a
    summary dict.
"""

from __future__ import annotations

import os

import pandas as pd

from rmstcoo.markers import classify_lineage
from rmstcoo.resultstore import put, get  # noqa: F401 – re-exported for convenience

# ---------------------------------------------------------------------------
# Paths to cached CSVs (relative to this file)
# ---------------------------------------------------------------------------
_DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
_RMST_CSV   = os.path.join(_DATA_DIR, "carrier_celltype_detection.csv")
_KCNQ_CSV   = os.path.join(_DATA_DIR, "kcnq1ot1_celltype_detection.csv")


# ---------------------------------------------------------------------------
# Pure function
# ---------------------------------------------------------------------------

def expression_breadth(df: pd.DataFrame, det_threshold: float = 0.05) -> dict:
    """Compute per-tissue breadth metrics for one gene's detection DataFrame.

    Parameters
    ----------
    df : pd.DataFrame
        Columns required: tissue, cell_type, n_pos, n_total.
        (det_rate and mean_count are accepted but not used directly here.)
    det_threshold : float
        A coarse lineage must have lineage-level det_rate (= lineage sum n_pos /
        lineage sum n_total) >= det_threshold to count as "detected".

    Returns
    -------
    dict with keys:
        "per_tissue_overall_det"          {tissue: float (4dp)}
        "per_tissue_n_lineages_detected"  {tissue: int}
        "per_tissue_top_lineage_share"    {tissue: float (4dp)}
        "mean_overall_det"                float
        "mean_n_lineages_detected"        float
    """
    work = df.copy()
    work["lineage"] = work["cell_type"].map(classify_lineage)

    per_tissue_overall_det: dict[str, float] = {}
    per_tissue_n_lineages_detected: dict[str, int] = {}
    per_tissue_top_lineage_share: dict[str, float] = {}

    for tissue, tdf in work.groupby("tissue", sort=True):
        total_n_pos   = tdf["n_pos"].sum()
        total_n_total = tdf["n_total"].sum()

        # --- overall detection rate for the tissue ---
        overall_det = total_n_pos / total_n_total if total_n_total > 0 else 0.0
        per_tissue_overall_det[tissue] = round(float(overall_det), 4)

        # --- per-lineage detection rate ---
        lin_grp = tdf.groupby("lineage", sort=True)
        lin_n_pos   = lin_grp["n_pos"].sum()
        lin_n_total = lin_grp["n_total"].sum()
        lin_det = lin_n_pos / lin_n_total.replace(0, float("nan"))

        n_detected = int((lin_det >= det_threshold).sum())
        per_tissue_n_lineages_detected[tissue] = n_detected

        # --- top-lineage concentration share ---
        max_lineage_n_pos = lin_n_pos.max() if len(lin_n_pos) > 0 else 0
        top_share = (max_lineage_n_pos / total_n_pos) if total_n_pos > 0 else 0.0
        per_tissue_top_lineage_share[tissue] = round(float(top_share), 4)

    tissues = list(per_tissue_overall_det.keys())
    mean_overall_det = (
        sum(per_tissue_overall_det[t] for t in tissues) / len(tissues)
        if tissues else 0.0
    )
    mean_n_lineages_detected = (
        sum(per_tissue_n_lineages_detected[t] for t in tissues) / len(tissues)
        if tissues else 0.0
    )

    return {
        "per_tissue_overall_det":         per_tissue_overall_det,
        "per_tissue_n_lineages_detected":  per_tissue_n_lineages_detected,
        "per_tissue_top_lineage_share":    per_tissue_top_lineage_share,
        "mean_overall_det":                mean_overall_det,
        "mean_n_lineages_detected":        mean_n_lineages_detected,
    }


# ---------------------------------------------------------------------------
# I/O + results-store
# ---------------------------------------------------------------------------

def run() -> dict:
    """Load CSVs, compute breadth for RMST and KCNQ1OT1, store and print."""
    rmst_df   = pd.read_csv(_RMST_CSV)
    kcnq_df   = pd.read_csv(_KCNQ_CSV)

    rmst_breadth  = expression_breadth(rmst_df)
    kcnq_breadth  = expression_breadth(kcnq_df)

    contrast = {
        "rmst_mean_overall_det":         rmst_breadth["mean_overall_det"],
        "kcnq1ot1_mean_overall_det":     kcnq_breadth["mean_overall_det"],
        "rmst_mean_n_lineages_detected": rmst_breadth["mean_n_lineages_detected"],
        "kcnq1ot1_mean_n_lineages_detected": kcnq_breadth["mean_n_lineages_detected"],
        "kcnq1ot1_broader": (
            kcnq_breadth["mean_n_lineages_detected"]
            > rmst_breadth["mean_n_lineages_detected"]
        ),
    }

    put("c5.rmst_breadth",     rmst_breadth)
    put("c5.kcnq1ot1_breadth", kcnq_breadth)
    put("c5.contrast",         contrast)

    # ---- readable side-by-side summary ----
    tissues = sorted(
        set(rmst_breadth["per_tissue_overall_det"])
        | set(kcnq_breadth["per_tissue_overall_det"])
    )
    col_w = 12
    hdr   = f"{'Tissue':<20}  {'RMST det':>{col_w}}  {'KCNQ1OT1 det':>{col_w}}  "
    hdr  += f"{'RMST #lin':>{col_w}}  {'KCNQ #lin':>{col_w}}"
    print("\n=== C5 – Expression Breadth: RMST vs KCNQ1OT1 ===")
    print(hdr)
    print("-" * len(hdr))
    for t in tissues:
        r_det  = rmst_breadth["per_tissue_overall_det"].get(t, float("nan"))
        k_det  = kcnq_breadth["per_tissue_overall_det"].get(t, float("nan"))
        r_lin  = rmst_breadth["per_tissue_n_lineages_detected"].get(t, "-")
        k_lin  = kcnq_breadth["per_tissue_n_lineages_detected"].get(t, "-")
        print(
            f"{t:<20}  {r_det:>{col_w}.4f}  {k_det:>{col_w}.4f}  "
            f"{str(r_lin):>{col_w}}  {str(k_lin):>{col_w}}"
        )
    print("-" * len(hdr))
    print(
        f"{'MEAN':<20}  "
        f"{contrast['rmst_mean_overall_det']:>{col_w}.4f}  "
        f"{contrast['kcnq1ot1_mean_overall_det']:>{col_w}.4f}  "
        f"{contrast['rmst_mean_n_lineages_detected']:>{col_w}.2f}  "
        f"{contrast['kcnq1ot1_mean_n_lineages_detected']:>{col_w}.2f}"
    )
    print()
    print(f"kcnq1ot1_broader: {contrast['kcnq1ot1_broader']}")
    print()

    return {
        "rmst_breadth":     rmst_breadth,
        "kcnq1ot1_breadth": kcnq_breadth,
        "contrast":         contrast,
    }


if __name__ == "__main__":
    print(run())
