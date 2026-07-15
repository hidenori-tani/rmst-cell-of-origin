# rmstcoo/c6_robustness.py
"""
Task C6 – Robustness checks + liver unattributable cautionary case.

RMST is a reported bulk liver biomarker (GTEx median TPM > 0), yet single-cell
and single-nucleus data show near-zero detection across suspension types and
zero detection in diseased liver nuclei.  This module formalises that
cautionary finding and adds a complementary fibroblast-dominance robustness
check for the cardiac decomposition.

Public API
----------
liver_cautionary(df)
    Pure function; returns detection strata and unattributability flags.

fibroblast_share_excluding_other(df_heart)
    Pure function; returns fibroblast share of healthy cardiac pseudobulk RMST
    computed over all lineages EXCEPT "other".

run()
    Loads both CSVs, reads c1.liver_tpm, computes (A) and (B), stores results,
    prints a readable summary, and returns a dict.
"""

from __future__ import annotations

import os

import pandas as pd

from rmstcoo.resultstore import put, get

# ---------------------------------------------------------------------------
# Paths to cached CSVs (relative to this file)
# ---------------------------------------------------------------------------
_DATA_DIR        = os.path.join(os.path.dirname(__file__), "..", "data", "raw")
_LIVER_CSV       = os.path.join(_DATA_DIR, "liver_cautionary.csv")
_HEART_CSV       = os.path.join(_DATA_DIR, "heart_decomp_input.csv")


# ---------------------------------------------------------------------------
# (A) Pure function – liver cautionary case
# ---------------------------------------------------------------------------

def liver_cautionary(df: pd.DataFrame) -> dict:
    """Formalise the liver unattributable cautionary case.

    Parameters
    ----------
    df : pd.DataFrame
        Columns required: stratum, n_pos (int), n_total (int), det_rate (float).
        Expected strata: "suspension=cell", "suspension=nucleus",
                         "nucleus_normal", "nucleus_disease".

    Returns
    -------
    dict with keys:
        "strata"                         {stratum: {"n_pos", "n_total", "det_rate"}}
        "diseased_nuclei_npos"           int
        "diseased_nuclei_ntotal"         int
        "snrna_rescues_detection"        bool
        "unattributable_in_diseased_liver" bool
    """
    strata: dict[str, dict] = {}
    for _, row in df.iterrows():
        strata[str(row["stratum"])] = {
            "n_pos":    int(row["n_pos"]),
            "n_total":  int(row["n_total"]),
            "det_rate": float(row["det_rate"]),
        }

    diseased_row = strata["nucleus_disease"]
    diseased_nuclei_npos   = diseased_row["n_pos"]
    diseased_nuclei_ntotal = diseased_row["n_total"]

    det_cell    = strata["suspension=cell"]["det_rate"]
    det_nucleus = strata["suspension=nucleus"]["det_rate"]
    snrna_rescues_detection       = bool(det_nucleus > det_cell)
    unattributable_in_diseased_liver = bool(diseased_nuclei_npos == 0)

    return {
        "strata":                          strata,
        "diseased_nuclei_npos":            diseased_nuclei_npos,
        "diseased_nuclei_ntotal":          diseased_nuclei_ntotal,
        "snrna_rescues_detection":         snrna_rescues_detection,
        "unattributable_in_diseased_liver": unattributable_in_diseased_liver,
    }


# ---------------------------------------------------------------------------
# (B) Pure function – fibroblast share excluding "other"
# ---------------------------------------------------------------------------

def fibroblast_share_excluding_other(df_heart: pd.DataFrame) -> float:
    """Share of healthy cardiac pseudobulk RMST from fibroblast/mesenchymal,
    computed over all lineages EXCEPT "other".

    Parameters
    ----------
    df_heart : pd.DataFrame
        Columns required: lineage, frac_healthy, expr_healthy.

    Returns
    -------
    float : fibroblast pseudobulk_healthy / sum(pseudobulk_healthy excl. "other")
    """
    work = df_heart.copy()
    work["pb_healthy"] = work["frac_healthy"] * work["expr_healthy"]

    included = work[work["lineage"] != "other"]
    fibroblast_mask = included["lineage"] == "fibroblast/mesenchymal"

    fibroblast_pb = float(included.loc[fibroblast_mask, "pb_healthy"].sum())
    total_pb      = float(included["pb_healthy"].sum())

    return fibroblast_pb / total_pb


# ---------------------------------------------------------------------------
# I/O + results-store
# ---------------------------------------------------------------------------

def run() -> dict:
    """Load CSVs, run robustness checks, store results, print summary."""
    liver_df = pd.read_csv(_LIVER_CSV)
    heart_df = pd.read_csv(_HEART_CSV)

    # --- retrieve already-stored GTEx bulk value ---
    gtex_liver_tpm: float = get("c1.liver_tpm")

    # --- compute ---
    liver_result = liver_cautionary(liver_df)
    fib_share    = fibroblast_share_excluding_other(heart_df)

    singlecell_liver_det_cell = liver_result["strata"]["suspension=cell"]["det_rate"]
    bulk_and_singlecell_agree_liver_low = bool(
        (gtex_liver_tpm < 0.1) and (singlecell_liver_det_cell < 0.01)
    )

    # --- store ---
    put("c6.liver_cautionary",            liver_result)
    put("c6.fibroblast_share_excl_other", fib_share)
    put("c6.gtex_liver_tpm",              gtex_liver_tpm)
    put("c6.singlecell_liver_det_cell",   singlecell_liver_det_cell)
    put("c6.bulk_and_singlecell_agree_liver_low", bulk_and_singlecell_agree_liver_low)

    # ---- readable summary ----
    print("\n=== C6 – Robustness Checks + Liver Cautionary Case ===")
    print()
    print("--- Liver detection by stratum ---")
    for stratum, vals in liver_result["strata"].items():
        print(f"  {stratum:<30}  n_pos={vals['n_pos']:>6}  "
              f"n_total={vals['n_total']:>8}  det_rate={vals['det_rate']:.6f}")
    print()
    print(f"  diseased_nuclei_npos              : {liver_result['diseased_nuclei_npos']}")
    print(f"  diseased_nuclei_ntotal            : {liver_result['diseased_nuclei_ntotal']}")
    print(f"  snrna_rescues_detection           : {liver_result['snrna_rescues_detection']}")
    print(f"  unattributable_in_diseased_liver  : {liver_result['unattributable_in_diseased_liver']}")
    print()
    print("--- Bulk vs single-cell liver agreement ---")
    print(f"  GTEx liver median TPM             : {gtex_liver_tpm:.6f}")
    print(f"  Single-cell det_rate (cell susp.) : {singlecell_liver_det_cell:.6f}")
    print(f"  bulk_and_singlecell_agree_liver_low: {bulk_and_singlecell_agree_liver_low}")
    print()
    print("--- Cardiac fibroblast dominance robustness ---")
    print(f"  fibroblast_share_excl_other       : {fib_share:.4f}  "
          f"({'≥0.85 high' if fib_share >= 0.85 else '<0.85 moderate'})")
    print()

    return {
        "liver_cautionary":              liver_result,
        "fibroblast_share_excl_other":   fib_share,
        "gtex_liver_tpm":                gtex_liver_tpm,
        "singlecell_liver_det_cell":     singlecell_liver_det_cell,
        "bulk_and_singlecell_agree_liver_low": bulk_and_singlecell_agree_liver_low,
    }


if __name__ == "__main__":
    print(run())
