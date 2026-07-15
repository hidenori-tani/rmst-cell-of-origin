# rmstcoo/c4_tissue_dependence.py
"""
Task C4 — Tissue-dependent RMST carrier identity.

tissue_dependence(df, min_pos=20)
    Pure function: for each tissue, identifies the dominant RMST+ cell type
    (highest n_pos) and its coarse lineage.  Returns a dict summarising
    per-tissue top cell types, their lineages, and a boolean flag indicating
    whether the carrier identity is tissue-dependent.

run()
    Reads the cached CSV, calls tissue_dependence, stores results via
    resultstore.put, prints a human-readable table, and returns the dict.
"""

from __future__ import annotations

import os

import pandas as pd

from rmstcoo.markers import classify_lineage
from rmstcoo.resultstore import put

# ---------------------------------------------------------------------------
# Path to cached input CSV (relative to this file)
# ---------------------------------------------------------------------------
_CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "carrier_celltype_detection.csv"
)


# ---------------------------------------------------------------------------
# Pure analysis function
# ---------------------------------------------------------------------------

def tissue_dependence(df: pd.DataFrame, min_pos: int = 20) -> dict:
    """Return tissue-dependent RMST carrier statistics.

    Parameters
    ----------
    df : pd.DataFrame
        Columns required: tissue, cell_type, det_rate, n_pos, n_total, mean_count.
    min_pos : int
        Minimum number of RMST+ cells required for a cell type to be considered
        a "confident" candidate.  If no cell type in a tissue meets this threshold,
        the overall maximum is still returned but with ``low_confidence: True``.

    Returns
    -------
    dict with keys:
        per_tissue_top_celltype : dict[tissue -> entry_dict]
            entry_dict keys: cell_type, lineage, n_pos, det_rate,
                             low_confidence (only present and True when triggered)
        per_tissue_top_lineage  : dict[tissue -> lineage str]
        distinct_top_lineages   : sorted list of distinct top lineages
        is_tissue_dependent     : bool  (True iff > 1 distinct top lineage)
    """
    # Work on a copy to avoid mutating the caller's DataFrame.
    work = df.copy()

    per_tissue_top_celltype: dict = {}
    per_tissue_top_lineage: dict = {}

    for tissue, group in work.groupby("tissue"):
        # Candidates that pass the min_pos threshold.
        candidates = group[group["n_pos"] >= min_pos]
        low_confidence = False

        if candidates.empty:
            # Fall back to overall max; mark as low confidence.
            top_row = group.loc[group["n_pos"].idxmax()]
            low_confidence = True
        else:
            top_row = candidates.loc[candidates["n_pos"].idxmax()]

        cell_type = top_row["cell_type"]
        n_pos = int(top_row["n_pos"])
        det_rate = float(top_row["det_rate"])
        lineage = classify_lineage(cell_type)

        entry: dict = {
            "cell_type": cell_type,
            "lineage": lineage,
            "n_pos": n_pos,
            "det_rate": det_rate,
        }
        if low_confidence:
            entry["low_confidence"] = True

        per_tissue_top_celltype[tissue] = entry
        per_tissue_top_lineage[tissue] = lineage

    distinct_top_lineages: list[str] = sorted(set(per_tissue_top_lineage.values()))
    is_tissue_dependent: bool = len(distinct_top_lineages) > 1

    return {
        "per_tissue_top_celltype": per_tissue_top_celltype,
        "per_tissue_top_lineage": per_tissue_top_lineage,
        "distinct_top_lineages": distinct_top_lineages,
        "is_tissue_dependent": is_tissue_dependent,
    }


# ---------------------------------------------------------------------------
# I/O driver
# ---------------------------------------------------------------------------

def run() -> dict:
    """Read CSV, compute tissue dependence, store results, print table."""
    df = pd.read_csv(_CSV_PATH)
    result = tissue_dependence(df)

    # Persist all items under the c4.* namespace.
    for key, value in result.items():
        put(f"c4.{key}", value)

    # Human-readable table.
    print(f"\n{'Tissue':<20} {'Top cell type':<50} {'Lineage':<30} {'n_pos':>7}  {'det_rate':>9}  {'Note'}")
    print("-" * 130)
    for tissue, entry in sorted(result["per_tissue_top_celltype"].items()):
        note = "LOW CONFIDENCE" if entry.get("low_confidence") else ""
        print(
            f"{tissue:<20} {entry['cell_type']:<50} {entry['lineage']:<30} "
            f"{entry['n_pos']:>7}  {entry['det_rate']:>9.4f}  {note}"
        )

    print(f"\ndistinct_top_lineages : {result['distinct_top_lineages']}")
    print(f"is_tissue_dependent   : {result['is_tissue_dependent']}")

    return result


if __name__ == "__main__":
    print(run())
