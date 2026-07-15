# rmstcoo/c2_carrier_map.py
"""
Task C2b: Pan-body RMST carrier map.

Aggregates per-cell-type RMST detection into coarse lineages to show
which cell lineages carry RMST across tissues.

Public API
----------
aggregate_carrier_map(df)  – pure function; no I/O
run()                      – reads CSV, calls aggregate_carrier_map, writes results store
"""

from __future__ import annotations

import os
from collections import defaultdict
from typing import Any

import pandas as pd

from rmstcoo.markers import classify_lineage
from rmstcoo.resultstore import put

# ---------------------------------------------------------------------------
# CSV path (relative to this file)
# ---------------------------------------------------------------------------
_CSV_PATH = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "carrier_celltype_detection.csv"
)


# ---------------------------------------------------------------------------
# Pure function
# ---------------------------------------------------------------------------

def aggregate_carrier_map(df: pd.DataFrame) -> dict[str, Any]:
    """Aggregate per-cell-type RMST detection into coarse lineage statistics.

    Parameters
    ----------
    df:
        DataFrame with columns: tissue, cell_type, det_rate, n_pos, n_total,
        mean_count.  The caller's DataFrame is not mutated.

    Returns
    -------
    dict with keys:
      tissue_panel                            sorted list of tissues
      lineage_npos_overall                    {lineage: total n_pos}
      lineage_share_overall                   {lineage: pooled share, 4dp}
      per_tissue_dominant_lineage             {tissue: dominant lineage}
      per_tissue_lineage_share                {tissue: {lineage: share, 4dp}}
      fibro_mesench_plus_epithelial_share_overall  float
      hepatocyte_share_overall                float
      neural_share_overall                    float
    """
    # Work on a copy so we never mutate the caller's DataFrame
    data = df.copy()

    # Assign lineage
    data["lineage"] = data["cell_type"].map(classify_lineage)

    # -------------------------------------------------------------------
    # Tissue panel
    # -------------------------------------------------------------------
    tissue_panel: list[str] = sorted(data["tissue"].unique().tolist())

    # -------------------------------------------------------------------
    # Overall lineage aggregation (all tissues pooled)
    # -------------------------------------------------------------------
    lineage_npos: dict[str, int] = (
        data.groupby("lineage")["n_pos"].sum().to_dict()
    )
    # Fill zeros for lineages present in classify_lineage but absent in data
    all_lineages = [
        "fibroblast/mesenchymal", "endothelial", "epithelial/parenchymal",
        "immune", "neural", "hepatocyte", "other",
    ]
    for lin in all_lineages:
        lineage_npos.setdefault(lin, 0)

    total_npos: int = sum(lineage_npos.values())

    lineage_share: dict[str, float] = {
        lin: round(count / total_npos, 4) if total_npos > 0 else 0.0
        for lin, count in lineage_npos.items()
    }

    # -------------------------------------------------------------------
    # Per-tissue dominant lineage and lineage shares
    # -------------------------------------------------------------------
    per_tissue_dominant: dict[str, str] = {}
    per_tissue_share: dict[str, dict[str, float]] = {}

    for tissue, grp in data.groupby("tissue"):
        tlin_npos = grp.groupby("lineage")["n_pos"].sum().to_dict()
        tissue_total = sum(tlin_npos.values())

        # Dominant lineage = max n_pos in this tissue
        per_tissue_dominant[tissue] = max(tlin_npos, key=lambda lin: tlin_npos[lin])

        # Per-tissue shares (only lineages present in this tissue)
        per_tissue_share[tissue] = {
            lin: round(cnt / tissue_total, 4) if tissue_total > 0 else 0.0
            for lin, cnt in tlin_npos.items()
        }

    # -------------------------------------------------------------------
    # Convenience summary scalars
    # -------------------------------------------------------------------
    fibro_epi_share = round(
        (lineage_npos.get("fibroblast/mesenchymal", 0)
         + lineage_npos.get("epithelial/parenchymal", 0)) / total_npos,
        4,
    ) if total_npos > 0 else 0.0

    hepatocyte_share = round(
        lineage_npos.get("hepatocyte", 0) / total_npos, 4
    ) if total_npos > 0 else 0.0

    neural_share = round(
        lineage_npos.get("neural", 0) / total_npos, 4
    ) if total_npos > 0 else 0.0

    return {
        "tissue_panel": tissue_panel,
        "lineage_npos_overall": lineage_npos,
        "lineage_share_overall": lineage_share,
        "per_tissue_dominant_lineage": per_tissue_dominant,
        "per_tissue_lineage_share": per_tissue_share,
        "fibro_mesench_plus_epithelial_share_overall": fibro_epi_share,
        "hepatocyte_share_overall": hepatocyte_share,
        "neural_share_overall": neural_share,
    }


# ---------------------------------------------------------------------------
# I/O driver
# ---------------------------------------------------------------------------

def run() -> dict[str, Any]:
    """Read CSV, aggregate, persist to results store, print summary."""
    df = pd.read_csv(_CSV_PATH)
    result = aggregate_carrier_map(df)

    # Persist
    for key, value in result.items():
        put(f"c2.{key}", value)

    # --- Readable summary ---
    print("=" * 60)
    print("C2 Pan-body RMST carrier map")
    print("=" * 60)
    print(f"Tissues: {result['tissue_panel']}")
    print()
    print("Overall lineage shares (pooled n_pos):")
    for lin, share in sorted(result["lineage_share_overall"].items(),
                              key=lambda kv: -kv[1]):
        npos = result["lineage_npos_overall"][lin]
        print(f"  {lin:<35s}  n_pos={npos:>8,d}  share={share:.4f}")
    print()
    print("Per-tissue dominant lineage:")
    for tissue in result["tissue_panel"]:
        dom = result["per_tissue_dominant_lineage"][tissue]
        print(f"  {tissue:<20s}  -> {dom}")
    print()
    print(f"Fibro/mesenchymal + epithelial/parenchymal (pooled): "
          f"{result['fibro_mesench_plus_epithelial_share_overall']:.4f}")
    print(f"Hepatocyte share (pooled):  {result['hepatocyte_share_overall']:.4f}")
    print(f"Neural share (pooled):      {result['neural_share_overall']:.4f}")
    print("=" * 60)

    return result


if __name__ == "__main__":
    print(run())
