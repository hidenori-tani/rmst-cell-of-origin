"""C3: Heart healthy-vs-disease source decomposition.

Attributes the bulk RMST change between healthy and disease heart cells to
cell lineages, separating compositional (cell-fraction shift) from intrinsic
(per-cell expression shift) contributions.
"""
import os

import pandas as pd

from rmstcoo.decompose import source_decomposition
from rmstcoo.resultstore import put

_CSV = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "heart_decomp_input.csv")

_FIBRO = "fibroblast/mesenchymal"


def decompose_heart(df: pd.DataFrame) -> dict:
    """Apply source decomposition to a heart lineage DataFrame.

    Parameters
    ----------
    df : DataFrame with columns:
        lineage, frac_healthy, frac_disease, expr_healthy, expr_disease
        (plus optional n_healthy, n_disease).

    Returns
    -------
    dict with per-lineage decomposition and headline scalars.
    """
    df = df.copy()
    df = df.set_index("lineage")

    frac_a = df["frac_healthy"]
    frac_b = df["frac_disease"]
    expr_a = df["expr_healthy"]
    expr_b = df["expr_disease"]

    dec = source_decomposition(frac_a, frac_b, expr_a, expr_b)

    total_bulk_a = dec["bulk_a"].sum()
    total_delta = dec["delta_bulk"].sum()
    leading = dec["delta_bulk"].abs().idxmax()

    fibro_row = dec.loc[_FIBRO]
    fibro_expr_h = float(expr_a[_FIBRO])
    fibro_expr_d = float(expr_b[_FIBRO])
    fibro_frac_h = float(frac_a[_FIBRO])
    fibro_frac_d = float(frac_b[_FIBRO])
    fibro_pct = round(fibro_expr_d / fibro_expr_h - 1, 4)

    return {
        "decomposition": dec.round(6).to_dict(orient="index"),
        "total_delta_bulk": float(total_delta),
        "total_bulk_healthy": float(total_bulk_a),
        "fibroblast_pseudobulk_share_healthy": float(fibro_row["bulk_a"] / total_bulk_a),
        "leading_lineage_by_abs_contribution": str(leading),
        "fibroblast_comp_term": float(fibro_row["comp_term"]),
        "fibroblast_intr_term": float(fibro_row["intr_term"]),
        "fibroblast_delta_bulk": float(fibro_row["delta_bulk"]),
        "fibroblast_expr_healthy": fibro_expr_h,
        "fibroblast_expr_disease": fibro_expr_d,
        "fibroblast_frac_healthy": fibro_frac_h,
        "fibroblast_frac_disease": fibro_frac_d,
        "fibroblast_pct_change_per_cell": fibro_pct,
    }


def run() -> dict:
    """Read cached CSV, decompose, store results, print summary."""
    df = pd.read_csv(_CSV)
    result = decompose_heart(df)

    # Persist every top-level item
    for key, value in result.items():
        put(f"c3.{key}", value)

    # Readable summary
    dec = pd.DataFrame(result["decomposition"]).T
    print("\n=== C3 Heart Source Decomposition ===\n")
    print(dec[["bulk_a", "bulk_b", "delta_bulk", "comp_term", "intr_term", "frac_share"]]
          .to_string(float_format="{:.5f}".format))
    print()
    print(f"Total bulk RMST  healthy : {result['total_bulk_healthy']:.5f}")
    print(f"Total delta bulk          : {result['total_delta_bulk']:.5f}")
    print(f"Fibroblast share of healthy pseudobulk : {result['fibroblast_pseudobulk_share_healthy']:.4f}")
    print(f"Leading lineage (|delta|) : {result['leading_lineage_by_abs_contribution']}")
    print(f"Fibroblast per-cell change: {result['fibroblast_pct_change_per_cell']:+.4f}  "
          f"(expr healthy={result['fibroblast_expr_healthy']:.4f}, "
          f"disease={result['fibroblast_expr_disease']:.4f})")
    print(f"Fibroblast frac  healthy={result['fibroblast_frac_healthy']:.4f}, "
          f"disease={result['fibroblast_frac_disease']:.4f}")
    print(f"Fibroblast comp_term={result['fibroblast_comp_term']:.5f}, "
          f"intr_term={result['fibroblast_intr_term']:.5f}, "
          f"delta_bulk={result['fibroblast_delta_bulk']:.5f}")
    print()
    return result


if __name__ == "__main__":
    print(run())
