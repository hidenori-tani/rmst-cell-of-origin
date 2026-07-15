"""TDD tests for c3_heart_decomposition.decompose_heart.

Uses a small synthetic DataFrame with hand-computable expectations.
No CSV or Census dependency.
"""
import math

import pandas as pd
import pytest

from rmstcoo.c3_heart_decomposition import decompose_heart


def _synthetic_df():
    """3-lineage synthetic DataFrame including 'fibroblast/mesenchymal'."""
    return pd.DataFrame(
        {
            "lineage": ["fibroblast/mesenchymal", "endothelial", "immune"],
            "n_healthy": [600, 200, 200],
            "n_disease": [300, 350, 350],
            "frac_healthy": [0.60, 0.20, 0.20],
            "frac_disease": [0.30, 0.35, 0.35],
            "expr_healthy": [0.50, 0.10, 0.02],
            "expr_disease": [0.65, 0.08, 0.04],
        }
    )


# Hand-computed expectations for fibroblast/mesenchymal row:
#   bulk_a = 0.60 * 0.50 = 0.30
#   bulk_b = 0.30 * 0.65 = 0.195
#   delta_bulk = 0.195 - 0.30 = -0.105
#   dfrac = 0.30 - 0.60 = -0.30
#   dexpr = 0.65 - 0.50 = 0.15
#   mean_expr = (0.50 + 0.65) / 2 = 0.575
#   mean_frac = (0.60 + 0.30) / 2 = 0.45
#   comp_term = -0.30 * 0.575 = -0.1725
#   intr_term = 0.45 * 0.15 = 0.0675
#   comp + intr = -0.1725 + 0.0675 = -0.105  ✓ == delta_bulk

FIBRO_BULK_A = 0.60 * 0.50          # 0.30
FIBRO_BULK_B = 0.30 * 0.65          # 0.195
FIBRO_DELTA = FIBRO_BULK_B - FIBRO_BULK_A  # -0.105
FIBRO_COMP = (-0.30) * 0.575        # -0.1725
FIBRO_INTR = 0.45 * 0.15            # 0.0675

# Hand-computed totals:
#   endo:   bulk_a=0.20*0.10=0.02, bulk_b=0.35*0.08=0.028, delta=-0.020+0.028=wait
#   endo:   bulk_a=0.02, bulk_b=0.028, delta=0.028-0.02=0.008
#   immune: bulk_a=0.20*0.02=0.004, bulk_b=0.35*0.04=0.014, delta=0.010
#   total_bulk_healthy = 0.30 + 0.02 + 0.004 = 0.324
#   total_delta = -0.105 + 0.008 + 0.010 = -0.087

TOTAL_BULK_HEALTHY = 0.30 + 0.02 + 0.004   # 0.324
TOTAL_DELTA = -0.105 + 0.008 + 0.010       # -0.087

FIBRO_SHARE_HEALTHY = FIBRO_BULK_A / TOTAL_BULK_HEALTHY  # 0.30 / 0.324

FIBRO_PCT_CHANGE = round(0.65 / 0.50 - 1, 4)  # 0.3


def test_comp_plus_intr_equals_delta():
    """comp_term + intr_term == delta_bulk per lineage (within 1e-9)."""
    df = _synthetic_df()
    result = decompose_heart(df)
    dec = result["decomposition"]
    for lineage, row in dec.items():
        reconstructed = row["comp_term"] + row["intr_term"]
        assert math.isclose(reconstructed, row["delta_bulk"], abs_tol=1e-9), (
            f"{lineage}: comp+intr={reconstructed} != delta_bulk={row['delta_bulk']}"
        )


def test_total_delta_bulk():
    """total_delta_bulk == sum(frac_b*expr_b) - sum(frac_a*expr_a) within 1e-9."""
    df = _synthetic_df()
    result = decompose_heart(df)
    assert math.isclose(result["total_delta_bulk"], TOTAL_DELTA, abs_tol=1e-9), (
        f"total_delta_bulk={result['total_delta_bulk']}, expected {TOTAL_DELTA}"
    )


def test_total_bulk_healthy():
    """total_bulk_healthy == sum(frac_healthy * expr_healthy) within 1e-9."""
    df = _synthetic_df()
    result = decompose_heart(df)
    assert math.isclose(result["total_bulk_healthy"], TOTAL_BULK_HEALTHY, abs_tol=1e-9), (
        f"total_bulk_healthy={result['total_bulk_healthy']}, expected {TOTAL_BULK_HEALTHY}"
    )


def test_fibroblast_pseudobulk_share_healthy():
    """fibroblast_pseudobulk_share_healthy == fibro bulk_a / total bulk_a."""
    df = _synthetic_df()
    result = decompose_heart(df)
    expected = FIBRO_SHARE_HEALTHY
    assert math.isclose(result["fibroblast_pseudobulk_share_healthy"], expected, abs_tol=1e-9), (
        f"share={result['fibroblast_pseudobulk_share_healthy']}, expected {expected}"
    )


def test_fibroblast_pct_change_per_cell():
    """fibroblast_pct_change_per_cell == (expr_disease/expr_healthy - 1), rounded 4dp."""
    df = _synthetic_df()
    result = decompose_heart(df)
    assert math.isclose(result["fibroblast_pct_change_per_cell"], FIBRO_PCT_CHANGE, abs_tol=1e-6), (
        f"pct_change={result['fibroblast_pct_change_per_cell']}, expected {FIBRO_PCT_CHANGE}"
    )


def test_fibroblast_comp_intr_delta():
    """Fibroblast decomposition terms match hand-computed values within 1e-9."""
    df = _synthetic_df()
    result = decompose_heart(df)
    assert math.isclose(result["fibroblast_comp_term"], FIBRO_COMP, abs_tol=1e-9)
    assert math.isclose(result["fibroblast_intr_term"], FIBRO_INTR, abs_tol=1e-9)
    assert math.isclose(result["fibroblast_delta_bulk"], FIBRO_DELTA, abs_tol=1e-9)


def test_leading_lineage_is_string():
    """leading_lineage_by_abs_contribution is a valid lineage name (str)."""
    df = _synthetic_df()
    result = decompose_heart(df)
    leading = result["leading_lineage_by_abs_contribution"]
    assert isinstance(leading, str)
    assert leading in df["lineage"].tolist()


def test_leading_lineage_for_synthetic():
    """For synthetic data, fibroblast has max |delta_bulk| (-0.105)."""
    df = _synthetic_df()
    result = decompose_heart(df)
    assert result["leading_lineage_by_abs_contribution"] == "fibroblast/mesenchymal"


def test_input_df_not_mutated():
    """decompose_heart must not mutate the caller's DataFrame."""
    df = _synthetic_df()
    cols_before = list(df.columns)
    shape_before = df.shape
    _ = decompose_heart(df)
    assert list(df.columns) == cols_before
    assert df.shape == shape_before
