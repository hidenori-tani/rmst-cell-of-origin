"""TDD tests for c6_robustness.

Uses small synthetic DataFrames only – no CSV or Census dependency.
"""

import pandas as pd
import pytest

from rmstcoo.c6_robustness import liver_cautionary, fibroblast_share_excluding_other


# ---------------------------------------------------------------------------
# Synthetic data helpers – liver
# ---------------------------------------------------------------------------

def _liver_df_no_rescue():
    """snRNA does NOT rescue; diseased nuclei have n_pos=0."""
    return pd.DataFrame({
        "stratum":  ["suspension=cell", "suspension=nucleus", "nucleus_normal", "nucleus_disease"],
        "n_pos":    [10,  3,  3,  0],
        "n_total":  [1000, 800, 300, 500],
        "det_rate": [0.010, 0.00375, 0.010, 0.000],
    })


def _liver_df_rescue():
    """snRNA DOES rescue (nucleus det_rate > cell det_rate); diseased nuclei still 0."""
    return pd.DataFrame({
        "stratum":  ["suspension=cell", "suspension=nucleus", "nucleus_normal", "nucleus_disease"],
        "n_pos":    [5,   20,  20, 0],
        "n_total":  [1000, 800, 400, 400],
        "det_rate": [0.005, 0.025, 0.050, 0.000],
    })


# ---------------------------------------------------------------------------
# Tests for liver_cautionary
# ---------------------------------------------------------------------------

def test_strata_dict_contains_all_rows():
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    assert set(result["strata"].keys()) == set(df["stratum"])


def test_strata_dict_values():
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    assert result["strata"]["suspension=cell"]["n_pos"] == 10
    assert result["strata"]["suspension=cell"]["n_total"] == 1000
    assert abs(result["strata"]["suspension=cell"]["det_rate"] - 0.010) < 1e-9


def test_diseased_nuclei_npos_zero():
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    assert result["diseased_nuclei_npos"] == 0


def test_diseased_nuclei_ntotal():
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    assert result["diseased_nuclei_ntotal"] == 500


def test_unattributable_in_diseased_liver_true():
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    assert result["unattributable_in_diseased_liver"] is True


def test_snrna_does_not_rescue():
    """nucleus det_rate < cell det_rate => snrna_rescues_detection False."""
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    assert result["snrna_rescues_detection"] is False


def test_snrna_rescues_when_nucleus_higher():
    """nucleus det_rate > cell det_rate => snrna_rescues_detection True."""
    df = _liver_df_rescue()
    result = liver_cautionary(df)
    assert result["snrna_rescues_detection"] is True


def test_unattributable_false_when_diseased_has_positives():
    """If nucleus_disease n_pos > 0 then unattributable_in_diseased_liver is False."""
    df = pd.DataFrame({
        "stratum":  ["suspension=cell", "suspension=nucleus", "nucleus_normal", "nucleus_disease"],
        "n_pos":    [10, 3, 3, 5],
        "n_total":  [1000, 800, 300, 500],
        "det_rate": [0.010, 0.00375, 0.010, 0.010],
    })
    result = liver_cautionary(df)
    assert result["unattributable_in_diseased_liver"] is False
    assert result["diseased_nuclei_npos"] == 5


def test_strata_n_pos_type_int():
    """n_pos values in strata dict should be plain ints (JSON-serialisable)."""
    df = _liver_df_no_rescue()
    result = liver_cautionary(df)
    for v in result["strata"].values():
        assert isinstance(v["n_pos"], int)
        assert isinstance(v["n_total"], int)


def test_input_not_mutated_liver():
    df = _liver_df_no_rescue()
    cols_before = list(df.columns)
    _ = liver_cautionary(df)
    assert list(df.columns) == cols_before


# ---------------------------------------------------------------------------
# Synthetic data helpers – heart
# ---------------------------------------------------------------------------

def _heart_df():
    """Three lineages: fibroblast, endothelial, and 'other'."""
    return pd.DataFrame({
        "lineage":      ["fibroblast/mesenchymal", "endothelial", "other"],
        "n_healthy":    [600, 400, 300],
        "n_disease":    [700, 350, 250],
        "frac_healthy": [0.6,  0.4,  0.3],
        "frac_disease": [0.7,  0.35, 0.25],
        "expr_healthy": [0.5,  0.2,  0.05],
        "expr_disease": [0.6,  0.15, 0.04],
    })


# ---------------------------------------------------------------------------
# Tests for fibroblast_share_excluding_other
# ---------------------------------------------------------------------------

def test_fibroblast_share_basic():
    """
    pseudobulk_healthy:
      fibroblast/mesenchymal = 0.6 * 0.5 = 0.30
      endothelial            = 0.4 * 0.2 = 0.08
      other                  = excluded
    share = 0.30 / (0.30 + 0.08) = 0.30 / 0.38
    """
    df = _heart_df()
    expected = 0.30 / (0.30 + 0.08)
    result = fibroblast_share_excluding_other(df)
    assert abs(result - expected) < 1e-9


def test_fibroblast_share_returns_float():
    df = _heart_df()
    result = fibroblast_share_excluding_other(df)
    assert isinstance(result, float)


def test_fibroblast_share_without_other_row():
    """If no 'other' row exists, result equals fibroblast / total."""
    df = pd.DataFrame({
        "lineage":      ["fibroblast/mesenchymal", "endothelial"],
        "n_healthy":    [600, 400],
        "n_disease":    [700, 350],
        "frac_healthy": [0.6, 0.4],
        "frac_disease": [0.7, 0.35],
        "expr_healthy": [0.5, 0.2],
        "expr_disease": [0.6, 0.15],
    })
    expected = (0.6 * 0.5) / (0.6 * 0.5 + 0.4 * 0.2)
    result = fibroblast_share_excluding_other(df)
    assert abs(result - expected) < 1e-9


def test_fibroblast_share_sum_excludes_other():
    """
    Verify the denominator EXCLUDES 'other' by checking that adding a large
    'other' row does not change the result.
    """
    df_no_other = pd.DataFrame({
        "lineage":      ["fibroblast/mesenchymal", "endothelial"],
        "n_healthy":    [600, 400],
        "n_disease":    [700, 350],
        "frac_healthy": [0.6, 0.4],
        "frac_disease": [0.7, 0.35],
        "expr_healthy": [0.5, 0.2],
        "expr_disease": [0.6, 0.15],
    })
    df_with_large_other = pd.DataFrame({
        "lineage":      ["fibroblast/mesenchymal", "endothelial", "other"],
        "n_healthy":    [600, 400, 10000],
        "n_disease":    [700, 350, 9000],
        "frac_healthy": [0.6, 0.4, 99.0],
        "frac_disease": [0.7, 0.35, 88.0],
        "expr_healthy": [0.5, 0.2, 100.0],
        "expr_disease": [0.6, 0.15, 50.0],
    })
    result_no_other   = fibroblast_share_excluding_other(df_no_other)
    result_with_other = fibroblast_share_excluding_other(df_with_large_other)
    assert abs(result_no_other - result_with_other) < 1e-9


def test_input_not_mutated_heart():
    df = _heart_df()
    cols_before = list(df.columns)
    _ = fibroblast_share_excluding_other(df)
    assert list(df.columns) == cols_before
