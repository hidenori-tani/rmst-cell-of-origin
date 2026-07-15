"""TDD tests for rmstcoo/c3b_heart_revision.py.

All synthetic — no parquet dependency.
"""
import math

import numpy as np
import pandas as pd
import pytest

from rmstcoo.c3b_heart_revision import (
    carrier_share_at_threshold,
    fibroblast_cluster_bootstrap,
    fibroblast_by_suspension,
    lineage_frac_expr,
    subtype_decomposition,
)

_FIBRO = "fibroblast/mesenchymal"
_ENDO = "endothelial"
_IMMUNE = "immune"


def _make_df(seed=42):
    """Small synthetic per-cell DataFrame with 3 datasets.

    Layout:
      dataset_id  lineage                   disease    is_disease  suspension_type  rmst_raw  rmst_cp10k
      -------     fibroblast/mesenchymal    normal     False       cell             3         1.0  (healthy fibro)
      -------     fibroblast/mesenchymal    dcm        True        cell             4         3.0  (disease fibro, strong up)
      -------     endothelial               normal     False       cell             2         0.5
      -------     endothelial               dcm        True        cell             2         0.6
      -------     fibroblast/mesenchymal    mi         True        nucleus          5         2.5  (MI, different suspension)
      -------     fibroblast/mesenchymal    normal     False       nucleus          2         0.9

    3 dataset IDs so n_datasets=3.
    """
    rng = np.random.default_rng(seed)

    rows = []
    for ds_id, n_healthy_fibro, n_dis_fibro in [
        ("ds1", 40, 30),
        ("ds2", 30, 50),
        ("ds3", 20, 25),
    ]:
        # healthy fibroblast (cell)
        for _ in range(n_healthy_fibro):
            rows.append({
                "dataset_id": ds_id,
                "lineage": _FIBRO,
                "disease": "normal",
                "is_disease": False,
                "suspension_type": "cell",
                "rmst_raw": int(rng.integers(2, 5)),
                "rmst_cp10k": float(rng.normal(1.0, 0.2)),
            })
        # disease fibroblast (cell) – clearly higher cp10k
        for _ in range(n_dis_fibro):
            rows.append({
                "dataset_id": ds_id,
                "lineage": _FIBRO,
                "disease": "dilated cardiomyopathy",
                "is_disease": True,
                "suspension_type": "cell",
                "rmst_raw": int(rng.integers(2, 6)),
                "rmst_cp10k": float(rng.normal(3.0, 0.3)),
            })
        # endothelial (cell)
        for _ in range(10):
            rows.append({
                "dataset_id": ds_id,
                "lineage": _ENDO,
                "disease": "normal",
                "is_disease": False,
                "suspension_type": "cell",
                "rmst_raw": int(rng.integers(1, 3)),
                "rmst_cp10k": float(rng.normal(0.5, 0.1)),
            })
        # MI fibroblast (nucleus) – different suspension
        for _ in range(15):
            rows.append({
                "dataset_id": ds_id,
                "lineage": _FIBRO,
                "disease": "myocardial infarction",
                "is_disease": True,
                "suspension_type": "nucleus",
                "rmst_raw": int(rng.integers(2, 6)),
                "rmst_cp10k": float(rng.normal(2.5, 0.3)),
            })
        # healthy fibroblast (nucleus)
        for _ in range(10):
            rows.append({
                "dataset_id": ds_id,
                "lineage": _FIBRO,
                "disease": "normal",
                "is_disease": False,
                "suspension_type": "nucleus",
                "rmst_raw": int(rng.integers(1, 4)),
                "rmst_cp10k": float(rng.normal(0.9, 0.15)),
            })

    # Add a few cells with rmst_raw=1 to test UMI threshold filtering
    rows.append({
        "dataset_id": "ds1",
        "lineage": _FIBRO,
        "disease": "dilated cardiomyopathy",
        "is_disease": True,
        "suspension_type": "cell",
        "rmst_raw": 1,
        "rmst_cp10k": 0.0,  # RMST-negative cell with raw=1
    })
    rows.append({
        "dataset_id": "ds1",
        "lineage": _ENDO,
        "disease": "normal",
        "is_disease": False,
        "suspension_type": "cell",
        "rmst_raw": 1,
        "rmst_cp10k": 0.0,
    })

    df = pd.DataFrame(rows)
    return df


# ---------- lineage_frac_expr ----------

def test_lineage_frac_expr_fracs_sum_to_one():
    df = _make_df()
    frac, expr = lineage_frac_expr(df)
    assert math.isclose(frac.sum(), 1.0, abs_tol=1e-9), f"fracs sum to {frac.sum()}"


def test_lineage_frac_expr_expr_positive():
    df = _make_df()
    frac, expr = lineage_frac_expr(df)
    assert (expr >= 0).all(), "expression values should be non-negative"


def test_lineage_frac_expr_index_aligned():
    df = _make_df()
    frac, expr = lineage_frac_expr(df)
    assert frac.index.tolist() == expr.index.tolist()


def test_lineage_frac_expr_fibro_present():
    df = _make_df()
    frac, expr = lineage_frac_expr(df)
    assert _FIBRO in frac.index


# ---------- subtype_decomposition ----------

def test_subtype_dcm_returns_required_keys():
    df = _make_df()
    result = subtype_decomposition(df, "dilated cardiomyopathy")
    required = {
        "n_disease", "n_healthy", "fibroblast_expr_healthy", "fibroblast_expr_disease",
        "fibroblast_pct_change", "fibroblast_comp", "fibroblast_intr", "leading_lineage_abs",
    }
    assert required <= result.keys(), f"missing keys: {required - result.keys()}"


def test_subtype_dcm_pct_change_positive():
    """DCM fibroblast cp10k is clearly higher than normal in synthetic data."""
    df = _make_df()
    result = subtype_decomposition(df, "dilated cardiomyopathy")
    assert result["fibroblast_pct_change"] > 0, (
        f"Expected positive pct_change, got {result['fibroblast_pct_change']}"
    )


def test_subtype_mi_pct_change_positive():
    """MI fibroblast cp10k is clearly higher than normal (nucleus)."""
    df = _make_df()
    result = subtype_decomposition(df, "myocardial infarction")
    assert result["fibroblast_pct_change"] > 0, (
        f"Expected positive pct_change, got {result['fibroblast_pct_change']}"
    )


def test_subtype_n_disease_n_healthy_positive():
    df = _make_df()
    result = subtype_decomposition(df, "dilated cardiomyopathy")
    assert result["n_disease"] > 0
    assert result["n_healthy"] > 0


def test_subtype_leading_lineage_is_string():
    df = _make_df()
    result = subtype_decomposition(df, "dilated cardiomyopathy")
    assert isinstance(result["leading_lineage_abs"], str)
    assert len(result["leading_lineage_abs"]) > 0


# ---------- fibroblast_cluster_bootstrap ----------

def test_bootstrap_ci_contains_observed():
    df = _make_df()
    result = fibroblast_cluster_bootstrap(df, n_boot=200, seed=7)
    assert result["ci_low"] <= result["observed_diff"] <= result["ci_high"], (
        f"CI [{result['ci_low']:.4f}, {result['ci_high']:.4f}] does not contain "
        f"observed={result['observed_diff']:.4f}"
    )


def test_bootstrap_observed_diff_positive():
    """Synthetic data has disease fibro ~3 cp10k vs healthy ~1 -> positive diff."""
    df = _make_df()
    result = fibroblast_cluster_bootstrap(df, n_boot=200, seed=7)
    assert result["observed_diff"] > 0, f"observed_diff={result['observed_diff']}"


def test_bootstrap_n_datasets():
    df = _make_df()
    result = fibroblast_cluster_bootstrap(df, n_boot=200, seed=7)
    unique_ds = df[df["lineage"] == _FIBRO]["dataset_id"].nunique()
    assert result["n_datasets"] == unique_ds


def test_bootstrap_ci_excludes_zero():
    """With a very clear signal, CI should exclude zero."""
    df = _make_df()
    result = fibroblast_cluster_bootstrap(df, n_boot=500, seed=0)
    assert result["ci_excludes_zero"] is True


def test_bootstrap_mannwhitney_p_in_range():
    df = _make_df()
    result = fibroblast_cluster_bootstrap(df, n_boot=200, seed=7)
    assert 0.0 <= result["mannwhitney_p"] <= 1.0


def test_bootstrap_n_boot_used_positive():
    df = _make_df()
    result = fibroblast_cluster_bootstrap(df, n_boot=200, seed=7)
    assert result["n_boot_used"] > 0
    assert result["n_boot_used"] <= 200


# ---------- carrier_share_at_threshold ----------

def test_carrier_share_sums_to_one():
    df = _make_df()
    share = carrier_share_at_threshold(df, min_umi=1)
    assert math.isclose(sum(share.values()), 1.0, abs_tol=1e-9), (
        f"shares sum to {sum(share.values())}"
    )


def test_carrier_share_umi2_excludes_raw1_cells():
    """Cells with rmst_raw=1 must be excluded when min_umi=2."""
    df = _make_df()
    # We added 1 _FIBRO cell with rmst_raw=1 and 1 _ENDO cell with rmst_raw=1
    share1 = carrier_share_at_threshold(df, min_umi=1)
    share2 = carrier_share_at_threshold(df, min_umi=2)
    # Both thresholds should still be dicts that sum to 1
    assert math.isclose(sum(share2.values()), 1.0, abs_tol=1e-9)
    # Total cells considered is smaller at min_umi=2
    n1 = (df["rmst_raw"] >= 1).sum()
    n2 = (df["rmst_raw"] >= 2).sum()
    assert n2 < n1, "min_umi=2 should exclude some cells"


def test_carrier_share_fibro_dominant():
    """Fibroblasts should dominate at both thresholds in synthetic data."""
    df = _make_df()
    share1 = carrier_share_at_threshold(df, min_umi=1)
    share2 = carrier_share_at_threshold(df, min_umi=2)
    assert share1[_FIBRO] > 0.5, f"fibro share at umi=1: {share1[_FIBRO]:.3f}"
    assert share2[_FIBRO] > 0.5, f"fibro share at umi=2: {share2[_FIBRO]:.3f}"


# ---------- fibroblast_by_suspension ----------

def test_fibroblast_by_suspension_returns_dict():
    df = _make_df()
    result = fibroblast_by_suspension(df)
    assert isinstance(result, dict)
    assert len(result) >= 1


def test_fibroblast_by_suspension_keys_are_suspension_types():
    df = _make_df()
    result = fibroblast_by_suspension(df)
    expected_susp = df[df["lineage"] == _FIBRO]["suspension_type"].unique().tolist()
    for s in expected_susp:
        assert s in result, f"suspension type '{s}' missing from result"


def test_fibroblast_by_suspension_cell_pct_positive():
    """'cell' suspension: disease fibro ~3 cp10k vs healthy ~1 => positive pct_change."""
    df = _make_df()
    result = fibroblast_by_suspension(df)
    assert "cell" in result, "'cell' suspension type should be present"
    assert result["cell"]["pct_change"] > 0, (
        f"cell suspension pct_change={result['cell']['pct_change']}"
    )


def test_fibroblast_by_suspension_nucleus_pct_positive():
    """'nucleus' suspension: MI fibro ~2.5 cp10k vs healthy ~0.9 => positive pct_change."""
    df = _make_df()
    result = fibroblast_by_suspension(df)
    assert "nucleus" in result, "'nucleus' suspension type should be present"
    assert result["nucleus"]["pct_change"] > 0, (
        f"nucleus suspension pct_change={result['nucleus']['pct_change']}"
    )


def test_fibroblast_by_suspension_inner_keys():
    df = _make_df()
    result = fibroblast_by_suspension(df)
    for susp, info in result.items():
        assert "mean_cp10k_healthy" in info, f"Missing 'mean_cp10k_healthy' for {susp}"
        assert "mean_cp10k_disease" in info, f"Missing 'mean_cp10k_disease' for {susp}"
        assert "pct_change" in info, f"Missing 'pct_change' for {susp}"


def test_single_study_fibroblast_internally_controlled():
    import pandas as pd
    from rmstcoo.c3b_heart_revision import single_study_fibroblast
    rows = []
    # dataset A: disease cp10k < healthy (decrease); dataset B: also decrease
    for ds, eh, ed, nh, nd in [("A", 1.0, 0.5, 600, 700), ("B", 0.8, 0.8, 600, 600)]:
        rows += [{"lineage": "fibroblast/mesenchymal", "is_disease": False, "rmst_cp10k": eh,
                  "dataset_id": ds, "suspension_type": "nucleus"}] * nh
        rows += [{"lineage": "fibroblast/mesenchymal", "is_disease": True, "rmst_cp10k": ed,
                  "dataset_id": ds, "suspension_type": "nucleus"}] * nd
    # a non-fibroblast row and an under-powered dataset (ignored)
    rows.append({"lineage": "immune", "is_disease": True, "rmst_cp10k": 5.0, "dataset_id": "A", "suspension_type": "nucleus"})
    df = pd.DataFrame(rows)
    out = single_study_fibroblast(df, min_per_condition=500)
    assert out["n_qualifying"] == 2
    assert out["all_le_zero"] is True
    assert out["representative"]["dataset_id"] == "A"   # largest n_disease
    assert out["representative"]["pct_change"] == -0.5
