"""TDD tests for c5_kcnq_control.expression_breadth.

Uses small synthetic DataFrames only – no CSV or Census dependency.
"""

import pandas as pd
import pytest

from rmstcoo.c5_kcnq_control import expression_breadth


# ---------------------------------------------------------------------------
# Synthetic data helpers
# ---------------------------------------------------------------------------
# "Broad" gene: positives spread across 3 distinct lineages in tissue "alpha"
#   - fibroblast: n_pos=60 / n_total=100   => lineage fibroblast/mesenchymal
#   - cardiac muscle cell: n_pos=50 / n_total=100  => lineage epithelial/parenchymal
#   - macrophage: n_pos=40 / n_total=100  => lineage immune
#   overall det = (60+50+40) / (100+100+100) = 150/300 = 0.5
#   top_lineage_share = max(60,50,40)/150 = 60/150 = 0.4
#   n_lineages_detected (threshold 0.05): all 3 have lineage det >= 0.05
#
# "Restricted" gene: positives concentrated in one lineage in tissue "alpha"
#   - fibroblast: n_pos=90 / n_total=100   => lineage fibroblast/mesenchymal
#   - cardiac muscle cell: n_pos=1 / n_total=100   => lineage epithelial/parenchymal (below 0.05)
#   - macrophage: n_pos=1 / n_total=100  => lineage immune (below 0.05)
#   overall det = 92/300 ~ 0.3067
#   top_lineage_share = 90/92 ~ 0.978
#   n_lineages_detected: only fibroblast/mesenchymal (0.9) >= 0.05 -> 1

def _broad_df():
    return pd.DataFrame({
        "tissue":    ["alpha", "alpha", "alpha"],
        "cell_type": ["fibroblast", "cardiac muscle cell", "macrophage"],
        "det_rate":  [0.60, 0.50, 0.40],
        "n_pos":     [60,   50,   40],
        "n_total":   [100,  100,  100],
        "mean_count":[1.0,  0.9,  0.8],
    })


def _restricted_df():
    return pd.DataFrame({
        "tissue":    ["alpha", "alpha", "alpha"],
        "cell_type": ["fibroblast", "cardiac muscle cell", "macrophage"],
        "det_rate":  [0.90, 0.01, 0.01],
        "n_pos":     [90,   1,    1],
        "n_total":   [100,  100,  100],
        "mean_count":[2.0,  0.01, 0.01],
    })


def _two_tissue_df():
    """Two tissues; each has its own lineage composition."""
    return pd.DataFrame({
        "tissue":    ["alpha", "alpha", "beta", "beta"],
        "cell_type": ["fibroblast", "macrophage", "fibroblast", "macrophage"],
        "det_rate":  [0.50, 0.40, 0.30, 0.20],
        "n_pos":     [50,   40,   30,   20],
        "n_total":   [100,  100,  100,  100],
        "mean_count":[1.0,  0.8,  0.5,  0.4],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_broad_has_more_lineages_than_restricted():
    """Broad gene must show more detected lineages per tissue than restricted gene."""
    broad = expression_breadth(_broad_df())
    restricted = expression_breadth(_restricted_df())
    assert broad["per_tissue_n_lineages_detected"]["alpha"] > \
           restricted["per_tissue_n_lineages_detected"]["alpha"]


def test_broad_lower_top_lineage_share():
    """Broad gene must have lower top_lineage_share (more spread) than restricted."""
    broad = expression_breadth(_broad_df())
    restricted = expression_breadth(_restricted_df())
    assert broad["per_tissue_top_lineage_share"]["alpha"] < \
           restricted["per_tissue_top_lineage_share"]["alpha"]


def test_overall_det_broad():
    """Broad gene overall detection in tissue 'alpha' = 150/300 = 0.5."""
    result = expression_breadth(_broad_df())
    assert abs(result["per_tissue_overall_det"]["alpha"] - 0.5) < 1e-4


def test_overall_det_restricted():
    """Restricted gene overall detection in tissue 'alpha' = 92/300."""
    result = expression_breadth(_restricted_df())
    expected = 92 / 300
    assert abs(result["per_tissue_overall_det"]["alpha"] - expected) < 1e-4


def test_top_lineage_share_broad():
    """Broad gene top_lineage_share = 60/150 = 0.4."""
    result = expression_breadth(_broad_df())
    expected = round(60 / 150, 4)
    assert abs(result["per_tissue_top_lineage_share"]["alpha"] - expected) < 1e-4


def test_n_lineages_broad_all_three():
    """Broad gene: all 3 lineages have det_rate >= 0.05, so n_lineages_detected=3."""
    result = expression_breadth(_broad_df())
    assert result["per_tissue_n_lineages_detected"]["alpha"] == 3


def test_n_lineages_restricted_one():
    """Restricted gene: only fibroblast/mesenchymal lineage is above threshold; n=1."""
    result = expression_breadth(_restricted_df())
    assert result["per_tissue_n_lineages_detected"]["alpha"] == 1


def test_threshold_parameter_respected():
    """With a high threshold (0.95) only the dominant fibroblast lineage qualifies in restricted."""
    result = expression_breadth(_restricted_df(), det_threshold=0.95)
    # fibroblast/mesenchymal lineage det = 90/100 = 0.9 < 0.95 -> 0 lineages
    assert result["per_tissue_n_lineages_detected"]["alpha"] == 0


def test_threshold_zero_counts_all():
    """With threshold=0, every lineage with at least 1 positive is counted."""
    result = expression_breadth(_restricted_df(), det_threshold=0.0)
    # all 3 cell types have n_pos >= 1
    assert result["per_tissue_n_lineages_detected"]["alpha"] == 3


def test_mean_overall_det_two_tissues():
    """mean_overall_det = mean of per-tissue overall dets."""
    result = expression_breadth(_two_tissue_df())
    alpha_det = (50 + 40) / (100 + 100)  # = 0.45
    beta_det  = (30 + 20) / (100 + 100)  # = 0.25
    expected_mean = (alpha_det + beta_det) / 2  # = 0.35
    assert abs(result["mean_overall_det"] - expected_mean) < 1e-4


def test_mean_n_lineages_two_tissues():
    """mean_n_lineages_detected = mean of per-tissue lineage counts (threshold=0.05)."""
    # alpha: fibroblast/mes det=50/100=0.5, immune det=40/100=0.4 -> 2 lineages
    # beta:  fibroblast/mes det=30/100=0.3, immune det=20/100=0.2 -> 2 lineages
    result = expression_breadth(_two_tissue_df())
    assert abs(result["mean_n_lineages_detected"] - 2.0) < 1e-4


def test_input_not_mutated():
    """expression_breadth must not add columns to the caller's DataFrame."""
    df = _broad_df()
    cols_before = list(df.columns)
    _ = expression_breadth(df)
    assert list(df.columns) == cols_before


def test_4dp_rounding():
    """per_tissue_overall_det values are rounded to 4 decimal places."""
    result = expression_breadth(_broad_df())
    val = result["per_tissue_overall_det"]["alpha"]
    assert val == round(val, 4)
