"""TDD tests for c4_tissue_dependence.tissue_dependence.

Uses a small synthetic DataFrame with hand-computable expectations.
No CSV or Census dependency.
"""

import pandas as pd
import pytest

from rmstcoo.c4_tissue_dependence import tissue_dependence


# ---------------------------------------------------------------------------
# Synthetic data
# ---------------------------------------------------------------------------
# Two tissues with clearly distinct top lineages:
#   heart  -> fibroblast (n_pos=100) beats cardiomyocyte (n_pos=10)
#             => lineage "fibroblast/mesenchymal"
#   lung   -> "pulmonary alveolar type 2 cell" (n_pos=80) beats fibroblast (n_pos=5)
#             => lineage "epithelial/parenchymal"
# One tissue where ALL cell types are below min_pos (default 20):
#   tiny_tissue -> only cell with n_pos=5  => low_confidence: True
# (All det_rate / mean_count values are placeholders; logic only uses n_pos.)

def _synthetic_df():
    return pd.DataFrame(
        {
            "tissue": [
                "heart", "heart",
                "lung", "lung",
                "tiny_tissue",
            ],
            "cell_type": [
                "fibroblast", "cardiac muscle cell",
                "pulmonary alveolar type 2 cell", "fibroblast",
                "some rare cell",
            ],
            "det_rate": [0.10, 0.01, 0.08, 0.005, 0.001],
            "n_pos":    [100,  10,   80,   5,      5],
            "n_total":  [1000, 1000, 1000, 1000,   1000],
            "mean_count": [0.2, 0.02, 0.15, 0.01, 0.005],
        }
    )


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_heart_top_celltype():
    """Heart's dominant cell type by n_pos is 'fibroblast' (n_pos=100 > 10)."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    top = result["per_tissue_top_celltype"]
    assert top["heart"]["cell_type"] == "fibroblast"
    assert top["heart"]["n_pos"] == 100


def test_lung_top_celltype():
    """Lung's dominant cell type is 'pulmonary alveolar type 2 cell' (n_pos=80)."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    top = result["per_tissue_top_celltype"]
    assert top["lung"]["cell_type"] == "pulmonary alveolar type 2 cell"
    assert top["lung"]["n_pos"] == 80


def test_heart_lineage():
    """Heart's top cell type (fibroblast) maps to 'fibroblast/mesenchymal'."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    assert result["per_tissue_top_celltype"]["heart"]["lineage"] == "fibroblast/mesenchymal"
    assert result["per_tissue_top_lineage"]["heart"] == "fibroblast/mesenchymal"


def test_lung_lineage():
    """Lung's top cell type (AT2) maps to 'epithelial/parenchymal'."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    assert result["per_tissue_top_celltype"]["lung"]["lineage"] == "epithelial/parenchymal"
    assert result["per_tissue_top_lineage"]["lung"] == "epithelial/parenchymal"


def test_is_tissue_dependent_true():
    """is_tissue_dependent must be True when top lineages differ across tissues."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    assert result["is_tissue_dependent"] is True


def test_distinct_top_lineages_contains_expected():
    """distinct_top_lineages includes both fibroblast/mesenchymal and epithelial/parenchymal."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    lineages = result["distinct_top_lineages"]
    assert "fibroblast/mesenchymal" in lineages
    assert "epithelial/parenchymal" in lineages


def test_distinct_top_lineages_is_sorted():
    """distinct_top_lineages is a sorted list."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    lineages = result["distinct_top_lineages"]
    assert lineages == sorted(lineages)


def test_low_confidence_tissue():
    """A tissue where all cell types are below min_pos must have low_confidence=True."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    tiny = result["per_tissue_top_celltype"]["tiny_tissue"]
    assert tiny.get("low_confidence") is True


def test_normal_tissues_no_low_confidence():
    """Heart and lung (which have cells above min_pos) must NOT have low_confidence."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    top = result["per_tissue_top_celltype"]
    assert not top["heart"].get("low_confidence", False)
    assert not top["lung"].get("low_confidence", False)


def test_det_rate_preserved_in_top():
    """The top entry preserves the correct det_rate from the source row."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    # heart fibroblast has det_rate=0.10
    assert abs(result["per_tissue_top_celltype"]["heart"]["det_rate"] - 0.10) < 1e-9


def test_input_not_mutated():
    """tissue_dependence must not mutate the caller's DataFrame."""
    df = _synthetic_df()
    cols_before = list(df.columns)
    shape_before = df.shape
    _ = tissue_dependence(df)
    assert list(df.columns) == cols_before
    assert df.shape == shape_before


def test_min_pos_respected_for_normal_tissue():
    """With min_pos=50, fibroblast lung (n_pos=5) is excluded;
    heart fibroblast (100) still wins but lung top must be AT2 (80 >= 50)."""
    df = _synthetic_df()
    result = tissue_dependence(df, min_pos=50)
    # heart: fibroblast 100 >= 50 -> fibroblast wins
    assert result["per_tissue_top_celltype"]["heart"]["cell_type"] == "fibroblast"
    # lung: AT2 80 >= 50 -> AT2 wins (fibroblast 5 < 50, excluded from candidates)
    assert result["per_tissue_top_celltype"]["lung"]["cell_type"] == "pulmonary alveolar type 2 cell"


def test_all_below_min_pos_gives_overall_max():
    """When all cells in a tissue are below min_pos, the overall n_pos max is returned."""
    df = _synthetic_df()
    result = tissue_dependence(df)
    tiny = result["per_tissue_top_celltype"]["tiny_tissue"]
    # Only one cell: 'some rare cell' n_pos=5
    assert tiny["cell_type"] == "some rare cell"
    assert tiny["n_pos"] == 5
