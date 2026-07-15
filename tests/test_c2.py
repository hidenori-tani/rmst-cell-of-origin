# tests/test_c2.py
"""
TDD tests for rmstcoo.c2_carrier_map.aggregate_carrier_map.

Uses a SMALL synthetic DataFrame — no CSV, no Census.

Synthetic data:
  heart / fibroblast                       n_pos=80,  n_total=400  -> fibroblast/mesenchymal
  heart / cardiac muscle cell              n_pos=20,  n_total=100  -> epithelial/parenchymal
  liver / hepatocyte                       n_pos=30,  n_total=150  -> hepatocyte
  lung  / pulmonary alveolar type 2 cell   n_pos=70,  n_total=200  -> epithelial/parenchymal

Total n_pos = 80+20+30+70 = 200

Lineage n_pos:
  fibroblast/mesenchymal   = 80
  epithelial/parenchymal   = 20+70 = 90
  hepatocyte               = 30
  (all others              = 0)

Shares (4 dp):
  fibroblast/mesenchymal   = 80/200  = 0.4000
  epithelial/parenchymal   = 90/200  = 0.4500
  hepatocyte               = 30/200  = 0.1500

fibro+epithelial share     = (80+90)/200 = 0.8500
hepatocyte_share_overall   = 30/200 = 0.1500
neural_share_overall       = 0/200  = 0.0000

Per-tissue dominant:
  heart: fibroblast/mesenchymal (n_pos=80 > 20)
  liver: hepatocyte (sole row)
  lung:  epithelial/parenchymal (sole row)
"""

import pandas as pd
import pytest
from rmstcoo.c2_carrier_map import aggregate_carrier_map


# ---------------------------------------------------------------------------
# Fixture
# ---------------------------------------------------------------------------

@pytest.fixture
def synthetic_df():
    return pd.DataFrame({
        "tissue":     ["heart",          "heart",              "liver",      "lung"],
        "cell_type":  ["fibroblast",     "cardiac muscle cell","hepatocyte", "pulmonary alveolar type 2 cell"],
        "det_rate":   [0.2,              0.2,                  0.2,          0.35],
        "n_pos":      [80,               20,                   30,           70],
        "n_total":    [400,              100,                  150,          200],
        "mean_count": [1.0,              0.5,                  0.8,          1.2],
    })


# ---------------------------------------------------------------------------
# Tests
# ---------------------------------------------------------------------------

def test_tissue_panel(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    assert result["tissue_panel"] == ["heart", "liver", "lung"]


def test_lineage_share_sums_to_one(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    total = sum(result["lineage_share_overall"].values())
    assert abs(total - 1.0) < 1e-6, f"Shares sum to {total}, expected ~1.0"


def test_lineage_npos_overall(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    npos = result["lineage_npos_overall"]
    assert npos["fibroblast/mesenchymal"] == 80
    assert npos["epithelial/parenchymal"] == 90
    assert npos["hepatocyte"] == 30


def test_lineage_share_values(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    share = result["lineage_share_overall"]
    assert share["fibroblast/mesenchymal"] == round(80 / 200, 4)
    assert share["epithelial/parenchymal"] == round(90 / 200, 4)
    assert share["hepatocyte"] == round(30 / 200, 4)


def test_per_tissue_dominant_lineage(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    dom = result["per_tissue_dominant_lineage"]
    assert dom["heart"] == "fibroblast/mesenchymal"
    assert dom["liver"] == "hepatocyte"
    assert dom["lung"] == "epithelial/parenchymal"


def test_per_tissue_lineage_share_sums_to_one(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    for tissue, shares in result["per_tissue_lineage_share"].items():
        total = sum(shares.values())
        assert abs(total - 1.0) < 1e-6, f"{tissue} shares sum to {total}"


def test_fibro_epithelial_share(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    expected = round((80 + 90) / 200, 4)
    assert abs(result["fibro_mesench_plus_epithelial_share_overall"] - expected) < 1e-6


def test_hepatocyte_share(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    expected = round(30 / 200, 4)
    assert abs(result["hepatocyte_share_overall"] - expected) < 1e-6


def test_neural_share_zero(synthetic_df):
    result = aggregate_carrier_map(synthetic_df)
    assert result["neural_share_overall"] == 0.0


def test_input_df_not_mutated(synthetic_df):
    """aggregate_carrier_map must not add columns to the caller's DataFrame."""
    cols_before = list(synthetic_df.columns)
    aggregate_carrier_map(synthetic_df)
    assert list(synthetic_df.columns) == cols_before
