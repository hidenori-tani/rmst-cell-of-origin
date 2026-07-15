"""Offline tests for the mouse cross-species control aggregation logic.

The Census-querying functions (store_mouse_brain/store_mouse_liver) are not
unit-tested here because they hit the network; we test the pure aggregation
helper that turns a per-cell_type probe table into per-lineage positives.
"""
import pandas as pd

from rmstcoo.build_mouse_controls import _lineage_detection


def _probe_table(rows):
    """rows: list of (cell_type, n_pos, n_total) -> probe-style DataFrame."""
    df = pd.DataFrame(
        [{"n_pos": p, "n_total": t, "det_rate": p / t, "mean_count": 0.0} for _, p, t in rows],
        index=[ct for ct, _, _ in rows],
    )
    df.index.name = "cell_type"
    return df


def test_lineage_detection_sums_within_lineage():
    det = _probe_table([
        ("dopaminergic neuron", 70, 100),
        ("astrocyte of the cerebral cortex", 30, 100),  # also neural
        ("endothelial cell", 1, 50),
    ])
    by_lin = _lineage_detection(det)
    assert by_lin["neural"]["n_pos"] == 100
    assert by_lin["neural"]["n_total"] == 200
    assert by_lin["endothelial"]["n_pos"] == 1
    assert by_lin["endothelial"]["n_total"] == 50


def test_lineage_detection_handles_zero_positive_lineages():
    det = _probe_table([
        ("hepatocyte", 0, 1000),
        ("endothelial cell", 0, 200),
    ])
    by_lin = _lineage_detection(det)
    assert by_lin["hepatocyte"]["n_pos"] == 0
    assert by_lin["endothelial"]["n_pos"] == 0
    assert by_lin["hepatocyte"]["n_total"] == 1000
