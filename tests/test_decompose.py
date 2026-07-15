import numpy as np
import pandas as pd
from rmstcoo.decompose import source_decomposition


def _frames():
    frac_a = pd.Series({"hep": 0.80, "endo": 0.05, "mesen": 0.05, "immune": 0.10})
    frac_b = pd.Series({"hep": 0.60, "endo": 0.20, "mesen": 0.15, "immune": 0.05})
    expr_a = pd.Series({"hep": 0.0, "endo": 5.0, "mesen": 1.0, "immune": 0.0})
    expr_b = pd.Series({"hep": 0.0, "endo": 6.0, "mesen": 2.0, "immune": 0.0})
    return frac_a, frac_b, expr_a, expr_b


def test_decomposition_is_exact():
    frac_a, frac_b, expr_a, expr_b = _frames()
    out = source_decomposition(frac_a, frac_b, expr_a, expr_b)
    recon = out["comp_term"] + out["intr_term"]
    np.testing.assert_allclose(recon.values, out["delta_bulk"].values, atol=1e-12)
    bulk_a = (frac_a * expr_a).sum()
    bulk_b = (frac_b * expr_b).sum()
    assert abs(out["delta_bulk"].sum() - (bulk_b - bulk_a)) < 1e-12


def test_hepatocyte_contributes_zero():
    frac_a, frac_b, expr_a, expr_b = _frames()
    out = source_decomposition(frac_a, frac_b, expr_a, expr_b)
    assert abs(out.loc["hep", "comp_term"]) < 1e-12
    assert abs(out.loc["hep", "intr_term"]) < 1e-12


def test_endothelial_dominates_signal():
    frac_a, frac_b, expr_a, expr_b = _frames()
    out = source_decomposition(frac_a, frac_b, expr_a, expr_b)
    contrib = (out["comp_term"] + out["intr_term"]).abs()
    assert contrib.idxmax() == "endo"
