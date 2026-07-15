# code/decompose.py
import pandas as pd


def source_decomposition(frac_a, frac_b, expr_a, expr_b):
    """Exact symmetric (midpoint) decomposition of the change in pseudobulk
    expression between condition A and B, per cell type.

    Bulk = sum_c frac_c * expr_c.  For each cell type c:
        delta_bulk_c = frac_b*expr_b - frac_a*expr_a
                     = dfrac * mean_expr  +  mean_frac * dexpr        (exact)
    where mean_expr = (expr_a+expr_b)/2, mean_frac = (frac_a+frac_b)/2.

    All inputs are pd.Series indexed by cell type (same or unioned index).
    Fractions need not be renormalised here; caller ensures they sum to ~1
    per condition.
    """
    idx = frac_a.index.union(frac_b.index)
    fa = frac_a.reindex(idx).fillna(0.0)
    fb = frac_b.reindex(idx).fillna(0.0)
    ea = expr_a.reindex(idx).fillna(0.0)
    eb = expr_b.reindex(idx).fillna(0.0)

    dfrac = fb - fa
    dexpr = eb - ea
    mean_expr = (ea + eb) / 2.0
    mean_frac = (fa + fb) / 2.0

    comp = dfrac * mean_expr      # compositional term
    intr = mean_frac * dexpr      # cell-intrinsic term
    delta_bulk = fb * eb - fa * ea

    out = pd.DataFrame({
        "bulk_a": fa * ea,
        "bulk_b": fb * eb,
        "delta_bulk": delta_bulk,
        "comp_term": comp,
        "intr_term": intr,
    })
    total_abs = out["delta_bulk"].abs().sum()
    out["frac_share"] = out["delta_bulk"].abs() / total_abs if total_abs > 0 else 0.0
    return out
