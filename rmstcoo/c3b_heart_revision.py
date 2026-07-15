"""C3b: Heart revision analyses for peer-review responses.

Addresses statistical rigor (cluster-bootstrap CI), disease-subtype
stratification (DCM vs MI), detection-threshold robustness (UMI filters),
and suspension-type controls.

All pure functions operate on the per-cell parquet cached at:
    data/raw/heart_percell.parquet

No Census queries are made here.
"""
from __future__ import annotations

import os
from typing import Dict, Tuple

import numpy as np
import pandas as pd
from scipy import stats

from rmstcoo.decompose import source_decomposition
from rmstcoo.resultstore import put

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
_PARQUET = os.path.join(
    os.path.dirname(__file__), "..", "data", "raw", "heart_percell.parquet"
)
_FIBRO = "fibroblast/mesenchymal"
_NORMAL = "normal"


# ---------------------------------------------------------------------------
# (A) Helper: lineage fraction + mean expression over a cell subset
# ---------------------------------------------------------------------------

def lineage_frac_expr(df: pd.DataFrame) -> Tuple[pd.Series, pd.Series]:
    """Compute lineage composition fraction and mean RMST CP10K for a cell subset.

    Parameters
    ----------
    df : per-cell DataFrame (sub-setted by caller)

    Returns
    -------
    frac : pd.Series indexed by lineage — fraction of cells in each lineage
    expr : pd.Series indexed by lineage — mean rmst_cp10k per lineage
    """
    frac = df["lineage"].value_counts(normalize=True)
    expr = df.groupby("lineage")["rmst_cp10k"].mean()
    # Align to same index order
    frac = frac.sort_index()
    expr = expr.sort_index()
    return frac, expr


# ---------------------------------------------------------------------------
# (B) Disease-subtype decomposition
# ---------------------------------------------------------------------------

def subtype_decomposition(df: pd.DataFrame, subtype: str) -> dict:
    """Source decomposition for a specific disease subtype vs normal.

    Parameters
    ----------
    df      : full per-cell parquet DataFrame
    subtype : value of the ``disease`` column to use as the disease condition
              (e.g. 'dilated cardiomyopathy', 'myocardial infarction')

    Returns
    -------
    dict with keys:
        n_disease, n_healthy,
        fibroblast_expr_healthy, fibroblast_expr_disease,
        fibroblast_pct_change, fibroblast_comp, fibroblast_intr,
        leading_lineage_abs
    """
    disease_df = df[df["disease"] == subtype]
    healthy_df = df[df["disease"] == _NORMAL]

    frac_h, expr_h = lineage_frac_expr(healthy_df)
    frac_d, expr_d = lineage_frac_expr(disease_df)

    dec = source_decomposition(frac_h, frac_d, expr_h, expr_d)

    leading = dec["delta_bulk"].abs().idxmax()

    fibro_expr_h = float(expr_h.get(_FIBRO, 0.0))
    fibro_expr_d = float(expr_d.get(_FIBRO, 0.0))
    fibro_pct = float(fibro_expr_d / fibro_expr_h - 1) if fibro_expr_h > 0 else float("nan")

    fibro_row = dec.loc[_FIBRO] if _FIBRO in dec.index else pd.Series({"comp_term": 0.0, "intr_term": 0.0})

    disease_fibro = disease_df[disease_df["lineage"] == _FIBRO]

    return {
        "n_disease": int(len(disease_df)),
        "n_healthy": int(len(healthy_df)),
        "fibroblast_n_disease": int(len(disease_fibro)),
        "fibroblast_npos_disease": int((disease_fibro["rmst_raw"] > 0).sum()),
        "fibroblast_expr_healthy": fibro_expr_h,
        "fibroblast_expr_disease": fibro_expr_d,
        "fibroblast_pct_change": fibro_pct,
        "fibroblast_comp": float(fibro_row["comp_term"]),
        "fibroblast_intr": float(fibro_row["intr_term"]),
        "leading_lineage_abs": str(leading),
    }


# ---------------------------------------------------------------------------
# (C) Fibroblast cluster bootstrap CI
# ---------------------------------------------------------------------------

def fibroblast_cluster_bootstrap(
    df: pd.DataFrame,
    n_boot: int = 1000,
    seed: int = 0,
) -> dict:
    """Cluster bootstrap CI for fibroblast per-cell RMST CP10K disease vs healthy difference.

    Resamples *datasets* (not individual cells) to avoid cell-count / donor
    weighting bias.  Each bootstrap iteration draws len(unique_datasets)
    datasets with replacement, pools their fibroblast cells, and computes the
    mean CP10K difference (disease − healthy).

    Parameters
    ----------
    df     : full per-cell DataFrame
    n_boot : number of bootstrap iterations
    seed   : random seed for numpy default_rng

    Returns
    -------
    dict with keys:
        observed_diff    – full-data mean CP10K (disease − healthy) for fibroblasts
        ci_low           – 2.5th percentile of bootstrap distribution
        ci_high          – 97.5th percentile of bootstrap distribution
        n_datasets       – number of unique datasets in the fibroblast subset
        n_boot_used      – iterations that had both conditions present
        ci_excludes_zero – bool: ci_low > 0 or ci_high < 0
        mannwhitney_p    – Mann-Whitney U p-value on per-cell CP10K healthy vs disease
                           (NOTE: with ~1e6 cells this p approaches machine-epsilon;
                            CI width and observed_diff are the scientifically
                            meaningful quantities)
    """
    rng = np.random.default_rng(seed)

    fibro = df[df["lineage"] == _FIBRO].copy()

    # Observed full-data difference
    healthy_cp10k = fibro.loc[~fibro["is_disease"], "rmst_cp10k"].values
    disease_cp10k = fibro.loc[fibro["is_disease"], "rmst_cp10k"].values
    observed_diff = float(np.mean(disease_cp10k) - np.mean(healthy_cp10k))

    # Mann-Whitney U (two-sided)
    # NOTE: with ~1e6 cells p is near machine-epsilon; CI/effect size is meaningful
    mw_stat, mw_p = stats.mannwhitneyu(
        healthy_cp10k, disease_cp10k, alternative="two-sided"
    )

    # Cluster bootstrap
    datasets = fibro["dataset_id"].unique()
    n_datasets = int(len(datasets))
    boot_diffs = []

    for _ in range(n_boot):
        sampled_ds = rng.choice(datasets, size=n_datasets, replace=True)
        pool = pd.concat(
            [fibro[fibro["dataset_id"] == ds] for ds in sampled_ds],
            ignore_index=True,
        )
        h = pool.loc[~pool["is_disease"], "rmst_cp10k"].values
        d = pool.loc[pool["is_disease"], "rmst_cp10k"].values
        if len(h) == 0 or len(d) == 0:
            continue  # skip iterations lacking either condition
        boot_diffs.append(float(np.mean(d) - np.mean(h)))

    boot_arr = np.array(boot_diffs)
    ci_low = float(np.percentile(boot_arr, 2.5))
    ci_high = float(np.percentile(boot_arr, 97.5))

    return {
        "observed_diff": observed_diff,
        "ci_low": ci_low,
        "ci_high": ci_high,
        "n_datasets": n_datasets,
        "n_boot_used": int(len(boot_diffs)),
        "ci_excludes_zero": bool(ci_low > 0 or ci_high < 0),
        "mannwhitney_p": float(mw_p),
    }


# ---------------------------------------------------------------------------
# (D) Carrier share at UMI threshold
# ---------------------------------------------------------------------------

def carrier_share_at_threshold(df: pd.DataFrame, min_umi: int) -> Dict[str, float]:
    """Fraction of RMST-positive cells (rmst_raw >= min_umi) per lineage.

    Parameters
    ----------
    df      : full per-cell DataFrame
    min_umi : minimum UMI count to count as a positive carrier

    Returns
    -------
    dict {lineage: share} — values sum to 1.0
    """
    positive = df[df["rmst_raw"] >= min_umi]
    counts = positive["lineage"].value_counts(normalize=True)
    return counts.to_dict()


# ---------------------------------------------------------------------------
# (E) Fibroblast CP10K by suspension type
# ---------------------------------------------------------------------------

def fibroblast_by_suspension(df: pd.DataFrame) -> Dict[str, dict]:
    """Per-suspension-type fibroblast mean CP10K for healthy vs disease.

    Shows that the per-cell RMST increase is not a cell-vs-nucleus artefact.

    Returns
    -------
    dict { suspension_type: {mean_cp10k_healthy, mean_cp10k_disease, pct_change} }
    """
    fibro = df[df["lineage"] == _FIBRO]
    result: Dict[str, dict] = {}
    for susp in fibro["suspension_type"].unique():
        sub = fibro[fibro["suspension_type"] == susp]
        h = sub.loc[~sub["is_disease"], "rmst_cp10k"].mean()
        d = sub.loc[sub["is_disease"], "rmst_cp10k"].mean()
        pct = float(d / h - 1) if (not np.isnan(h) and h > 0) else float("nan")
        result[susp] = {
            "mean_cp10k_healthy": float(h) if not np.isnan(h) else None,
            "mean_cp10k_disease": float(d) if not np.isnan(d) else None,
            "pct_change": pct,
        }
    return result


# ---------------------------------------------------------------------------
# (G) single-study (internally controlled) fibroblast per-cell change
# ---------------------------------------------------------------------------

def single_study_fibroblast(df, min_per_condition: int = 500) -> dict:
    """Within-dataset fibroblast per-cell RMST change, controlling for batch/protocol.

    For each dataset with >= min_per_condition fibroblast cells in BOTH the healthy
    and disease conditions, compute mean CP10K in each and the percent change. This
    removes the cross-study and suspension-protocol confounding that inflates the
    naive pooled estimate.
    """
    fibro = df[df["lineage"] == _FIBRO]
    rows = []
    for ds, g in fibro.groupby("dataset_id"):
        h = g[~g["is_disease"]]
        d = g[g["is_disease"]]
        if len(h) >= min_per_condition and len(d) >= min_per_condition:
            eh = float(h["rmst_cp10k"].mean())
            ed = float(d["rmst_cp10k"].mean())
            pct = float(ed / eh - 1) if eh > 0 else None
            rows.append({
                "dataset_id": str(ds), "n_healthy": int(len(h)), "n_disease": int(len(d)),
                "expr_healthy": round(eh, 4), "expr_disease": round(ed, 4),
                "pct_change": round(pct, 4) if pct is not None else None,
                "suspension": ",".join(sorted(g["suspension_type"].unique())),
            })
    rows.sort(key=lambda r: -r["n_disease"])
    pcts = [r["pct_change"] for r in rows if r["pct_change"] is not None]
    rep = next((r for r in rows if r["pct_change"] is not None), None)
    return {
        "datasets": rows, "n_qualifying": len(rows),
        "pct_change_min": min(pcts) if pcts else None,
        "pct_change_max": max(pcts) if pcts else None,
        "all_le_zero": (all(p <= 0 for p in pcts) if pcts else None),
        "representative": rep,
    }


# ---------------------------------------------------------------------------
# (F) run(): orchestrate, store, print summary
# ---------------------------------------------------------------------------

def run() -> dict:
    """Load per-cell parquet, run all C3b analyses, store to results/values.json."""
    df = pd.read_parquet(_PARQUET)

    # (B) disease-subtype decompositions
    dcm = subtype_decomposition(df, "dilated cardiomyopathy")
    mi = subtype_decomposition(df, "myocardial infarction")

    # (C) cluster bootstrap CI
    bootstrap = fibroblast_cluster_bootstrap(df, n_boot=1000, seed=0)

    # (D) carrier share at UMI thresholds 1 and 2
    carrier_umi1 = carrier_share_at_threshold(df, min_umi=1)
    carrier_umi2 = carrier_share_at_threshold(df, min_umi=2)

    # (E) fibroblast by suspension
    by_suspension = fibroblast_by_suspension(df)

    # (G) single-study internally-controlled fibroblast per-cell change
    single_study = single_study_fibroblast(df, min_per_condition=500)

    # Store results
    put("c3b.subtype_dcm", dcm)
    put("c3b.subtype_mi", mi)
    put("c3b.fibroblast_bootstrap", bootstrap)
    put("c3b.carrier_share_umi1", carrier_umi1)
    put("c3b.carrier_share_umi2", carrier_umi2)
    put("c3b.fibroblast_by_suspension", by_suspension)
    put("c3b.single_study", single_study)
    print("\n-- Single-study (internally controlled) fibroblast per-cell change --")
    print(f"  qualifying datasets={single_study['n_qualifying']}  "
          f"pct_change range=[{single_study['pct_change_min']}, {single_study['pct_change_max']}]  "
          f"all<=0: {single_study['all_le_zero']}")
    for r in single_study["datasets"]:
        print(f"    {r['dataset_id'][:18]} n_h={r['n_healthy']:>6} n_d={r['n_disease']:>6} "
              f"expr {r['expr_healthy']}->{r['expr_disease']} pct={r['pct_change']} [{r['suspension']}]")

    # Readable summary
    print("\n=== C3b Heart Revision Analyses ===\n")

    print("-- Disease Subtype: Dilated Cardiomyopathy (DCM) --")
    print(f"  n_healthy={dcm['n_healthy']:,}  n_disease={dcm['n_disease']:,}")
    print(f"  Fibroblast expr  healthy={dcm['fibroblast_expr_healthy']:.4f}  "
          f"disease={dcm['fibroblast_expr_disease']:.4f}  "
          f"pct_change={dcm['fibroblast_pct_change']:+.4f}")
    print(f"  comp={dcm['fibroblast_comp']:.5f}  intr={dcm['fibroblast_intr']:.5f}  "
          f"leading={dcm['leading_lineage_abs']}")

    print("\n-- Disease Subtype: Myocardial Infarction (MI) --")
    print(f"  n_healthy={mi['n_healthy']:,}  n_disease={mi['n_disease']:,}")
    print(f"  Fibroblast expr  healthy={mi['fibroblast_expr_healthy']:.4f}  "
          f"disease={mi['fibroblast_expr_disease']:.4f}  "
          f"pct_change={mi['fibroblast_pct_change']:+.4f}")
    print(f"  comp={mi['fibroblast_comp']:.5f}  intr={mi['fibroblast_intr']:.5f}  "
          f"leading={mi['leading_lineage_abs']}")

    print("\n-- Fibroblast Cluster Bootstrap CI (n_boot=1000) --")
    print(f"  observed_diff={bootstrap['observed_diff']:+.5f}  "
          f"CI=[{bootstrap['ci_low']:+.5f}, {bootstrap['ci_high']:+.5f}]")
    print(f"  ci_excludes_zero={bootstrap['ci_excludes_zero']}  "
          f"n_datasets={bootstrap['n_datasets']}  "
          f"n_boot_used={bootstrap['n_boot_used']}")
    print(f"  Mann-Whitney p={bootstrap['mannwhitney_p']:.3e}  "
          f"(near-zero with large N; CI/effect size is the key quantity)")

    print("\n-- Carrier Share at UMI Thresholds --")
    print("  min_umi=1:")
    for lin, s in sorted(carrier_umi1.items(), key=lambda x: -x[1]):
        print(f"    {lin:<35} {s:.4f}")
    print("  min_umi=2:")
    for lin, s in sorted(carrier_umi2.items(), key=lambda x: -x[1]):
        print(f"    {lin:<35} {s:.4f}")

    print("\n-- Fibroblast Mean CP10K by Suspension Type --")
    for susp, info in sorted(by_suspension.items()):
        h = info.get("mean_cp10k_healthy")
        d = info.get("mean_cp10k_disease")
        p = info.get("pct_change")
        h_str = f"{h:.4f}" if h is not None else "N/A"
        d_str = f"{d:.4f}" if d is not None else "N/A"
        p_str = f"{p:+.4f}" if (p is not None and not (isinstance(p, float) and np.isnan(p))) else "N/A"
        print(f"  [{susp}]  healthy={h_str}  disease={d_str}  pct_change={p_str}")

    print()

    return {
        "subtype_dcm": dcm,
        "subtype_mi": mi,
        "fibroblast_bootstrap": bootstrap,
        "carrier_share_umi1": carrier_umi1,
        "carrier_share_umi2": carrier_umi2,
        "fibroblast_by_suspension": by_suspension,
        "single_study": single_study,
    }


if __name__ == "__main__":
    print(run())
