# rmstcoo/c8_assay_confound.py
"""
Revision analysis (addresses Reviewer 1, Major point 2):
Is RMST's single-cell detection pattern (neural-high, liver-absent) driven by
sequencing assay / platform (10x v1-v3 sensitivity, batch) rather than biology?

Strategy — pull RMST plus two nuclear positive-control lncRNAs (MALAT1, NEAT1) in
ONE Census query per tissue (fewer full-tissue scans = less memory/time), then:
  (1) per assay x tissue: RMST vs MALAT1/NEAT1 detection + cell counts
      -> MALAT1/NEAT1 show the expected assay-sensitivity gradient (method IS
         assay-sensitive), yet RMST's tissue pattern is not explained by assay.
  (2) per assay x coarse lineage, within brain / liver / heart:
      -> brain neurons stay RMST-high across every assay; liver stays ~0 across
         every assay, INCLUDING the same high-sensitivity assays that detect RMST
         in brain -> liver absence is not "liver was run with a low-sensitivity kit".

Outputs:
  data/raw/assay_by_tissue.csv          (tissue x assay: counts + det of 3 genes)
  data/raw/assay_lineage_<tissue>.csv   (tissue x assay x lineage: RMST detection)
  results/assay_confound.json           (headline numbers for the rebuttal)

Run (Python 3.12 venv):
  PYTHONPATH=. .venv312/bin/python rmstcoo/c8_assay_confound.py
"""
from __future__ import annotations
import gc
import json
import os
import pathlib

import cellxgene_census
import numpy as np
import pandas as pd

from rmstcoo.genes import GENES
from rmstcoo.markers import classify_lineage

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

# Ensembl IDs (RMST verified in genes.py; nuclear controls are broadly expressed).
RMST = GENES["human"]["RMST"]["ensembl"]          # ENSG00000255794
MALAT1 = "ENSG00000251562"                         # nuclear, ubiquitous positive control
NEAT1 = "ENSG00000245532"                          # nuclear, broadly expressed positive control
GENE_IDS = {"RMST": RMST, "MALAT1": MALAT1, "NEAT1": NEAT1}

# Tissues: liver = the null, heart = fibroblast carrier, kidney = epithelial carrier.
# The 29M-cell brain is intentionally excluded here (bandwidth-prohibitive); brain's
# platform-robustness is already established by its whole-cell vs single-nucleus
# invariance (17.4% vs 17.2%), reported in the main text.
TISSUES = ["liver", "heart", "kidney"]
KEY_LINEAGE = {"liver": "epithelial/parenchymal", "heart": "fibroblast/mesenchymal",
               "kidney": "epithelial/parenchymal", "brain": "neural"}
MIN_CELLS_STRATUM = 500   # suppress tiny assay strata from headline claims


def _counts_matrix(adata) -> dict[str, np.ndarray]:
    """Return {gene_symbol: dense per-cell count vector} for genes present in var."""
    var_ids = list(adata.var["feature_id"]) if "feature_id" in adata.var else list(adata.var_names)
    X = adata.X
    Xd = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    out = {}
    for sym, eid in GENE_IDS.items():
        if eid in var_ids:
            j = var_ids.index(eid)
            out[sym] = np.asarray(Xd[:, j]).ravel()
        else:
            out[sym] = np.zeros(Xd.shape[0], dtype=float)
    return out


def run_tissue(tissue: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    flt = f"tissue_general == '{tissue}' and is_primary_data == True"
    var_filter = " or ".join(f"feature_id == '{e}'" for e in GENE_IDS.values())
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=var_filter,
            obs_column_names=["cell_type", "assay"],   # only what the aggregation needs
            var_column_names=["feature_id"],
        )
    counts = _counts_matrix(adata)
    obs = adata.obs.copy()
    del adata
    gc.collect()

    for sym, vec in counts.items():
        obs[f"pos_{sym}"] = (vec > 0).astype(np.int8)
    obs["lineage"] = obs["cell_type"].astype(str).map(classify_lineage)

    # (1) per assay
    g = obs.groupby("assay", observed=True)
    by_assay = pd.DataFrame({
        "tissue": tissue,
        "n_cells": g.size(),
        "det_RMST": g["pos_RMST"].mean(),
        "det_MALAT1": g["pos_MALAT1"].mean(),
        "det_NEAT1": g["pos_NEAT1"].mean(),
        "npos_RMST": g["pos_RMST"].sum(),
    }).reset_index().sort_values("n_cells", ascending=False)

    # (2) per assay x lineage (RMST only)
    gl = obs.groupby(["assay", "lineage"], observed=True)
    by_lineage = pd.DataFrame({
        "tissue": tissue,
        "n_cells": gl.size(),
        "det_RMST": gl["pos_RMST"].mean(),
        "npos_RMST": gl["pos_RMST"].sum(),
    }).reset_index().sort_values(["assay", "n_cells"], ascending=[True, False])

    del obs
    gc.collect()
    return by_assay, by_lineage


def main() -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    all_by_assay = []
    summary = {"min_cells_stratum": MIN_CELLS_STRATUM, "genes": GENE_IDS, "tissues": {}}

    for tis in TISSUES:
        print(f"\n===== {tis} =====", flush=True)
        by_assay, by_lineage = run_tissue(tis)
        by_lineage.to_csv(RAW / f"assay_lineage_{tis}.csv", index=False)
        all_by_assay.append(by_assay)
        print(by_assay.to_string(index=False), flush=True)

        # headline: RMST detection spread across assays with >= MIN_CELLS_STRATUM cells
        big = by_assay[by_assay["n_cells"] >= MIN_CELLS_STRATUM]
        summary["tissues"][tis] = {
            "n_assays": int(by_assay.shape[0]),
            "n_assays_ge_min": int(big.shape[0]),
            "rmst_det_by_assay": {r["assay"]: round(float(r["det_RMST"]), 5)
                                  for _, r in big.iterrows()},
            "rmst_det_min": round(float(big["det_RMST"].min()), 5) if len(big) else None,
            "rmst_det_max": round(float(big["det_RMST"].max()), 5) if len(big) else None,
            "malat1_det_by_assay": {r["assay"]: round(float(r["det_MALAT1"]), 4)
                                    for _, r in big.iterrows()},
        }
        # key-lineage RMST detection per assay (the within-lineage preservation test)
        key_lin = KEY_LINEAGE.get(tis)
        if key_lin is not None:
            sub = by_lineage[(by_lineage["lineage"] == key_lin) &
                             (by_lineage["n_cells"] >= MIN_CELLS_STRATUM)]
            summary["tissues"][tis]["key_lineage"] = key_lin
            summary["tissues"][tis]["key_lineage_rmst_det_by_assay"] = {
                r["assay"]: round(float(r["det_RMST"]), 5) for _, r in sub.iterrows()
            }

        # incremental persistence: rewrite aggregates after EACH tissue so a slow/killed
        # run still leaves usable partial results.
        pd.concat(all_by_assay, ignore_index=True).to_csv(RAW / "assay_by_tissue.csv", index=False)
        with open(RESULTS / "assay_confound.json", "w") as fh:
            json.dump(summary, fh, indent=2)
        print(f"  [saved partial: {tis} done]", flush=True)

    print("\nWrote data/raw/assay_by_tissue.csv, assay_lineage_*.csv, results/assay_confound.json")


if __name__ == "__main__":
    main()
