# rmstcoo/probe_fibrosis.py
# Phase 0b: confirm Option-1 feasibility. In heart & lung, is RMST detectable in
# DISEASE vs HEALTHY with enough RMST+ fibroblasts/mesenchyme to run a decomposition?
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_H = GENES["human"]["RMST"]["ensembl"]


def lineage(ct):
    s = str(ct).lower()
    if any(k in s for k in ["fibroblast", "myofibroblast", "stellate", "mesenchym", "mesothel", "pericyte", "smooth muscle"]):
        return "fibroblast/mesenchymal"
    if any(k in s for k in ["endothel", "endocard", "capillary"]):
        return "endothelial"
    if any(k in s for k in ["epitheli", "alveolar", "basal cell", "secretory", "secreting", "ciliated", "club", "goblet", "cardiomyocyte", "cardiac muscle"]):
        return "epithelial/parenchymal"
    if any(k in s for k in ["t cell", "b cell", "macrophage", "monocyte", "nk", "myeloid", "dendritic", "lymph", "mast", "neutrophil", "leukocyte", "plasma"]):
        return "immune"
    return "other"


def run(tissue):
    flt = f"tissue_general == '{tissue}' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_H}'",
            column_names={"obs": ["cell_type", "disease"]},
        )
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["count"] = counts
    obs["pos"] = (counts > 0).astype(int)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")
    obs["lineage"] = obs["cell_type"].map(lineage)

    print(f"\n########## {tissue.upper()} ##########")
    print("disease labels (top):")
    print(obs["disease"].value_counts().head(8).to_string())
    print("\nRMST detection by is_disease x lineage (det_rate | n_pos | n_total):")
    g = obs.groupby(["is_disease", "lineage"], observed=True)
    tab = pd.DataFrame({"det_rate": g["pos"].mean(), "n_pos": g["pos"].sum(), "n_total": g["pos"].count()})
    print(tab.to_string())
    fib = obs[obs["lineage"] == "fibroblast/mesenchymal"]
    print("\nPOWER CHECK fibroblast/mesenchymal RMST+ cells: "
          f"healthy={int(fib[~fib['is_disease']]['pos'].sum())}, disease={int(fib[fib['is_disease']]['pos'].sum())}")


if __name__ == "__main__":
    import sys
    for t in (sys.argv[1:] or ["heart", "lung"]):
        run(t)
