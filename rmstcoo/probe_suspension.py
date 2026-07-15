# data/probe_suspension.py
# Gate probe: does single-nucleus (snRNA) capture RMST better than whole-cell scRNA in liver?
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_H = GENES["human"]["RMST"]["ensembl"]


def run(tissue="liver"):
    flt = f"tissue_general == '{tissue}' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_H}'",
            column_names={"obs": ["cell_type", "suspension_type", "disease"]},
        )
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["count"] = counts
    obs["pos"] = (counts > 0).astype(int)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")

    print("=== RMST detection by suspension_type (liver) ===")
    g = obs.groupby("suspension_type", observed=True)
    print(pd.DataFrame({
        "det_rate": g["pos"].mean(),
        "n_pos": g["pos"].sum(),
        "n_total": g["pos"].count(),
        "mean_count": g["count"].mean(),
    }).to_string())

    nuc = obs[obs["suspension_type"] == "nucleus"]
    if len(nuc):
        print("\n=== nucleus-only: top cell types by n_pos ===")
        gg = nuc.groupby("cell_type", observed=True)
        tab = pd.DataFrame({
            "det_rate": gg["pos"].mean(),
            "n_pos": gg["pos"].sum(),
            "n_total": gg["pos"].count(),
        }).sort_values("n_pos", ascending=False)
        print(tab.head(15).to_string())

        print("\n=== nucleus-only: normal vs disease ===")
        gd = nuc.groupby("is_disease", observed=True)
        print(pd.DataFrame({
            "det_rate": gd["pos"].mean(),
            "n_pos": gd["pos"].sum(),
            "n_total": gd["pos"].count(),
        }).to_string())


if __name__ == "__main__":
    run()
