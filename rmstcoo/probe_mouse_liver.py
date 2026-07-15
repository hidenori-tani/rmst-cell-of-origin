# data/probe_mouse_liver.py
# Gate probe: is mouse Rmst detectable in mouse liver single-cell (normal vs disease)?
# His IJMS 2024 biomarker finding was in MICE, so this is the species-matched test.
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_M = GENES["mouse"]["Rmst"]["ensembl"]


def run():
    flt = "tissue_general == 'liver' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Mus musculus",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_M}'",
            column_names={"obs": ["cell_type", "suspension_type", "disease"]},
        )
    if adata.n_vars == 0:
        print("Rmst not in mouse Census var space.")
        return
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["count"] = counts
    obs["pos"] = (counts > 0).astype(int)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")
    print(f"mouse liver cells: {len(obs)}   total Rmst+ : {int(obs['pos'].sum())}")
    print("\n=== by suspension_type ===")
    g = obs.groupby("suspension_type", observed=True)
    print(pd.DataFrame({"det_rate": g["pos"].mean(), "n_pos": g["pos"].sum(), "n_total": g["pos"].count()}).to_string())
    print("\n=== normal vs disease ===")
    gd = obs.groupby("is_disease", observed=True)
    print(pd.DataFrame({"det_rate": gd["pos"].mean(), "n_pos": gd["pos"].sum(), "n_total": gd["pos"].count()}).to_string())
    print("\n=== top cell types by n_pos ===")
    gg = obs.groupby("cell_type", observed=True)
    tab = pd.DataFrame({"det_rate": gg["pos"].mean(), "n_pos": gg["pos"].sum(), "n_total": gg["pos"].count()}).sort_values("n_pos", ascending=False)
    print(tab.head(15).to_string())
    print("\n=== disease labels present ===")
    print(obs["disease"].value_counts().head(10).to_string())


if __name__ == "__main__":
    run()
