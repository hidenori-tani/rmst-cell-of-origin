# rmstcoo/build_brain_cache.py
# Controller-run (R3 reviewer ask): profile RMST in human BRAIN at single-cell/nucleus
# resolution to test the "not brain-specific at single-cell" claim honestly (the carrier
# panel excluded brain). Saves data/raw/brain_celltype_detection.csv.
import os
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_H = GENES["human"]["RMST"]["ensembl"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "brain_celltype_detection.csv")


def run():
    flt = "tissue_general == 'brain' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_H}'",
            column_names={"obs": ["cell_type", "suspension_type"]},
        )
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["pos"] = (counts > 0).astype(int)
    g = obs.groupby("cell_type", observed=True)
    tab = pd.DataFrame({"det_rate": g["pos"].mean(), "n_pos": g["pos"].sum(), "n_total": g["pos"].count()})
    tab = tab.sort_values("n_pos", ascending=False).reset_index()
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    tab.to_csv(OUT, index=False)
    print(f"brain cells={len(obs):,}  total RMST+={int(obs['pos'].sum()):,}  overall det={obs['pos'].mean():.4f}")
    print("by suspension:", obs.groupby("suspension_type")["pos"].agg(["mean", "sum", "count"]).to_string())
    print("top cell types by n_pos:")
    print(tab.head(15).to_string(index=False))
    print(f"wrote {OUT}")


if __name__ == "__main__":
    run()
