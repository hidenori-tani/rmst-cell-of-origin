# data/fetch_census.py
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_H = GENES["human"]["RMST"]["ensembl"]
RMST_M = GENES["mouse"]["Rmst"]["ensembl"]


def probe_tissue(tissue_general, organism="Homo sapiens", gene=RMST_H,
                 extra_obs=None, census_version="stable"):
    """Per-cell-type detection of `gene` within one tissue.

    Returns a DataFrame indexed by cell_type with columns:
      det_rate (fraction of cells with counts>0), n_pos, n_total, mean_count.
    """
    obs_cols = ["cell_type"] + (extra_obs or [])
    flt = f"tissue_general == '{tissue_general}' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version=census_version) as census:
        adata = cellxgene_census.get_anndata(
            census, organism=organism,
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{gene}'",
            column_names={"obs": obs_cols},
        )
    if adata.n_vars == 0:
        return None
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["count"] = counts
    obs["pos"] = (counts > 0).astype(int)
    g = obs.groupby("cell_type", observed=True)
    out = pd.DataFrame({
        "det_rate": g["pos"].mean(),
        "n_pos": g["pos"].sum(),
        "n_total": g["pos"].count(),
        "mean_count": g["count"].mean(),
    }).sort_values("n_pos", ascending=False)
    return out


if __name__ == "__main__":
    import sys
    tis = sys.argv[1] if len(sys.argv) > 1 else "liver"
    det = probe_tissue(tis)
    if det is None:
        print(f"G1: RMST absent from Census var space for {tis}.")
    else:
        print(f"=== {tis}: RMST detection per cell type (top 20) ===")
        print(det.head(20).to_string())
        print(f"\nTotal RMST+ cells: {int(det['n_pos'].sum())} / {int(det['n_total'].sum())}")
