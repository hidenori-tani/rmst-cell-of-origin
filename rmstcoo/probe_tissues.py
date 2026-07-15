# data/probe_tissues.py
# Where IS RMST robustly single-cell-detectable? (grounds the pivot options)
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_H = GENES["human"]["RMST"]["ensembl"]
TISSUES = ["pituitary gland", "thyroid gland", "vasculature", "blood vessel", "heart", "lung"]


def probe(tissue, census):
    flt = f"tissue_general == '{tissue}' and is_primary_data == True"
    adata = cellxgene_census.get_anndata(
        census, organism="Homo sapiens",
        obs_value_filter=flt,
        var_value_filter=f"feature_id == '{RMST_H}'",
        column_names={"obs": ["cell_type"]},
    )
    if adata.n_obs == 0 or adata.n_vars == 0:
        return None
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["pos"] = (counts > 0).astype(int)
    g = obs.groupby("cell_type", observed=True)
    tab = pd.DataFrame({"det_rate": g["pos"].mean(), "n_pos": g["pos"].sum(), "n_total": g["pos"].count()})
    return obs["pos"].mean(), int(obs["pos"].sum()), len(obs), tab.sort_values("n_pos", ascending=False).head(6)


if __name__ == "__main__":
    with cellxgene_census.open_soma(census_version="stable") as census:
        for t in TISSUES:
            try:
                r = probe(t, census)
            except Exception as e:
                print(f"\n### {t}: ERROR {type(e).__name__}: {str(e)[:80]}")
                continue
            if r is None:
                print(f"\n### {t}: no cells / RMST absent")
                continue
            rate, npos, ntot, top = r
            print(f"\n### {t}: overall det_rate={rate:.4f}  RMST+={npos}/{ntot}")
            print(top.to_string())
