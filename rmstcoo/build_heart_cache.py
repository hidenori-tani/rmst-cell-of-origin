# rmstcoo/build_heart_cache.py
# Controller-run: cache per-lineage fraction + CP10K-normalized mean RMST for the
# C3 heart source-decomposition (healthy vs disease). Writes data/raw/heart_decomp_input.csv.
# Normalization: CP10K = RMST_raw_count / cell_raw_sum * 1e4 (uses Census obs 'raw_sum'),
# so per-cell mean expression is library-size corrected (not confounded by depth).
import os
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES
from rmstcoo.markers import classify_lineage

RMST_H = GENES["human"]["RMST"]["ensembl"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "heart_decomp_input.csv")


def run(tissue="heart"):
    flt = f"tissue_general == '{tissue}' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_H}'",
            column_names={"obs": ["cell_type", "disease", "raw_sum"]},
        )
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["rmst_raw"] = counts
    rs = obs["raw_sum"].astype(float).replace(0, np.nan)
    obs["rmst_cp10k"] = obs["rmst_raw"] / rs * 1e4
    obs["rmst_cp10k"] = obs["rmst_cp10k"].fillna(0.0)
    obs["lineage"] = obs["cell_type"].astype(str).map(classify_lineage)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")

    def cond_table(sub):
        n_total = len(sub)
        g = sub.groupby("lineage", observed=True)
        n = g.size()
        frac = (n / n_total)
        expr = g["rmst_cp10k"].mean()
        return n, frac, expr

    healthy = obs[~obs["is_disease"]]
    disease = obs[obs["is_disease"]]
    nh, fh, eh = cond_table(healthy)
    nd, fd, ed = cond_table(disease)

    lineages = sorted(set(fh.index) | set(fd.index))
    rows = []
    for L in lineages:
        rows.append({
            "lineage": L,
            "n_healthy": int(nh.get(L, 0)), "n_disease": int(nd.get(L, 0)),
            "frac_healthy": float(fh.get(L, 0.0)), "frac_disease": float(fd.get(L, 0.0)),
            "expr_healthy": float(eh.get(L, 0.0)), "expr_disease": float(ed.get(L, 0.0)),
        })
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(f"healthy cells={len(healthy)}  disease cells={len(disease)}")
    print(df.to_string(index=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    run()
