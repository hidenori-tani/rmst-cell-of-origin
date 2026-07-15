# rmstcoo/build_heart_percell.py
# Controller-run: rich per-cell heart export for revision analyses (R1 reviewer asks):
# disease-subtype-stratified decomposition, bootstrap CIs / Wilcoxon, >=2-UMI robustness,
# suspension-type stratification. Saves data/raw/heart_percell.parquet (gitignored).
import os
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES
from rmstcoo.markers import classify_lineage

RMST_H = GENES["human"]["RMST"]["ensembl"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "heart_percell.parquet")


def run():
    flt = "tissue_general == 'heart' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_H}'",
            column_names={"obs": ["cell_type", "disease", "suspension_type", "dataset_id", "raw_sum"]},
        )
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["rmst_raw"] = counts.astype(np.int32)
    rs = obs["raw_sum"].astype(float).replace(0, np.nan)
    obs["rmst_cp10k"] = (obs["rmst_raw"] / rs * 1e4).fillna(0.0).astype(np.float32)
    obs["lineage"] = obs["cell_type"].astype(str).map(classify_lineage)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")
    keep = ["cell_type", "lineage", "disease", "is_disease", "suspension_type",
            "dataset_id", "raw_sum", "rmst_raw", "rmst_cp10k"]
    out = obs[keep].reset_index(drop=True)
    out["raw_sum"] = out["raw_sum"].astype(np.int32)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"rows={len(out)}  RMST+={int((out['rmst_raw']>0).sum())}  datasets={out['dataset_id'].nunique()}")
    print("disease value_counts (top):")
    print(out["disease"].value_counts().head(8).to_string())
    print(f"wrote {OUT}")


if __name__ == "__main__":
    run()
