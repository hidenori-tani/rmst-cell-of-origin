# rmstcoo/build_liver_cautionary_cache.py
# Controller-run: formalize the C6 "liver cautionary case" — RMST is unattributable in
# liver single cells/nuclei despite being a reported bulk liver biomarker. Saves the
# detection breakdown to data/raw/liver_cautionary.csv (reproducible from Census).
import os
import cellxgene_census
import numpy as np
import pandas as pd
from rmstcoo.genes import GENES

RMST_H = GENES["human"]["RMST"]["ensembl"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "liver_cautionary.csv")


def run():
    flt = "tissue_general == 'liver' and is_primary_data == True"
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter=f"feature_id == '{RMST_H}'",
            column_names={"obs": ["suspension_type", "disease"]},
        )
    X = adata.X
    counts = np.asarray(X.todense()).ravel() if hasattr(X, "todense") else np.asarray(X).ravel()
    obs = adata.obs.copy()
    obs["pos"] = (counts > 0).astype(int)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")

    rows = []
    # by suspension type
    for st, sub in obs.groupby("suspension_type", observed=True):
        rows.append({"stratum": f"suspension={st}", "n_pos": int(sub["pos"].sum()), "n_total": int(len(sub)),
                     "det_rate": float(sub["pos"].mean())})
    # nucleus: normal vs disease (the headline 0/diseased-nuclei result)
    nuc = obs[obs["suspension_type"] == "nucleus"]
    for isd, sub in nuc.groupby("is_disease", observed=True):
        label = "nucleus_disease" if isd else "nucleus_normal"
        rows.append({"stratum": label, "n_pos": int(sub["pos"].sum()), "n_total": int(len(sub)),
                     "det_rate": float(sub["pos"].mean())})
    df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    df.to_csv(OUT, index=False)
    print(df.to_string(index=False))
    print(f"\nwrote {OUT}")


if __name__ == "__main__":
    run()
