# rmstcoo/build_liver_multigene.py
# Controller-run: liver per-cell export for RMST + nuclear-lncRNA controls (NEAT1, MALAT1),
# to answer R1 reviewer asks: (a) >=2-UMI robustness of the liver non-detection, (b) show
# nuclear lncRNAs ARE detectable in the SAME diseased-liver nuclei (so RMST absence is
# gene-specific, not a blanket nuclear-dropout artefact). Saves data/raw/liver_multigene.parquet.
import os
import cellxgene_census
import numpy as np
import pandas as pd

GENES3 = {
    "RMST": "ENSG00000255794",
    "NEAT1": "ENSG00000245532",
    "MALAT1": "ENSG00000251562",
}
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "liver_multigene.parquet")


def run():
    flt = "tissue_general == 'liver' and is_primary_data == True"
    ids = list(GENES3.values())
    with cellxgene_census.open_soma(census_version="stable") as census:
        adata = cellxgene_census.get_anndata(
            census, organism="Homo sapiens",
            obs_value_filter=flt,
            var_value_filter="feature_id in ['%s']" % "','".join(ids),
            column_names={"obs": ["cell_type", "disease", "suspension_type", "raw_sum"]},
        )
    # map var rows to gene symbols robustly via the feature_id column (not the index)
    var = adata.var
    fids = list(var["feature_id"]) if "feature_id" in var.columns else list(var.index)
    print("var columns:", list(var.columns), "| n_var:", len(fids), "| fids:", fids)
    X = adata.X
    Xd = np.asarray(X.todense()) if hasattr(X, "todense") else np.asarray(X)
    obs = adata.obs.copy().reset_index(drop=True)
    id2sym = {v: k for k, v in GENES3.items()}
    present = []
    for j, fid in enumerate(fids):
        sym = id2sym.get(str(fid))
        if sym:
            obs[f"{sym}_raw"] = Xd[:, j].astype(np.int32)
            present.append(sym)
    obs["is_disease"] = (obs["disease"].astype(str) != "normal")
    obs["raw_sum"] = obs["raw_sum"].astype(np.int32)
    keep = ["cell_type", "disease", "is_disease", "suspension_type", "raw_sum"] + \
           [f"{s}_raw" for s in present]
    out = obs[keep]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    out.to_parquet(OUT, index=False)
    print(f"rows={len(out)}  genes found={present}")
    nuc = out[out["suspension_type"] == "nucleus"]
    dz_nuc = nuc[nuc["is_disease"]]
    for s in present:
        print(f"{s}: liver+ (>0)={int((out[s+'_raw']>0).sum())}  | diseased-nuclei+ ={int((dz_nuc[s+'_raw']>0).sum())}/{len(dz_nuc)}")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    run()
