# rmstcoo/c1_gtex_baseline.py
import numpy as np
import pandas as pd
from rmstcoo.fetch_gtex import fetch
from rmstcoo.genes import GENES
from rmstcoo.resultstore import put

MARK_ENDO = ["PECAM1", "CDH5", "VWF"]
MARK_HEP = ["ALB"]
RMST_ENS = GENES["human"]["RMST"]["ensembl"]


def _row_for(df, symbol, ensembl=None):
    """Return the single tissue-vector row for a gene, disambiguating duplicates by Ensembl."""
    sub = df[df["Description"] == symbol]
    if len(sub) > 1 and ensembl is not None:
        sub = sub[sub["Name"].str.split(".").str[0] == ensembl]
    return sub.iloc[0]


def run():
    df = fetch()
    tissues = [c for c in df.columns if c not in ("Name", "Description")]
    rmst = _row_for(df, "RMST", RMST_ENS)[tissues].astype(float)

    brain_cols = [t for t in tissues if "Brain" in t]
    bsi = float(rmst[brain_cols].max() / rmst.sum()) if rmst.sum() > 0 else np.nan

    endo = pd.concat([_row_for(df, g)[tissues].astype(float) for g in MARK_ENDO if (df["Description"] == g).any()], axis=1).mean(axis=1)
    hep = pd.concat([_row_for(df, g)[tissues].astype(float) for g in MARK_HEP if (df["Description"] == g).any()], axis=1).mean(axis=1)

    r_endo = float(np.corrcoef(np.log1p(rmst.values), np.log1p(endo.values))[0, 1])
    r_hep = float(np.corrcoef(np.log1p(rmst.values), np.log1p(hep.values))[0, 1])

    nonbrain = rmst[[t for t in tissues if "Brain" not in t]].sort_values(ascending=False)
    liver_tpm = float(rmst["Liver"]) if "Liver" in rmst.index else None
    brain_median = float(rmst[brain_cols].median())

    put("c1.rmst_ensembl", RMST_ENS)
    put("c1.brain_specificity_index", bsi)
    put("c1.brain_median_tpm", brain_median)
    put("c1.liver_tpm", liver_tpm)
    put("c1.corr_rmst_endothelial", r_endo)
    put("c1.corr_rmst_hepatocyte", r_hep)
    put("c1.top5_nonbrain_tissues", {k: float(v) for k, v in nonbrain.head(5).items()})
    return dict(bsi=bsi, brain_median=brain_median, liver_tpm=liver_tpm,
                r_endo=r_endo, r_hep=r_hep, top5_nonbrain=nonbrain.head(5))


if __name__ == "__main__":
    res = run()
    print(f"brain-specificity index (max brain / sum all tissues): {res['bsi']:.3f}")
    print(f"brain median TPM: {res['brain_median']:.3f}   Liver TPM: {res['liver_tpm']:.3f}")
    print(f"corr(RMST, endothelial markers) = {res['r_endo']:.3f}")
    print(f"corr(RMST, hepatocyte marker ALB) = {res['r_hep']:.3f}")
    print("top non-brain tissues by RMST TPM:")
    print(res["top5_nonbrain"].to_string())
