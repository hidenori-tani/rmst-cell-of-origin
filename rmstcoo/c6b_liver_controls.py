# rmstcoo/c6b_liver_controls.py
# R1 revision: nuclear-lncRNA detection controls for the liver cautionary case.
# Shows that in the SAME diseased-liver nuclei, nuclear lncRNAs NEAT1/MALAT1 are
# abundantly detected while RMST is detected in zero -> RMST's absence is gene-specific,
# not a blanket nuclear-dropout/ambient artefact. Also RMST liver detection at UMI>=2.
# Reads data/raw/liver_multigene.parquet (gitignored). No Census.
import os
import pandas as pd
from rmstcoo.resultstore import put

GENES = ["RMST", "NEAT1", "MALAT1"]
PARQUET = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "liver_multigene.parquet")


def liver_controls(df):
    """Return per-gene liver detection + diseased-nucleus detection, and RMST UMI>=2 count."""
    nuc = df[df["suspension_type"] == "nucleus"]
    dz_nuc = nuc[nuc["is_disease"]]
    out = {}
    for g in GENES:
        col = f"{g}_raw"
        out[g] = {
            "liver_pos": int((df[col] > 0).sum()),
            "liver_total": int(len(df)),
            "liver_pos_frac": round(float((df[col] > 0).mean()), 4),
            "diseased_nuclei_pos": int((dz_nuc[col] > 0).sum()),
            "diseased_nuclei_total": int(len(dz_nuc)),
            "diseased_nuclei_frac": round(float((dz_nuc[col] > 0).mean()), 4) if len(dz_nuc) else 0.0,
        }
    rmst_umi2 = int((df["RMST_raw"] >= 2).sum())
    return {"per_gene": out, "rmst_liver_umi2_count": rmst_umi2}


def run():
    df = pd.read_parquet(PARQUET)
    res = liver_controls(df)
    put("c6b.nuclear_controls", res["per_gene"])
    put("c6b.rmst_liver_umi2_count", res["rmst_liver_umi2_count"])
    for g, d in res["per_gene"].items():
        print(f"{g:7s} liver+={d['liver_pos']:>9,} ({d['liver_pos_frac']:.1%})  "
              f"diseased-nuclei+={d['diseased_nuclei_pos']:>7,}/{d['diseased_nuclei_total']:,} ({d['diseased_nuclei_frac']:.1%})")
    print(f"RMST liver cells at UMI>=2: {res['rmst_liver_umi2_count']}")
    return res


if __name__ == "__main__":
    print(run())
