# rmstcoo/c0_brain.py
# R3 revision: RMST in human BRAIN at single-cell resolution. The carrier panel excluded
# brain; this shows RMST is in fact MOST broadly detected in brain neural cells at single
# cell -> bulk GTEx (low brain TPM) UNDER-represents it (the under-attribution direction
# of the cell-of-origin thesis). Reads data/raw/brain_celltype_detection.csv. No Census.
import os
import pandas as pd
from rmstcoo.resultstore import put

CSV = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "brain_celltype_detection.csv")

_NEURAL_KW = ["neuron", "neural", "glia", "astrocyte", "oligodendro", "purkinje",
              "interneuron", "glutamatergic", "gabaergic", "radial glial", "neuroblast"]


def is_neural(cell_type):
    s = str(cell_type).lower()
    return any(k in s for k in _NEURAL_KW)


def brain_summary(df, min_pos=10000):
    """Summarise RMST detection across brain cell types."""
    df = df.copy()
    tot = int(df["n_total"].sum())
    pos = int(df["n_pos"].sum())
    df["neural"] = df["cell_type"].map(is_neural)
    neural = df[df["neural"]]
    neuron = df[df["cell_type"] == "neuron"]
    top = (df[df["n_pos"] >= min_pos]
           .sort_values("det_rate", ascending=False)
           .head(6)[["cell_type", "det_rate", "n_pos"]])
    return {
        "overall_det": round(pos / tot, 4) if tot else 0.0,
        "total_cells": tot,
        "total_rmst_pos": pos,
        "neuron_det": round(float(neuron["det_rate"].iloc[0]), 4) if len(neuron) else None,
        "neural_lineage_det": round(float(neural["n_pos"].sum() / neural["n_total"].sum()), 4) if len(neural) else None,
        "max_neural_subtype_det": round(float(neural[neural["n_pos"] >= min_pos]["det_rate"].max()), 4) if len(neural) else None,
        "top_celltypes": [
            {"cell_type": r.cell_type, "det_rate": round(float(r.det_rate), 4), "n_pos": int(r.n_pos)}
            for r in top.itertuples()
        ],
    }


def run():
    df = pd.read_csv(CSV)
    s = brain_summary(df)
    for k, v in s.items():
        if k != "top_celltypes":
            put(f"brain.{k}", v)
    put("brain.top_celltypes", s["top_celltypes"])
    print(f"brain overall det={s['overall_det']:.1%}  ({s['total_rmst_pos']:,}/{s['total_cells']:,})")
    print(f"  neuron det={s['neuron_det']:.1%}  neural-lineage det={s['neural_lineage_det']:.1%}  "
          f"max neural subtype={s['max_neural_subtype_det']:.1%}")
    for t in s["top_celltypes"]:
        print(f"    {t['cell_type']:<55} {t['det_rate']:.1%}  (n+={t['n_pos']:,})")
    return s


if __name__ == "__main__":
    print(run())
