# rmstcoo/build_kcnq_cache.py
# Controller-run: cache per-tissue per-cell-type KCNQ1OT1 detection across the same panel
# as the RMST carrier map, to serve as the C5 broad-expression control (KCNQ1OT1 is
# imprinted/broadly expressed; contrast its lineage breadth against RMST's restricted carrier).
import os
import pandas as pd
from rmstcoo.fetch_census import probe_tissue
from rmstcoo.genes import GENES

KCNQ = GENES["human"]["KCNQ1OT1"]["ensembl"]
PANEL = ["heart", "lung", "vasculature", "liver", "kidney", "skin of body"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "kcnq1ot1_celltype_detection.csv")


def run():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    frames = []
    for t in PANEL:
        try:
            det = probe_tissue(t, gene=KCNQ)
        except Exception as e:
            print(f"{t}: ERROR {type(e).__name__}: {str(e)[:80]}")
            continue
        if det is None or len(det) == 0:
            print(f"{t}: no cells / KCNQ1OT1 absent")
            continue
        d = det.reset_index()
        d.insert(0, "tissue", t)
        frames.append(d)
        print(f"{t}: {int(d['n_pos'].sum())} KCNQ1OT1+ / {int(d['n_total'].sum())} cells, {len(d)} cell types")
    if frames:
        alld = pd.concat(frames, ignore_index=True)
        alld.to_csv(OUT, index=False)
        print(f"\nwrote {OUT}  ({len(alld)} rows)")
    else:
        print("no data written")


if __name__ == "__main__":
    run()
