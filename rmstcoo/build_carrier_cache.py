# rmstcoo/build_carrier_cache.py
# Controller-run: cache per-tissue per-cell-type RMST detection for the C2 carrier map.
# Writes data/raw/carrier_celltype_detection.csv (gitignored raw cache).
# Census queries are slow; run this once. c2_carrier_map.py reads the CSV (offline, deterministic).
import os
import pandas as pd
from rmstcoo.fetch_census import probe_tissue

PANEL = ["heart", "lung", "vasculature", "liver", "kidney", "skin of body"]
OUT = os.path.join(os.path.dirname(__file__), "..", "data", "raw", "carrier_celltype_detection.csv")


def run():
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    frames = []
    for t in PANEL:
        try:
            det = probe_tissue(t)
        except Exception as e:
            print(f"{t}: ERROR {type(e).__name__}: {str(e)[:80]}")
            continue
        if det is None or len(det) == 0:
            print(f"{t}: no cells / RMST absent")
            continue
        d = det.reset_index()  # cell_type, det_rate, n_pos, n_total, mean_count
        d.insert(0, "tissue", t)
        frames.append(d)
        print(f"{t}: {int(d['n_pos'].sum())} RMST+ / {int(d['n_total'].sum())} cells, {len(d)} cell types")
    if frames:
        alld = pd.concat(frames, ignore_index=True)
        alld.to_csv(OUT, index=False)
        print(f"\nwrote {OUT}  ({len(alld)} rows)")
    else:
        print("no data written")


if __name__ == "__main__":
    run()
