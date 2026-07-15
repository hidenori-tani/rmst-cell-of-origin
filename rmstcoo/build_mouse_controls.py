# rmstcoo/build_mouse_controls.py
"""Cross-species controls for the RMST cell-of-origin audit.

Two Census queries, each persisted to the results store so the manuscript
numbers are reproducible:

  (1) POSITIVE control -- mouse brain. Demonstrates that the mouse *Rmst*
      feature_id maps in the Census var space and IS detected where biology
      expects it (brain neurons). This SUPPORTS (though does not on its own
      prove) that the near-absence in mouse liver is biological rather than a
      transcript-mapping artefact; it does not exclude liver atlas coverage,
      sensitivity, or disease-state gaps. Addresses the reviewer request for a
      positive control on the mouse pipeline.

  (2) NEGATIVE / species-matched control -- mouse liver. His prior biomarker
      report (Yokoyama ... Tani 2024, IJMS) was in MICE, so this is the
      species-matched test of whether Rmst is detectable in mouse liver cells.

Each function queries Census (slow; minutes), stores a compact summary under
`mouse_brain.*` / `mouse_liver.*`, and prints a human-readable table. No values
are hard-coded; everything written to the store is computed here.
"""
from __future__ import annotations

from rmstcoo.fetch_census import probe_tissue
from rmstcoo.genes import GENES
from rmstcoo.markers import classify_lineage
from rmstcoo.resultstore import put

RMST_M = GENES["mouse"]["Rmst"]["ensembl"]


def _lineage_detection(det):
    """Aggregate a per-cell_type probe table to per-lineage positives."""
    by_lin: dict[str, dict[str, int]] = {}
    for cell_type, row in det.iterrows():
        lin = classify_lineage(str(cell_type))
        d = by_lin.setdefault(lin, {"n_pos": 0, "n_total": 0})
        d["n_pos"] += int(row["n_pos"])
        d["n_total"] += int(row["n_total"])
    return by_lin


def store_mouse_brain() -> dict:
    """POSITIVE control: detection of mouse Rmst across mouse brain cells."""
    det = probe_tissue("brain", organism="Mus musculus", gene=RMST_M)
    if det is None:
        raise SystemExit("Rmst absent from mouse Census var space -- positive control void.")
    n_pos = int(det["n_pos"].sum())
    n_total = int(det["n_total"].sum())
    by_lin = _lineage_detection(det)
    neural = by_lin.get("neural", {"n_pos": 0, "n_total": 0})
    neural_det = neural["n_pos"] / neural["n_total"] if neural["n_total"] else 0.0
    # top neural cell types by detection rate (>= 500 cells, for stability)
    neural_rows = [
        (str(ct), float(r["det_rate"]), int(r["n_pos"]), int(r["n_total"]))
        for ct, r in det.iterrows()
        if classify_lineage(str(ct)) == "neural" and int(r["n_total"]) >= 500
    ]
    neural_rows.sort(key=lambda x: x[1], reverse=True)
    top_neural = [
        {"cell_type": ct, "det_rate": round(dr, 4), "n_pos": npos, "n_total": ntot}
        for ct, dr, npos, ntot in neural_rows[:6]
    ]
    out = {
        "gene": RMST_M,
        "overall_det": round(n_pos / n_total, 5) if n_total else 0.0,
        "total_pos": n_pos,
        "total_cells": n_total,
        "neural_det": round(neural_det, 5),
        "neural_n_pos": neural["n_pos"],
        "neural_n_total": neural["n_total"],
        "max_neural_subtype_det": round(top_neural[0]["det_rate"], 4) if top_neural else 0.0,
        "top_neural_celltypes": top_neural,
        "detected": n_pos > 0,
    }
    put("mouse_brain", out)
    print(f"[POSITIVE control] mouse brain: Rmst+ = {n_pos:,} / {n_total:,} "
          f"= {out['overall_det']:.4f}  (neural {out['neural_det']:.4f})")
    for r in top_neural:
        print(f"    {r['cell_type'][:50]:50s}  det={r['det_rate']:.3f}  n_pos={r['n_pos']:,}")
    return out


def store_mouse_liver() -> dict:
    """NEGATIVE / species-matched control: mouse liver Rmst detection."""
    det = probe_tissue("liver", organism="Mus musculus", gene=RMST_M)
    if det is None:
        raise SystemExit("Rmst absent from mouse Census var space.")
    n_pos = int(det["n_pos"].sum())
    n_total = int(det["n_total"].sum())
    by_lin = _lineage_detection(det)
    # which cell_types carried any positive (for "no endothelial / stellate positives")
    pos_celltypes = [
        str(ct) for ct, r in det.iterrows() if int(r["n_pos"]) > 0
    ]
    endo_pos = by_lin.get("endothelial", {"n_pos": 0})["n_pos"]
    # hepatic stellate cells classify to fibroblast/mesenchymal; report that lineage
    stellate_pos = sum(
        int(r["n_pos"]) for ct, r in det.iterrows()
        if "stellate" in str(ct).lower()
    )
    out = {
        "gene": RMST_M,
        "overall_det": round(n_pos / n_total, 6) if n_total else 0.0,
        "total_pos": n_pos,
        "total_cells": n_total,
        "endothelial_pos": int(endo_pos),
        "stellate_pos": int(stellate_pos),
        "positive_celltypes": pos_celltypes,
    }
    put("mouse_liver", out)
    print(f"[species-matched] mouse liver: Rmst+ = {n_pos:,} / {n_total:,} "
          f"= {out['overall_det']:.5f}  (endo+ {endo_pos}, stellate+ {stellate_pos})")
    return out


def run() -> dict:
    brain = store_mouse_brain()
    liver = store_mouse_liver()
    return {"mouse_brain": brain, "mouse_liver": liver}


if __name__ == "__main__":
    import sys
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    if which == "brain":
        store_mouse_brain()
    elif which == "liver":
        store_mouse_liver()
    else:
        run()
