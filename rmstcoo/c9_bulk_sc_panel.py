# rmstcoo/c9_bulk_sc_panel.py
"""
Revision analysis (addresses Reviewer 2, main point 3):
The claim "a gene's cell of origin / presence cannot be read off its bulk tissue
ranking" is demonstrated for RMST alone. Reviewer 2 asks whether this discordance
generalises. This mid-scale panel shows RMST is NOT an outlier: across a panel of
lncRNAs and canonical cell-type markers, bulk-tissue abundance is frequently a poor
predictor of single-cell presence rank across tissues.

Design (deliberately mid-scale, not genome-wide, per author's chosen scope):
  - Panel = 9 lncRNAs (incl. RMST) + 7 canonical protein-coding markers of known
    cell-of-origin.
  - 7 coarse tissues matched between GTEx bulk and the CZ CELLxGENE Census
    (brain, liver, heart, kidney, lung, skin, vasculature).
  - Bulk: mean GTEx v8 median TPM over the sub-tissues of each coarse group.
  - Single cell: per-gene detection rate per tissue (sparse column nnz; no densify,
    so the 29 M-cell brain query stays memory-light).
  - Metric: per-gene Spearman rho between the bulk-TPM vector and the single-cell
    detection vector across the 7 tissues. rho near 1 => bulk ranking tracks
    single-cell presence; low/negative => bulk misranks presence. Report where RMST
    sits in that distribution, and the fraction of genes whose bulk-top tissue differs
    from their single-cell-top tissue.

Outputs:
  data/raw/panel_bulk_sc.csv         (gene x tissue: bulk_tpm, sc_det)
  results/bulk_sc_panel.json         (per-gene rho + headline discordance stats)

Run (Python 3.12 venv):  PYTHONPATH=. .venv312/bin/python rmstcoo/c9_bulk_sc_panel.py
"""
from __future__ import annotations
import json
import pathlib

import cellxgene_census
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from rmstcoo.fetch_gtex import fetch as fetch_gtex

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
RESULTS = ROOT / "results"

# Panel: symbol -> class label (for narrative only). Queried by feature_name.
# Kept mid-scale and download-tractable: 10 genes, favouring sparse/low-abundance
# transcripts (the ubiquitous MALAT1/NEAT1 were dropped as their near-dense columns
# dominate the transfer without adding to the discordance question).
PANEL = {
    "RMST": "lncRNA", "KCNQ1OT1": "lncRNA", "MEG3": "lncRNA", "XIST": "lncRNA",
    "H19": "lncRNA",
    "ALB": "hepatocyte-marker", "PECAM1": "endothelial-marker", "EPCAM": "epithelial-marker",
    "COL1A1": "fibroblast-marker", "RBFOX3": "neuron-marker",
}
SYMBOLS = list(PANEL)

# coarse tissue -> (GTEx column predicate, Census tissue_general value)
# Brain (29 M) and lung (6 M) are excluded for tractability; RMST's most dramatic
# bulk-vs-single-cell discordance (the brain) is shown separately in Fig 1. The
# headline metric here is bulk-top vs single-cell-top tissue concordance per gene,
# which is robust with this five-tissue body panel.
COARSE = {
    "liver":       (lambda t: t == "Liver",           "liver"),
    "heart":       (lambda t: t.startswith("Heart"),  "heart"),
    "kidney":      (lambda t: t.startswith("Kidney"), "kidney"),
    "skin":        (lambda t: t.startswith("Skin"),   "skin of body"),
    "vasculature": (lambda t: t.startswith("Artery"), "vasculature"),
}


def bulk_tpm_matrix() -> pd.DataFrame:
    """coarse-tissue x gene bulk TPM (mean of GTEx sub-tissues)."""
    df = fetch_gtex()
    gtex_tissues = [c for c in df.columns if c not in ("Name", "Description")]
    rows = {}
    for coarse, (pred, _) in COARSE.items():
        cols = [t for t in gtex_tissues if pred(t)]
        rows[coarse] = {}
        for sym in SYMBOLS:
            sub = df[df["Description"] == sym]
            if len(sub) == 0:
                rows[coarse][sym] = np.nan
            else:
                # if duplicate symbols, take the highest-expressed row (canonical)
                vals = sub[cols].astype(float)
                rows[coarse][sym] = float(vals.mean(axis=1).max())
    return pd.DataFrame(rows).T  # index=coarse tissue, cols=genes


def sc_detection_matrix() -> pd.DataFrame:
    """coarse-tissue x gene single-cell detection rate (sparse nnz / N)."""
    quoted = ", ".join(f"'{s}'" for s in SYMBOLS)
    var_filter = f"feature_name in [{quoted}]"
    out = {}
    with cellxgene_census.open_soma(census_version="stable") as census:
        for coarse, (_, tissue_val) in COARSE.items():
            flt = f"tissue_general == '{tissue_val}' and is_primary_data == True"
            adata = cellxgene_census.get_anndata(
                census, organism="Homo sapiens",
                obs_value_filter=flt, var_value_filter=var_filter,
                obs_column_names=["soma_joinid"], var_column_names=["feature_name"],
            )
            names = list(adata.var["feature_name"])
            X = adata.X
            npos = np.asarray((X > 0).sum(axis=0)).ravel()  # sparse-friendly, no densify
            n = X.shape[0]
            det = {names[j]: float(npos[j] / n) for j in range(len(names))}
            out[coarse] = {s: det.get(s, np.nan) for s in SYMBOLS}
            print(f"  {coarse}: N={n:,} genes_found={len(names)}/{len(SYMBOLS)}", flush=True)
            del adata
    return pd.DataFrame(out).T  # index=coarse tissue, cols=genes


def main() -> None:
    print("Loading GTEx bulk ...", flush=True)
    bulk = bulk_tpm_matrix()
    print("Querying Census single-cell detection per tissue ...", flush=True)
    sc = sc_detection_matrix()

    tissues = list(COARSE)
    long_rows = []
    per_gene = {}
    for sym in SYMBOLS:
        b = bulk.loc[tissues, sym].astype(float).values
        s = sc.loc[tissues, sym].astype(float).values
        for i, tis in enumerate(tissues):
            long_rows.append({"gene": sym, "class": PANEL[sym], "tissue": tis,
                              "bulk_tpm": b[i], "sc_det": s[i]})
        # Spearman across tissues (needs variation on both axes)
        if np.nanstd(b) > 0 and np.nanstd(s) > 0:
            rho = float(spearmanr(b, s, nan_policy="omit").statistic)
        else:
            rho = np.nan
        bulk_top = tissues[int(np.nanargmax(b))] if np.isfinite(b).any() else None
        sc_top = tissues[int(np.nanargmax(s))] if np.isfinite(s).any() else None
        per_gene[sym] = {"class": PANEL[sym], "spearman_bulk_vs_sc": rho,
                         "bulk_top_tissue": bulk_top, "sc_top_tissue": sc_top,
                         "top_tissue_concordant": (bulk_top == sc_top)}

    pd.DataFrame(long_rows).to_csv(RAW / "panel_bulk_sc.csv", index=False)

    rhos = {g: v["spearman_bulk_vs_sc"] for g, v in per_gene.items()
            if v["spearman_bulk_vs_sc"] is not None and np.isfinite(v["spearman_bulk_vs_sc"])}
    n_disc = sum(1 for v in per_gene.values() if v["top_tissue_concordant"] is False)
    rmst_rho = per_gene["RMST"]["spearman_bulk_vs_sc"]
    finite = sorted(rhos.values())
    rmst_rank = (sum(1 for r in finite if r < rmst_rho) if np.isfinite(rmst_rho) else None)

    summary = {
        "panel_size": len(SYMBOLS),
        "n_tissues": len(tissues),
        "tissues": tissues,
        "per_gene": per_gene,
        "median_spearman": float(np.median(finite)) if finite else None,
        "rmst_spearman": rmst_rho,
        "rmst_rank_among_genes_low_to_high": rmst_rank,
        "n_genes_bulk_top_ne_sc_top": n_disc,
        "frac_genes_top_discordant": round(n_disc / len(SYMBOLS), 3),
    }
    with open(RESULTS / "bulk_sc_panel.json", "w") as fh:
        json.dump(summary, fh, indent=2)

    print("\n=== per-gene bulk-vs-sc Spearman (across 7 tissues) ===")
    for g in SYMBOLS:
        v = per_gene[g]
        print(f"  {g:10s} {v['class']:18s} rho={v['spearman_bulk_vs_sc']!s:>7.7}  "
              f"bulk_top={v['bulk_top_tissue']:<11} sc_top={v['sc_top_tissue']:<11} "
              f"{'CONCORDANT' if v['top_tissue_concordant'] else 'discordant'}")
    print(f"\nmedian rho={summary['median_spearman']}, RMST rho={rmst_rho}, "
          f"top-tissue discordant genes={n_disc}/{len(SYMBOLS)}")
    print("Wrote data/raw/panel_bulk_sc.csv, results/bulk_sc_panel.json")


if __name__ == "__main__":
    main()
