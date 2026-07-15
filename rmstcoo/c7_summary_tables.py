# rmstcoo/c7_summary_tables.py
"""
Revision analysis (addresses Reviewer 1, Major point 1):
Build dataset-distribution summary tables from the cached per-cell-type
detection CSVs, so readers can assess the breadth and validity of the survey.

Outputs (results/summary_tables/):
  tableA_tissue_summary.tsv   - per tissue: #cell types, #cells, RMST+ vs RMST-,
                                 overall detection, #lineages detected, dominant lineage
  tableB_lineage_by_tissue.tsv- per (tissue x coarse lineage): #cells, RMST+ vs RMST-,
                                 detection rate, share of the tissue's RMST+ pool
  summary_tables.md           - both tables rendered for the Supplementary file

Inputs (data/raw/, all deterministic caches from the Census probes):
  carrier_celltype_detection.csv   (6 non-brain tissues; per cell_type det_rate/n_pos/n_total)
  brain_celltype_detection.csv     (brain; per cell_type)
Every number is a re-aggregation of those caches; no new Census query is made here.
Run: PYTHONPATH=. python3 rmstcoo/c7_summary_tables.py
"""
from __future__ import annotations
import pathlib
import pandas as pd

from rmstcoo.markers import classify_lineage

ROOT = pathlib.Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "results" / "summary_tables"

def _md_table(df: pd.DataFrame) -> str:
    cols = list(df.columns)
    head = "| " + " | ".join(cols) + " |"
    sep = "| " + " | ".join("---" for _ in cols) + " |"
    body = "\n".join(
        "| " + " | ".join(str(v) for v in row) + " |"
        for row in df.itertuples(index=False, name=None)
    )
    return "\n".join([head, sep, body])


LINEAGE_ORDER = [
    "fibroblast/mesenchymal",
    "epithelial/parenchymal",
    "endothelial",
    "immune",
    "neural",
    "hepatocyte",
    "other",
]


def _load(csv_name: str) -> pd.DataFrame:
    df = pd.read_csv(RAW / csv_name)
    # n_pos = RMST-positive cells; n_total = cells surveyed for that cell_type
    df["n_pos"] = df["n_pos"].astype(int)
    df["n_total"] = df["n_total"].astype(int)
    df["lineage"] = df["cell_type"].map(classify_lineage)
    return df


def table_A(carrier: pd.DataFrame, brain: pd.DataFrame) -> pd.DataFrame:
    rows = []
    frames = [("brain", brain)] + [(t, g) for t, g in carrier.groupby("tissue", observed=True)]
    for tissue, g in frames:
        n_cells = int(g["n_total"].sum())
        n_pos = int(g["n_pos"].sum())
        n_types = int((g["n_total"] > 0).sum())
        # lineages with >=1 RMST+ cell
        lin = g.groupby("lineage", observed=True)["n_pos"].sum()
        n_lin_detected = int((lin > 0).sum())
        # dominant lineage by RMST+ count (only meaningful when any positive)
        dominant = lin.sort_values(ascending=False).index[0] if n_pos > 0 else "n/a"
        rows.append({
            "tissue": tissue,
            "n_cell_types": n_types,
            "n_cells_surveyed": n_cells,
            "n_RMST_pos": n_pos,
            "n_RMST_neg": n_cells - n_pos,
            "overall_det_rate": round(n_pos / n_cells, 6) if n_cells else 0.0,
            "n_lineages_with_detection": n_lin_detected,
            "dominant_lineage_by_RMSTpos": dominant,
        })
    out = pd.DataFrame(rows).sort_values("n_cells_surveyed", ascending=False)
    return out


def table_B(carrier: pd.DataFrame, brain: pd.DataFrame) -> pd.DataFrame:
    both = pd.concat([
        brain.assign(tissue="brain"),
        carrier,
    ], ignore_index=True)
    grp = both.groupby(["tissue", "lineage"], observed=True).agg(
        n_cells=("n_total", "sum"),
        n_RMST_pos=("n_pos", "sum"),
    ).reset_index()
    grp["n_RMST_neg"] = grp["n_cells"] - grp["n_RMST_pos"]
    grp["det_rate"] = (grp["n_RMST_pos"] / grp["n_cells"]).round(6)
    # share of the tissue's RMST+ pool carried by this lineage
    pos_by_tissue = grp.groupby("tissue")["n_RMST_pos"].transform("sum")
    grp["share_of_tissue_RMSTpos"] = (grp["n_RMST_pos"] / pos_by_tissue.where(pos_by_tissue > 0)).round(4)
    # order rows: tissue by size, lineage by canonical order
    grp["_lin_ord"] = grp["lineage"].map({l: i for i, l in enumerate(LINEAGE_ORDER)}).fillna(99)
    tissue_size = grp.groupby("tissue")["n_cells"].transform("sum")
    grp["_tis_ord"] = -tissue_size
    grp = grp.sort_values(["_tis_ord", "_lin_ord"]).drop(columns=["_lin_ord", "_tis_ord"])
    return grp


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    carrier = _load("carrier_celltype_detection.csv")
    brain = _load("brain_celltype_detection.csv")

    A = table_A(carrier, brain)
    B = table_B(carrier, brain)

    A.to_csv(OUT / "tableA_tissue_summary.tsv", sep="\t", index=False)
    B.to_csv(OUT / "tableB_lineage_by_tissue.tsv", sep="\t", index=False)

    with open(OUT / "summary_tables.md", "w") as fh:
        fh.write("## Supplementary Table S2 — Survey composition and RMST detection\n\n")
        fh.write("### S2a. Per-tissue summary\n\n")
        fh.write(_md_table(A))
        fh.write("\n\n### S2b. Coarse lineage x tissue\n\n")
        fh.write(_md_table(B))
        fh.write("\n")

    # console summary for the operator
    print("=== Table A: per-tissue summary ===")
    print(A.to_string(index=False))
    print("\n=== Table B: lineage x tissue (head) ===")
    print(B.to_string(index=False))
    print(f"\nWrote: {OUT}/tableA_tissue_summary.tsv, tableB_lineage_by_tissue.tsv, summary_tables.md")


if __name__ == "__main__":
    main()
