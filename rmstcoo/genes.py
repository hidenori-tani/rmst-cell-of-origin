# rmstcoo/genes.py
# Ensembl IDs VERIFIED live via rest.ensembl.org on 2026-06-09 (see docs/STATUS.md).
GENES = {
    "human": {
        "RMST":     {"symbol": "RMST",     "ensembl": "ENSG00000255794", "aliases": ["NCRMS", "LINC00054"]},
        "KCNQ1OT1": {"symbol": "KCNQ1OT1", "ensembl": "ENSG00000269821", "aliases": ["LIT1", "KvDMR1"]},
    },
    "mouse": {
        # Mouse Rmst IS annotated (lncRNA, chr10) -> gate G3 viable.
        "Rmst":     {"symbol": "Rmst",     "ensembl": "ENSMUSG00000112117", "aliases": []},
        "Kcnq1ot1": {"symbol": "Kcnq1ot1", "ensembl": "ENSMUSG00000101609", "aliases": []},
    },
}
