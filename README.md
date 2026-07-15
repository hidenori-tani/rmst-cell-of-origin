# A single-cell cell-of-origin audit of the lncRNA RMST

Analysis code for the study **"A single-cell cell-of-origin audit of the lncRNA
*RMST*: bulk expression under-represents its broad neural expression and
over-attributes a liver biomarker"** (Hidenori Tani; *Functional & Integrative
Genomics*).

The study resolves the paradox that *RMST* is described as brain-specific
(Tani, *J. Biochem.* 2025, mvae083) yet was reported as a chronic-liver-disease
biomarker (Yokoyama et al., *IJMS* 2024). Using GTEx bulk data and >40 million
single cells/nuclei from the CZ CELLxGENE Discover Census, it shows that bulk
expression misrepresents *RMST*'s location in both directions — under-representing
its broad neural presence and over-attributing an unattributable liver biomarker —
via an exact **source-decomposition** of bulk change into compositional and
cell-intrinsic terms.

- **Author:** Hidenori Tani — Yokohama University of Pharmacy — ORCID 0000-0001-6390-4136
- **Data:** public only — GTEx v8 (https://gtexportal.org) and the CZ CELLxGENE
  Discover Census, "stable" release 2025-11-08 (https://chanzuckerberg.github.io/cellxgene-census/).
  No new data were generated.
- Every reported value is written to a single deterministic results store
  (`results/values.json`); figures are generated from that store. Dataset
  accessions are pinned in `docs/MANIFEST.md`.

## Environment

`cellxgene-census` / `tiledbsoma` require Python `<3.13`. Use a Python 3.12 venv:

```bash
python3.12 -m venv .venv312
.venv312/bin/pip install -r requirements.txt
```

Pure-logic tests (decomposition, results store, classifier) run under any
Python ≥3.11 with pandas/numpy/pytest.

## Reproduce

```bash
PYTHONPATH=. .venv312/bin/python -m pytest tests/ -q          # unit tests
PYTHONPATH=. .venv312/bin/python rmstcoo/fetch_gtex.py        # GTEx bulk baseline
PYTHONPATH=. .venv312/bin/python rmstcoo/c1_gtex_baseline.py  # C1 bulk baseline
PYTHONPATH=. .venv312/bin/python rmstcoo/fetch_census.py liver  # single-cell detectability probe
# C2..C6: carrier map, heart decomposition, tissue-dependence, KCNQ1OT1 control, liver cautionary
PYTHONPATH=. .venv312/bin/python rmstcoo/c7_summary_tables.py   # survey composition (Table S2)
PYTHONPATH=. .venv312/bin/python rmstcoo/c8_assay_confound.py   # assay/platform stratification (Table S3)
PYTHONPATH=. .venv312/bin/python rmstcoo/c9_bulk_sc_panel.py    # bulk-vs-single-cell gene panel (Table S4)
PYTHONPATH=. .venv312/bin/python figures/make_figures.py       # figures from the results store
```

Raw single-cell/bulk downloads are not redistributed here; the `fetch_*`/`build_*`
scripts regenerate them from the public GTEx and CZ CELLxGENE Census sources above.

## License

MIT — see `LICENSE`.
