# rmstcoo/markers.py
"""
Coarse-lineage classification for Census cell_type strings.

CELL_CLASS_MARKERS  – canonical marker genes per lineage (for downstream sanity checks).
classify_lineage()  – maps a fine-grained cell_type label to one of seven coarse classes.

Precedence order (first match wins):
  1. hepatocyte       – must beat generic epithelial (e.g. "hepatocyte" is also a cell/tissue)
  2. immune           – kupffer cell contains "kupffer" but NOT generic words; checked early
                        so immune-specific terms win over any accidental overlap
  3. neural           – checked before epithelial to prevent hypothetical overlap
  4. endothelial      – before fibroblast/mesenchymal (e.g. endocardial before cardiac overlap)
  5. fibroblast/mesenchymal
  6. epithelial/parenchymal  – widest parenchymal bucket; checked after more specific classes
  7. other            – fallback

Matching strategy:
  Most keywords use plain substring matching (fast, sufficient for unambiguous stems).
  A small set of short tokens that are prone to false substring hits ("t cell", "b cell",
  "nk", "mast ") use regex word-boundary matching to avoid e.g. "goblet cell" → "t cell"
  or "club cell" → "b cell".
"""

from __future__ import annotations
import re

# ---------------------------------------------------------------------------
# Canonical marker gene symbols per coarse lineage
# (used for downstream sanity / enrichment checks; not exhaustive)
# ---------------------------------------------------------------------------

CELL_CLASS_MARKERS: dict[str, list[str]] = {
    "fibroblast/mesenchymal": ["COL1A1", "ACTA2", "PDGFRB", "DCN", "VIM", "FN1"],
    "endothelial":            ["PECAM1", "CDH5", "VWF", "KDR", "ICAM1", "TEK"],
    "epithelial/parenchymal": ["EPCAM", "KRT8", "KRT18", "KRT19", "CDH1", "MUC1"],
    "hepatocyte":             ["ALB", "APOA1", "TTR", "CYP3A4", "HNF4A", "ASGR1"],
    "immune":                 ["PTPRC", "CD3E", "LYZ", "CD68", "ITGAM", "NKG7"],
    "neural":                 ["RBFOX3", "MAP2", "SOX2", "TUBB3", "GFAP", "MBP"],
}

# ---------------------------------------------------------------------------
# Keyword rules per lineage
# ---------------------------------------------------------------------------
# Each rule is either:
#   ("substr", keyword)  – plain case-insensitive substring match
#   ("regex", pattern)   – compiled regex applied to the lowercased label
#
# Short tokens prone to false substring hits (e.g. "t cell" inside "goblet cell",
# "b cell" inside "club cell") use regex word-boundary patterns.
# ---------------------------------------------------------------------------

def _r(pat: str) -> re.Pattern[str]:
    return re.compile(pat, re.IGNORECASE)


_RULES: list[tuple[str, list[tuple[str, object]]]] = [
    # 1. hepatocyte – must beat generic epithelial
    ("hepatocyte", [
        ("substr", "hepatocyte"),
    ]),

    # 2. immune – checked early; some terms need word boundaries to avoid
    #    false positives (e.g. "t cell" in "goblet cell").
    ("immune", [
        ("regex",  _r(r"\bt\s+cell")),          # "T cell" / "t cell" — not "goblet cell"
        ("regex",  _r(r"\bb\s+cell")),           # "B cell" — not "club cell"
        ("regex",  _r(r"\bnk[\s\-]cell")),       # "NK cell" / "NK-cell"
        ("regex",  _r(r"\bmast\s+cell")),        # "mast cell" — not "mast" prefix alone
        ("substr", "macrophage"),
        ("substr", "monocyte"),
        ("substr", "myeloid"),
        ("substr", "dendritic"),
        ("substr", "lymph"),
        ("substr", "neutrophil"),
        ("substr", "leukocyte"),
        ("substr", "plasma cell"),
        ("substr", "kupffer"),
        ("substr", "natural killer"),       # "natural killer cell" (the \bnk-cell\b regex misses this)
        ("substr", "phagocyte"),            # e.g. "mononuclear phagocyte"
    ]),

    # 3. neural
    ("neural", [
        ("substr", "neuron"),
        ("substr", "neural"),
        ("substr", "glia"),
        ("substr", "astrocyte"),
        ("substr", "oligodendrocyte"),
    ]),

    # 4. endothelial
    ("endothelial", [
        ("substr", "endothel"),
        ("substr", "endocard"),
        ("substr", "capillary"),
    ]),

    # 5. fibroblast/mesenchymal
    ("fibroblast/mesenchymal", [
        ("substr", "fibroblast"),
        ("substr", "myofibroblast"),
        ("substr", "stellate"),
        ("substr", "mesenchym"),
        ("substr", "mesothel"),
        ("substr", "pericyte"),
        ("substr", "smooth muscle"),
    ]),

    # 6. epithelial/parenchymal – widest bucket, last specific class
    ("epithelial/parenchymal", [
        ("substr", "epitheli"),
        ("substr", "cholangiocyte"),        # biliary epithelial cells (incl. "intrahepatic cholangiocyte")
        ("substr", "hepatoblast"),          # bipotent hepatic progenitor (epithelial); NOT a mature hepatocyte
        ("substr", "alveolar"),
        ("substr", "basal cell"),
        ("substr", "secretory"),
        ("substr", "secreting"),
        ("substr", "ciliated"),
        ("substr", "club cell"),
        ("substr", "goblet"),
        ("substr", "cardiomyocyte"),
        ("substr", "cardiac muscle"),
    ]),
]


def classify_lineage(cell_type_label: str) -> str:
    """Return the coarse lineage for *cell_type_label*.

    Parameters
    ----------
    cell_type_label:
        A Census ``cell_type`` ontology string (free-form, any case).

    Returns
    -------
    str
        One of ``"fibroblast/mesenchymal"``, ``"endothelial"``,
        ``"epithelial/parenchymal"``, ``"immune"``, ``"neural"``,
        ``"hepatocyte"``, or ``"other"``.

    Notes
    -----
    Matching is case-insensitive (substring or regex).
    Precedence is determined by the order in ``_RULES`` (first match wins);
    see module docstring for rationale.
    """
    lower = cell_type_label.lower()
    for lineage, rules in _RULES:
        for kind, pat in rules:
            if kind == "substr":
                if pat in lower:         # type: ignore[operator]
                    return lineage
            else:  # "regex"
                if pat.search(lower):    # type: ignore[union-attr]
                    return lineage
    return "other"
