# tests/test_markers.py
# TDD: written BEFORE rmstcoo/markers.py exists.
import pytest
from rmstcoo.markers import CELL_CLASS_MARKERS, classify_lineage


# ---------------------------------------------------------------------------
# CELL_CLASS_MARKERS structure tests
# ---------------------------------------------------------------------------

class TestCellClassMarkersStructure:
    EXPECTED_LINEAGES = {
        "fibroblast/mesenchymal",
        "endothelial",
        "epithelial/parenchymal",
        "immune",
        "neural",
        "hepatocyte",
    }

    def test_all_lineages_present(self):
        assert set(CELL_CLASS_MARKERS.keys()) == self.EXPECTED_LINEAGES

    def test_each_lineage_has_nonempty_list(self):
        for lineage, markers in CELL_CLASS_MARKERS.items():
            assert isinstance(markers, list), f"{lineage}: expected list"
            assert len(markers) > 0, f"{lineage}: empty marker list"

    def test_canonical_markers_present(self):
        fb = CELL_CLASS_MARKERS["fibroblast/mesenchymal"]
        for g in ["COL1A1", "ACTA2", "PDGFRB", "DCN"]:
            assert g in fb, f"Expected {g} in fibroblast/mesenchymal markers"

        endo = CELL_CLASS_MARKERS["endothelial"]
        for g in ["PECAM1", "CDH5", "VWF", "KDR"]:
            assert g in endo

        hep = CELL_CLASS_MARKERS["hepatocyte"]
        for g in ["ALB", "APOA1", "TTR"]:
            assert g in hep

        epi = CELL_CLASS_MARKERS["epithelial/parenchymal"]
        for g in ["EPCAM", "KRT8", "KRT18"]:
            assert g in epi

        imm = CELL_CLASS_MARKERS["immune"]
        for g in ["PTPRC", "CD3E", "LYZ"]:
            assert g in imm

        neu = CELL_CLASS_MARKERS["neural"]
        for g in ["RBFOX3", "MAP2", "SOX2"]:
            assert g in neu


# ---------------------------------------------------------------------------
# classify_lineage — required precedence cases (from spec)
# ---------------------------------------------------------------------------

class TestClassifyLineagePrecedence:
    """All cases from the task specification."""

    def test_hepatocyte_beats_generic_epithelial(self):
        assert classify_lineage("hepatocyte") == "hepatocyte"

    def test_liver_sinusoidal_endothelial(self):
        assert classify_lineage("Liver sinusoidal endothelial cell") == "endothelial"

    def test_hepatic_stellate_cell(self):
        assert classify_lineage("Hepatic stellate cell") == "fibroblast/mesenchymal"

    def test_cardiac_muscle_cell(self):
        assert classify_lineage("cardiac muscle cell") == "epithelial/parenchymal"

    def test_kupffer_cell(self):
        assert classify_lineage("Kupffer cell") == "immune"

    def test_pulmonary_alveolar_type2(self):
        assert classify_lineage("pulmonary alveolar type 2 cell") == "epithelial/parenchymal"

    def test_neuron(self):
        assert classify_lineage("neuron") == "neural"

    def test_unknown_label(self):
        assert classify_lineage("some unknown label") == "other"


# ---------------------------------------------------------------------------
# classify_lineage — additional coverage
# ---------------------------------------------------------------------------

class TestClassifyLineageAdditional:
    """Extra cases to verify keyword breadth and case-insensitivity."""

    # Case-insensitivity
    def test_case_insensitive_fibroblast(self):
        assert classify_lineage("FIBROBLAST") == "fibroblast/mesenchymal"

    def test_case_insensitive_endothelial(self):
        assert classify_lineage("Endothelial Cell") == "endothelial"

    # fibroblast/mesenchymal keywords
    def test_myofibroblast(self):
        assert classify_lineage("myofibroblast") == "fibroblast/mesenchymal"

    def test_stellate_alone(self):
        assert classify_lineage("stellate cell") == "fibroblast/mesenchymal"

    def test_mesenchymal(self):
        assert classify_lineage("mesenchymal stem cell") == "fibroblast/mesenchymal"

    def test_pericyte(self):
        assert classify_lineage("pericyte") == "fibroblast/mesenchymal"

    def test_smooth_muscle(self):
        assert classify_lineage("smooth muscle cell") == "fibroblast/mesenchymal"

    # endothelial
    def test_capillary_endothelial(self):
        assert classify_lineage("capillary endothelial cell") == "endothelial"

    def test_endocard(self):
        assert classify_lineage("endocardial cell") == "endothelial"

    # epithelial/parenchymal
    def test_epithelial(self):
        assert classify_lineage("epithelial cell") == "epithelial/parenchymal"

    def test_basal_cell(self):
        assert classify_lineage("basal cell") == "epithelial/parenchymal"

    def test_goblet(self):
        assert classify_lineage("goblet cell") == "epithelial/parenchymal"

    def test_ciliated(self):
        assert classify_lineage("ciliated cell") == "epithelial/parenchymal"

    def test_club_cell(self):
        assert classify_lineage("club cell") == "epithelial/parenchymal"

    def test_cardiomyocyte(self):
        assert classify_lineage("cardiomyocyte") == "epithelial/parenchymal"

    def test_secretory_cell(self):
        assert classify_lineage("secretory cell") == "epithelial/parenchymal"

    def test_cholangiocyte(self):
        assert classify_lineage("cholangiocyte") == "epithelial/parenchymal"

    def test_intrahepatic_cholangiocyte(self):
        assert classify_lineage("intrahepatic cholangiocyte") == "epithelial/parenchymal"

    def test_hepatoblast_is_epithelial_not_hepatocyte(self):
        # hepatoblast is the bipotent progenitor; must NOT be counted as a mature hepatocyte
        assert classify_lineage("hepatoblast") == "epithelial/parenchymal"

    # immune (labels the \bnk-cell\b regex / substring set previously missed)
    def test_natural_killer_cell(self):
        assert classify_lineage("natural killer cell") == "immune"

    def test_mononuclear_phagocyte(self):
        assert classify_lineage("mononuclear phagocyte") == "immune"

    # hepatocyte
    def test_hepatocyte_prefix(self):
        assert classify_lineage("Hepatocyte") == "hepatocyte"

    def test_midzonal_hepatocyte_still_hepatocyte(self):
        # hepatocyte precedence must still win over the new epithelial cholangiocyte rule
        assert classify_lineage("midzonal region hepatocyte") == "hepatocyte"

    # neural
    def test_astrocyte(self):
        assert classify_lineage("astrocyte") == "neural"

    def test_oligodendrocyte(self):
        assert classify_lineage("oligodendrocyte") == "neural"

    def test_glial_cell(self):
        assert classify_lineage("glial cell") == "neural"

    # immune
    def test_t_cell(self):
        assert classify_lineage("T cell") == "immune"

    def test_b_cell(self):
        assert classify_lineage("B cell") == "immune"

    def test_macrophage(self):
        assert classify_lineage("macrophage") == "immune"

    def test_nk_cell(self):
        assert classify_lineage("NK cell") == "immune"

    def test_dendritic(self):
        assert classify_lineage("dendritic cell") == "immune"

    def test_plasma_cell(self):
        assert classify_lineage("plasma cell") == "immune"

    def test_mast_cell(self):
        assert classify_lineage("mast cell") == "immune"

    def test_neutrophil(self):
        assert classify_lineage("neutrophil") == "immune"

    # other
    def test_empty_string(self):
        assert classify_lineage("") == "other"

    def test_numeric_string(self):
        assert classify_lineage("cluster 5") == "other"
