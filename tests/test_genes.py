from rmstcoo.genes import GENES


def test_human_rmst_id_present():
    g = GENES["human"]["RMST"]
    assert g["symbol"] == "RMST"
    assert g["ensembl"].startswith("ENSG")
    assert isinstance(g["aliases"], list) and "NCRMS" in g["aliases"]


def test_human_kcnq1ot1_present():
    assert GENES["human"]["KCNQ1OT1"]["ensembl"].startswith("ENSG")


def test_mouse_orthologs_present():
    assert GENES["mouse"]["Rmst"]["ensembl"].startswith("ENSMUSG") or \
           GENES["mouse"]["Rmst"]["ensembl"] == "UNRESOLVED"
