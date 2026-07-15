import pandas as pd
from rmstcoo.c6b_liver_controls import liver_controls


def _df():
    # 4 nuclei (2 disease, 2 normal) + 1 cell. NEAT1 detected widely; RMST only in a normal nucleus.
    return pd.DataFrame({
        "suspension_type": ["nucleus", "nucleus", "nucleus", "nucleus", "cell"],
        "is_disease":      [True,      True,      False,     False,     True],
        "RMST_raw":        [0,         0,         3,         0,         1],
        "NEAT1_raw":       [5,         2,         4,         1,         0],
        "MALAT1_raw":      [10,        0,         8,         3,         2],
    })


def test_rmst_absent_in_diseased_nuclei_but_neat1_present():
    r = liver_controls(_df())["per_gene"]
    assert r["RMST"]["diseased_nuclei_pos"] == 0
    assert r["NEAT1"]["diseased_nuclei_pos"] == 2          # both disease nuclei NEAT1+
    assert r["NEAT1"]["diseased_nuclei_total"] == 2


def test_liver_pos_counts():
    r = liver_controls(_df())["per_gene"]
    assert r["RMST"]["liver_pos"] == 2                     # one normal nucleus + one cell
    assert r["MALAT1"]["liver_pos"] == 4


def test_rmst_umi2():
    out = liver_controls(_df())
    assert out["rmst_liver_umi2_count"] == 1               # only the RMST_raw==3 cell
