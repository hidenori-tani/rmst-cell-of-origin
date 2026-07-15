import pandas as pd
from rmstcoo.c0_brain import is_neural, brain_summary


def test_is_neural():
    assert is_neural("neuron")
    assert is_neural("L2/3 intratelencephalic projecting glutamatergic neuron")
    assert is_neural("astrocyte")
    assert is_neural("oligodendrocyte")
    assert not is_neural("fibroblast")
    assert not is_neural("hepatocyte")


def test_brain_summary():
    df = pd.DataFrame({
        "cell_type": ["neuron", "astrocyte", "oligodendrocyte", "endothelial cell"],
        "det_rate": [0.35, 0.31, 0.02, 0.01],
        "n_pos": [350, 310, 20, 5],
        "n_total": [1000, 1000, 1000, 500],
    })
    s = brain_summary(df, min_pos=10)
    assert s["total_cells"] == 3500
    assert s["total_rmst_pos"] == 685
    assert s["neuron_det"] == 0.35
    # neural lineage = neuron+astrocyte+oligo: (350+310+20)/3000
    assert abs(s["neural_lineage_det"] - (680 / 3000)) < 1e-3
    assert s["max_neural_subtype_det"] == 0.35   # neuron highest among neural with n_pos>=10
    assert s["top_celltypes"][0]["cell_type"] == "neuron"
