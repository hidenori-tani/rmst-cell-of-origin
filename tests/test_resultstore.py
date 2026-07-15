from rmstcoo import resultstore
from rmstcoo.resultstore import put, get


def test_roundtrip(tmp_path, monkeypatch):
    monkeypatch.setattr(resultstore, "PATH", str(tmp_path / "values.json"))
    put("c1.brain_specificity_index", 0.93)
    assert get("c1.brain_specificity_index") == 0.93


def test_missing_key_raises(tmp_path, monkeypatch):
    monkeypatch.setattr(resultstore, "PATH", str(tmp_path / "values.json"))
    put("a.b", 1)
    try:
        get("a.zzz")
        assert False, "expected KeyError"
    except KeyError:
        pass
