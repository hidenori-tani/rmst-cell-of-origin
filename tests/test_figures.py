"""
tests/test_figures.py — Smoke test: call make_all() and verify all 5 PNGs are written.
"""

import os
import pytest


def test_make_all_writes_five_pngs():
    """make_all() must produce Fig1.png .. Fig5.png, each non-empty."""
    # Import here so conftest sys.path manipulation is already in effect
    from figures.make_figures import make_all  # noqa: PLC0415

    make_all()

    figures_dir = os.path.join(os.path.dirname(__file__), "..", "figures")
    for i in range(1, 6):
        path = os.path.join(figures_dir, f"Fig{i}.png")
        assert os.path.exists(path), f"Fig{i}.png does not exist"
        assert os.path.getsize(path) > 0, f"Fig{i}.png is empty"
