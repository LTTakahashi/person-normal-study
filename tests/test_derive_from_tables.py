"""scripts/derive_from_tables.py: the crossing rule, and agreement with the committed table.

Reads committed aggregate result tables only; no participant data.
"""
import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("derive_from_tables", ROOT / "scripts" / "derive_from_tables.py")
dft = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dft)


def curve(values):
    return pd.DataFrame({"gap": np.arange(1, len(values) + 1), "r": values})


def test_first_below_needs_four_consecutive_gaps():
    # one dip below 0.5 at gap 3 does not count; the run starting at gap 6 does
    d = curve([0.8, 0.6, 0.45, 0.55, 0.52, 0.49, 0.48, 0.47, 0.46, 0.40])
    assert dft.first_below(d, "r") == 6.0


def test_first_below_is_nan_when_the_curve_stays_above():
    assert np.isnan(dft.first_below(curve([0.9, 0.8, 0.7, 0.6, 0.55]), "r"))


def test_first_below_ignores_row_order():
    d = curve([0.7, 0.4, 0.4, 0.4, 0.4]).sample(frac=1, random_state=0)
    assert dft.first_below(d, "r") == 2.0


def test_half_is_the_break_even_retest():
    """Var(x_t - x_old) = 2 s^2 (1 - r) exceeds Var(x_t - mean) = s^2 exactly when r < 0.5."""
    rng = np.random.default_rng(0)
    for r, noisier in ((0.3, True), (0.7, False)):
        x = rng.multivariate_normal([0, 0], [[1, r], [r, 1]], size=200_000)
        assert bool(np.var(x[:, 1] - x[:, 0]) > np.var(x[:, 1])) == noisier


def test_committed_table_is_reproduced(tmp_path):
    saved = ROOT / "results" / "derived" / "derived_from_tables.csv"
    if not saved.exists():
        pytest.skip("derived table not present")
    out = tmp_path / "derived.csv"
    assert dft.main(["--results", str(ROOT / "results"), "--out", str(out)]) == 0
    assert out.read_bytes() == saved.read_bytes()


def test_headroom_rows_are_ordered():
    saved = ROOT / "results" / "derived" / "derived_from_tables.csv"
    if not saved.exists():
        pytest.skip("derived table not present")
    d = pd.read_csv(saved)
    h = d[d["block"] == "headroom"].set_index("quantity")["estimate"]
    assert h["R2, forecast from past answers (model-implied)"] < h["R2 ceiling, last week's true state known (forecast)"] \
        < h["R2 ceiling, this week's true state known (nowcast)"] < 1
