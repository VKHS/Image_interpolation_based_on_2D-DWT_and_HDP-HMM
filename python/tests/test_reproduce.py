"""The reproduction check itself: how two tables are compared, and that no stored result is left without a check (docs/19)."""

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python" / "scripts"))
pd = pytest.importorskip("pandas")
reproduce = pytest.importorskip("reproduce")


def test_values_are_compared_as_they_were_stored():
    exact = np.array([1.23456789012, -4.2e-136, 0.0, np.nan, 7.0])
    stored = np.array([float(f"{v:.7g}") for v in exact])
    assert reproduce.compare_values(exact, stored) == (5, 5, 0.0)      # rounding to the digits of the file is no difference
    n, same, worst = reproduce.compare_values(exact * [1.001, 1, 1, 1, 1], stored)
    assert (n, same) == (5, 4) and worst == pytest.approx(1e-3 * 1.23456789 / 1.234568, rel=1e-3)
    assert reproduce.compare_values(np.array([1.0, np.nan]), np.array([1.0, 2.0]))[2] == np.inf    # missing on one side only
    assert reproduce.compare_values(["a", "b"], ["a", "c"]) == (2, 1, np.inf)


def test_a_changed_table_is_noticed():
    file = "stochastic/chain_ridge.csv"
    t = reproduce.read_table(ROOT / "results" / file, file)
    r = reproduce.compare_table(t.iloc[[4, 1]], file)
    assert r["rows"] == 2 and r["identical"] == r["values"] and r["deviation"] == 0
    t.loc[1, "p_one_block"] *= 1.0001
    assert reproduce.compare_table(t.iloc[[4, 1]], file)["deviation"] > reproduce.TOLERANCE
    with pytest.raises(ValueError, match="no stored row"):
        reproduce.compare_table(t.assign(J=t.J + 1000).iloc[[0]], file)


def test_every_stored_result_has_been_recomputed():
    done = pd.read_csv(ROOT / "results" / "reproduction_check.csv")
    assert {f for f in reproduce.KEYS if not f.startswith("benchmark/")} <= set(done.file)       # a new result needs a check
    assert set(done.check) == {name for name, _, _ in reproduce.CHECKS}
    assert (done.deviation <= reproduce.TOLERANCE).all()
