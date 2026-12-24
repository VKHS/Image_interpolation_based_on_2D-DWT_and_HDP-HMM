"""MCMC diagnostics: autocorrelation, integrated autocorrelation time, ESS, split R-hat, co-assignment."""

import numpy as np

from dwt_hdphmm.diagnostics import (autocorr, coassignment, ess, integrated_autocorr_time, rank_normalize,
                                    split_rhat, summarize)
from dwt_hdphmm.rng import PortableRNG


def ar1(phi: float, n: int, seed: int) -> np.ndarray:
    z = PortableRNG(seed).normal(n)
    x = np.empty(n)
    x[0] = z[0] / np.sqrt(1 - phi * phi)
    for i in range(1, n):
        x[i] = phi * x[i - 1] + z[i]
    return x


def test_autocorr_of_ar1_is_geometric():
    phi = 0.8
    rho = autocorr(ar1(phi, 40000, 1), 5)
    np.testing.assert_allclose(rho, phi ** np.arange(6), atol=0.03)
    assert abs(rho[0] - 1.0) < 1e-12


def test_iat_of_ar1_matches_theory():
    for phi in (0.0, 0.5, 0.9):
        tau = integrated_autocorr_time(ar1(phi, 40000, 2))
        theory = (1 + phi) / (1 - phi)
        assert abs(tau - theory) < 0.15 * theory


def test_ess_counts_independent_draws():
    x = PortableRNG(3).normal(8000).reshape(4, 2000)
    assert 6500 < ess(x) < 9500
    y = np.array([ar1(0.9, 2000, 10 + i) for i in range(4)])
    assert ess(y) < 0.15 * y.size                # tau ~ 19 -> ESS ~ 420 of 8,000


def test_split_rhat_detects_disagreeing_chains():
    x = PortableRNG(4).normal(4000).reshape(4, 1000)
    assert abs(split_rhat(x) - 1.0) < 0.01
    shifted = x + np.array([0.0, 0.0, 0.0, 1.0])[:, None]
    assert split_rhat(shifted) > 1.1
    trend = x + np.linspace(0, 3, 1000)[None, :]  # within-chain drift: caught by splitting
    assert split_rhat(trend) > 1.1


def test_rank_normalisation_is_monotone_and_handles_ties():
    x = np.array([[3.0, 1.0, 2.0, 2.0]])
    z = rank_normalize(x)
    assert z[0, 1] < z[0, 2] == z[0, 3] < z[0, 0]
    np.testing.assert_allclose(z.mean(), 0.0, atol=1e-12)


def test_coassignment_is_label_invariant():
    paths = np.array([[0, 0, 1], [1, 1, 0], [2, 2, 2], [0, 1, 1]])
    P = coassignment(paths)
    np.testing.assert_allclose(np.diag(P), 1.0)
    np.testing.assert_allclose(P, P.T)
    assert P[0, 1] == 0.75 and P[0, 2] == 0.25 and P[1, 2] == 0.5
    np.testing.assert_allclose(coassignment((paths + 5) % 7), P)   # relabelling changes nothing


def test_summarize_fields():
    s = summarize(PortableRNG(5).normal(2000).reshape(2, 1000))
    assert set(s) == {"mean", "sd", "q05", "q50", "q95", "ess", "rhat"}
    assert abs(s["mean"]) < 0.1 and abs(s["sd"] - 1) < 0.1
