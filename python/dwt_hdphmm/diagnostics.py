"""MCMC diagnostics for the Gibbs samplers: autocorrelation, integrated autocorrelation time,
effective sample size, (rank-normalised) split R-hat and the co-assignment matrix of state paths.

Conventions
-----------
A *chain* is a 1-D array of draws of one scalar quantity; ``chains`` is an (m, n) array of m
chains with n draws each, burn-in already removed.
"""

from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import rankdata

__all__ = ["autocorr", "integrated_autocorr_time", "ess", "split_rhat", "rank_normalize",
           "coassignment", "summarize"]


def autocorr(x: np.ndarray, max_lag: int | None = None) -> np.ndarray:
    """Normalised autocorrelation rho_0..rho_max_lag of one chain (FFT, biased estimator)."""
    x = np.asarray(x, dtype=np.float64)
    n = x.size
    if max_lag is None:
        max_lag = n - 1
    xc = x - x.mean()
    var = np.dot(xc, xc) / n
    if var == 0.0:
        out = np.zeros(max_lag + 1)
        out[0] = 1.0
        return out
    nfft = 1 << (2 * n - 1).bit_length()
    f = np.fft.rfft(xc, nfft)
    acov = np.fft.irfft(f * np.conj(f), nfft)[: max_lag + 1] / n
    return acov / var


def integrated_autocorr_time(x: np.ndarray, c: float = 5.0) -> float:
    """tau = 1 + 2 sum_{k=1}^{W} rho_k with Sokal's automatic window W = min{W : W >= c tau(W)}."""
    x = np.asarray(x, dtype=np.float64)
    if x.size < 4 or np.var(x) == 0.0:
        return 1.0
    rho = autocorr(x)
    taus = 2.0 * np.cumsum(rho) - 1.0          # tau(W) = 1 + 2 sum_{k=1}^{W} rho_k
    W = np.arange(taus.size)
    ok = W >= c * taus
    w = int(np.argmax(ok)) if ok.any() else taus.size - 1
    return float(max(taus[w], 1.0 / x.size))


def ess(chains: np.ndarray, c: float = 5.0) -> float:
    """Effective sample size: sum over chains of n / tau (tau of each chain by Sokal windowing)."""
    chains = np.atleast_2d(np.asarray(chains, dtype=np.float64))
    return float(sum(ch.size / integrated_autocorr_time(ch, c) for ch in chains))


def rank_normalize(chains: np.ndarray) -> np.ndarray:
    """Rank-normalisation of Vehtari et al. (2021): pooled ranks mapped to normal quantiles."""
    chains = np.atleast_2d(np.asarray(chains, dtype=np.float64))
    r = rankdata(chains.ravel(), method="average").reshape(chains.shape)
    S = chains.size
    return ndtri((r - 0.375) / (S + 0.25))


def split_rhat(chains: np.ndarray, rank: bool = True) -> float:
    """Split R-hat (Gelman-Rubin on chain halves); rank-normalised by default.

    Values close to 1 indicate that the chains sample the same distribution; > 1.01-1.05 flags
    poor mixing or chains stuck in different modes.
    """
    chains = np.atleast_2d(np.asarray(chains, dtype=np.float64))
    m, n = chains.shape
    h = n // 2
    if h < 2:
        return float("nan")
    halves = np.vstack([chains[:, :h], chains[:, n - h:]])
    if rank:
        halves = rank_normalize(halves)
    means = halves.mean(axis=1)
    W = halves.var(axis=1, ddof=1).mean()
    B = h * means.var(ddof=1)
    if W == 0.0:
        return 1.0 if B == 0.0 else float("inf")
    var_plus = (h - 1) / h * W + B / h
    return float(np.sqrt(var_plus / W))


def coassignment(paths: np.ndarray) -> np.ndarray:
    """Posterior probability that nodes i and j share a state: mean over draws of [z_i == z_j].

    ``paths`` is (S, T): S sampled state paths of a chain with T nodes. The matrix is invariant to
    label switching, which makes it the natural summary of a clustering posterior.
    """
    paths = np.asarray(paths)
    eq = paths[:, :, None] == paths[:, None, :]
    return eq.mean(axis=0)


def summarize(chains: np.ndarray) -> dict:
    """Posterior mean, s.d., 5/50/95 % quantiles, ESS and split R-hat of an (m, n) set of chains."""
    chains = np.atleast_2d(np.asarray(chains, dtype=np.float64))
    flat = chains.ravel()
    q05, q50, q95 = np.percentile(flat, [5, 50, 95])
    return {"mean": float(flat.mean()), "sd": float(flat.std(ddof=1)) if flat.size > 1 else 0.0,
            "q05": float(q05), "q50": float(q50), "q95": float(q95),
            "ess": ess(chains), "rhat": split_rhat(chains)}
