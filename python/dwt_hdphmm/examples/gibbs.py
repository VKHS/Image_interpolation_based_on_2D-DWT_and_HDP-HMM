"""Gibbs sampling side examples (docs/10_gibbs_sampling.md)."""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import linear_sum_assignment

from ..hdphmm import HDPHMM
from ..rng import PortableRNG, categorical

LOG2PI = math.log(2.0 * math.pi)


# ---------------------------------------------------------------- bivariate normal
def gibbs_bivariate_normal(rho: float, n_sweeps: int, rng: PortableRNG,
                           start=(-2.5, 2.5)):
    """Systematic-scan Gibbs sampler for N(0, [[1, rho], [rho, 1]]).

    The full conditionals are x | y ~ N(rho y, 1 - rho^2) and y | x ~ N(rho x, 1 - rho^2).
    Returns ``draws`` (n_sweeps + 1, 2), one point per sweep, and ``path`` (2 n_sweeps + 1, 2),
    which also holds the point after the x-update, i.e. the axis-parallel moves of the sampler.
    """
    s = math.sqrt(1.0 - rho * rho)
    x, y = float(start[0]), float(start[1])
    z = rng.normal(2 * n_sweeps)
    draws = np.empty((n_sweeps + 1, 2))
    path = np.empty((2 * n_sweeps + 1, 2))
    draws[0] = path[0] = (x, y)
    for i in range(n_sweeps):
        x = rho * y + s * z[2 * i]
        path[2 * i + 1] = (x, y)
        y = rho * x + s * z[2 * i + 1]
        path[2 * i + 2] = (x, y)
        draws[i + 1] = (x, y)
    return draws, path


def blocked_bivariate_normal(rho: float, n: int, rng: PortableRNG) -> np.ndarray:
    """Joint draws through the Cholesky factor: the fully blocked sampler (independent draws)."""
    z = rng.normal(2 * n).reshape(n, 2)
    L = np.array([[1.0, 0.0], [rho, math.sqrt(1.0 - rho * rho)]])
    return z @ L.T


def bivariate_theory(rho: float) -> dict:
    """Lag-k autocorrelation of x is rho^(2k); IAT = (1 + rho^2) / (1 - rho^2)."""
    r2 = rho * rho
    return {"lag1": r2, "iat": (1.0 + r2) / (1.0 - r2)}


# ------------------------------------------------------------- finite Gaussian mixture
def simulate_mixture(n: int, weights, means, sds, rng: PortableRNG):
    """n draws of a 1-D Gaussian mixture: labels by inverse CDF, then Box-Muller normals."""
    weights = np.asarray(weights, dtype=np.float64)
    z = categorical(np.repeat(weights[None, :], n, axis=0), rng.uniform(n))
    y = np.asarray(means)[z] + np.asarray(sds)[z] * rng.normal(n)
    return y, z


def gmm_gibbs(y: np.ndarray, K: int, n_sweeps: int, rng: PortableRNG, *, a_dir: float = 1.0,
              m0: float = 0.0, s0: float = 10.0, a0: float = 2.0, b0: float = 1.0,
              init_means=None):
    """Data-augmentation Gibbs sampler of a K-component Gaussian mixture.

    Prior: pi ~ Dir(a_dir, ..., a_dir), mu_k ~ N(m0, s0^2), sigma_k^2 ~ IG(a0, b0).
    One sweep: z_i | . (categorical) -> pi | z (Dirichlet) -> for each k: mu_k | sigma_k^2, z
    (normal) and sigma_k^2 | mu_k, z (inverse gamma). Returns a dict of traces.
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    if init_means is None:
        mu = np.sort(y[np.linspace(0, n - 1, K).astype(int)])
    else:
        mu = np.asarray(init_means, dtype=np.float64).copy()
    sig2 = np.full(K, np.var(y))
    pi = np.full(K, 1.0 / K)
    tr = {"mu": np.empty((n_sweeps, K)), "sd": np.empty((n_sweeps, K)), "pi": np.empty((n_sweeps, K)),
          "loglik": np.empty(n_sweeps), "z": None}
    for it in range(n_sweeps):
        lp = np.log(pi)[None, :] - 0.5 * (LOG2PI + np.log(sig2))[None, :] \
            - (y[:, None] - mu[None, :]) ** 2 / (2.0 * sig2[None, :])
        p = np.exp(lp - lp.max(axis=1, keepdims=True))
        z = categorical(p, rng.uniform(n))
        cnt = np.bincount(z, minlength=K).astype(np.float64)
        pi = rng.dirichlet(a_dir + cnt)
        for k in range(K):
            yk = y[z == k]
            v = 1.0 / (1.0 / s0 ** 2 + cnt[k] / sig2[k])
            m = v * (m0 / s0 ** 2 + yk.sum() / sig2[k])
            mu[k] = m + math.sqrt(v) * rng.normal1()
            shape = a0 + 0.5 * cnt[k]
            rate = b0 + 0.5 * float(np.sum((yk - mu[k]) ** 2))
            sig2[k] = rate / rng.gamma(shape)
        mix = np.log(pi)[None, :] - 0.5 * (LOG2PI + np.log(sig2))[None, :] \
            - (y[:, None] - mu[None, :]) ** 2 / (2.0 * sig2[None, :])
        mx = mix.max(axis=1, keepdims=True)
        tr["loglik"][it] = float(np.sum(mx[:, 0] + np.log(np.exp(mix - mx).sum(axis=1))))
        tr["mu"][it] = mu
        tr["sd"][it] = np.sqrt(sig2)
        tr["pi"][it] = pi
    tr["z"] = z
    return tr


# ------------------------------------------------------------------------ HMM samplers
def simulate_hmm(N: int, T: int, pi0, Pi, means, sds, rng: PortableRNG):
    """N sequences of length T from a Gaussian HMM; states by inverse CDF, then emissions."""
    pi0 = np.asarray(pi0, dtype=np.float64)
    Pi = np.asarray(Pi, dtype=np.float64)
    z = np.empty((N, T), dtype=np.int64)
    z[:, 0] = categorical(np.repeat(pi0[None, :], N, axis=0), rng.uniform(N))
    for t in range(1, T):
        z[:, t] = categorical(Pi[z[:, t - 1]], rng.uniform(N))
    y = np.asarray(means)[z] + np.asarray(sds)[z] * rng.normal(N * T).reshape(N, T)
    return y, z


def single_site_states(hmm: HDPHMM, Y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """One single-site Gibbs pass over the states: z_t | z_{t-1}, z_{t+1}, y_t for t = 0..T-1.

    Each site sees only its two neighbours, so a run of states can change only one site at a
    time; FFBS (``HDPHMM.ffbs``) instead draws the whole path from p(z_1..T | y, params).
    """
    s = hmm.state
    logL = hmm.emission_loglik(Y)
    N, T = z.shape
    z = z.copy()
    lpi0 = np.log(s.pi0 + 1e-300)
    lPi = np.log(s.Pi + 1e-300)
    for t in range(T):
        lp = logL[:, t, :].copy()
        lp += lpi0[None, :] if t == 0 else lPi[z[:, t - 1], :]
        if t < T - 1:
            lp += lPi[:, z[:, t + 1]].T
        p = np.exp(lp - lp.max(axis=1, keepdims=True))
        z[:, t] = categorical(p, hmm.rng.uniform(N))
    return z


def single_site_sweep(hmm: HDPHMM, Y: np.ndarray, z: np.ndarray) -> np.ndarray:
    """Like ``HDPHMM.sweep`` but with single-site state updates in place of FFBS."""
    cfg, s, rng = hmm.cfg, hmm.state, hmm.rng
    K = cfg.K
    z = single_site_states(hmm, Y, z)
    logL = hmm.emission_loglik(Y)
    n0, n = hmm.counts(z, K)
    m = hmm.sample_tables(n0, n)
    s.beta = rng.dirichlet(s.gamma / K + m.sum(axis=0))
    s.pi0 = rng.dirichlet(s.alpha * s.beta + n0)
    for j in range(K):
        s.Pi[j] = rng.dirichlet(s.alpha * s.beta + n[j])
    hmm.sample_emissions(Y, z)
    if cfg.resample_hyper:
        hmm.sample_hyper(n0, n, m)
    hmm.log.n_states.append(int(np.unique(z).size))
    hmm.log.loglik.append(float(np.sum(np.take_along_axis(logL, z[:, :, None], axis=2))))
    hmm.log.alpha.append(s.alpha)
    hmm.log.gamma.append(s.gamma)
    return z


def matched_hamming(z_true: np.ndarray, z: np.ndarray) -> float:
    """Fraction of mislabelled nodes after the best one-to-one matching of the labels."""
    a = np.asarray(z_true).ravel()
    b = np.asarray(z).ravel()
    ka, kb = a.max() + 1, b.max() + 1
    C = np.zeros((ka, kb))
    np.add.at(C, (a, b), 1.0)
    r, c = linear_sum_assignment(-C)
    return 1.0 - C[r, c].sum() / a.size


def purity_error(z_true: np.ndarray, z: np.ndarray) -> float:
    """Fraction of nodes outside the majority true state of their sampled state (many-to-one
    matching): 0 when every sampled state lies inside one true state, even if a true state is
    split into several sampled states."""
    a = np.asarray(z_true).ravel()
    b = np.asarray(z).ravel()
    err = 0
    for k in np.unique(b):
        m = b == k
        err += int(m.sum() - np.bincount(a[m]).max())
    return err / a.size
