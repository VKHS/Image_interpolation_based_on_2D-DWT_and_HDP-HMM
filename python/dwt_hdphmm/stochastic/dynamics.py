"""EM as a dynamical system, data augmentation as its noisy counterpart (docs/17, Sect. 17.2 and 17.9).

EM iterates a deterministic map theta -> M(theta).  Near a maximum theta* it contracts linearly with the matrix

    R = dM/dtheta (theta*) = I - I_com^{-1} I_obs,

the fraction of missing information (Dempster, Laird & Rubin 1977): I_com is the information of the complete data
(states and observations), I_obs that of the observations alone.  The Gibbs sampler that alternates states and
parameters is a Markov chain around the same point.  When the posterior is close to normal it is a vector
autoregression whose coefficient matrix has the eigenvalues of R (Sahu & Roberts 1999): EM is the skeleton of the
sampler with the noise removed, and both slow down together.
"""

from __future__ import annotations

import numpy as np

from .em import em_run
from .forest import Observations, Prior, Theta, smooth


# ================================================================== unconstrained parameter vector
def to_vector(th: Theta) -> np.ndarray:
    """(mu, log sig2, log-odds of every row against its diagonal) of S parameter sets -> (S, K + K + K (K-1))."""
    K, S = th.K, len(th)
    P = np.maximum(th.Pi, 1e-300)
    off = ~np.eye(K, dtype=bool)
    lo = (np.log(P) - np.log(P[:, np.arange(K), np.arange(K)])[:, :, None])[:, off].reshape(S, -1)
    return np.hstack([th.mu, np.log(th.sig2), lo])


def from_vector(v: np.ndarray, K: int, pi0=None) -> Theta:
    v = np.atleast_2d(v)
    S = v.shape[0]
    L = np.zeros((S, K, K))
    L[:, ~np.eye(K, dtype=bool)] = v[:, 2 * K:]
    P = np.exp(L - L.max(axis=2, keepdims=True))
    P /= P.sum(axis=2, keepdims=True)
    p0 = np.full((S, K), 1.0 / K) if pi0 is None else np.broadcast_to(pi0, (S, K))
    return Theta.pack(p0, P, v[:, :K], np.exp(v[:, K:2 * K]))


# =========================================================================================== EM map
def em_map(obs: Observations, v: np.ndarray, K: int, prior: Prior, pi0) -> np.ndarray:
    """One EM step in the unconstrained parameters (initial distribution held fixed)."""
    f = em_run(obs, from_vector(v, K, pi0), prior, "em", max_iter=1, tol=0.0)
    return to_vector(f.theta)[0]


def em_rate_matrix(obs: Observations, v: np.ndarray, K: int, prior: Prior, pi0, h: float = 1e-5) -> np.ndarray:
    """Jacobian of the EM map at ``v`` by central differences."""
    d = v.size
    J = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = h
        J[:, j] = (em_map(obs, v + e, K, prior, pi0) - em_map(obs, v - e, K, prior, pi0)) / (2 * h)
    return J


def score(obs: Observations, v: np.ndarray, K: int, prior: Prior, pi0) -> np.ndarray:
    """Gradient of log p(y | theta) + log NIG in (mu, log sig2, log-odds): Fisher's identity on one smoothing pass."""
    th = from_vector(v, K, pi0)
    r = smooth(obs, th)
    G, X = r["marginals"], r["counts"]
    ok = ~np.isnan(obs.y)
    y, g = obs.y[ok], G[ok]
    mu, s2 = th.mu[0], th.sig2[0]
    n = g.sum(axis=0)
    d = y[:, None] - mu
    dmu = (g * d).sum(axis=0) / s2 - prior.k0 * (mu - prior.m0) / s2
    dls = 0.5 * (g * d * d).sum(axis=0) / s2 - 0.5 * n \
        - (prior.a0 + 1.5) + (2.0 * prior.b0 + prior.k0 * (mu - prior.m0) ** 2) / (2.0 * s2)
    dlo = (X - X.sum(axis=1, keepdims=True) * th.Pi[0])[~np.eye(K, dtype=bool)]
    return np.concatenate([dmu, dls, dlo])


def observed_information(obs: Observations, v: np.ndarray, K: int, prior: Prior, pi0, h: float = 1e-5) -> np.ndarray:
    """Minus the Hessian of the penalised log-likelihood at ``v`` (central differences of the score)."""
    d = v.size
    H = np.empty((d, d))
    for j in range(d):
        e = np.zeros(d)
        e[j] = h
        H[:, j] = -(score(obs, v + e, K, prior, pi0) - score(obs, v - e, K, prior, pi0)) / (2 * h)
    return 0.5 * (H + H.T)


def wald_covariance(H: np.ndarray, rtol: float = 1e-6) -> tuple[np.ndarray, bool]:
    """Inverse of the observed information over the directions that have curvature, and whether all have.

    A transition that the data do not show is estimated as zero.  There, at the edge of the parameter space, the likelihood is
    flat in the log-odds of the transition: its eigenvalue is zero up to rounding, and the sign is chance.  Directions whose
    eigenvalue is below ``rtol`` times the largest one are held fixed, as if the zero were known."""
    w, U = np.linalg.eigh(H)
    keep = w > rtol * w[-1]
    return (U[:, keep] / w[keep]) @ U[:, keep].T, bool(keep.all())


# ============================================================================ the chain around the mode
def var1_matrix(X: np.ndarray) -> np.ndarray:
    """Coefficient matrix B of the regression x_{s+1} = B x_s + noise of a trace (S, d)."""
    Z = X - X.mean(axis=0)
    C0 = Z[:-1].T @ Z[:-1]
    C1 = Z[1:].T @ Z[:-1]
    return np.linalg.solve(C0.T, C1.T).T


def spectrum(M: np.ndarray) -> np.ndarray:
    """Moduli of the eigenvalues, largest first."""
    return np.sort(np.abs(np.linalg.eigvals(M)))[::-1]
