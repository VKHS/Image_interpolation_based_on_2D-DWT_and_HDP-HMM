"""The EM family on forests: EM (Baum-Welch), hard EM (Viterbi training) and stochastic EM.

All three maximise log p(y | theta) + sum_k log NIG(mu_k, sig2_k): maximum likelihood for the initial and
transition probabilities, posterior mode for the emissions under the prior that the Gibbs samplers use.
They share the upward pass of the samplers and differ in the way down: EM averages over the states, hard
EM takes the most probable configuration, stochastic EM draws one.
"""

from __future__ import annotations

import ctypes as ct
import math
import time
from dataclasses import dataclass, field

import numpy as np

from .forest import Observations, Prior, Theta
from .kernel import Cfg, KernelRNG, lib, ptr
from .samplers import cluster_1d

MODES = {"em": 0, "hard": 1, "stochastic": 2}


@dataclass
class EMFit:
    K: int
    theta: Theta
    objective: float                      # log-likelihood + log prior of the emissions (hard EM: joint score)
    loglik: float                         # marginal log-likelihood (hard EM: joint score of y and z)
    trace: np.ndarray = field(repr=False)
    z: np.ndarray = field(repr=False, default=None)
    seconds: float = 0.0
    iterations: int = 0                   # upward passes used by this run
    restarts: np.ndarray = field(repr=False, default=None)   # objective of every restart


def n_parameters(K: int, regression: bool = False) -> int:
    """Free parameters of a K-state model: initial and transition probabilities, means, variances."""
    return (K - 1) + K * (K - 1) + 2 * K + (2 * K if regression else 0)


def random_start(obs: Observations, K: int, prior: Prior, rng: KernelRNG) -> Theta:
    """k-means++ means, pooled within-cluster variance, rows 0.5 I + 0.5 Dirichlet(1)."""
    y = obs.y
    lab = cluster_1d(y, K, rng, iters=2)
    ok = ~np.isnan(y)
    n = np.bincount(lab[ok], minlength=K).astype(float)
    mu = np.where(n > 0, np.bincount(lab[ok], weights=y[ok], minlength=K) / np.maximum(n, 1), np.nanmean(y))
    s2 = round(max(float(np.mean((y[ok] - mu[lab[ok]]) ** 2)), 1e-3 * float(np.var(y[ok]))), 9)
    A = 0.5 * np.eye(K) + 0.5 * rng.dirichlet(np.ones(K), K) if K > 1 else np.ones((1, 1))
    ra = rs2 = None
    if obs.C:
        lf = ~np.isnan(obs.sww)
        a = round(obs.stw[lf].sum() / max(obs.stt[lf].sum(), 1e-12), 9)   # pooled gain, spread by 0.5
        ra = a + 0.5 * rng.normal(K)
        rs2 = np.full(K, round(float(np.mean(obs.sww[lf]) / obs.C), 9) + 1e-9)
    return Theta.pack(np.full(K, 1.0 / K), A, mu, np.full(K, s2), ra, rs2)


def em_run(obs: Observations, start: Theta, prior: Prior, mode: str = "em", max_iter: int = 2000, tol: float = 1e-9,
           rng: KernelRNG | None = None, c_dir: float = 1.0) -> EMFit:
    """Iterate one member of the family from ``start`` until the objective moves by less than ``tol`` (relative)."""
    K = start.K
    cfg = Cfg(n=obs.n, K=K, leaf=obs.C, m0=prior.m0, k0=prior.k0, a0=prior.a0, b0=prior.b0, r0=prior.r0, l0=prior.l0,
              c0=prior.c0, d0=prior.d0, c_dir=c_dir)
    pi0, Pi = start.pi0[0].copy(), start.Pi[0].copy()
    mu, s2, ra, rs2 = start.mu[0].copy(), start.sig2[0].copy(), start.ra[0].copy(), start.rs2[0].copy()
    z, trace, ll = np.zeros(obs.n, dtype=np.int32), np.empty(max_iter + 2), np.empty(1)
    rng = rng or KernelRNG(0)
    t0 = time.perf_counter()
    it = lib().em_run(ct.byref(cfg), *obs.args(), MODES[mode], max_iter, tol, ct.byref(rng.c), ptr(pi0), ptr(Pi), ptr(mu),
                      ptr(s2), ptr(ra), ptr(rs2), ptr(z), ptr(trace), ptr(ll))
    tr = trace[:it + 1].copy()
    return EMFit(K, Theta.pack(pi0, Pi, mu, s2, ra, rs2), float(tr.max() if mode == "stochastic" else tr[-1]), float(ll[0]),
                 tr, z, time.perf_counter() - t0, int(it) + 1)


def em_fit(obs: Observations, K: int, prior: Prior, rng: KernelRNG, mode: str = "em", restarts: int = 10,
           max_iter: int = 2000, tol: float = 1e-9, sem_iter: int = 200, c_dir: float = 1.0) -> EMFit:
    """Best of ``restarts`` random starts.  Stochastic EM: ``sem_iter`` iterations, then EM from the best iterate.

    ``c_dir`` - 1 is added to every expected transition count: 1 = maximum likelihood, 2 = one pseudo-count.
    """
    best, objs, sec, its = None, [], 0.0, 0
    for _ in range(restarts if K > 1 else 1):
        th = random_start(obs, K, prior, rng)
        if mode == "stochastic":
            s = em_run(obs, th, prior, "stochastic", sem_iter, 0.0, rng, c_dir)
            f = em_run(obs, s.theta, prior, "em", max_iter, tol, None, c_dir)
            f.seconds += s.seconds
            f.iterations += s.iterations
        else:
            f = em_run(obs, th, prior, mode, max_iter, tol, None, c_dir)
        objs.append(f.objective)
        sec += f.seconds
        its += f.iterations
        if best is None or f.objective > best.objective:
            best = f
    best.restarts, best.seconds, best.iterations = np.array(objs), sec, its
    return best


def criterion(fit: EMFit, obs: Observations) -> float:
    """BIC (EM) or ICL-BIC (hard EM, whose ``loglik`` is the joint score)."""
    return -2.0 * fit.loglik + n_parameters(fit.K, obs.C > 0) * math.log(obs.n_observed)


def em_select(obs: Observations, Ks, prior: Prior, rng: KernelRNG, mode: str = "em", **kw) -> tuple[EMFit, np.ndarray]:
    """Fit every K and keep the one with the smallest criterion; returns the fit and rows (K, criterion, loglik, seconds)."""
    rows, best, score = [], None, math.inf
    for K in Ks:
        f = em_fit(obs, K, prior, rng, mode, **kw)
        c = criterion(f, obs)
        rows.append((K, c, f.loglik, f.seconds, f.iterations))
        if c < score:
            best, score = f, c
    return best, np.array(rows)
