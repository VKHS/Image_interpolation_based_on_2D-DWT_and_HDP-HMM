"""Exact posterior of the filter learner by enumerating all partitions of the frequency bins.

The posterior of the shared chain depends on the path only through the partition it induces
on the T = 7 bins (Sect. 14.2), and there are Bell(7) = 877 partitions.  For every partition

    log p(partition, alpha, gamma | Y) = log p(partition | alpha, gamma)      (franchise prior)
                                       + sum_clusters log Z(cluster)        (NIG evidence)
                                       + log p(alpha) + log p(gamma) - log p(Y)

with the transition rows, the global weights beta and the emission parameters integrated out
in closed form (:func:`~dwt_hdphmm.inference.core.log_prior_partition`).  The concentrations
are integrated numerically on a logarithmic grid (trapezoid rule in log alpha, log gamma) or
held fixed.  The result is the reference every other engine is compared with.
"""

from __future__ import annotations

import time

import numpy as np
from scipy.special import logsumexp

from .base import Engine
from .core import (Posterior, Problem, franchise_terms, log_gamma_density, log_prior_partition,
                   n_blocks, set_partitions, summarize_partitions)

_CACHE: dict = {}
_PRIOR_GRID: dict = {}


def partition_table(T: int):
    """All partitions of T bins with their franchise terms (cached)."""
    if T not in _CACHE:
        parts = set_partitions(T)
        _CACHE[T] = (parts, [franchise_terms(p) for p in parts])
    return _CACHE[T]


def log_grid(lo: float, hi: float, n: int):
    """Grid in log space and the trapezoid weights of an integral over x = exp(u)."""
    u = np.linspace(np.log(lo), np.log(hi), n)
    du = u[1] - u[0]
    w = np.full(n, du)
    w[0] = w[-1] = 0.5 * du
    x = np.exp(u)
    return x, np.log(w) + u              # log(weight * Jacobian dx/du)


class ExactEnumeration(Engine):
    """Exact posterior over partitions (weak-limit or exact HDP prior; concentrations integrated)."""

    name = "exact"
    family = "exact"

    def __init__(self, model: str = "weak-limit", hyper: str = "integrate", alpha: float = 1.0,
                 gamma: float = 1.0, grid: int = 81, lo: float = 1e-4, hi: float = 50.0):
        self.model = model
        self.hyper = hyper
        self.alpha = alpha
        self.gamma = gamma
        self.grid = grid
        self.lo = lo
        self.hi = hi
        self.target = model if hyper == "integrate" else f"{model}, fixed alpha/gamma"

    def fit(self, problem: Problem, rng=None, checkpoint=None, resume=False) -> Posterior:
        t0 = time.perf_counter()
        T = problem.T
        K = problem.K if self.model == "weak-limit" else None
        parts, terms = partition_table(T)
        log_ev = np.array([problem.partition_log_evidence(p) for p in parts])
        pr = problem.prior
        if self.hyper == "integrate":
            a, g, prior_grid = self.prior_grid(T, K, pr)
            joint = prior_grid + log_ev[:, None, None]
            log_Z = float(logsumexp(joint))
            post_part = np.exp(logsumexp(joint, axis=(1, 2)) - log_Z)
            post_ag = np.exp(logsumexp(joint, axis=0) - log_Z)          # (n_alpha, n_gamma)
            pa = post_ag.sum(axis=1)
            pg = post_ag.sum(axis=0)
            ma, mg = float(pa @ a), float(pg @ g)
            alpha = (ma, float(np.sqrt(max(pa @ (a * a) - ma * ma, 0.0))))
            gamma = (mg, float(np.sqrt(max(pg @ (g * g) - mg * mg, 0.0))))
            extra = {"alpha_grid": a, "gamma_grid": g, "post_alpha_gamma": post_ag}
        else:
            lp = np.array([float(log_prior_partition(tm, self.alpha, self.gamma, K)) for tm in terms])
            joint = lp + log_ev
            log_Z = float(logsumexp(joint))
            post_part = np.exp(joint - log_Z)
            alpha = (self.alpha, 0.0)
            gamma = (self.gamma, 0.0)
            extra = {}
        m, sd, C, ns = summarize_partitions(problem, parts, post_part)
        extra["log_evidence_partition"] = log_ev
        post = Posterior(self.label(), m, sd, C, parts, post_part, ns, alpha, gamma, log_Z,
                         time.perf_counter() - t0, 1, {}, extra)
        if checkpoint is not None:
            from .optim import save_state
            save_state(checkpoint, partitions=parts, weights=post_part, log_evidence=log_Z,
                       **{k: v for k, v in extra.items()})
        return post

    def prior_grid(self, T: int, K, pr):
        """log p(partition | alpha, gamma) + log p(alpha) p(gamma) + log quadrature weights on the grid.

        Independent of the data, so it is computed once per (T, K, grid, hyper-prior) and cached.
        """
        key = (T, K, self.grid, self.lo, self.hi, pr.a_alpha, pr.b_alpha, pr.a_gamma, pr.b_gamma)
        if key not in _PRIOR_GRID:
            parts, terms = partition_table(T)
            a, la = log_grid(self.lo, self.hi, self.grid)
            g, lg = log_grid(self.lo, self.hi, self.grid)
            la = la + log_gamma_density(a, pr.a_alpha, pr.b_alpha)
            lg = lg + log_gamma_density(g, pr.a_gamma, pr.b_gamma)
            A, G = np.meshgrid(a, g, indexing="ij")
            base = la[:, None] + lg[None, :]
            out = np.empty((parts.shape[0],) + A.shape)
            for i, tm in enumerate(terms):
                out[i] = log_prior_partition(tm, A, G, K) + base
            _PRIOR_GRID[key] = (a, g, out)
        return _PRIOR_GRID[key]

    def label(self) -> str:
        if self.model == "weak-limit" and self.hyper == "integrate":
            return "exact"
        tag = "HDP" if self.model == "hdp" else "weak limit"
        return f"exact ({tag}{'' if self.hyper == 'integrate' else ', α = γ = 1'})"


def partition_log_target(problem: Problem, labels, alpha: float, gamma: float, K: int | None) -> float:
    """log p(partition | alpha, gamma) + log p(Y | partition): the fully collapsed target."""
    from .core import canonical
    tm = franchise_terms(canonical(labels))
    return float(log_prior_partition(tm, alpha, gamma, K)) + problem.partition_log_evidence(labels)


def number_of_partitions(T: int) -> int:
    return partition_table(T)[0].shape[0]


def blocks_histogram(parts, weights, T: int) -> np.ndarray:
    out = np.zeros(T)
    for p, w in zip(parts, weights):
        out[n_blocks(p) - 1] += w
    return out
