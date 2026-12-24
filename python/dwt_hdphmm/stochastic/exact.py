"""Exact posterior of the HDP-HMM on a small forest by enumerating all partitions of its nodes.

Extends the enumeration of the filter chain (dwt_hdphmm/inference/exact.py) to any forest and to the
sticky model.  With at most eight nodes (Bell(8) = 4140 partitions) the law of the hidden partition is
available in closed form, which is the reference that every sampler of the kernel is tested against.

For a labelled configuration with transition counts n_rk (restaurant r = 0 for roots, 1 + j for the
children of nodes in state j) the rows integrate out to

    prod_r Gamma(S) / Gamma(S + n_r.)  prod_k Gamma(c_rk + n_rk) / Gamma(c_rk),
    c_0k = S beta_k,     c_(1+j)k = S ((1 - rho) beta_k + rho 1[j = k]),

every ratio expands as sum_m s(n, m) c^m with unsigned Stirling numbers, a self-transition cell expands once
more in the number w of tables that the bias rho assigned, and the remaining monomials in beta have
closed-form expectations under Dir(gamma/K) or GEM(gamma).
"""

from __future__ import annotations

import itertools
import math

import numpy as np
from scipy.special import gammaln, logsumexp

from ..hdphmm import nig_log_evidence
from ..inference.core import log_gamma_density, log_stirling1, set_partitions
from .forest import Observations, Prior


def forest_counts(parent: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """Customers n_rk of every restaurant: row 0 = roots, row 1 + j = children of nodes in state j."""
    k = int(labels.max()) + 1
    cnt = np.zeros((k + 1, k), dtype=np.int64)
    r = np.where(parent < 0, 0, 1 + labels[np.maximum(parent, 0)])
    np.add.at(cnt, (r, labels), 1)
    return cnt


def table_terms(cnt: np.ndarray, sticky: bool):
    """All table configurations: (coefficient logs, m_total, (1-rho) exponent, rho exponent, tables per dish)."""
    k = cnt.shape[1]
    cells = []
    for r in range(k + 1):
        for c in range(k):
            n = int(cnt[r, c])
            if n == 0:
                continue
            opts = []
            for m in range(1, n + 1):
                ls = log_stirling1(n, m)
                if sticky and r == 1 + c:
                    opts += [(ls + math.lgamma(m + 1) - math.lgamma(w + 1) - math.lgamma(m - w + 1), m, m - w, w, m - w)
                             for w in range(m + 1)]
                else:
                    opts.append((ls, m, m if r > 0 else 0, 0, m))
            cells.append((c, opts))
    out = []
    for combo in itertools.product(*(o for _, o in cells)):
        col = np.zeros(k)
        for (c, _), o in zip(cells, combo):
            col[c] += o[4]
        out.append((sum(o[0] for o in combo), sum(o[1] for o in combo), sum(o[2] for o in combo),
                    sum(o[3] for o in combo), col))
    logs, mt, e1, e2, cols = zip(*out)
    return np.array(logs), np.array(mt, float), np.array(e1, float), np.array(e2, float), np.array(cols)


def log_prior(cnt: np.ndarray, S, gamma, rho=0.0, K: int | None = 12) -> np.ndarray:
    """log p(partition | S, gamma, rho); arrays of S, gamma, rho broadcast.  K = None: exact HDP (rho = 0)."""
    S, gamma, rho = np.broadcast_arrays(*(np.asarray(a, dtype=np.float64) for a in (S, gamma, rho)))
    sticky = bool(np.any(rho > 0))
    logs, mt, e1, e2, cols = table_terms(cnt, sticky)
    k = cnt.shape[1]
    nr = cnt.sum(axis=1)
    rest = sum(gammaln(S) - gammaln(S + n) for n in nr if n > 0)
    M = cols.sum(axis=1)
    g = gamma[..., None]
    inner = logs + mt * np.log(S)[..., None]
    if sticky:
        inner = inner + e1 * np.log1p(-rho)[..., None] + e2 * np.log(rho)[..., None]
    if K is None:
        inner = inner + k * np.log(g) + gammaln(g) - gammaln(g + M) + np.sum(gammaln(cols), axis=1)
        lab = 0.0
    else:
        gk = (gamma / K)[..., None, None]
        inner = inner + gammaln(g) - gammaln(g + M) + np.sum(gammaln(gk + cols) - gammaln(gk), axis=-1)
        lab = math.lgamma(K + 1) - math.lgamma(K - k + 1) if k <= K else -math.inf
    return rest + lab + logsumexp(inner, axis=-1)


def exact_partition_law(obs: Observations, prior: Prior, K: int | None = 12, hyper=None, grid: int = 61,
                        lo: float = 1e-4, hi: float = 60.0):
    """All partitions of the nodes and their posterior probabilities.

    ``hyper = (S, rho, gamma)`` fixes the concentrations; ``None`` integrates S and gamma over their
    Gamma priors on a logarithmic grid (no self-transition bias).
    """
    parts = set_partitions(obs.n)
    par = obs.forest.parent
    if hyper is None:
        u = np.linspace(math.log(lo), math.log(hi), grid)
        w = np.full(grid, u[1] - u[0])
        w[[0, -1]] *= 0.5
        x = np.exp(u)
        S, G = np.meshgrid(x, x, indexing="ij")
        lw = (np.log(w) + u + log_gamma_density(x, prior.a_S, prior.b_S))[:, None] \
            + (np.log(w) + u + log_gamma_density(x, prior.a_g, prior.b_g))[None, :]
    lp = np.empty(parts.shape[0])
    for i, lab in enumerate(parts):
        cnt = forest_counts(par, lab)
        if hyper is None:
            v = float(logsumexp(log_prior(cnt, S, G, 0.0, K) + lw))
        else:
            v = float(log_prior(cnt, hyper[0], hyper[2], hyper[1], K))
        for c in range(cnt.shape[1]):
            yk = obs.y[(lab == c) & ~np.isnan(obs.y)]
            v += nig_log_evidence(yk.size, yk.sum(), float(yk @ yk), prior.m0, prior.k0, prior.a0, prior.b0)
        lp[i] = v
    log_z = float(logsumexp(lp))
    return parts, np.exp(lp - log_z), log_z


def empirical_partition_law(z: np.ndarray, parts: np.ndarray) -> np.ndarray:
    """Frequencies of the partitions ``parts`` among sampled configurations (S, n)."""
    z = np.asarray(z, dtype=np.int64)
    n = z.shape[1]
    canon = np.zeros_like(z)
    seen = np.zeros(z.shape[0], dtype=np.int64)
    for t in range(n):
        lab = np.full(z.shape[0], -1, dtype=np.int64)
        for u in range(t):
            m = (lab < 0) & (z[:, u] == z[:, t])
            lab[m] = canon[m, u]
        new = lab < 0
        lab[new] = seen[new]
        seen[new] += 1
        canon[:, t] = lab
    pw = n ** np.arange(n - 1, -1, -1)
    lut = {int(c): i for i, c in enumerate(parts @ pw)}
    codes, cnt = np.unique(canon @ pw, return_counts=True)
    f = np.zeros(parts.shape[0])
    for c, k in zip(codes, cnt):
        f[lut[int(c)]] = k
    return f / z.shape[0]
