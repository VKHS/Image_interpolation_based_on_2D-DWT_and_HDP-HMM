"""The blocked Gibbs sweep and one EM step on a forest, written for reading.

Pure NumPy counterparts of ``gibbs_run`` (samplers "blocked" and "sticky") and ``em_run`` in ``_kernel.c``.  They
draw from the repository's portable generator in the order of the kernel, so a run of the kernel with
``KernelRNG(seed, kind=1)`` follows the same path, state by state (tests/test_stochastic.py).  The MATLAB functions
``dh_forest_gibbs`` and ``dh_forest_em`` are the third implementation of the same steps.
"""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from ..inference.base import beta_draw, slice_sample
from ..rng import PortableRNG, categorical
from .forest import Observations, Prior
from .samplers import State

LOG2PI = math.log(2.0 * math.pi)


def node_loglik(obs: Observations, mu, sig2, ra, rs2) -> np.ndarray:
    """log p(data of node i | z_i = k) -> (n, K)."""
    ok = ~np.isnan(obs.y)
    y = np.where(ok, obs.y, 0.0)[:, None]
    L = np.where(ok[:, None], -0.5 * (LOG2PI + np.log(sig2)) - (y - mu) ** 2 / (2.0 * sig2), 0.0)
    if obs.C:
        lf = ~np.isnan(obs.sww)
        q = obs.sww[lf, None] - 2.0 * ra * obs.stw[lf, None] + ra ** 2 * obs.stt[lf, None]
        L[lf] += -0.5 * obs.C * (LOG2PI + np.log(rs2)) - q / (2.0 * rs2)
    return L


def upward(parent, L, pi0, Pi):
    """Messages B_i(k) ~ p(data below and at i | z_i = k), u_i(k) = sum_l Pi[k, l] B_i(l), and the log-likelihood."""
    n, K = L.shape
    mx = L.max(axis=1, keepdims=True)
    B = np.exp(L - mx)
    U = np.ones((n, K))
    ll = float(mx.sum())
    for i in range(n - 1, -1, -1):
        s = B[i].sum()
        B[i] /= s
        ll += math.log(s)
        if parent[i] >= 0:
            U[i] = Pi @ B[i]
            B[parent[i]] *= U[i]
        else:
            ll += math.log(pi0 @ B[i])
    return B, U, ll


def blocked_sweep(obs: Observations, st: State, prior: Prior, rng: PortableRNG, sticky: bool = False) -> float:
    """One sweep of the weak-limit sampler; updates ``st`` in place and returns log p(y | theta) before the sweep."""
    par, K = obs.forest.parent, st.mu.size
    # 1. states: upward pass, then one draw per node from the roots down
    B, _, ll = upward(par, node_loglik(obs, st.mu, st.sig2, st.ra, st.rs2), st.pi0, st.Pi)
    for i in range(obs.n):
        row = st.pi0 if par[i] < 0 else st.Pi[st.z[par[i]]]
        st.z[i] = categorical((row * B[i])[None, :], rng.uniform(1))[0]
    z = st.z
    # 2. transition counts and Chinese-restaurant tables
    n = np.zeros((K + 1, K))
    np.add.at(n, (np.where(par < 0, 0, 1 + z[np.maximum(par, 0)]), z), 1.0)
    S, rho, gamma = st.hyper
    rho = rho if sticky else 0.0
    conc = np.vstack([S * st.beta, S * ((1.0 - rho) * st.beta + rho * np.eye(K))])
    m = np.zeros_like(n)
    for r in range(K + 1):
        for k in range(K):
            c = max(conc[r, k], 1e-300)
            m[r, k] = sum(rng.uniform1() < c / (c + i) for i in range(int(n[r, k])))
    mk, W = m.sum(axis=0), 0
    if sticky:                                                         # tables that the self-transition bias explains
        for j in range(K):
            q = rho / (rho + (1.0 - rho) * st.beta[j])
            w = sum(rng.uniform1() < q for _ in range(int(m[j + 1, j])))
            mk[j] -= w
            W += w
    # 3. concentrations, with beta and Pi integrated out
    slw = ss = 0.0
    for nr in n.sum(axis=1):
        if nr > 0:
            slw += math.log(max(beta_draw(rng, S + 1.0, nr), 1e-300))
            ss += float(rng.uniform1() < nr / (nr + S))
    st.hyper[0] = rng.gamma(prior.a_S + m.sum() - ss) / (prior.b_S - slw)
    if sticky:
        st.hyper[1] = beta_draw(rng, prior.a_rho + W, prior.b_rho + m[1:].sum() - W)

    def log_post(x):
        g = math.exp(x)
        return (prior.a_g * x - prior.b_g * g + math.lgamma(g) - math.lgamma(g + mk.sum())
                + float(np.sum(gammaln(g / K + mk) - gammaln(g / K))))
    st.hyper[2] = math.exp(slice_sample(log_post, math.log(gamma), rng))
    # 4. global weights and transition rows
    S, rho, gamma = st.hyper[0], (st.hyper[1] if sticky else 0.0), st.hyper[2]
    st.beta[:] = rng.dirichlet(gamma / K + mk)
    st.pi0[:] = rng.dirichlet(S * st.beta + n[0])
    for j in range(K):
        st.Pi[j] = rng.dirichlet(S * ((1.0 - rho) * st.beta + rho * (np.arange(K) == j)) + n[j + 1])
    # 5. emissions
    ok = ~np.isnan(obs.y)
    draw_nig(st.mu, st.sig2, z[ok], np.ones(int(ok.sum())), obs.y[ok], obs.y[ok] ** 2, 1,
             (prior.m0, prior.k0, prior.a0, prior.b0), rng)
    if obs.C:
        lf = ~np.isnan(obs.sww)
        draw_nig(st.ra, st.rs2, z[lf], obs.stt[lf], obs.stw[lf], obs.sww[lf], obs.C,
                 (prior.r0, prior.l0, prior.c0, prior.d0), rng)
    return ll


def draw_nig(mean, var, z, xx, xy, yy, per_node, prior, rng) -> None:
    """Conjugate draws for y ~ N(mean_k x, var_k): x = 1 for the Gaussian emissions, x = t for the regression."""
    m0, k0, a0, b0 = prior
    for k in range(mean.size):
        s = z == k
        kn = k0 + xx[s].sum()
        mn = (k0 * m0 + xy[s].sum()) / kn
        an = a0 + 0.5 * per_node * s.sum()
        bn = b0 + 0.5 * max(k0 * m0 ** 2 + yy[s].sum() - kn * mn ** 2, 0.0)
        var[k] = bn / rng.gamma(an)
        mean[k] = mn + math.sqrt(var[k] / kn) * rng.normal1()


def em_step(obs: Observations, pi0, Pi, mu, sig2, prior: Prior):
    """One EM iteration for Gaussian emissions; returns the new parameters and the old log-likelihood."""
    par, n, K = obs.forest.parent, obs.n, mu.size
    B, U, ll = upward(par, node_loglik(obs, mu, sig2, None, None), pi0, Pi)
    G, X = np.empty((n, K)), np.zeros((K, K))
    for i in range(n):                                                 # downward pass: average instead of draw
        if par[i] < 0:
            G[i] = pi0 * B[i] / (pi0 @ B[i])
        else:
            pair = (G[par[i]] / U[i])[:, None] * Pi * B[i]
            X += pair
            G[i] = pair.sum(axis=0)
    ok = ~np.isnan(obs.y)
    g, y = G[ok], obs.y[ok]
    cnt, sy, syy = g.sum(axis=0), g.T @ y, g.T @ (y * y)
    kn = prior.k0 + cnt
    m = (prior.k0 * prior.m0 + sy) / kn
    b = prior.b0 + 0.5 * (prior.k0 * prior.m0 ** 2 + syy - kn * m * m)
    p0 = G[par < 0].sum(axis=0)
    return p0 / p0.sum(), X / X.sum(axis=1, keepdims=True), m, b / (prior.a0 + 0.5 * cnt + 1.5), ll
