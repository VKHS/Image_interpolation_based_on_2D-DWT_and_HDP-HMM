"""Dirichlet-process side examples (docs/11_dirichlet_processes.md)."""

from __future__ import annotations

import math

import numpy as np
from scipy.special import gammaln

from ..rng import PortableRNG, categorical


# ----------------------------------------------------------------- stick breaking
def stick_breaking(alpha: float, n_atoms: int, rng: PortableRNG) -> np.ndarray:
    """GEM(alpha) weights w_k = v_k prod_{l<k} (1 - v_l), v_k ~ Beta(1, alpha), truncated at n_atoms."""
    v = np.array([rng.beta(1.0, alpha) for _ in range(n_atoms)])
    rest = np.concatenate([[1.0], np.cumprod(1.0 - v)[:-1]])
    return v * rest


def expected_stick_weights(alpha: float, n_atoms: int) -> np.ndarray:
    """E[w_k] = (1 / (1 + alpha)) (alpha / (1 + alpha))^(k-1)."""
    k = np.arange(n_atoms)
    return (1.0 / (1.0 + alpha)) * (alpha / (1.0 + alpha)) ** k


def dp_draw(alpha: float, n_atoms: int, rng: PortableRNG):
    """Truncated draw G = sum_k w_k delta(theta_k) of DP(alpha, N(0, 1)): weights first, then atoms."""
    w = stick_breaking(alpha, n_atoms, rng)
    theta = rng.normal(n_atoms)
    return theta, w


# ------------------------------------------------------------ Chinese restaurant process
def crp(n: int, alpha: float, rng: PortableRNG):
    """Seat n customers: existing table k with prob. n_k / (i + alpha), a new one with alpha / (i + alpha).

    Returns the table of each customer and the number of occupied tables after each customer.
    """
    counts: list[float] = []
    z = np.empty(n, dtype=np.int64)
    n_tables = np.empty(n, dtype=np.int64)
    u = rng.uniform(n)
    for i in range(n):
        w = np.array(counts + [alpha])
        k = int(categorical(w[None, :], u[i:i + 1])[0])
        if k == len(counts):
            counts.append(1.0)
        else:
            counts[k] += 1.0
        z[i] = k
        n_tables[i] = len(counts)
    return z, n_tables


def expected_tables(n: int, alpha: float) -> np.ndarray:
    """E[K_i] = sum_{l=1}^{i} alpha / (alpha + l - 1) for i = 1..n (grows like alpha log(1 + n / alpha))."""
    i = np.arange(1, n + 1)
    return np.cumsum(alpha / (alpha + i - 1.0))


def polya_urn(n: int, alpha: float, rng: PortableRNG) -> np.ndarray:
    """Blackwell-MacQueen urn with base N(0, 1): a fresh draw w.p. alpha/(i+alpha), else a copy."""
    out = np.empty(n)
    for i in range(n):
        if rng.uniform1() < alpha / (i + alpha):
            out[i] = rng.normal1()
        else:
            out[i] = out[int(rng.uniform1() * i)]
    return out


# --------------------------------------------------------------- DP mixture (collapsed)
def _nig_logZ(n, sy, syy, m0, k0, a0, b0):
    """Vectorised Normal-inverse-gamma log evidence of n observations with sums sy, syy."""
    kn = k0 + n
    mn = (k0 * m0 + sy) / kn
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * np.maximum(syy + k0 * m0 * m0 - kn * mn * mn, 1e-300)
    return (-0.5 * n * math.log(2.0 * math.pi) + 0.5 * (math.log(k0) - np.log(kn))
            + a0 * math.log(b0) - an * np.log(bn) + gammaln(an) - gammaln(a0))


def dp_mixture_gibbs(y: np.ndarray, alpha: float, n_sweeps: int, rng: PortableRNG, *,
                     m0: float = 0.0, k0: float = 0.05, a0: float = 2.0, b0: float = 0.5,
                     resample_alpha: bool = True, a_alpha: float = 1.0, b_alpha: float = 1.0):
    """Collapsed Gibbs sampler of a 1-D DP mixture of Gaussians (Neal 2000, Algorithm 3).

    For each observation in turn: remove it from its cluster, then seat it at cluster k with
    probability proportional to n_k p(y_i | y_k) or at a new cluster proportional to
    alpha p(y_i) — the CRP conditionals (Eqs. 7-8 of the article) with the NIG predictive.
    After each sweep alpha is resampled (Escobar & West 1995). One uniform per observation.
    """
    y = np.asarray(y, dtype=np.float64)
    n = y.size
    z = np.zeros(n, dtype=np.int64)
    cnt = [float(n)]
    sy = [float(y.sum())]
    syy = [float((y * y).sum())]
    tr = {"K": np.empty(n_sweeps, dtype=np.int64), "alpha": np.empty(n_sweeps), "z": []}
    for it in range(n_sweeps):
        u = rng.uniform(n)
        for i in range(n):
            k = z[i]
            cnt[k] -= 1.0
            sy[k] -= y[i]
            syy[k] -= y[i] * y[i]
            if cnt[k] == 0.0:                              # remove the empty cluster
                last = len(cnt) - 1
                if k != last:
                    cnt[k], sy[k], syy[k] = cnt[last], sy[last], syy[last]
                    z[z == last] = k
                cnt.pop()
                sy.pop()
                syy.pop()
            c = np.array(cnt)
            s1 = np.array(sy)
            s2 = np.array(syy)
            lpred = _nig_logZ(c + 1.0, s1 + y[i], s2 + y[i] ** 2, m0, k0, a0, b0) \
                - _nig_logZ(c, s1, s2, m0, k0, a0, b0)
            lz_prior = float(_nig_logZ(1.0, y[i], y[i] ** 2, m0, k0, a0, b0))
            lp = np.concatenate([np.log(c) + lpred, [math.log(alpha) + lz_prior]])
            p = np.exp(lp - lp.max())
            k = int(categorical(p[None, :], u[i:i + 1])[0])
            if k == len(cnt):
                cnt.append(0.0)
                sy.append(0.0)
                syy.append(0.0)
            cnt[k] += 1.0
            sy[k] += y[i]
            syy[k] += y[i] * y[i]
            z[i] = k
        K = len(cnt)
        if resample_alpha:
            eta = rng.beta(alpha + 1.0, float(n))
            rate = b_alpha - math.log(eta)
            odds = (a_alpha + K - 1.0) / (n * rate)
            shape = a_alpha + K if rng.uniform1() < odds / (1.0 + odds) else a_alpha + K - 1.0
            alpha = rng.gamma(shape) / rate
        tr["K"][it] = K
        tr["alpha"][it] = alpha
        tr["z"].append(z.copy())
    tr["z"] = np.array(tr["z"])
    return tr


def dp_mixture_predictive(y: np.ndarray, z: np.ndarray, alpha: float, grid: np.ndarray, *,
                          m0: float = 0.0, k0: float = 0.05, a0: float = 2.0, b0: float = 0.5):
    """Posterior predictive density p(y* | z, y) on a grid: CRP weights times NIG predictives."""
    labels = np.unique(z)
    n = y.size
    dens = np.zeros_like(grid, dtype=np.float64)
    for k in labels:
        yk = y[z == k]
        nk = float(yk.size)
        lz = _nig_logZ(nk, yk.sum(), (yk ** 2).sum(), m0, k0, a0, b0)
        lzp = _nig_logZ(nk + 1.0, yk.sum() + grid, (yk ** 2).sum() + grid ** 2, m0, k0, a0, b0)
        dens += nk / (n + alpha) * np.exp(lzp - lz)
    dens += alpha / (n + alpha) * np.exp(_nig_logZ(1.0, grid, grid ** 2, m0, k0, a0, b0))
    return dens


# ------------------------------------------------------------------ hierarchical DP
def hdp_draws(gamma: float, alpha: float, J: int, n_atoms: int, rng: PortableRNG):
    """Truncated HDP draw: G0 = sum beta_k delta(theta_k) with beta ~ GEM(gamma), and
    G_j = sum pi_jk delta(theta_k) with pi_j ~ Dir(alpha beta) — all groups share the atoms."""
    beta = stick_breaking(gamma, n_atoms, rng)
    beta = beta / beta.sum()
    theta = rng.normal(n_atoms)
    pis = np.array([rng.dirichlet(alpha * beta) for _ in range(J)])
    return theta, beta, pis


def independent_dp_draws(alpha: float, J: int, n_atoms: int, rng: PortableRNG):
    """J independent DP(alpha, N(0, 1)) draws: with a continuous base they share no atom."""
    out = []
    for _ in range(J):
        theta, w = dp_draw(alpha, n_atoms, rng)
        out.append((theta, w))
    return out


def chinese_restaurant_franchise(n_customers, alpha: float, gamma: float, rng: PortableRNG):
    """Simulate the CRF: in restaurant j a customer joins table t w.p. ∝ n_jt or opens a table
    w.p. ∝ alpha; a new table orders dish d w.p. ∝ m_d (tables serving d anywhere) or a new
    dish w.p. ∝ gamma. Returns, per restaurant, the list of (dish, customers) of its tables."""
    m_dish: list[float] = []
    restaurants = []
    for nj in n_customers:
        tables: list[list] = []            # [dish, customers]
        for _ in range(int(nj)):
            w = np.array([t[1] for t in tables] + [alpha], dtype=np.float64)
            t = int(categorical(w[None, :], rng.uniform(1))[0])
            if t == len(tables):
                wd = np.array(m_dish + [gamma], dtype=np.float64)
                d = int(categorical(wd[None, :], rng.uniform(1))[0])
                if d == len(m_dish):
                    m_dish.append(0.0)
                m_dish[d] += 1.0
                tables.append([d, 0])
            tables[t][1] += 1
        restaurants.append([(d, c) for d, c in tables])
    return restaurants, np.array(m_dish)


# ---------------------------------------------------------- Chinese restaurant table
def crt_sample(n: int, a: float, rng: PortableRNG) -> int:
    """Number of tables m ~ CRT(n, a) = sum_{i=1}^{n} Bernoulli(a / (a + i - 1))."""
    u = rng.uniform(n)
    i = np.arange(n)
    return int(np.sum(u < a / (a + i)))


def crt_pmf(n: int, a: float) -> np.ndarray:
    """Exact P(m | n, a) = |s(n, m)| a^m Gamma(a) / Gamma(a + n), m = 0..n (unsigned Stirling numbers)."""
    ls = np.full(n + 1, -np.inf)              # log |s(i, m)| for the current i
    ls[0] = 0.0
    for i in range(n):                          # |s(i+1, m)| = i |s(i, m)| + |s(i, m-1)|
        new = np.full(n + 1, -np.inf)
        new[1:] = np.logaddexp(ls[1:] + (math.log(i) if i > 0 else -np.inf), ls[:-1])
        new[0] = ls[0] + (math.log(i) if i > 0 else -np.inf)
        ls = new
    m = np.arange(n + 1)
    lp = ls + m * math.log(a) + gammaln(a) - gammaln(a + n)
    return np.exp(lp - np.logaddexp.reduce(lp))


# --------------------------------------------------------------- weak-limit prior
def weak_limit_weights(gamma: float, K: int, rng: PortableRNG) -> np.ndarray:
    """beta ~ Dir(gamma/K, ..., gamma/K): the finite approximation of GEM(gamma) used by the sampler."""
    return rng.dirichlet(np.full(K, gamma / K))


def hdp_hmm_prior_transitions(alpha: float, gamma: float, K: int, rng: PortableRNG):
    """beta ~ Dir(gamma/K), pi_j ~ Dir(alpha beta): one prior draw of the HDP-HMM transition matrix."""
    beta = weak_limit_weights(gamma, K, rng)
    Pi = np.array([rng.dirichlet(alpha * beta) for _ in range(K)])
    return beta, Pi
