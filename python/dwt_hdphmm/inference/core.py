"""Shared mathematics of the inference engines (docs/14_inference_engines.md).

The inference problem of the filter learner
-------------------------------------------
``J`` LR-HR pairs give ``J`` observations of each of the ``T = 7`` free frequency bins:
``Y[j, t]`` is the normalised amplitude of the highest-PSNR filter of pair ``j`` at bin
``t + 1`` and ``W[j, t]`` its precision weight (Sect. 10.6).  One hidden chain
``z_0 .. z_{T-1}`` runs along the frequency axis and is shared by all pairs:

    beta ~ Dir(gamma/K, ..., gamma/K)          (weak limit; GEM(gamma) for the exact HDP)
    pi_0, pi_k ~ Dir(alpha * beta)              initial and transition distributions
    z_0 ~ pi_0,  z_t | z_{t-1} = j ~ pi_j
    (mu_k, sigma2_k) ~ NIG(m0, k0, a0, b0)
    Y[j, t] | z_t = k ~ N(mu_k, sigma2_k / W[j, t])
    alpha ~ Gamma(a_alpha, b_alpha),  gamma ~ Gamma(a_gamma, b_gamma)   (shape, rate)

Bins in the same state share their amplitude ``mu_k``: a hidden path is a *partition* of
the seven bins (plus state labels, which carry no information).  There are only
Bell(7) = 877 partitions, so the posterior can be computed exactly
(:mod:`dwt_hdphmm.inference.exact`) and every approximate engine can be measured against it.

This module holds what all engines share: the per-bin sufficient statistics, the
weighted Normal-Inverse-Gamma (NIG) algebra, canonical partitions, the Chinese restaurant
franchise prior of a partition, and the :class:`Posterior` summary that every engine returns.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln

from ..hdphmm import HDPHMMConfig, nig_log_evidence_w

LOG2PI = math.log(2.0 * math.pi)


# ============================================================================ the problem
@dataclass
class Problem:
    """Observations of the shared frequency chain and the prior of the filter learner."""

    Y: np.ndarray                      # (J, T) normalised amplitudes
    W: np.ndarray                      # (J, T) precision weights
    prior: HDPHMMConfig = field(default_factory=lambda: HDPHMMConfig(
        K=12, alpha=1.0, gamma=1.0, m0=0.5, k0=1e-3, a0=2.0, b0=4e-4))
    name: str = ""

    def __post_init__(self):
        self.Y = np.atleast_2d(np.asarray(self.Y, dtype=np.float64))
        self.W = np.atleast_2d(np.asarray(self.W, dtype=np.float64))
        if self.Y.shape != self.W.shape:
            raise ValueError("Y and W must have the same shape")
        J, T = self.Y.shape
        # per-bin block statistics: count, sum w, sum w y, sum w y^2, sum log w
        self.n = np.full(T, float(J))
        self.sw = self.W.sum(axis=0)
        self.swy = (self.W * self.Y).sum(axis=0)
        self.swyy = (self.W * self.Y * self.Y).sum(axis=0)
        self.slw = np.log(self.W).sum(axis=0)

    @property
    def J(self) -> int:
        return self.Y.shape[0]

    @property
    def T(self) -> int:
        return self.Y.shape[1]

    @property
    def K(self) -> int:
        return self.prior.K

    def rows(self, idx) -> "Problem":
        """The sub-problem of the pairs ``idx`` (same prior)."""
        idx = np.asarray(idx, dtype=np.int64)
        return Problem(self.Y[idx], self.W[idx], self.prior, self.name)

    # ------------------------------------------------------------------ NIG algebra
    def block_stats(self, mask) -> np.ndarray:
        """Sufficient statistics (n, sw, swy, swyy, slw) of the bins selected by ``mask``."""
        mask = np.asarray(mask, dtype=bool)
        return np.array([self.n[mask].sum(), self.sw[mask].sum(), self.swy[mask].sum(),
                         self.swyy[mask].sum(), self.slw[mask].sum()])

    def log_evidence(self, stats) -> float:
        p = self.prior
        return nig_log_evidence_w(stats[0], stats[1], stats[2], stats[3], stats[4],
                                  p.m0, p.k0, p.a0, p.b0)

    def nig_post(self, stats):
        """Weighted NIG posterior (m_n, k_n, a_n, b_n) of one cluster."""
        p = self.prior
        kn = p.k0 + stats[1]
        mn = (p.k0 * p.m0 + stats[2]) / kn
        an = p.a0 + 0.5 * stats[0]
        bn = p.b0 + 0.5 * max(p.k0 * p.m0 * p.m0 + stats[3] - kn * mn * mn, 0.0)
        return mn, kn, an, bn

    def partition_log_evidence(self, labels) -> float:
        """log p(Y | partition): emissions integrated out cluster by cluster."""
        labels = np.asarray(labels)
        return float(sum(self.log_evidence(self.block_stats(labels == c)) for c in np.unique(labels)))

    def partition_amplitude(self, labels):
        """Posterior mean and variance of the amplitude of every bin given the partition."""
        labels = np.asarray(labels)
        mean = np.empty(self.T)
        var = np.empty(self.T)
        for c in np.unique(labels):
            sel = labels == c
            mn, kn, an, bn = self.nig_post(self.block_stats(sel))
            mean[sel] = mn
            var[sel] = bn / ((an - 1.0) * kn)          # Student-t variance of mu
        return mean, var

    # --------------------------------------------------------- likelihood of one state
    def node_loglik(self, mu: np.ndarray, sig2: np.ndarray) -> np.ndarray:
        """log p(Y[:, t] | z_t = k) for emission parameters (mu_k, sigma2_k) -> (T, K)."""
        mu = np.asarray(mu, dtype=np.float64)[None, :]
        sig2 = np.asarray(sig2, dtype=np.float64)[None, :]
        quad = (self.swyy[:, None] - 2.0 * mu * self.swy[:, None] + mu * mu * self.sw[:, None]) / sig2
        return (-0.5 * self.n[:, None] * (LOG2PI + np.log(sig2)) + 0.5 * self.slw[:, None] - 0.5 * quad)


# ============================================================================ partitions
def canonical(labels) -> tuple:
    """Relabel by order of first appearance (restricted growth string): a partition key."""
    out, seen = [], {}
    for v in np.asarray(labels).tolist():
        if v not in seen:
            seen[v] = len(seen)
        out.append(seen[v])
    return tuple(out)


def set_partitions(T: int) -> np.ndarray:
    """All Bell(T) partitions of T ordered nodes as restricted growth strings -> (B, T)."""
    out = []

    def rec(prefix, mx):
        if len(prefix) == T:
            out.append(prefix)
            return
        for v in range(mx + 2):
            rec(prefix + [v], max(mx, v))

    rec([0], 0)
    return np.array(out, dtype=np.int64)


def n_blocks(labels) -> int:
    return int(np.unique(np.asarray(labels)).size)


def partition_label(labels) -> str:
    """Readable partition of the bins 1..T, e.g. (0,1,2,3,4,5,5) -> '1|2|3|4|5|67'."""
    lab = canonical(labels)
    blocks = {}
    for t, c in enumerate(lab):
        blocks.setdefault(c, []).append(str(t + 1))
    return "|".join("".join(b) for b in blocks.values())


# ===================================================== Chinese restaurant franchise prior
_STIRLING: dict = {}


def log_stirling1(n: int, m: int) -> float:
    """log of the unsigned Stirling number of the first kind s(n, m)."""
    key = (n, m)
    if key not in _STIRLING:
        if n == 0 and m == 0:
            v = 1.0
        elif n == 0 or m == 0 or m > n:
            v = 0.0
        else:
            # s(n, m) = s(n-1, m-1) + (n-1) s(n-1, m), computed exactly with integers
            tab = [[0] * (n + 1) for _ in range(n + 1)]
            tab[0][0] = 1
            for i in range(1, n + 1):
                for j in range(1, i + 1):
                    tab[i][j] = tab[i - 1][j - 1] + (i - 1) * tab[i - 1][j]
            v = float(tab[n][m])
        _STIRLING[key] = math.log(v) if v > 0 else -math.inf
    return _STIRLING[key]


def restaurant_counts(labels):
    """Customers of the franchise: row 0 = initial restaurant, row 1 + j = transitions out of j.

    ``labels`` is a canonical path with k blocks; returns an int array (k + 1, k).
    """
    labels = np.asarray(labels, dtype=np.int64)
    k = int(labels.max()) + 1
    cnt = np.zeros((k + 1, k), dtype=np.int64)
    cnt[0, labels[0]] += 1
    for a, b in zip(labels[:-1], labels[1:]):
        cnt[1 + a, b] += 1
    return cnt


@dataclass
class FranchiseTerms:
    """Everything the prior of one partition needs, independent of (alpha, gamma)."""

    k: int                      # number of blocks (dishes)
    n_rest: np.ndarray          # customers per restaurant (non-empty restaurants)
    combos_m: np.ndarray        # (C,) total tables m.. of every table configuration
    combos_logs: np.ndarray     # (C,) sum of log Stirling numbers
    combos_col: np.ndarray      # (C, k) tables per dish m.k


def franchise_terms(labels) -> FranchiseTerms:
    """Enumerate the table configurations m_{rk} in 1..n_{rk} of a partition's franchise."""
    cnt = restaurant_counts(canonical(labels))
    k = cnt.shape[1]
    cells = [(r, c, int(cnt[r, c])) for r in range(cnt.shape[0]) for c in range(k) if cnt[r, c] > 0]
    ranges = [range(1, n + 1) for _, _, n in cells]
    ms, logs, cols = [], [], []
    for combo in itertools.product(*ranges):
        col = np.zeros(k)
        ls = 0.0
        for (r, c, n), m in zip(cells, combo):
            col[c] += m
            ls += log_stirling1(n, m)
        ms.append(sum(combo))
        logs.append(ls)
        cols.append(col)
    n_rest = cnt.sum(axis=1)
    return FranchiseTerms(k, n_rest[n_rest > 0].astype(np.float64), np.array(ms, dtype=np.float64),
                          np.array(logs), np.array(cols))


def log_prior_partition(terms: FranchiseTerms, alpha, gamma, K: int | None):
    """log p(partition | alpha, gamma) of the HDP-HMM, vectorised over alpha and gamma.

    ``K`` = truncation of the weak limit (labels counted: K! / (K - k)! labelings of the
    partition, all equally likely), ``K = None`` = the exact HDP (Chinese restaurant franchise).
    For a labelled path (Teh et al. 2006, with the transition rows and beta integrated out)

        p(z | alpha, beta) = prod_r Gamma(alpha) / Gamma(alpha + n_r.) prod_k Gamma(alpha beta_k + n_rk) / Gamma(alpha beta_k)

    and Gamma(x + n) / Gamma(x) = sum_m s(n, m) x^m turns the beta-dependence into monomials
    beta_k^{m.k}, whose expectation under the prior of beta is closed-form.
    """
    alpha = np.asarray(alpha, dtype=np.float64)
    gamma = np.asarray(gamma, dtype=np.float64)
    a = alpha[..., None]
    g = gamma[..., None]
    rest = np.sum(gammaln(alpha)[..., None] - gammaln(a + terms.n_rest), axis=-1)
    mtot = terms.combos_m
    if K is None:
        top = (terms.k * np.log(g) + gammaln(g) - gammaln(g + mtot)
               + np.sum(gammaln(terms.combos_col), axis=1))
        lab = 0.0
    else:
        gk = g / K
        top = (gammaln(g) - gammaln(g + mtot)
               + np.sum(gammaln(gk[..., None] + terms.combos_col) - gammaln(gk[..., None]), axis=-1))
        lab = math.lgamma(K + 1) - math.lgamma(K - terms.k + 1) if terms.k <= K else -math.inf
    inner = terms.combos_logs + mtot * np.log(a) + top
    mx = np.max(inner, axis=-1, keepdims=True)
    return rest + lab + (mx[..., 0] + np.log(np.sum(np.exp(inner - mx), axis=-1)))


def log_gamma_density(x, shape: float, rate: float):
    x = np.asarray(x, dtype=np.float64)
    return shape * math.log(rate) - math.lgamma(shape) + (shape - 1.0) * np.log(x) - rate * x


# ============================================================================== posterior
@dataclass
class Posterior:
    """What every engine returns: a summary of its (approximate) posterior.

    ``partitions`` / ``weights`` hold the distribution over canonical partitions the engine
    represents (exact enumeration, sampled frequencies, the partition law of a variational
    q(z), or a single point estimate).  ``amp_mean`` / ``amp_sd`` are the posterior mean and
    standard deviation of the seven amplitudes, ``coassign[s, t] = P(z_s = z_t)``.
    """

    engine: str
    amp_mean: np.ndarray
    amp_sd: np.ndarray
    coassign: np.ndarray
    partitions: np.ndarray                      # (P, T) canonical partitions
    weights: np.ndarray                         # (P,) probabilities (sum to 1)
    n_states_pmf: np.ndarray                    # P(number of blocks = 1..T)
    alpha: tuple = (float("nan"), float("nan"))  # posterior mean, s.d. (nan when not inferred)
    gamma: tuple = (float("nan"), float("nan"))
    log_evidence: float = float("nan")          # exact log p(Y) or a lower bound (ELBO)
    seconds: float = 0.0
    iterations: int = 0
    trace: dict = field(default_factory=dict)    # per-iteration diagnostics of the engine
    extra: dict = field(default_factory=dict)

    def top(self, n: int = 10):
        o = np.argsort(-self.weights)[:n]
        return [(tuple(self.partitions[i]), float(self.weights[i])) for i in o]

    def map_partition(self) -> tuple:
        return tuple(self.partitions[int(np.argmax(self.weights))])


def summarize_partitions(problem: Problem, partitions, weights):
    """Amplitude mean / s.d., co-assignment and number-of-states law of a partition mixture.

    Amplitudes are Rao-Blackwellised: given a partition, every cluster amplitude has the
    closed-form NIG posterior, so the mixture moments are exact for the represented law.
    """
    partitions = np.asarray(partitions, dtype=np.int64)
    weights = np.asarray(weights, dtype=np.float64)
    weights = weights / weights.sum()
    T = problem.T
    m1 = np.zeros(T)
    m2 = np.zeros(T)
    C = np.zeros((T, T))
    ns = np.zeros(T)
    for lab, w in zip(partitions, weights):
        if w == 0.0:
            continue
        mean, var = problem.partition_amplitude(lab)
        m1 += w * mean
        m2 += w * (var + mean * mean)
        C += w * (lab[:, None] == lab[None, :])
        ns[n_blocks(lab) - 1] += w
    sd = np.sqrt(np.maximum(m2 - m1 * m1, 0.0))
    return m1, sd, C, ns


def collect_partitions(paths) -> tuple[np.ndarray, np.ndarray]:
    """Empirical law of canonical partitions of sampled paths -> (partitions, frequencies)."""
    counts: dict = {}
    for p in np.asarray(paths):
        key = canonical(p)
        counts[key] = counts.get(key, 0) + 1
    keys = sorted(counts, key=lambda k: -counts[k])
    parts = np.array(keys, dtype=np.int64).reshape(len(keys), -1)
    freq = np.array([counts[k] for k in keys], dtype=np.float64)
    return parts, freq / freq.sum()


def posterior_from_partitions(problem: Problem, engine: str, partitions, weights, **kw) -> Posterior:
    m, sd, C, ns = summarize_partitions(problem, partitions, weights)
    w = np.asarray(weights, dtype=np.float64)
    return Posterior(engine, m, sd, C, np.asarray(partitions, dtype=np.int64), w / w.sum(), ns, **kw)


# ======================================================================== comparison metrics
def tv_distance(p_parts, p_w, q_parts, q_w) -> float:
    """Total-variation distance between two laws over canonical partitions."""
    a = {tuple(x): float(w) for x, w in zip(np.asarray(p_parts), p_w)}
    b = {tuple(x): float(w) for x, w in zip(np.asarray(q_parts), q_w)}
    keys = set(a) | set(b)
    return 0.5 * sum(abs(a.get(k, 0.0) - b.get(k, 0.0)) for k in keys)


def adjusted_rand_index(a, b) -> float:
    """Adjusted Rand index of two partitions of the same nodes (1 = identical)."""
    a = np.asarray(a)
    b = np.asarray(b)
    n = a.size
    ua, ia = np.unique(a, return_inverse=True)
    ub, ib = np.unique(b, return_inverse=True)
    cont = np.zeros((ua.size, ub.size))
    np.add.at(cont, (ia, ib), 1)
    comb2 = lambda x: x * (x - 1) / 2.0
    s_ij = comb2(cont).sum()
    s_a = comb2(cont.sum(axis=1)).sum()
    s_b = comb2(cont.sum(axis=0)).sum()
    tot = comb2(n)
    exp = s_a * s_b / tot if tot > 0 else 0.0
    mx = 0.5 * (s_a + s_b)
    if mx == exp:
        return 1.0
    return float((s_ij - exp) / (mx - exp))


def compare(post: Posterior, ref: Posterior) -> dict:
    """Distances of an engine's posterior from a reference (usually the exact posterior)."""
    return {
        "tv_partition": tv_distance(post.partitions, post.weights, ref.partitions, ref.weights),
        "max_abs_coassign": float(np.max(np.abs(post.coassign - ref.coassign))),
        "max_abs_amp_mean": float(np.max(np.abs(post.amp_mean - ref.amp_mean))),
        "rms_amp_mean": float(np.sqrt(np.mean((post.amp_mean - ref.amp_mean) ** 2))),
        "sd_ratio_median": float(np.median(post.amp_sd / np.maximum(ref.amp_sd, 1e-300))),
        "tv_n_states": 0.5 * float(np.sum(np.abs(post.n_states_pmf - ref.n_states_pmf))),
        "p_ref_map": float(dict(zip(map(tuple, post.partitions), post.weights)).get(ref.map_partition(), 0.0)),
    }
