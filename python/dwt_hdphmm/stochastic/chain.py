"""The collapsed Gibbs sampler of the filter learner as a finite Markov chain (docs/16).

With the transition rows, the global weights, the emissions and the concentrations integrated out, the state of
the sampler is the partition of the seven frequency bins, one of Bell(7) = 877.  Its transition matrix is then an
877 x 877 matrix that can be written down, and every property of the sampler is computed instead of estimated:
stationarity, spectrum, total-variation distance after s sweeps, mixing and hitting times, asymptotic variances.

One single-site update of bin t draws the block of t from its conditional law given the other six bins.  On the
partitions this is the projection

    P_t(x, y) = pi(y) / sum_{y' in N_t(x)} pi(y')      for y in N_t(x),

N_t(x) = the partitions that agree with x on the other bins.  Compositions of the P_t give the scans:

    systematic   K = P_1 P_2 ... P_7                       (one sweep of the repository's step 1)
    random       K = (1/7 sum_t P_t)^7                     (seven updates of randomly chosen bins)
    palindromic  K = P_1 ... P_7 P_7 ... P_1               (two sweeps, reversible)

:func:`split_merge` adds the Metropolis-Hastings moves that split a block or merge two blocks in one step.
"""

from __future__ import annotations

import math
from functools import lru_cache

import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import LinearOperator, eigs, eigsh
from scipy.special import logsumexp

from ..inference.core import Problem, set_partitions
from ..inference.exact import ExactEnumeration


# ============================================================================== target distribution
def log_target(problem: Problem, model: str = "weak-limit", power: float = 1.0, hyper=None) -> np.ndarray:
    """log pi(partition), normalised, for all partitions of the bins.

    alpha and gamma are integrated over their priors (``hyper = (alpha, gamma)`` fixes them); ``power`` raises the
    likelihood to an inverse temperature.
    """
    T = problem.T
    parts = set_partitions(T)
    ev = _log_evidence(problem)
    eng = ExactEnumeration(model)
    if hyper is None:
        prior = logsumexp(eng.prior_grid(T, problem.K if model == "weak-limit" else None, problem.prior)[2], axis=(1, 2))
    else:
        from ..inference.core import franchise_terms, log_prior_partition
        K = problem.K if model == "weak-limit" else None
        prior = np.array([float(log_prior_partition(franchise_terms(p), hyper[0], hyper[1], K)) for p in parts])
    lp = prior + power * ev
    return lp - logsumexp(lp)


def _log_evidence(problem: Problem) -> np.ndarray:
    """log p(Y | partition) from the evidences of the 2^T - 1 subsets of the bins."""
    T = problem.T
    parts = set_partitions(T)
    sub = np.zeros(1 << T)
    for m in range(1, 1 << T):
        sub[m] = problem.log_evidence(problem.block_stats([(m >> t) & 1 for t in range(T)]))
    masks = np.zeros((parts.shape[0], T), dtype=np.int64)
    for t in range(T):
        masks[np.arange(parts.shape[0]), parts[:, t]] |= 1 << t
    return sub[masks].sum(axis=1)


# ======================================================================================= the kernels
@lru_cache(maxsize=8)
def neighbourhoods(T: int):
    """For every bin t, the index of the neighbourhood N_t(x) of every partition x (partition of the other bins)."""
    parts = set_partitions(T)
    out = np.empty((T, parts.shape[0]), dtype=np.int64)
    for t in range(T):
        rest = np.delete(parts, t, axis=1)
        canon = np.empty_like(rest)                                    # relabel by first appearance
        for i, r in enumerate(rest):
            seen: dict = {}
            canon[i] = [seen.setdefault(v, len(seen)) for v in r]
        out[t] = np.unique(canon, axis=0, return_inverse=True)[1].ravel()
    return out


class PartitionChain:
    """Single-site Gibbs updates on the partitions of T bins with target ``exp(log_pi)``."""

    def __init__(self, log_pi: np.ndarray, T: int = 7):
        self.T = T
        self.parts = set_partitions(T)
        self.log_pi = log_pi - logsumexp(log_pi)
        self.pi = np.exp(self.log_pi)
        self.size = self.pi.size
        self.nb = neighbourhoods(T)
        self.p = np.empty((T, self.size))                              # conditional probability of y in its neighbourhood
        for t in range(T):
            mx = np.full(self.nb[t].max() + 1, -np.inf)
            np.maximum.at(mx, self.nb[t], self.log_pi)
            w = np.exp(self.log_pi - mx[self.nb[t]])
            self.p[t] = w / np.bincount(self.nb[t], weights=w)[self.nb[t]]
        self.q = np.sqrt(self.p)

    # ---------------------------------------------------------------- action of the updates
    def left(self, mu: np.ndarray, t: int) -> np.ndarray:
        """Law of the state after updating bin t from the law ``mu`` (rows of a matrix are laws)."""
        mu = np.atleast_2d(mu)
        S = self._sum(t)
        return (mu @ S) @ S.T * self.p[t]

    def right(self, f: np.ndarray, t: int) -> np.ndarray:
        """Conditional expectation (P_t f)(x) = E[f after updating bin t | x]."""
        return self._sum(t) @ (self._sum(t).T @ (self.p[t][:, None] * f.reshape(self.size, -1)))

    @lru_cache(maxsize=None)
    def _sum(self, t: int):
        n = self.nb[t].max() + 1
        return sp.csr_matrix((np.ones(self.size), (np.arange(self.size), self.nb[t])), shape=(self.size, n))

    def symmetric(self, t: int):
        """S_t = D^{1/2} P_t D^{-1/2}, an orthogonal projection."""
        S = self._sum(t).multiply(self.q[t][:, None]).tocsr()
        return S @ S.T

    def kernel(self, scan: str = "systematic") -> np.ndarray:
        """Dense transition matrix of one sweep."""
        I = np.eye(self.size)
        if scan == "systematic":
            for t in range(self.T):
                I = self.left(I, t)
            return I
        if scan == "random":
            one = sum(self.left(np.eye(self.size), t) for t in range(self.T)) / self.T
            return np.linalg.matrix_power(one, self.T)
        if scan == "palindromic":
            for t in list(range(self.T)) + list(range(self.T))[::-1]:
                I = self.left(I, t)
            return I
        raise ValueError(scan)

    # ---------------------------------------------------------------------- spectrum
    def random_scan_eigenvalues(self) -> np.ndarray:
        """All eigenvalues of (1/T) sum_t P_t (one update), largest first; real and in [0, 1]."""
        M = sum(self.symmetric(t).toarray() for t in range(self.T)) / self.T
        return np.sort(np.linalg.eigvalsh(M))[::-1]

    def second_random(self, extra=None, weight: float = 0.0) -> float:
        """Second eigenvalue of one random update, optionally mixed with a reversible kernel (symmetrised)."""
        M = sum(self.symmetric(t) for t in range(self.T)) / self.T
        if extra is not None:
            M = (1.0 - weight) * M + weight * extra
        r = np.sqrt(self.pi)
        op = LinearOperator((self.size, self.size), matvec=lambda x: M @ x - r * (r @ x), dtype=np.float64)
        return float(eigsh(op, k=1, which="LA", tol=1e-12, return_eigenvectors=False)[0])

    def second_systematic(self, extra=None, moves: int = 0) -> float:
        """Modulus of the second eigenvalue of one systematic sweep (followed by ``moves`` steps of ``extra``)."""
        S = [self.symmetric(t) for t in range(self.T)]
        r = np.sqrt(self.pi)

        def mv(x):
            x = np.ravel(x)
            y = x - r * (r @ x)
            for _ in range(moves):
                y = extra @ y
            for A in S[::-1]:
                y = A @ y
            return y
        op = LinearOperator((self.size, self.size), matvec=mv, dtype=np.float64)
        return float(np.abs(eigs(op, k=1, which="LM", tol=1e-10, return_eigenvectors=False, v0=np.random.default_rng(0).random(self.size))[0]))

    # --------------------------------------------------------------- distance to stationarity
    def index(self, labels) -> int:
        from ..inference.core import canonical
        return int(np.flatnonzero((self.parts == np.array(canonical(labels))).all(axis=1))[0])

    def tv_profile(self, start: np.ndarray, sweeps: int, moves=None, n_moves: int = 0) -> np.ndarray:
        """Total-variation distance after 0..sweeps systematic sweeps, one row per starting state (or law)."""
        mu = np.zeros((len(start), self.size))
        mu[np.arange(len(start)), start] = 1.0
        out = [0.5 * np.abs(mu - self.pi).sum(axis=1)]
        for _ in range(sweeps):
            for t in range(self.T):
                mu = self.left(mu, t)
            for _m in range(n_moves):
                mu = np.asarray((moves.T @ mu.T).T)
            out.append(0.5 * np.abs(mu - self.pi).sum(axis=1))
        return np.array(out).T

    def mixing_time(self, eps: float = 0.25, max_sweeps: int = 100000) -> int:
        """min{s : max_x TV(K^s(x, .), pi) <= eps} for the systematic scan, by doubling and bisection."""
        K = self.kernel()
        d = lambda A: 0.5 * np.abs(A - self.pi).sum(axis=1).max()
        if d(K) <= eps:
            return 1
        pw = [K]
        while d(pw[-1]) > eps:
            pw.append(pw[-1] @ pw[-1])
            if 2 ** (len(pw) - 1) > max_sweeps:
                return max_sweeps
        s, A = 2 ** (len(pw) - 2), pw[-2]
        for j in range(len(pw) - 3, -1, -1):
            B = A @ pw[j]
            if d(B) > eps:
                A, s = B, s + 2 ** j
        return s + 1


# ============================================================================ split-merge moves
def split_merge(chain: PartitionChain) -> tuple[sp.csr_matrix, sp.csr_matrix]:
    """Metropolis-Hastings split-merge kernel and its symmetrised form D^{1/2} Q D^{-1/2}.

    A pair of bins (i, j) is drawn uniformly.  If they share a block, the block is split: every other member goes to
    the side of i or of j with probability 1/2.  If not, their blocks are merged.  A split of a block of size b is
    proposed with probability 2^-(b-2) and its reverse with probability 1, so the acceptance probabilities are
    min(1, 2^(b-2) pi(split) / pi(merged)) and min(1, 2^-(b-2) pi(merged) / pi(split)).
    """
    T, parts, lp = chain.T, chain.parts, chain.log_pi
    code = {tuple(p): i for i, p in enumerate(parts)}
    pairs = [(i, j) for i in range(T) for j in range(i + 1, T)]
    r, c, v, s = [], [], [], []

    def canon(x):
        seen: dict = {}
        return tuple(seen.setdefault(a, len(seen)) for a in x)
    for x, lab in enumerate(parts):
        for i, j in pairs:
            if lab[i] != lab[j]:
                continue
            others = [k for k in range(T) if lab[k] == lab[i] and k not in (i, j)]
            b = len(others)
            for m in range(1 << b):                                    # every split of the block that separates i and j
                y = lab.copy()
                y[j] = T
                for q, k in enumerate(others):
                    if (m >> q) & 1:
                        y[k] = T
                yi = code[canon(y)]
                fwd = 0.5 ** b * min(1.0, math.exp(min(0.0, b * math.log(2.0) + lp[yi] - lp[x]))) / len(pairs)
                bwd = min(1.0, math.exp(min(0.0, -b * math.log(2.0) + lp[x] - lp[yi]))) / len(pairs)
                sym = math.sqrt(fwd * bwd)                             # = fwd sqrt(pi_x / pi_y) by detailed balance
                r += [x, yi]
                c += [yi, x]
                v += [fwd, bwd]
                s += [sym, sym]
    n = chain.size
    Q = sp.csr_matrix((v, (r, c)), shape=(n, n))
    S = sp.csr_matrix((s, (r, c)), shape=(n, n))
    stay = sp.diags(1.0 - np.asarray(Q.sum(axis=1)).ravel())
    return (Q + stay).tocsr(), (S + stay).tocsr()


# ====================================================================== functionals of a kernel
def asymptotic_variance(K: np.ndarray, pi: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Variance constant of the central limit theorem, lim n Var(mean of f over n sweeps), for columns of ``f``.

    v = 2 <f_c, g> - <f_c, f_c> with the solution g of the Poisson equation (I - K + 1 pi) g = f_c.
    """
    f = f.reshape(pi.size, -1)
    fc = f - pi @ f
    g = np.linalg.solve(np.eye(pi.size) - K + np.outer(np.ones(pi.size), pi), fc)
    return 2.0 * np.einsum("i,ij,ij->j", pi, fc, g) - np.einsum("i,ij,ij->j", pi, fc, fc)


def autocorrelation(K: np.ndarray, pi: np.ndarray, f: np.ndarray, lags: int) -> np.ndarray:
    """Exact stationary autocorrelation of f(X_s) at lags 0..lags."""
    fc = f - pi @ f
    g, out = fc.copy(), []
    for _ in range(lags + 1):
        out.append(pi @ (fc * g))
        g = K @ g
    return np.array(out) / out[0]


def hitting_times(K: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Expected number of sweeps until the chain first enters the set ``target`` (boolean mask), from every state."""
    q = ~target
    h = np.zeros(K.shape[0])
    h[q] = np.linalg.solve(np.eye(int(q.sum())) - K[np.ix_(q, q)], np.ones(int(q.sum())))
    return h


def irreversible_flux(K: np.ndarray, pi: np.ndarray) -> float:
    """Share of the stationary probability flux between different states that is not balanced by the reverse flux."""
    F = pi[:, None] * K
    np.fill_diagonal(F, 0.0)
    return float(0.5 * np.abs(F - F.T).sum() / F.sum())


def conductance_of_slow_mode(M: np.ndarray, pi: np.ndarray) -> tuple[float, np.ndarray]:
    """Smallest conductance among the level sets of the slowest eigenfunction of a reversible kernel (sweep cut)."""
    r = np.sqrt(np.maximum(pi, 1e-300))
    S = r[:, None] * M / r[None, :]
    w, V = np.linalg.eigh(0.5 * (S + S.T))
    f = V[:, -2] / r
    o = np.argsort(f)
    F = pi[:, None] * M
    F = F[np.ix_(o, o)]
    c = np.cumsum(pi[o])
    inside = np.array([F[:k, k:].sum() for k in range(1, pi.size)])
    phi = inside / np.minimum(c[:-1], 1.0 - c[:-1]).clip(1e-300)
    k = int(np.argmin(phi)) + 1
    mask = np.zeros(pi.size, dtype=bool)
    mask[o[:k]] = True
    return float(phi[k - 1]), mask


def coordinate_ascent(chain: PartitionChain, count: bool = False):
    """Zero-temperature limit of the sampler: every update takes the most probable block.  Returns the end state of
    every starting partition (with ``count`` also the sweeps it takes, the last one without a change); the fixed
    points are the local maxima of pi under single-bin moves."""
    best = np.empty((chain.T, chain.size), dtype=np.int64)
    for t in range(chain.T):
        o = np.lexsort((np.arange(chain.size), -chain.log_pi, chain.nb[t]))
        first = np.unique(chain.nb[t][o], return_index=True)[1]
        best[t] = o[first][chain.nb[t]]
    x, sweeps = np.arange(chain.size), np.ones(chain.size, dtype=np.int64)
    while True:
        y = x
        for t in range(chain.T):
            y = best[t][y]
        if np.array_equal(x, y):
            return (x, sweeps) if count else x
        sweeps += x != y
        x = y


def annealing_law(log_pi: np.ndarray, powers: np.ndarray, start: np.ndarray, T: int = 7) -> np.ndarray:
    """Exact law of the state after a sweep at each of the ``powers`` of the posterior, from the law ``start``."""
    mu = np.atleast_2d(start)
    for b in powers:
        ch = PartitionChain(b * log_pi, T)
        for t in range(T):
            mu = ch.left(mu, t)
    return mu[0]
