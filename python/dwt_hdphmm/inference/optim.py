"""Point-estimate engines: EM (Baum-Welch), hard EM (Viterbi training) and small-variance asymptotics.

EM and hard EM fit an HMM with a *fixed* number of states K (maximum likelihood for the
initial and transition probabilities, posterior mode for the NIG emissions); the number of
states is chosen afterwards by an information criterion over K = 1 .. T (BIC for EM, the
complete-data ICL-BIC for hard EM), with several random restarts per K.  Small-variance
asymptotics (Roychowdhury, Jiang & Kulis 2013) replaces the posterior by the penalised
k-means objective of the infinite HMM,

    F = sum_t sum_j w_jt (y_jt - mu_{z_t})^2 + lambda sum_t -log T_{z_{t-1} z_t}
        + lambda_1 sum_k (s_k - 1) + lambda_2 (K - 1),

where T are the empirical transition frequencies, s_k the number of distinct successors of
state k and K the number of states (Sect. 14.6).
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import numpy as np

from .base import Engine
from .core import Posterior, Problem, canonical, n_blocks, set_partitions
from .hmm import coassignment_from_pairwise, forward_backward, partition_law, viterbi
from ..rng import PortableRNG

LOG2PI = math.log(2.0 * math.pi)


def save_state(path, **arrays) -> None:
    """Final state of a deterministic engine (its 'checkpoint')."""
    if path is None:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(path, **{k: np.asarray(v) for k, v in arrays.items()})


def log_nig(mu, s2, p) -> np.ndarray:
    """log NIG(mu, sigma2 | m0, k0, a0, b0) density."""
    mu = np.asarray(mu, dtype=np.float64)
    s2 = np.asarray(s2, dtype=np.float64)
    return (p.a0 * math.log(p.b0) - math.lgamma(p.a0) + 0.5 * math.log(p.k0 / (2.0 * math.pi))
            - (p.a0 + 1.5) * np.log(s2) - (2.0 * p.b0 + p.k0 * (mu - p.m0) ** 2) / (2.0 * s2))


def _resp_stats(problem: Problem, R: np.ndarray) -> np.ndarray:
    """Responsibility-weighted statistics (n, sw, swy, swyy) of each state -> (K, 4)."""
    blk = np.stack([problem.n, problem.sw, problem.swy, problem.swyy], axis=1)       # (T, 4)
    return R.T @ blk


def _nig_mode(problem: Problem, S: np.ndarray):
    p = problem.prior
    kn = p.k0 + S[:, 1]
    mn = (p.k0 * p.m0 + S[:, 2]) / kn
    an = p.a0 + 0.5 * S[:, 0]
    bn = p.b0 + 0.5 * np.maximum(p.k0 * p.m0 ** 2 + S[:, 3] - kn * mn * mn, 0.0)
    return mn, bn / (an + 1.5)


def _normalise_rows(C: np.ndarray) -> np.ndarray:
    C = np.asarray(C, dtype=np.float64)
    s = C.sum(axis=-1, keepdims=True)
    U = np.full_like(C, 1.0 / C.shape[-1])
    return np.where(s > 0, C / np.where(s > 0, s, 1.0), U)


def _init_means(problem: Problem, K: int, rng: PortableRNG):
    ybar = problem.swy / problem.sw
    order = np.argsort(rng.uniform(problem.T), kind="stable")
    if K <= problem.T:
        return ybar[order[:K]].copy()
    extra = ybar[order[np.arange(K - problem.T) % problem.T]] + 1e-3 * rng.normal(K - problem.T)
    return np.concatenate([ybar[order], extra])


def _pooled_var(problem: Problem) -> float:
    """Pooled within-bin variance sum w (y - ybar)^2 / (J T - T); prior mean of sigma2 if J = 1."""
    if problem.J < 2:
        p = problem.prior
        return p.b0 / max(p.a0 - 1.0, 1e-3)
    ss = problem.swyy - problem.swy ** 2 / problem.sw
    return float(np.sum(ss) / (problem.J * problem.T - problem.T))


def _point_posterior(problem, name, log_pi0, log_A, log_L, mu, extra=None) -> Posterior:
    """Plug-in chain posterior p(z | Y, theta_hat) summarised in the common currency."""
    parts, w, _ = partition_law(log_pi0, log_A, log_L)
    r, _, _ = forward_backward(log_pi0, log_A, log_L)
    m = r @ mu
    sd = np.sqrt(np.sum(r * (mu - m[:, None]) ** 2, axis=1))           # E[mu^2] - E[mu]^2 would leave the rounding of two large numbers
    C = coassignment_from_pairwise(log_pi0, log_A, log_L)
    ns = np.zeros(problem.T)
    for pp, ww in zip(parts, w):
        ns[n_blocks(pp) - 1] += ww
    return Posterior(name, m, sd, C, parts, w, ns, extra=extra or {})


# ==================================================================================== EM
def em_fit(problem: Problem, K: int, rng: PortableRNG, max_iter: int = 500, tol: float = 1e-10):
    """One EM run (MAP for the emissions, ML for pi0 and A).  Returns a dict of the fit."""
    mu = _init_means(problem, K, rng)
    s2 = np.full(K, max(_pooled_var(problem), 1e-8))
    pi0 = np.full(K, 1.0 / K)
    A = np.full((K, K), 1.0 / K)
    p = problem.prior
    trace = []
    for _ in range(max_iter):
        logL = problem.node_loglik(mu, s2)
        r, xi, logZ = forward_backward(np.log(pi0 + 1e-300), np.log(A + 1e-300), logL)
        obj = logZ + float(np.sum(log_nig(mu, s2, p)))
        trace.append(obj)
        pi0 = r[0] / r[0].sum()
        A = _normalise_rows(xi.sum(axis=0))
        mu, s2 = _nig_mode(problem, _resp_stats(problem, r))
        if len(trace) > 1 and abs(trace[-1] - trace[-2]) <= tol * max(1.0, abs(trace[-1])):
            break
    logL = problem.node_loglik(mu, s2)
    _, _, logZ = forward_backward(np.log(pi0 + 1e-300), np.log(A + 1e-300), logL)
    trace.append(logZ + float(np.sum(log_nig(mu, s2, p))))
    return {"K": K, "mu": mu, "s2": s2, "pi0": pi0, "A": A, "loglik": logZ, "objective": trace[-1],
            "trace": np.array(trace)}


def hard_em_fit(problem: Problem, K: int, rng: PortableRNG, max_iter: int = 200):
    """Viterbi training / segmental k-means: alternate the MAP path and the parameters."""
    mu = _init_means(problem, K, rng)
    s2 = np.full(K, max(_pooled_var(problem), 1e-8))
    pi0 = np.full(K, 1.0 / K)
    A = np.full((K, K), 1.0 / K)
    p = problem.prior
    path_old = None
    trace = []
    for _ in range(max_iter):
        logL = problem.node_loglik(mu, s2)
        path, score = viterbi(np.log(pi0 + 1e-300), np.log(A + 1e-300), logL)
        trace.append(score + float(np.sum(log_nig(mu, s2, p))))
        if path_old is not None and np.array_equal(path, path_old):
            break
        path_old = path
        R = np.zeros((problem.T, K))
        R[np.arange(problem.T), path] = 1.0
        pi0 = R[0]
        A = _normalise_rows(np.einsum("tk,tl->kl", R[:-1], R[1:]))
        S = _resp_stats(problem, R)
        mu_new, s2_new = _nig_mode(problem, S)
        used = S[:, 0] > 0
        mu = np.where(used, mu_new, mu)
        s2 = np.where(used, s2_new, s2)
    logL = problem.node_loglik(mu, s2)
    path, score = viterbi(np.log(pi0 + 1e-300), np.log(A + 1e-300), logL)
    _, _, logZ = forward_backward(np.log(pi0 + 1e-300), np.log(A + 1e-300), logL)
    used = np.unique(path).size
    return {"K": K, "K_used": used, "mu": mu, "s2": s2, "pi0": pi0, "A": A, "path": path,
            "complete_loglik": score, "loglik": logZ,
            "objective": score + float(np.sum(log_nig(mu, s2, p))), "trace": np.array(trace)}


def n_free_params(K: int) -> int:
    return (K - 1) + K * (K - 1) + 2 * K


class EM(Engine):
    """Baum-Welch EM with the number of states chosen by BIC over K = 1 .. K_max."""

    name = "em"
    family = "point"
    target = "plug-in (K by BIC)"

    def __init__(self, K_values=None, restarts: int = 6, seed: int = 2022, criterion: str = "bic",
                 fixed_K: int | None = None):
        self.K_values = K_values
        self.restarts = restarts
        self.seed = seed
        self.criterion = criterion
        self.fixed_K = fixed_K
        if fixed_K is not None:
            self.name = f"em-k{fixed_K}"
            self.target = f"plug-in (K = {fixed_K})"

    def _fit_one(self, problem, K, rng):
        return em_fit(problem, K, rng)

    def _score(self, fit, problem):
        N = problem.J * problem.T
        return -2.0 * fit["loglik"] + n_free_params(fit["K"]) * math.log(N)

    def fit(self, problem: Problem, rng=None, checkpoint=None, resume=False) -> Posterior:
        t0 = time.perf_counter()
        rng = rng if rng is not None else PortableRNG(self.seed)
        Ks = [self.fixed_K] if self.fixed_K is not None else (self.K_values or list(range(1, problem.T + 1)))
        curve = []
        best_overall = None
        for K in Ks:
            best = None
            for _ in range(self.restarts if K > 1 else 1):
                f = self._fit_one(problem, K, rng)
                # restarts that climb the same maximum end within the stopping tolerance of each other: the first one counts
                if best is None or f["objective"] > best["objective"] + 1e-6 * abs(best["objective"]):
                    best = f
            best["score"] = self._score(best, problem)
            curve.append(best)
            if best_overall is None or best["score"] < best_overall["score"]:
                best_overall = best
        f = best_overall
        logL = problem.node_loglik(f["mu"], f["s2"])
        post = self._posterior(problem, f, logL)
        post.seconds = time.perf_counter() - t0
        post.iterations = int(sum(len(c["trace"]) for c in curve))
        post.trace = {"objective": f["trace"]}
        post.log_evidence = float(f["loglik"])
        post.extra.update(K_selected=f["K"], criterion_curve=np.array([[c["K"], c["score"], c["loglik"]] for c in curve]))
        save_state(checkpoint, mu=f["mu"], s2=f["s2"], pi0=f["pi0"], A=f["A"], trace=f["trace"],
                   criterion_curve=post.extra["criterion_curve"])
        return post

    def _posterior(self, problem, f, logL):
        return _point_posterior(problem, self.name, np.log(f["pi0"] + 1e-300), np.log(f["A"] + 1e-300),
                                logL, f["mu"])


class HardEM(EM):
    """Viterbi training (segmental k-means) with K chosen by the complete-data ICL-BIC."""

    name = "hard-em"
    target = "point (K by ICL-BIC)"

    def __init__(self, K_values=None, restarts: int = 6, seed: int = 2022):
        super().__init__(K_values, restarts, seed, "icl")
        self.name = "hard-em"
        self.target = "point (K by ICL-BIC)"

    def _fit_one(self, problem, K, rng):
        return hard_em_fit(problem, K, rng)

    def _score(self, fit, problem):
        N = problem.J * problem.T
        return -2.0 * fit["complete_loglik"] + n_free_params(fit["K"]) * math.log(N)

    def _posterior(self, problem, f, logL):
        lab = np.array(canonical(f["path"]))
        return point_mass_posterior(problem, self.name, lab, f["mu"][f["path"]])


def point_mass_posterior(problem: Problem, name: str, lab, amp) -> Posterior:
    lab = np.asarray(lab, dtype=np.int64)
    T = problem.T
    ns = np.zeros(T)
    ns[n_blocks(lab) - 1] = 1.0
    return Posterior(name, np.asarray(amp, dtype=np.float64), np.zeros(T),
                     (lab[:, None] == lab[None, :]).astype(float), lab[None, :], np.ones(1), ns)


# ================================================================= small-variance asymptotics
def sva_cost(problem: Problem, lab, lam: float, lam1: float, lam2: float, parts: bool = False):
    """Asymptotic iHMM objective F of a labelled path (means and transitions profiled out)."""
    lab = np.asarray(canonical(lab), dtype=np.int64)
    K = int(lab.max()) + 1
    sse = 0.0
    for c in range(K):
        sel = lab == c
        sw, swy, swyy = problem.sw[sel].sum(), problem.swy[sel].sum(), problem.swyy[sel].sum()
        sse += swyy - swy * swy / sw
    n = np.zeros((K, K))
    np.add.at(n, (lab[:-1], lab[1:]), 1.0)
    rows = n.sum(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        tr = -np.sum(np.where(n > 0, n * np.log(n / np.where(rows[:, None] > 0, rows[:, None], 1.0)), 0.0))
    succ = float(np.sum([(np.count_nonzero(n[k]) - 1) for k in range(K) if rows[k] > 0]))
    terms = (max(sse, 0.0), lam * tr, lam1 * succ, lam2 * (K - 1))
    return terms if parts else float(sum(terms))


def sva_default_lambdas(problem: Problem):
    """lambda = 2 s2 (the HMM's own weighting of transitions), lambda_1 = lambda_2 = s2 log(JT)."""
    s2 = _pooled_var(problem)
    N = problem.J * problem.T
    return 2.0 * s2, s2 * math.log(max(N, 2)), s2 * math.log(max(N, 2))


class SVA(Engine):
    """Asymp-iHMM of Roychowdhury, Jiang & Kulis (2013) for the shared chain.

    Alternating minimisation from one state: (i) a dynamic-programming path update over the
    existing states plus one fresh state per node, whose penalties for unused transitions
    and new states are charged in the step costs; (ii) the local move of the paper that gives
    the nodes reached by one transition i -> j a dedicated new state; (iii) means and
    transition frequencies re-estimated.  A proposal is kept only if F decreases, so F is
    monotone.  ``exact_min`` also reports the global minimum of F over all partitions.
    """

    name = "sva"
    family = "asymptotic"
    target = "penalised k-means (asymp-iHMM)"

    def __init__(self, lam=None, lam1=None, lam2=None, max_iter: int = 100, solver: str = "greedy"):
        self.lam = lam
        self.lam1 = lam1
        self.lam2 = lam2
        self.max_iter = max_iter
        self.solver = solver
        if solver == "exact":
            self.name = "sva-exact"
            self.target = "global minimum of the asymp-iHMM objective"

    def lambdas(self, problem):
        d = sva_default_lambdas(problem)
        return (self.lam if self.lam is not None else d[0], self.lam1 if self.lam1 is not None else d[1],
                self.lam2 if self.lam2 is not None else d[2])

    def _dp(self, problem, lab, lam, lam1, lam2):
        T = problem.T
        K = int(lab.max()) + 1
        mu = np.array([problem.swy[lab == c].sum() / problem.sw[lab == c].sum() for c in range(K)])
        n = np.zeros((K, K))
        np.add.at(n, (lab[:-1], lab[1:]), 1.0)
        rows = n.sum(axis=1)
        node = problem.swyy[:, None] - 2.0 * mu[None, :] * problem.swy[:, None] + mu[None, :] ** 2 * problem.sw[:, None]
        fresh = problem.swyy - problem.swy ** 2 / problem.sw + lam2
        cost = np.hstack([node, fresh[:, None]])                    # column K = fresh state of this node
        tc = np.zeros((K + 1, K + 1))
        for j in range(K):
            for k in range(K):
                tc[j, k] = -lam * math.log(n[j, k] / rows[j]) if n[j, k] > 0 else lam1 + lam * math.log(rows[j] + 1.0)
            tc[j, K] = lam1 + lam * math.log(rows[j] + 1.0)
        tc[K, :] = 0.0                                               # a fresh state has one successor
        d = cost[0].copy()
        bp = np.zeros((T, K + 1), dtype=np.int64)
        for t in range(1, T):
            s = d[:, None] + tc
            bp[t] = np.argmin(s, axis=0)
            d = s[bp[t], np.arange(K + 1)] + cost[t]
        path = np.empty(T, dtype=np.int64)
        path[-1] = int(np.argmin(d))
        for t in range(T - 1, 0, -1):
            path[t - 1] = bp[t, path[t]]
        out = path.copy()
        nxt = K
        for t in range(T):                                           # every fresh choice is its own new state
            if path[t] == K:
                out[t] = nxt
                nxt += 1
        return np.array(canonical(out))

    def fit(self, problem: Problem, rng=None, checkpoint=None, resume=False, exact_min: bool = True) -> Posterior:
        t0 = time.perf_counter()
        lam, lam1, lam2 = self.lambdas(problem)
        T = problem.T
        lab = np.zeros(T, dtype=np.int64)
        F = sva_cost(problem, lab, lam, lam1, lam2)
        trace = [F]
        if self.solver == "exact":                       # enumerate all partitions of the bins
            parts = set_partitions(T)
            costs = np.array([sva_cost(problem, pp, lam, lam1, lam2) for pp in parts])
            lab, F = parts[int(np.argmin(costs))].copy(), float(costs.min())
            trace.append(F)
        for _ in range(self.max_iter if self.solver == "greedy" else 0):
            improved = False
            prop = self._dp(problem, lab, lam, lam1, lam2)
            Fp = sva_cost(problem, prop, lam, lam1, lam2)
            if Fp < F - 1e-12:
                lab, F, improved = prop, Fp, True
            while True:                                             # local new-state moves
                best = None
                for i in np.unique(lab):
                    for j in np.unique(lab):
                        S = [t for t in range(1, T) if lab[t - 1] == i and lab[t] == j]
                        if not S:
                            continue
                        x = lab.copy()
                        x[S] = T + 1
                        Fx = sva_cost(problem, x, lam, lam1, lam2)
                        if Fx < F - 1e-12 and (best is None or Fx < best[0]):
                            best = (Fx, np.array(canonical(x)))
                if best is None:
                    break
                F, lab = best
                improved = True
            trace.append(F)
            if not improved:
                break
        seconds = time.perf_counter() - t0
        mu = np.array([problem.swy[lab == c].sum() / problem.sw[lab == c].sum() for c in range(int(lab.max()) + 1)])
        post = point_mass_posterior(problem, self.name, lab, mu[lab])
        extra = {"objective": F, "lambda": lam, "lambda1": lam1, "lambda2": lam2,
                 "terms": np.array(sva_cost(problem, lab, lam, lam1, lam2, parts=True))}
        if exact_min:
            parts = set_partitions(T)
            costs = np.array([sva_cost(problem, pp, lam, lam1, lam2) for pp in parts])
            extra.update(exact_min=float(costs.min()), exact_argmin=parts[int(np.argmin(costs))])
        post.extra.update(extra)
        post.trace = {"objective": np.array(trace)}
        post.iterations = len(trace) - 1
        post.seconds = seconds                       # the exhaustive minimum above is a diagnostic
        save_state(checkpoint, labels=lab, objective=np.array(trace), lambdas=np.array([lam, lam1, lam2]))
        return post
