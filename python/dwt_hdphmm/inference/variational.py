"""Variational engines: mean-field VB, stochastic VI and memoized VB with birth/merge/delete.

All three use the direct-assignment truncation of the HDP-HMM (Liang et al. 2007; Johnson &
Willsky 2014): q(z) is a chain on K active states, every transition row (initial row and
one row per active state) has a Dirichlet factor over the K active states plus the
aggregate "rest" of the infinite state space, emissions have NIG factors, and alpha, gamma
are fixed (alpha = gamma = 1, the prior means).

=========  ================================================================================
vb         K = 12, point estimate of the stick-breaking weights u (q(beta) = delta), so the
           objective is the pseudo-bound of Johnson & Willsky (2014)
svi        the same family; each step uses a minibatch of LR-HR pairs (likelihood scaled by
           J / |B|) and a natural-gradient step of size rho_t = (tau + t)^-kappa
memo-vb    Hughes, Stephenson & Sudderth (2015): q(u_k) = Beta, the surrogate bound
           c_D(alpha beta) >= K log alpha + sum_l log beta_l, so the objective is a proper
           lower bound on log p(Y); starts from one state, birth / merge / delete moves are
           kept only when the bound increases
=========  ================================================================================
"""

from __future__ import annotations

import math

import numpy as np
from scipy.optimize import minimize
from scipy.special import digamma, gammaln

from .base import IterativeEngine
from .core import Posterior, Problem, n_blocks
from .hmm import coassignment_from_pairwise, forward_backward, partition_law

LOG2PI = math.log(2.0 * math.pi)


# ==================================================================== exponential-family helpers
def c_dir(theta: np.ndarray) -> np.ndarray:
    """Dirichlet log normaliser c_D(theta) = log Gamma(sum theta) - sum log Gamma(theta) (row-wise)."""
    return gammaln(theta.sum(axis=-1)) - gammaln(theta).sum(axis=-1)


def dir_elog(theta: np.ndarray) -> np.ndarray:
    return digamma(theta) - digamma(theta.sum(axis=-1, keepdims=True))


def kl_nig(m, k, a, b, p) -> np.ndarray:
    """KL(NIG(m, k, a, b) || NIG(m0, k0, a0, b0)) per state."""
    kl_ig = (a - p.a0) * digamma(a) - gammaln(a) + math.lgamma(p.a0) + p.a0 * (np.log(b) - math.log(p.b0)) \
        + a * (p.b0 - b) / b
    kl_n = 0.5 * (p.k0 / k - 1.0 - np.log(p.k0 / k) + p.k0 * (m - p.m0) ** 2 * a / b)
    return kl_ig + kl_n


def kl_beta(a1, b1, a2, b2) -> np.ndarray:
    return (gammaln(a2) + gammaln(b2) - gammaln(a2 + b2) - gammaln(a1) - gammaln(b1) + gammaln(a1 + b1)
            + (a1 - a2) * digamma(a1) + (b1 - b2) * digamma(b1) + (a2 - a1 + b2 - b1) * digamma(a1 + b1))


def nig_from_stats(S: np.ndarray, p):
    """NIG factor from responsibility-weighted statistics S (K, 4) = (n, sw, swy, swyy)."""
    kn = p.k0 + S[:, 1]
    mn = (p.k0 * p.m0 + S[:, 2]) / kn
    an = p.a0 + 0.5 * S[:, 0]
    bn = p.b0 + 0.5 * np.maximum(p.k0 * p.m0 ** 2 + S[:, 3] - kn * mn * mn, 1e-300)
    return mn, kn, an, bn


def node_stats(problem: Problem) -> np.ndarray:
    return np.stack([problem.n, problem.sw, problem.swy, problem.swyy], axis=1)     # (T, 4)


def expected_loglik(problem: Problem, m, k, a, b, scale: float = 1.0) -> np.ndarray:
    """E_q[log p(Y_t | z_t = k)] for every node and state -> (T, K)."""
    elog_s2 = np.log(b) - digamma(a)
    quad = (a / b)[None, :] * (problem.swyy[:, None] - 2.0 * m[None, :] * problem.swy[:, None]
                               + (m * m)[None, :] * problem.sw[:, None]) + problem.sw[:, None] / k[None, :]
    out = -0.5 * problem.n[:, None] * (LOG2PI + elog_s2[None, :]) + 0.5 * problem.slw[:, None] - 0.5 * quad
    return scale * out


def stick(v: np.ndarray) -> np.ndarray:
    """beta_1..beta_K, beta_rest from stick-breaking fractions v."""
    rem = np.concatenate([[1.0], np.cumprod(1.0 - v)])
    return np.concatenate([v * rem[:-1], [rem[-1]]])


def counts_from_q(R: np.ndarray, Xi: np.ndarray) -> np.ndarray:
    """Expected transition counts M ((K+1) x (K+1)): row 0 = initial state, last column = rest."""
    K = R.shape[1]
    M = np.zeros((K + 1, K + 1))
    M[0, :K] = R[0]
    M[1:, :K] = Xi.sum(axis=0)
    return M


def local_step(problem, P, m, k, a, b, scale: float = 1.0):
    """Optimal q(z): forward-backward with the expected log potentials."""
    K = m.size
    lL = expected_loglik(problem, m, k, a, b, scale)
    R, Xi, logZ = forward_backward(P[0, :K], P[1:, :K], lL)
    return R, Xi, logZ, lL


def amp_summary(R, m, k, a, b):
    mean = R @ m
    var_mu = b / ((a - 1.0) * k)
    sd = np.sqrt(np.maximum(R @ (var_mu + m * m) - mean * mean, 0.0))
    return mean, sd


def vb_posterior(problem, name, st, lL) -> Posterior:
    K = st["m"].size
    P = dir_elog(st["theta"])
    parts, w, exact = partition_law(P[0, :K], P[1:, :K], lL)
    R, _, _ = forward_backward(P[0, :K], P[1:, :K], lL)
    mean, sd = amp_summary(R, st["m"], st["k"], st["a"], st["b"])
    C = coassignment_from_pairwise(P[0, :K], P[1:, :K], lL)
    ns = np.zeros(problem.T)
    for pp, ww in zip(parts, w):
        ns[n_blocks(pp) - 1] += ww
    p = problem.prior
    return Posterior(name, mean, sd, C, parts, w, ns, alpha=(p.alpha, 0.0), gamma=(p.gamma, 0.0),
                     extra={"K_active": K, "states_used": int(np.sum(R.sum(axis=0) > 0.5)),
                            "partition_law_exact": exact})


# ====================================================================== point-beta VB
def _optimise_v(P: np.ndarray, alpha: float, gamma: float, v0: np.ndarray) -> np.ndarray:
    """Point estimate of the stick fractions: max_v sum_r [c_D(alpha beta) + alpha beta . P_r] + log p(v)."""
    Psum = P.sum(axis=0)
    R = P.shape[0]

    def negf(x):
        v = 1.0 / (1.0 + np.exp(-x))
        beta = np.maximum(stick(v), 1e-300)
        val = R * (math.lgamma(alpha) - np.sum(gammaln(alpha * beta))) + alpha * beta @ Psum \
            + np.sum(math.log(gamma) + (gamma - 1.0) * np.log1p(-np.minimum(v, 1 - 1e-15)))
        return -float(val)
    x0 = np.log(v0) - np.log1p(-v0)
    res = minimize(negf, np.clip(x0, -20, 20), method="L-BFGS-B", bounds=[(-20.0, 20.0)] * v0.size)
    return 1.0 / (1.0 + np.exp(-res.x))


def elbo_point(problem, st, logZ) -> float:
    p = problem.prior
    alpha, gamma = p.alpha, p.gamma
    beta = stick(st["v"])
    th = st["theta"]
    P = dir_elog(th)
    local = np.sum(c_dir(alpha * beta[None, :]) - c_dir(th) + np.sum((alpha * beta[None, :] - th) * P, axis=1))
    lp_v = np.sum(math.log(gamma) + (gamma - 1.0) * np.log1p(-np.minimum(st["v"], 1 - 1e-15)))
    return float(logZ - np.sum(kl_nig(st["m"], st["k"], st["a"], st["b"], p)) + local + lp_v)


def _init_q(problem: Problem, K: int, init: str):
    T = problem.T
    R = np.zeros((T, K))
    if init == "all distinct":
        R[np.arange(T), np.arange(T) % K] = 1.0
    elif init == "one state":
        R[:, 0] = 1.0
    else:
        raise ValueError(init)
    Xi = np.einsum("tk,tl->tkl", R[:-1], R[1:])
    return R, Xi


class VB(IterativeEngine):
    """Coordinate-ascent mean-field VB with the direct-assignment truncation and point beta."""

    name = "vb"
    family = "variational"
    target = "exact HDP, α = γ = 1"

    def __init__(self, K: int = 12, iters: int = 500, tol: float = 1e-9, init: str = "all distinct"):
        self.K = K
        self.iters = iters
        self.tol = tol
        self.init = init
        self.burn = 0

    def global_step(self, problem, st, R, Xi):
        p = problem.prior
        S = R.T @ node_stats(problem)
        st["m"], st["k"], st["a"], st["b"] = nig_from_stats(S, p)
        M = counts_from_q(R, Xi)
        st["theta"] = M + p.alpha * stick(st["v"])[None, :]
        st["v"] = _optimise_v(dir_elog(st["theta"]), p.alpha, p.gamma, st["v"])
        st["theta"] = M + p.alpha * stick(st["v"])[None, :]

    def init_state(self, problem, rng):
        K = self.K
        R, Xi = _init_q(problem, K, self.init)
        st = {"v": 1.0 / (K + 1.0 - np.arange(K)), "R": R, "Xi": Xi}
        self.global_step(problem, st, R, Xi)
        return st

    def step(self, problem, st, rng, it):
        if it > 0:
            self.global_step(problem, st, st["R"], st["Xi"])
        P = dir_elog(st["theta"])
        st["R"], st["Xi"], logZ, _ = local_step(problem, P, st["m"], st["k"], st["a"], st["b"])
        return {"elbo": elbo_point(problem, st, logZ), "K": np.int64(self.K),
                "states_used": np.int64(np.sum(st["R"].sum(axis=0) > 0.5))}

    def converged(self, rec):
        e = rec["elbo"]
        return len(e) > 2 and abs(e[-1] - e[-2]) <= self.tol * max(1.0, abs(e[-1]))

    def summarize(self, problem, st, rec):
        lL = expected_loglik(problem, st["m"], st["k"], st["a"], st["b"])
        post = vb_posterior(problem, self.name, st, lL)
        post.log_evidence = float(rec["elbo"][-1])
        return post


class SVI(VB):
    """Stochastic VI (Hoffman et al. 2013; Johnson & Willsky 2014) over minibatches of LR-HR pairs."""

    name = "svi"

    def __init__(self, K: int = 12, iters: int = 400, batch: int | None = None, tau: float = 1.0,
                 kappa: float = 0.6, eval_every: int = 10, init: str = "all distinct", seed: int = 2022):
        super().__init__(K, iters, 0.0, init)
        self.batch = batch
        self.tau = tau
        self.kappa = kappa
        self.eval_every = eval_every
        self.seed = seed

    def _nat(self, st):
        return np.stack([st["k"], st["k"] * st["m"], 2.0 * st["b"] + st["k"] * st["m"] ** 2, st["a"]])

    def _from_nat(self, st, h):
        st["k"] = h[0]
        st["m"] = h[1] / h[0]
        st["b"] = np.maximum(0.5 * (h[2] - h[1] ** 2 / h[0]), 1e-300)
        st["a"] = h[3]

    def init_state(self, problem, rng):
        st = super().init_state(problem, rng)
        st["perm"] = np.argsort(rng.uniform(problem.J), kind="stable")
        st["pos"] = 0
        return st

    def step(self, problem, st, rng, it):
        p = problem.prior
        J = problem.J
        b = self.batch or max(1, J // 5)
        if st["pos"] + b > J:
            st["perm"] = np.argsort(rng.uniform(J), kind="stable")
            st["pos"] = 0
        idx = st["perm"][st["pos"]:st["pos"] + b]
        st["pos"] += b
        sub = problem.rows(idx)
        s = J / idx.size
        P = dir_elog(st["theta"])
        R, Xi, _, _ = local_step(sub, P, st["m"], st["k"], st["a"], st["b"], scale=s)
        S = s * (R.T @ node_stats(sub))
        h_hat = np.stack([p.k0 + S[:, 1], p.k0 * p.m0 + S[:, 2], 2.0 * p.b0 + p.k0 * p.m0 ** 2 + S[:, 3],
                          p.a0 + 0.5 * S[:, 0]])
        th_hat = counts_from_q(R, Xi) + p.alpha * stick(st["v"])[None, :]
        rho = (self.tau + it + 1.0) ** (-self.kappa)
        self._from_nat(st, (1.0 - rho) * self._nat(st) + rho * h_hat)
        st["theta"] = (1.0 - rho) * st["theta"] + rho * th_hat
        st["v"] = _optimise_v(dir_elog(st["theta"]), p.alpha, p.gamma, st["v"])
        rec = {"rho": rho, "elbo": np.nan, "K": np.int64(self.K)}
        if (it + 1) % self.eval_every == 0 or it == 0 or it + 1 == self.iters:
            _, _, logZ, _ = local_step(problem, dir_elog(st["theta"]), st["m"], st["k"], st["a"], st["b"])
            rec["elbo"] = elbo_point(problem, st, logZ)
        return rec

    def converged(self, rec):
        return False

    def summarize(self, problem, st, rec):
        lL = expected_loglik(problem, st["m"], st["k"], st["a"], st["b"])
        post = vb_posterior(problem, self.name, st, lL)
        e = rec["elbo"][~np.isnan(rec["elbo"])]
        post.log_evidence = float(e[-1]) if e.size else float("nan")
        return post


# ================================================================== memoized VB with moves
def beta_moments(rho, omega):
    """E[log beta_l], E[beta_l] (l = 1..K, rest) under q(u_k) = Beta(rho omega, (1 - rho) omega)."""
    a, b = rho * omega, (1.0 - rho) * omega
    elu = digamma(a) - digamma(omega)
    el1u = digamma(b) - digamma(omega)
    c = np.concatenate([[0.0], np.cumsum(el1u)])
    elog_beta = np.concatenate([elu + c[:-1], [c[-1]]])
    rem = np.concatenate([[1.0], np.cumprod(1.0 - rho)])
    e_beta = np.concatenate([rho * rem[:-1], [rem[-1]]])
    return elog_beta, e_beta


def elbo_memo(problem, st, logZ) -> float:
    p = problem.prior
    alpha, gamma = p.alpha, p.gamma
    K = st["m"].size
    elog_beta, e_beta = beta_moments(st["rho"], st["omega"])
    th = st["theta"]
    P = dir_elog(th)
    rows = K * math.log(alpha) + elog_beta.sum() - c_dir(th) + np.sum((alpha * e_beta[None, :] - th) * P, axis=1)
    klu = kl_beta(st["rho"] * st["omega"], (1.0 - st["rho"]) * st["omega"], 1.0, gamma)
    return float(logZ - np.sum(kl_nig(st["m"], st["k"], st["a"], st["b"], p)) + rows.sum() - klu.sum())


def _optimise_u(P: np.ndarray, alpha: float, gamma: float, rho0, omega0):
    """Global update of q(u) = prod Beta(rho omega, (1-rho) omega) for fixed q(pi)."""
    K = rho0.size
    R = P.shape[0]
    Psum = P.sum(axis=0)

    def negf(x):
        rho = 1.0 / (1.0 + np.exp(-x[:K]))
        om = np.exp(x[K:])
        elog_beta, e_beta = beta_moments(rho, om)
        val = R * elog_beta.sum() + alpha * e_beta @ Psum - kl_beta(rho * om, (1.0 - rho) * om, 1.0, gamma).sum()
        return -float(val)
    x0 = np.concatenate([np.log(rho0) - np.log1p(-rho0), np.log(omega0)])
    bounds = [(-15.0, 15.0)] * K + [(math.log(1e-2), math.log(1e5))] * K
    res = minimize(negf, np.clip(x0, [b[0] for b in bounds], [b[1] for b in bounds]), method="L-BFGS-B",
                   bounds=bounds)
    return 1.0 / (1.0 + np.exp(-res.x[:K])), np.exp(res.x[K:])


class MemoVB(IterativeEngine):
    """Memoized VB with birth, merge and delete moves (Hughes, Stephenson & Sudderth 2015).

    With one chain shared by every pair, a memoized lap over batches of pairs coincides
    with a full pass; the engine therefore runs full passes and keeps the part of the
    method that matters here: a proper lower bound and state-space moves that are accepted
    only when the bound increases.  One iteration = one lap: a birth proposal (a random
    interval of 1-3 bins, cut into two contiguous blocks, each assigned to a new state,
    best cut kept), greedy merges of state pairs, deletes of states with < 1 bin of mass,
    then one coordinate-ascent update.
    """

    name = "memo-vb"
    family = "variational"
    target = "exact HDP, α = γ = 1"

    def __init__(self, iters: int = 40, tol: float = 1e-6, n_refine: int = 3, seed: int = 2022):
        self.iters = iters
        self.tol = tol
        self.n_refine = n_refine
        self.seed = seed
        self.burn = 0

    # ----------------------------------------------------------------- coordinate ascent
    def global_step(self, problem, st):
        p = problem.prior
        S = st["R"].T @ node_stats(problem)
        st["m"], st["k"], st["a"], st["b"] = nig_from_stats(S, p)
        M = counts_from_q(st["R"], st["Xi"])
        _, e_beta = beta_moments(st["rho"], st["omega"])
        st["theta"] = M + p.alpha * e_beta[None, :]
        st["rho"], st["omega"] = _optimise_u(dir_elog(st["theta"]), p.alpha, p.gamma, st["rho"], st["omega"])
        _, e_beta = beta_moments(st["rho"], st["omega"])
        st["theta"] = M + p.alpha * e_beta[None, :]

    def update(self, problem, st, n: int = 1) -> float:
        L = -np.inf
        for _ in range(n):
            self.global_step(problem, st)
            P = dir_elog(st["theta"])
            st["R"], st["Xi"], logZ, _ = local_step(problem, P, st["m"], st["k"], st["a"], st["b"])
            L = elbo_memo(problem, st, logZ)
        return L

    @staticmethod
    def _with_R(st, R, rho, omega):
        new = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in st.items()}
        new["R"] = R
        new["Xi"] = np.einsum("tk,tl->tkl", R[:-1], R[1:])
        new["rho"], new["omega"] = rho, omega
        return new

    # ---------------------------------------------------------------------- moves
    def birth(self, problem, st, L, rng):
        T = problem.T
        t0 = min(int(rng.uniform1() * T), T - 1)
        t1 = min(T - 1, t0 + min(int(rng.uniform1() * 3), 2))
        best = None
        for cut in range(t0, t1 + 2):
            R = np.hstack([st["R"], np.zeros((T, 2))])
            K = st["R"].shape[1]
            for t in range(t0, t1 + 1):
                R[t] = 0.0
                R[t, K if t < cut else K + 1] = 1.0
            keep = R.sum(axis=0) > 0
            keep[:K] = True
            R = R[:, keep]
            nk = R.shape[1] - K
            prop = self._with_R(st, R, np.concatenate([st["rho"], np.full(nk, 0.5)]),
                                np.concatenate([st["omega"], np.full(nk, 2.0)]))
            Lp = self.update(problem, prop, self.n_refine)
            if best is None or Lp > best[0]:
                best = (Lp, prop)
        if best[0] > L + 1e-9:
            return best[1], best[0], True
        return st, L, False

    def merges(self, problem, st, L):
        """Greedy merges: every pair is scored after one update, the best is refined and kept if L rises."""
        accepted = 0
        while st["R"].shape[1] > 1:
            K = st["R"].shape[1]
            best = None
            for i in range(K):
                for j in range(i + 1, K):
                    R = st["R"].copy()
                    R[:, i] += R[:, j]
                    R = np.delete(R, j, axis=1)
                    prop = self._with_R(st, R, np.delete(st["rho"], j), np.delete(st["omega"], j))
                    Lp = self.update(problem, prop, 1)
                    if best is None or Lp > best[0]:
                        best = (Lp, prop)
            Lp = self.update(problem, best[1], self.n_refine)
            if Lp <= L + 1e-9:
                break
            L, st = Lp, best[1]
            accepted += 1
        return st, L, accepted

    def deletes(self, problem, st, L):
        accepted = 0
        mass = st["R"].sum(axis=0)
        for j in np.argsort(mass):
            K = st["R"].shape[1]
            if K <= 1 or j >= K or st["R"][:, j].sum() >= 1.0:
                continue
            R = np.delete(st["R"], j, axis=1)
            s = R.sum(axis=1, keepdims=True)
            R = np.where(s > 0, R / np.where(s > 0, s, 1.0), 1.0 / R.shape[1])
            prop = self._with_R(st, R, np.delete(st["rho"], j), np.delete(st["omega"], j))
            Lp = self.update(problem, prop, self.n_refine)
            if Lp > L + 1e-9:
                st, L = prop, Lp
                accepted += 1
                break
        return st, L, accepted

    # ------------------------------------------------------------------------ loop
    def init_state(self, problem, rng):
        T = problem.T
        R = np.ones((T, 1))
        st = {"R": R, "Xi": np.ones((T - 1, 1, 1)), "rho": np.array([0.5]), "omega": np.array([2.0])}
        st["L"] = self.update(problem, st, 3)
        return st

    def step(self, problem, st, rng, it):
        L = float(st["L"])
        new, L, nb = self.birth(problem, st, L, rng)
        new, L, nm = self.merges(problem, new, L)
        new, L, nd = self.deletes(problem, new, L)
        L = self.update(problem, new, 1)
        new = dict(new)                                  # new may be st itself (no move accepted)
        st.clear()
        st.update(new)
        st["L"] = L
        return {"elbo": L, "K": np.int64(st["R"].shape[1]), "births": np.int64(nb), "merges": np.int64(nm),
                "deletes": np.int64(nd)}

    def converged(self, rec):
        e = rec["elbo"]
        if len(e) < 4:
            return False
        moves = sum(rec[k][-1] + rec[k][-2] for k in ("births", "merges", "deletes"))
        return moves == 0 and abs(e[-1] - e[-2]) <= self.tol * max(1.0, abs(e[-1]))

    def summarize(self, problem, st, rec):
        lL = expected_loglik(problem, st["m"], st["k"], st["a"], st["b"])
        post = vb_posterior(problem, self.name, st, lL)
        post.log_evidence = float(rec["elbo"][-1])
        return post
