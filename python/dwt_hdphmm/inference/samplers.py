"""Markov chain Monte Carlo engines for the shared frequency chain (docs/14, Sect. 14.4).

=============  ==========================================================  ===============
engine         state of the chain                                          target
=============  ==========================================================  ===============
gibbs-repo     the repository sampler (``HDPHMM.sweep_shared_collapsed``)  weak limit K=12
gibbs-ffbs     z by FFBS; beta, pi, (mu, sigma2) explicit (Fox 2011)       weak limit K=12
pgibbs         as gibbs-ffbs, z by conditional SMC + ancestor sampling     weak limit K=12
gibbs-da       direct assignment: pi and emissions integrated out          exact HDP
beam           slice variables truncate the infinite state space           exact HDP
split-merge    partition sampler: everything but alpha, gamma integrated   exact HDP
=============  ==========================================================  ===============

All samplers draw their random numbers from :class:`~dwt_hdphmm.rng.PortableRNG` and record
per sweep the canonical partition of the bins, the number of occupied states, alpha, gamma
and a log density.  Posterior summaries are Rao-Blackwellised: amplitudes are averaged
with their closed-form NIG posterior given each sampled partition.
"""

from __future__ import annotations

import copy
import math

import numpy as np
from scipy.special import gammaln

from ..filters import SQRT2, daub8_start, half_to_amplitude
from ..hdphmm import HDPHMM, HDPHMMState, SweepLog, two_state_assignment
from .base import (IterativeEngine, beta_draw, cat1, cat_log, crt, nig_draw, slice_sample, teh_alpha,
                   teh_gamma)
from .core import (Posterior, Problem, canonical, collect_partitions, franchise_terms,
                   log_gamma_density, log_prior_partition, posterior_from_partitions)
from .hmm import ffbs


# ================================================================================ helpers
def seed_path(problem: Problem) -> np.ndarray:
    """Two-state (blue / red) start of the repository learner: Daub-8 amplitudes >= 0.5."""
    T = problem.T
    if T == 7:
        a = half_to_amplitude(daub8_start())[1:] / SQRT2
    else:
        a = problem.swy / problem.sw
    return two_state_assignment(a[None, :], 0.5)[0].astype(np.int64)


def initial_path(problem: Problem, kind: str, rng=None) -> np.ndarray:
    T = problem.T
    if kind == "two-state seed":
        return seed_path(problem)
    if kind == "one state":
        return np.zeros(T, dtype=np.int64)
    if kind == "all distinct":
        return np.arange(T, dtype=np.int64)
    if kind == "random":
        return np.array(canonical(np.minimum((rng.uniform(T) * T).astype(np.int64), T - 1)))
    raise ValueError(kind)


def chain_counts(path: np.ndarray, K: int):
    """Initial-state counts n0 (K,) and transition counts n (K, K) of one path."""
    n0 = np.zeros(K)
    n0[path[0]] += 1
    n = np.zeros((K, K))
    np.add.at(n, (path[:-1], path[1:]), 1.0)
    return n0, n


def state_stats(problem: Problem, path: np.ndarray, K: int) -> np.ndarray:
    """Weighted NIG statistics (n, sw, swy, swyy, slw) of the bins in each state -> (5, K)."""
    blk = np.stack([problem.n, problem.sw, problem.swy, problem.swyy, problem.slw])
    acc = np.zeros((5, K))
    np.add.at(acc.T, path, blk.T)
    return acc


def sampler_summary(problem: Problem, name: str, rec: dict, burn: int, thin: int = 1, **extra) -> Posterior:
    keep = slice(burn, None, thin)
    parts, w = collect_partitions(rec["path"][keep])
    a = rec["alpha"][keep]
    g = rec["gamma"][keep]
    return posterior_from_partitions(problem, name, parts, w,
                                     alpha=(float(np.mean(a)), float(np.std(a))),
                                     gamma=(float(np.mean(g)), float(np.std(g))), extra=extra)


def _record(path, alpha, gamma, logp, **kw):
    out = {"path": np.array(canonical(path), dtype=np.int8), "n_states": np.int64(np.unique(path).size),
           "alpha": float(alpha), "gamma": float(gamma), "logp": float(logp)}
    out.update(kw)
    return out


class _Sampler(IterativeEngine):
    family = "mcmc"
    iters = 3000
    burn = 1000
    thin = 1

    def __init__(self, iters: int = 3000, burn: int = 1000, init: str = "two-state seed", seed: int = 2022):
        self.iters = iters
        self.burn = burn
        self.init = init
        self.seed = seed

    def summarize(self, problem, st, rec):
        return sampler_summary(problem, self.name, rec, self.burn, self.thin)


# ======================================================================= repository sampler
class GibbsRepo(_Sampler):
    """The repository's collapsed shared-path sampler, :meth:`HDPHMM.sweep_shared_collapsed`.

    Node blocks are re-seated one at a time with emissions integrated out and (beta, pi) held
    at their current values; then tables, beta, pi, emissions and (alpha, gamma) are drawn
    in the order of the repository (hyper-parameters last, Teh's update for gamma).
    """

    name = "gibbs-repo"
    target = "weak limit (K = 12)"
    _FIELDS = ("beta", "pi0", "Pi", "mu", "sig2", "ra", "rs2")

    def _model(self, problem, st, rng):
        m = HDPHMM.__new__(HDPHMM)
        m.cfg = problem.prior
        m.rng = rng
        m.state = HDPHMMState(*(np.asarray(st[f], dtype=np.float64).copy() for f in self._FIELDS),
                              float(st["alpha"]), float(st["gamma"]))
        m.log = SweepLog()
        return m

    def init_state(self, problem, rng):
        model = HDPHMM(copy.deepcopy(problem.prior), rng)
        path = initial_path(problem, self.init, rng)
        model.init_params_from_assignment(problem.Y, np.repeat(path[None, :], problem.J, axis=0))
        st = {f: getattr(model.state, f).copy() for f in self._FIELDS}
        st.update(alpha=model.state.alpha, gamma=model.state.gamma, path=path)
        return st

    def step(self, problem, st, rng, it):
        model = self._model(problem, st, rng)
        path = model.sweep_shared_collapsed(problem.Y, st["path"], problem.W)
        for f in self._FIELDS:
            st[f] = getattr(model.state, f)
        st["alpha"], st["gamma"], st["path"] = model.state.alpha, model.state.gamma, path
        return _record(path, st["alpha"], st["gamma"], model.log.loglik[-1],
                       mu_path=model.state.mu[path].copy())

    def summarize(self, problem, st, rec):
        post = sampler_summary(problem, self.name, rec, self.burn, self.thin)
        post.extra["amp_mean_sampled_mu"] = rec["mu_path"][self.burn:].mean(axis=0)
        return post


# ============================================================ weak-limit blocked samplers
class GibbsFFBS(_Sampler):
    """Weak-limit blocked Gibbs sampler (Fox et al. 2011): z by FFBS, all parameters explicit.

    Order of one sweep: z | pi, theta (FFBS) -> tables m | z, alpha, beta (CRT) ->
    alpha | m, n (Teh's auxiliary variables) -> gamma | m (slice sampling of the weak-limit
    conditional, beta integrated) -> beta | m, gamma -> pi | z, alpha, beta -> theta | z, Y.
    Drawing (alpha, gamma) before (beta, pi) keeps every step an exact conditional.
    """

    name = "gibbs-ffbs"
    target = "weak limit (K = 12)"

    def init_state(self, problem, rng):
        K = problem.K
        p = problem.prior
        path = initial_path(problem, self.init, rng)
        acc = state_stats(problem, path, K)
        mu = np.full(K, p.m0)
        sig2 = np.full(K, p.b0 / max(p.a0 - 1.0, 1e-3))
        for k in range(K):
            if acc[0, k] > 0:
                mn, kn, an, bn = problem.nig_post(acc[:, k])
                mu[k], sig2[k] = mn, bn / (an - 1.0)
        n0, n = chain_counts(path, K)
        used = np.bincount(path, minlength=K).astype(float)
        beta = (used + 1.0 / K) / (used + 1.0 / K).sum()
        return {"path": path, "mu": mu, "sig2": sig2, "beta": beta,
                "pi0": (n0 + 1.0) / (n0 + 1.0).sum(),
                "Pi": (n + 1.0) / (n + 1.0).sum(axis=1, keepdims=True),
                "alpha": p.alpha, "gamma": p.gamma}

    def sample_path(self, problem, st, rng, logL):
        path, _ = ffbs(np.log(st["pi0"] + 1e-300), np.log(st["Pi"] + 1e-300), logL, rng)
        return path

    def step(self, problem, st, rng, it):
        K = problem.K
        p = problem.prior
        logL = problem.node_loglik(st["mu"], st["sig2"])
        path = self.sample_path(problem, st, rng, logL)
        n0, n = chain_counts(path, K)
        cnt = np.vstack([n0[None, :], n])
        m = crt(cnt, st["alpha"] * st["beta"][None, :], rng)
        alpha = teh_alpha(st["alpha"], cnt.sum(axis=1), m.sum(), p.a_alpha, p.b_alpha, rng)
        mcol = m.sum(axis=0)
        M = float(mcol.sum())

        def lg(x):                                   # log p(log gamma | m), weak limit, beta integrated
            g = math.exp(x)
            return (float(log_gamma_density(g, p.a_gamma, p.b_gamma)) + x + math.lgamma(g) - math.lgamma(g + M)
                    + float(np.sum(gammaln(g / K + mcol) - gammaln(g / K))))
        gamma = math.exp(slice_sample(lg, math.log(st["gamma"]), rng))
        beta = rng.dirichlet(gamma / K + mcol)
        pi0 = rng.dirichlet(alpha * beta + n0)
        Pi = np.empty((K, K))
        for j in range(K):
            Pi[j] = rng.dirichlet(alpha * beta + n[j])
        acc = state_stats(problem, path, K)
        mu, sig2 = np.empty(K), np.empty(K)
        for k in range(K):
            mu[k], sig2[k] = nig_draw(problem.nig_post(acc[:, k]), rng)
        st.update(path=path, mu=mu, sig2=sig2, beta=beta, pi0=pi0, Pi=Pi, alpha=alpha, gamma=gamma)
        return _record(path, alpha, gamma, float(np.sum(logL[np.arange(problem.T), path])))


class ParticleGibbs(GibbsFFBS):
    """Particle Gibbs with ancestor sampling (Andrieu et al. 2010; Lindsten et al. 2014).

    The path update of :class:`GibbsFFBS` is replaced by one conditional SMC sweep with
    ``n_particles`` particles, the locally optimal proposal q(z_t | z_{t-1}) ∝ pi L_t and
    ancestor sampling of the reference trajectory.  Every other step is unchanged.
    """

    name = "pgibbs"

    def __init__(self, iters: int = 3000, burn: int = 1000, init: str = "two-state seed",
                 seed: int = 2022, n_particles: int = 10):
        super().__init__(iters, burn, init, seed)
        self.n_particles = n_particles

    def sample_path(self, problem, st, rng, logL):
        N = self.n_particles
        T, K = logL.shape
        ref = st["path"]
        L = np.exp(logL - logL.max(axis=1, keepdims=True))
        Pi, pi0 = st["Pi"], st["pi0"]
        X = np.empty((T, N), dtype=np.int64)
        A = np.zeros((T, N), dtype=np.int64)
        q0 = pi0 * L[0]
        for i in range(N - 1):
            X[0, i] = cat1(rng, q0)
        X[0, N - 1] = ref[0]
        logw = np.zeros(N)                                # proposal weight at t = 0 is a constant
        for t in range(1, T):
            w = np.exp(logw - logw.max())
            for i in range(N - 1):
                A[t, i] = cat1(rng, w)
            A[t, N - 1] = cat1(rng, w * Pi[X[t - 1], ref[t]])        # ancestor sampling
            for i in range(N - 1):
                X[t, i] = cat1(rng, Pi[X[t - 1, A[t, i]]] * L[t])
            X[t, N - 1] = ref[t]
            pred = (Pi[X[t - 1, A[t]]] * L[t][None, :]).sum(axis=1)   # incremental weights
            logw = np.log(pred + 1e-300)
        b = cat1(rng, np.exp(logw - logw.max()))
        path = np.empty(T, dtype=np.int64)
        for t in range(T - 1, -1, -1):
            path[t] = X[t, b]
            b = A[t, b]
        return path


# ================================================================ exact-HDP samplers
class GibbsDA(_Sampler):
    """Direct-assignment collapsed sampler of the exact HDP-HMM (Teh et al. 2006; Fox et al. 2011).

    Transition rows and emissions are integrated out; the global weights are kept as
    (beta_1 .. beta_k, beta_rest).  Each bin t is re-assigned with

        P(z_t = k) ∝ (alpha beta_k + n_{z_{t-1} k}) (alpha beta_{z_{t+1}} + n_{k z_{t+1}} + 1[z_{t-1} = k = z_{t+1}])
                     / (alpha + n_k. + 1[z_{t-1} = k]) * p(Y_t | bins in k)
        P(z_t = new) ∝ alpha beta_rest beta_{z_{t+1}} p(Y_t)

    followed by tables (CRT), alpha and gamma (Teh's auxiliary variables) and
    beta ~ Dir(m_.1, ..., m_.k, gamma).
    """

    name = "gibbs-da"
    target = "exact HDP"

    def init_state(self, problem, rng):
        path = np.array(canonical(initial_path(problem, self.init, rng)))
        k = int(path.max()) + 1
        used = np.bincount(path, minlength=k).astype(float)
        beta = np.concatenate([used, [problem.prior.gamma]])
        return {"path": path, "beta": beta / beta.sum(), "alpha": problem.prior.alpha,
                "gamma": problem.prior.gamma}

    def step(self, problem, st, rng, it):
        p = problem.prior
        T = problem.T
        path = st["path"].copy()
        beta = list(st["beta"])
        alpha, gamma = st["alpha"], st["gamma"]
        blk = np.stack([problem.n, problem.sw, problem.swy, problem.swyy, problem.slw])
        for t in range(T):
            k_cur = path[t]
            path[t] = -1
            if not np.any(path == k_cur):                    # state emptied: return its mass
                beta[-1] += beta[k_cur]
                del beta[k_cur]
                path[path > k_cur] -= 1
            k = len(beta) - 1
            n0 = np.zeros(k)
            n = np.zeros((k, k))
            for u in range(1, T):
                if path[u - 1] >= 0 and path[u] >= 0:
                    n[path[u - 1], path[u]] += 1
            prv = path[t - 1] if t > 0 else -1
            nxt = path[t + 1] if t < T - 1 else -1
            b = np.array(beta)
            lw = np.empty(k + 1)
            acc = np.zeros((5, k))
            for u in range(T):
                if path[u] >= 0:
                    acc[:, path[u]] += blk[:, u]
            for c in range(k):
                inc = alpha * b[c] + (n0[c] if t == 0 else n[prv, c])
                out = 1.0
                if nxt >= 0:
                    same = 1.0 if (t > 0 and prv == c) else 0.0
                    out = (alpha * b[nxt] + n[c, nxt] + (1.0 if (same and nxt == c) else 0.0)) / \
                          (alpha + n[c].sum() + same)
                lw[c] = (math.log(inc) + math.log(out) + problem.log_evidence(acc[:, c] + blk[:, t])
                         - problem.log_evidence(acc[:, c]))
            out_new = b[nxt] if nxt >= 0 else 1.0
            lw[k] = math.log(max(alpha * b[k], 1e-300)) + math.log(max(out_new, 1e-300)) \
                + problem.log_evidence(blk[:, t])
            c = cat_log(rng, lw)
            if c == k:                                       # open a new state: split beta_rest
                v = beta_draw(rng, 1.0, gamma)
                beta = beta[:-1] + [v * beta[-1], max((1.0 - v) * beta[-1], 1e-300)]
            path[t] = c
        k = len(beta) - 1
        K = k
        n0, n = chain_counts(path, K)
        cnt = np.vstack([n0[None, :], n])
        m = crt(cnt, alpha * np.array(beta[:-1])[None, :], rng)
        alpha = teh_alpha(alpha, cnt.sum(axis=1), m.sum(), p.a_alpha, p.b_alpha, rng)
        gamma = teh_gamma(gamma, K, m.sum(), p.a_gamma, p.b_gamma, rng)
        beta = rng.dirichlet(np.concatenate([m.sum(axis=0), [gamma]]))
        st.update(path=path, beta=beta, alpha=alpha, gamma=gamma)
        return _record(path, alpha, gamma, problem.partition_log_evidence(path))


class Beam(_Sampler):
    """Beam sampler of the exact HDP-HMM (Van Gael et al. 2008).

    Slice variables u_t ~ U(0, pi_{z_{t-1} z_t}) make the set of reachable states finite; the
    represented states are extended by stick breaking until every row's remaining mass is
    below min u, and the whole path is then drawn by forward filtering / backward sampling
    restricted to transitions with pi > u_t.  Parameters follow the order of
    :class:`GibbsFFBS` with the exact-HDP conditionals.
    """

    name = "beam"
    target = "exact HDP"
    k_max = 200

    def init_state(self, problem, rng):
        p = problem.prior
        path = np.array(canonical(initial_path(problem, self.init, rng)))
        k = int(path.max()) + 1
        acc = state_stats(problem, path, k)
        mu, sig2 = np.empty(k), np.empty(k)
        for c in range(k):
            mn, kn, an, bn = problem.nig_post(acc[:, c])
            mu[c], sig2[c] = mn, bn / (an - 1.0)
        used = np.bincount(path, minlength=k).astype(float)
        beta = np.concatenate([used, [p.gamma]])
        beta /= beta.sum()
        n0, n = chain_counts(path, k)
        pi0 = np.concatenate([n0, [0.0]]) + p.alpha * beta
        Pi = np.hstack([n, np.zeros((k, 1))]) + p.alpha * beta[None, :]
        return {"path": path, "mu": mu, "sig2": sig2, "beta": beta, "pi0": pi0 / pi0.sum(),
                "Pi": Pi / Pi.sum(axis=1, keepdims=True), "alpha": p.alpha, "gamma": p.gamma}

    def step(self, problem, st, rng, it):
        p = problem.prior
        T = problem.T
        path, mu, sig2 = st["path"].copy(), list(st["mu"]), list(st["sig2"])
        beta, pi0, Pi = st["beta"].copy(), st["pi0"].copy(), st["Pi"].copy()
        alpha, gamma = st["alpha"], st["gamma"]
        # 1. slice variables
        u = np.empty(T)
        u[0] = rng.uniform1() * pi0[path[0]]
        for t in range(1, T):
            u[t] = rng.uniform1() * Pi[path[t - 1], path[t]]
        umin = float(u.min())
        # 2. extend the represented states until every remaining mass is below min u
        while max(pi0[-1], Pi[:, -1].max()) > umin and len(mu) < self.k_max:
            v = beta_draw(rng, 1.0, gamma)
            bnew, brest = v * beta[-1], max((1.0 - v) * beta[-1], 1e-300)
            beta = np.concatenate([beta[:-1], [bnew, brest]])
            rows = [pi0] + [Pi[j] for j in range(Pi.shape[0])]
            new_rows = []
            for row in rows:
                w = beta_draw(rng, alpha * bnew, alpha * brest)
                new_rows.append(np.concatenate([row[:-1], [row[-1] * w, row[-1] * (1.0 - w)]]))
            pi0 = new_rows[0]
            Pi = np.vstack(new_rows[1:] + [rng.dirichlet(alpha * beta)])
            m_new, s_new = nig_draw((p.m0, p.k0, p.a0, p.b0), rng)
            mu.append(m_new)
            sig2.append(s_new)
        k = len(mu)
        # 3. forward filtering restricted by the slice variables, backward sampling
        logL = problem.node_loglik(np.array(mu), np.array(sig2))
        L = np.exp(logL - logL.max(axis=1, keepdims=True))
        F = np.empty((T, k))
        F[0] = (pi0[:k] > u[0]) * L[0]
        F[0] /= F[0].sum()
        for t in range(1, T):
            F[t] = (F[t - 1] @ (Pi[:, :k] > u[t])) * L[t]
            F[t] /= F[t].sum()
        new = np.empty(T, dtype=np.int64)
        new[-1] = cat1(rng, F[-1])
        for t in range(T - 2, -1, -1):
            new[t] = cat1(rng, F[t] * (Pi[:, new[t + 1]] > u[t + 1]))
        # 4. keep the occupied states only (relabelled by first appearance)
        lab = np.array(canonical(new))
        order = [int(new[np.flatnonzero(lab == c)[0]]) for c in range(int(lab.max()) + 1)]
        path = lab
        k = len(order)
        mu = np.array(mu)[order]
        sig2 = np.array(sig2)[order]
        # 5. tables, concentrations, beta, pi, emissions
        n0, n = chain_counts(path, k)
        cnt = np.vstack([n0[None, :], n])
        m = crt(cnt, alpha * beta[order][None, :], rng)       # dropped states' mass joins the rest
        alpha = teh_alpha(alpha, cnt.sum(axis=1), m.sum(), p.a_alpha, p.b_alpha, rng)
        gamma = teh_gamma(gamma, k, m.sum(), p.a_gamma, p.b_gamma, rng)
        beta = rng.dirichlet(np.concatenate([m.sum(axis=0), [gamma]]))
        pi0 = rng.dirichlet(alpha * beta + np.concatenate([n0, [0.0]]))
        Pi = np.vstack([rng.dirichlet(alpha * beta + np.concatenate([n[j], [0.0]])) for j in range(k)])
        acc = state_stats(problem, path, k)
        for c in range(k):
            mu[c], sig2[c] = nig_draw(problem.nig_post(acc[:, c]), rng)
        st.update(path=path, mu=mu, sig2=sig2, beta=beta, pi0=pi0, Pi=Pi, alpha=alpha, gamma=gamma)
        return _record(path, alpha, gamma, float(np.sum(logL[np.arange(T), new])), n_represented=np.int64(len(order)))


class SplitMerge(_Sampler):
    """Fully collapsed partition sampler with Jain-Neal split-merge moves.

    The state is the partition of the bins plus (alpha, gamma).  Its target is the exact
    collapsed density p(partition | alpha, gamma) p(Y | partition) of Sect. 14.2 (transition
    rows, global weights and emissions integrated out).  One sweep = a single-site Gibbs
    scan over the bins, ``n_split_merge`` restricted-Gibbs split-merge proposals (Jain & Neal
    2004, ``n_launch`` intermediate scans) and slice-sampling updates of log alpha and
    log gamma (Neal 2003).
    """

    name = "split-merge"
    target = "exact HDP"

    def __init__(self, iters: int = 3000, burn: int = 1000, init: str = "two-state seed",
                 seed: int = 2022, model: str = "hdp", n_split_merge: int = 3, n_launch: int = 3):
        super().__init__(iters, burn, init, seed)
        self.model = model
        self.n_split_merge = n_split_merge
        self.n_launch = n_launch
        if model != "hdp":
            self.target = "weak limit (K = 12)"
        self._terms = {}

    def _setup(self, problem):
        T = problem.T
        if getattr(self, "_problem", None) is not problem:
            self._problem = problem
            self._ev = np.zeros(1 << T)
            for mask in range(1, 1 << T):
                sel = np.array([(mask >> t) & 1 for t in range(T)], dtype=bool)
                self._ev[mask] = problem.log_evidence(problem.block_stats(sel))
            self._K = problem.K if self.model == "weak-limit" else None

    def _log_target(self, lab, alpha, gamma, cache):
        key = canonical(lab)
        if key not in cache:
            if key not in self._terms:
                self._terms[key] = franchise_terms(key)
            lp = float(log_prior_partition(self._terms[key], alpha, gamma, self._K))
            arr = np.array(key)
            ev = sum(self._ev[int(np.sum(1 << np.flatnonzero(arr == c)))] for c in range(int(arr.max()) + 1))
            cache[key] = lp + ev
        return cache[key]

    def init_state(self, problem, rng):
        self._setup(problem)
        return {"path": np.array(canonical(initial_path(problem, self.init, rng))),
                "alpha": problem.prior.alpha, "gamma": problem.prior.gamma}

    def step(self, problem, st, rng, it):
        self._setup(problem)
        p = problem.prior
        T = problem.T
        lab = st["path"].copy()
        alpha, gamma = st["alpha"], st["gamma"]
        cache: dict = {}
        tgt = lambda x: self._log_target(x, alpha, gamma, cache)
        # single-site Gibbs scan
        for t in range(T):
            others = np.unique(np.delete(lab, t))
            cands = []
            for c in others:
                x = lab.copy()
                x[t] = c
                cands.append(x)
            x = lab.copy()
            x[t] = T + 1
            cands.append(x)
            lw = np.array([tgt(x) for x in cands])
            lab = np.array(canonical(cands[cat_log(rng, lw)]))
        # Jain-Neal split-merge proposals with restricted Gibbs launch states
        n_acc = 0
        for _ in range(self.n_split_merge):
            i = min(int(rng.uniform1() * T), T - 1)
            j = min(int(rng.uniform1() * (T - 1)), T - 2)
            j = j + 1 if j >= i else j
            ci, cj = lab[i], lab[j]
            S = [k for k in range(T) if k not in (i, j) and lab[k] in (ci, cj)]
            A, B = T + 1, T + 2

            def config(g):
                x = lab.copy()
                x[i], x[j] = A, B
                for k in S:
                    x[k] = A if g[k] == 0 else B
                return x
            g = {k: (0 if rng.uniform1() < 0.5 else 1) for k in S}

            def scan(g, force=None):
                lq = 0.0
                for k in S:
                    g0, g1 = dict(g), dict(g)
                    g0[k], g1[k] = 0, 1
                    l0, l1 = tgt(config(g0)), tgt(config(g1))
                    mx = max(l0, l1)
                    p0 = math.exp(l0 - mx) / (math.exp(l0 - mx) + math.exp(l1 - mx))
                    if force is None:
                        g[k] = 0 if rng.uniform1() < p0 else 1
                    else:
                        g[k] = force[k]
                    lq += math.log(max(p0 if g[k] == 0 else 1.0 - p0, 1e-300))
                return lq
            for _s in range(self.n_launch):
                scan(g)
            cur = tgt(lab)
            if ci == cj:
                lq = scan(g)
                prop = np.array(canonical(config(g)))
                log_a = tgt(prop) - cur - lq
            else:
                lq = scan(g, force={k: (0 if lab[k] == ci else 1) for k in S})
                prop = lab.copy()
                prop[i] = cj
                for k in S:
                    prop[k] = cj
                prop = np.array(canonical(prop))
                log_a = tgt(prop) - cur + lq
            if math.log(rng.uniform1()) < log_a:
                lab = prop
                n_acc += 1
        # concentrations by slice sampling on the log scale
        key = canonical(lab)
        if key not in self._terms:
            self._terms[key] = franchise_terms(key)
        tm = self._terms[key]

        def la(x):
            return (float(log_prior_partition(tm, math.exp(x), gamma, self._K))
                    + float(log_gamma_density(math.exp(x), p.a_alpha, p.b_alpha)) + x)
        alpha = math.exp(slice_sample(la, math.log(alpha), rng))

        def lgm(x):
            return (float(log_prior_partition(tm, alpha, math.exp(x), self._K))
                    + float(log_gamma_density(math.exp(x), p.a_gamma, p.b_gamma)) + x)
        gamma = math.exp(slice_sample(lgm, math.log(gamma), rng))
        st.update(path=lab, alpha=alpha, gamma=gamma)
        return _record(lab, alpha, gamma, self._log_target(lab, alpha, gamma, {}), sm_accepted=np.int64(n_acc))
