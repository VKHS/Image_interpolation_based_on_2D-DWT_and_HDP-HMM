"""HDP-HMM with a blocked Gibbs sampler (weak-limit truncation).

Model (Eq. (1)-(3) of the paper, in hidden-Markov form)
-------------------------------------------------------
    G0 ~ DP(gamma, H)                      global measure,  beta ~ GEM(gamma)
    G_j | G0 ~ DP(alpha, G0)               one group per *current* state j
                                           (G_Blue, G_Red, ... in Fig. 6)
    z_1 ~ pi_0,   z_t | z_{t-1} = j ~ pi_j        (pi_j are the weights of G_j)
    y_t | z_t = k ~ N(mu_k, sigma2_k)             Gaussian emission  (Eq. (2))
    (mu_k, sigma2_k) ~ NIG(m0, k0, a0, b0)        base measure H
    optional leaf emission at the last node (regression, used by the
    inter-scale model):  w_c | z_T = k ~ N(a_k t_c, s2_k),  (a_k, s2_k) ~ NIG

The truncation keeps K states:  beta ~ Dir(gamma/K, ..., gamma/K) and
pi_j ~ Dir(alpha * beta).  Groups share atoms through beta - the defining HDP
property that lets blue and red states exchange mixture components.

Blocked Gibbs sweep (one "full cycle" of Fig. 3)
------------------------------------------------
  3. sample all state sequences jointly by forward filtering / backward
     sampling (FFBS)                                   - posterior of clusters
     ... auxiliary table counts by the Chinese restaurant table (CRT)
     distribution, then beta | m and pi_j | n         - Dirichlet updates
  2. sample (mu_k, sigma2_k) and (a_k, s2_k)           - mixture parameters
  1. sample alpha and gamma (Teh et al. 2006 auxiliary variables)
                                                       - hyper-parameters
Random numbers are consumed in exactly this order:
  FFBS (nodes T-1 .. 0, N uniforms each) -> CRT (one uniform per customer,
  rows [initial, 0..K-1], states inner) -> beta (K log-gammas) -> pi_0 (K) ->
  pi_j rows j = 0..K-1 (K each) -> Gaussian emissions (k = 0..K-1: gamma, normal)
  -> leaf emissions (k: gamma, normal) -> alpha -> gamma.
The MATLAB class ``matlab/core/DhHdpHmm.m`` follows the same order.

Chinese-restaurant initialisation (Eq. (4)-(10))
------------------------------------------------
New observations are seated one at a time with the collapsed conditionals

    P(z_i = k | z_-i, x) ∝ n_k / (n + alpha) * N(x_i; m_k, v_k)      existing cluster (7)/(9)
    P(z_i = new | z_-i, x) ∝ alpha / (n + alpha) * N(x_i; m0, v0)    new cluster      (8)/(10)

with the conjugate posterior mean m_k = (k0 m0 + n_k xbar_k) / (k0 + n_k)
(Eq. (9) is the special case m0 = 0, k0 = 1, unit variances).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from .rng import PortableRNG, categorical

LOG2PI = math.log(2.0 * math.pi)


def nig_log_evidence_w(n: float, sw: float, swy: float, swyy: float, slogw: float,
                       m0: float, k0: float, a0: float, b0: float) -> float:
    """Evidence of n observations y_i ~ N(mu, sigma2 / w_i) under the NIG base measure.

    Precision weights w_i fuse per-pair likelihoods of different reliability;
    with w_i = 1 this equals :func:`nig_log_evidence`.
    """
    if n <= 0:
        return 0.0
    kn = k0 + sw
    mn = (k0 * m0 + swy) / kn
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * max(k0 * m0 * m0 + swyy - kn * mn * mn, 0.0)
    return (0.5 * slogw - 0.5 * n * LOG2PI + 0.5 * math.log(k0 / kn) + a0 * math.log(b0)
            - an * math.log(bn) + math.lgamma(an) - math.lgamma(a0))


def nig_log_evidence(n: float, sy: float, syy: float, m0: float, k0: float, a0: float, b0: float) -> float:
    """log p(y_1..y_n) under the Normal-Inverse-Gamma base measure (means and variances integrated out)."""
    if n <= 0:
        return 0.0
    ybar = sy / n
    ss = max(syy - n * ybar * ybar, 0.0)
    kn = k0 + n
    an = a0 + 0.5 * n
    bn = b0 + 0.5 * ss + k0 * n * (ybar - m0) ** 2 / (2.0 * kn)
    return (math.lgamma(an) - math.lgamma(a0) + a0 * math.log(b0) - an * math.log(bn)
            + 0.5 * math.log(k0 / kn) - 0.5 * n * LOG2PI)


@dataclass
class HDPHMMConfig:
    K: int = 12                      # weak-limit truncation level
    alpha: float = 1.0               # group concentration (initial value)
    gamma: float = 1.0               # top-level concentration (initial value)
    m0: float = 0.0                  # NIG prior of the Gaussian emissions
    k0: float = 0.01
    a0: float = 2.0
    b0: float = 0.1
    leaf: bool = False               # regression emission at the last node
    r0: float = 0.0                  # NIG prior of the leaf regression
    l0: float = 1.0
    c0: float = 2.0
    d0: float = 1.0
    a_alpha: float = 1.0             # Gamma(a, b) hyper-priors of alpha and gamma
    b_alpha: float = 1.0
    a_gamma: float = 1.0
    b_gamma: float = 1.0
    resample_hyper: bool = True


@dataclass
class HDPHMMState:
    beta: np.ndarray
    pi0: np.ndarray
    Pi: np.ndarray
    mu: np.ndarray
    sig2: np.ndarray
    ra: np.ndarray
    rs2: np.ndarray
    alpha: float
    gamma: float

    def copy(self) -> "HDPHMMState":
        return HDPHMMState(self.beta.copy(), self.pi0.copy(), self.Pi.copy(), self.mu.copy(),
                           self.sig2.copy(), self.ra.copy(), self.rs2.copy(), self.alpha, self.gamma)


@dataclass
class SweepLog:
    n_states: list = field(default_factory=list)      # occupied states per sweep
    loglik: list = field(default_factory=list)        # complete-data log-likelihood
    alpha: list = field(default_factory=list)
    gamma: list = field(default_factory=list)


class HDPHMM:
    """Weak-limit HDP-HMM sampled with the blocked Gibbs sampler."""

    def __init__(self, cfg: HDPHMMConfig, rng: PortableRNG):
        self.cfg = cfg
        self.rng = rng
        K = cfg.K
        prior_sig2 = cfg.b0 / max(cfg.a0 - 1.0, 1e-3)
        prior_s2 = cfg.d0 / max(cfg.c0 - 1.0, 1e-3)
        self.state = HDPHMMState(
            beta=np.full(K, 1.0 / K), pi0=np.full(K, 1.0 / K), Pi=np.full((K, K), 1.0 / K),
            mu=np.full(K, cfg.m0), sig2=np.full(K, prior_sig2),
            ra=np.full(K, cfg.r0), rs2=np.full(K, prior_s2),
            alpha=cfg.alpha, gamma=cfg.gamma)
        self.log = SweepLog()

    # ----------------------------------------------------------------- likelihoods
    def emission_loglik(self, Y: np.ndarray, leaf=None) -> np.ndarray:
        """log p(y_t | z_t = k) for all sequences, nodes and states -> (N, T, K)."""
        s = self.state
        obs = ~np.isnan(Y)
        Yz = np.where(obs, Y, 0.0)
        L = -0.5 * (LOG2PI + np.log(s.sig2))[None, None, :] \
            - (Yz[:, :, None] - s.mu[None, None, :]) ** 2 / (2.0 * s.sig2[None, None, :])
        L = np.where(obs[:, :, None], L, 0.0)
        if leaf is not None:
            W, Tt = leaf
            C = W.shape[1]
            res = W[:, :, None] - Tt[:, :, None] * s.ra[None, None, :]
            Lleaf = -0.5 * C * (LOG2PI + np.log(s.rs2))[None, :] \
                - np.sum(res ** 2, axis=1) / (2.0 * s.rs2[None, :])
            L[:, -1, :] += Lleaf
        return L

    def forward(self, logL: np.ndarray) -> np.ndarray:
        """Normalised forward messages alpha_t(k) = p(z_t = k | y_1..t) -> (N, T, K)."""
        s = self.state
        N, T, K = logL.shape
        lik = np.exp(logL - logL.max(axis=2, keepdims=True))
        msgs = np.empty((N, T, K))
        a = s.pi0[None, :] * lik[:, 0, :] + 1e-300
        a /= a.sum(axis=1, keepdims=True)
        msgs[:, 0] = a
        for t in range(1, T):
            a = (a @ s.Pi) * lik[:, t, :] + 1e-300
            a /= a.sum(axis=1, keepdims=True)
            msgs[:, t] = a
        return msgs

    # ------------------------------------------------------------------- sampling
    def ffbs(self, logL: np.ndarray) -> np.ndarray:
        """Forward filtering, backward sampling of all sequences (block update)."""
        s = self.state
        msgs = self.forward(logL)
        N, T, K = logL.shape
        z = np.empty((N, T), dtype=np.int64)
        z[:, T - 1] = categorical(msgs[:, T - 1], self.rng.uniform(N))
        for t in range(T - 2, -1, -1):
            p = msgs[:, t] * s.Pi[:, z[:, t + 1]].T
            z[:, t] = categorical(p, self.rng.uniform(N))
        return z

    @staticmethod
    def counts(z: np.ndarray, K: int):
        n0 = np.bincount(z[:, 0], minlength=K).astype(np.float64)
        if z.shape[1] > 1:
            tr = (z[:, :-1] * K + z[:, 1:]).ravel()
            n = np.bincount(tr, minlength=K * K).reshape(K, K).astype(np.float64)
        else:
            n = np.zeros((K, K))
        return n0, n

    def sample_tables(self, n0: np.ndarray, n: np.ndarray) -> np.ndarray:
        """CRT auxiliary counts m (rows: initial group, then states 0..K-1)."""
        s = self.state
        K = self.cfg.K
        cnt = np.vstack([n0[None, :], n]).astype(np.int64)
        conc = s.alpha * s.beta
        reps = cnt.ravel()
        total = int(reps.sum())
        m = np.zeros((K + 1) * K)
        if total > 0:
            cvec = np.repeat(np.tile(conc, K + 1), reps)
            starts = np.repeat(np.cumsum(reps) - reps, reps)
            ivec = np.arange(total) - starts           # 0-based customer index in its block
            p = cvec / (cvec + ivec)
            u = self.rng.uniform(total)
            owner = np.repeat(np.arange((K + 1) * K), reps)
            m = np.bincount(owner, weights=(u < p).astype(np.float64), minlength=(K + 1) * K)
        return m.reshape(K + 1, K)

    def sample_emissions(self, Y: np.ndarray, z: np.ndarray, leaf=None, Wt: np.ndarray | None = None) -> None:
        """Conjugate draws of (mu_k, sigma2_k) (optionally with precision weights Wt) and of the leaf gains."""
        cfg, s, rng = self.cfg, self.state, self.rng
        K = cfg.K
        obs = ~np.isnan(Y)
        yv = Y[obs]
        zv = z[obs]
        wv = np.ones_like(yv) if Wt is None else Wt[obs]
        cnt = np.bincount(zv, minlength=K).astype(np.float64)
        sw = np.bincount(zv, weights=wv, minlength=K)
        swy = np.bincount(zv, weights=wv * yv, minlength=K)
        swyy = np.bincount(zv, weights=wv * yv * yv, minlength=K)
        for k in range(K):
            kn = cfg.k0 + sw[k]
            mn = (cfg.k0 * cfg.m0 + swy[k]) / kn
            an = cfg.a0 + 0.5 * cnt[k]
            bn = cfg.b0 + 0.5 * max(cfg.k0 * cfg.m0 * cfg.m0 + swyy[k] - kn * mn * mn, 0.0)
            s.sig2[k] = bn / rng.gamma(an)
            s.mu[k] = mn + math.sqrt(s.sig2[k] / kn) * rng.normal1()
        if leaf is not None:
            W, Tt = leaf
            zl = z[:, -1]
            C = W.shape[1]
            cnt = np.bincount(zl, minlength=K).astype(np.float64) * C
            stt = np.bincount(zl, weights=np.sum(Tt * Tt, axis=1), minlength=K)
            stw = np.bincount(zl, weights=np.sum(Tt * W, axis=1), minlength=K)
            sww = np.bincount(zl, weights=np.sum(W * W, axis=1), minlength=K)
            for k in range(K):
                ln = cfg.l0 + stt[k]
                rn = (cfg.l0 * cfg.r0 + stw[k]) / ln
                cn = cfg.c0 + 0.5 * cnt[k]
                dn = cfg.d0 + 0.5 * max(sww[k] + cfg.l0 * cfg.r0 ** 2 - ln * rn * rn, 0.0)
                s.rs2[k] = dn / rng.gamma(cn)
                s.ra[k] = rn + math.sqrt(s.rs2[k] / ln) * rng.normal1()

    def sample_hyper(self, n0: np.ndarray, n: np.ndarray, m: np.ndarray) -> None:
        cfg, s, rng = self.cfg, self.state, self.rng
        cnt = np.vstack([n0[None, :], n])
        nr = cnt.sum(axis=1)
        mtot = float(m.sum())
        # alpha | tables (one auxiliary pair per non-empty restaurant)
        sum_logw, sum_s = 0.0, 0.0
        for r in range(nr.size):
            if nr[r] > 0:
                w = rng.beta(s.alpha + 1.0, nr[r])
                sum_logw += math.log(max(w, 1e-300))
                sum_s += 1.0 if rng.uniform1() < nr[r] / (nr[r] + s.alpha) else 0.0
        shape = cfg.a_alpha + mtot - sum_s
        rate = cfg.b_alpha - sum_logw
        s.alpha = rng.gamma(shape) / rate
        # gamma | number of dishes
        kbar = float(np.count_nonzero(m.sum(axis=0) > 0))
        if mtot > 0:
            eta = rng.beta(s.gamma + 1.0, mtot)
            rate = cfg.b_gamma - math.log(max(eta, 1e-300))
            odds = (cfg.a_gamma + kbar - 1.0) / (mtot * rate)
            pi_eta = odds / (1.0 + odds)
            shape = cfg.a_gamma + kbar - (0.0 if rng.uniform1() < pi_eta else 1.0)
            s.gamma = rng.gamma(max(shape, 1e-3)) / rate

    def sweep(self, Y: np.ndarray, leaf=None, z: np.ndarray | None = None) -> np.ndarray:
        """One blocked Gibbs sweep over N independent chains; returns the new state sequences."""
        cfg, s, rng = self.cfg, self.state, self.rng
        K = cfg.K
        logL = self.emission_loglik(Y, leaf)
        z = self.ffbs(logL)
        n0, n = self.counts(z, K)
        m = self.sample_tables(n0, n)
        s.beta = rng.dirichlet(s.gamma / K + m.sum(axis=0))
        s.pi0 = rng.dirichlet(s.alpha * s.beta + n0)
        for j in range(K):
            s.Pi[j] = rng.dirichlet(s.alpha * s.beta + n[j])
        self.sample_emissions(Y, z, leaf)
        if cfg.resample_hyper:
            self.sample_hyper(n0, n, m)
        # diagnostics
        ll = float(np.sum(np.take_along_axis(logL, z[:, :, None], axis=2)))
        self.log.n_states.append(int(np.unique(z).size))
        self.log.loglik.append(ll)
        self.log.alpha.append(s.alpha)
        self.log.gamma.append(s.gamma)
        return z

    def sweep_shared_collapsed(self, Y: np.ndarray, path: np.ndarray, Wt: np.ndarray | None = None) -> np.ndarray:
        """Blocked Gibbs sweep for ONE hidden chain observed by every row of ``Y``.

        Node blocks (the J observations of chain node t) are re-assigned one at a
        time with the conditional of Eq. (4)-(10), emissions integrated out:

            P(z_t = k | z_-t, Y) ∝ Pi[z_{t-1}, k] Pi[k, z_{t+1}]
                                   * p(Y[:, t] | all other blocks currently in state k),

        where the last factor is the Normal-Inverse-Gamma posterior predictive
        (an empty state gives the prior predictive, i.e. a *new cluster*).
        ``Wt`` holds precision weights (observation y_jt ~ N(mu, sigma2 / Wt_jt)),
        so that every LR-HR pair enters with the reliability of its own
        likelihood.  The remaining updates (tables, beta, pi, emission
        parameters, alpha, gamma) are the blocked steps of :meth:`sweep`.  One
        uniform per node (t = 0..T-1) is consumed before the blocked steps.
        """
        cfg, s, rng = self.cfg, self.state, self.rng
        K = cfg.K
        J, T = Y.shape
        Wt = np.ones_like(Y) if Wt is None else Wt
        path = np.asarray(path, dtype=np.int64).copy()
        bsw = Wt.sum(axis=0)
        bswy = (Wt * Y).sum(axis=0)
        bswyy = (Wt * Y * Y).sum(axis=0)
        bslw = np.log(Wt).sum(axis=0)
        acc = np.zeros((5, K))              # n, sw, swy, swyy, slogw per state
        blk = np.stack([np.full(T, float(J)), bsw, bswy, bswyy, bslw])
        for t in range(T):
            acc[:, path[t]] += blk[:, t]
        logPi = np.log(s.Pi + 1e-300)
        logpi0 = np.log(s.pi0 + 1e-300)
        ev = lambda a: nig_log_evidence_w(a[0], a[1], a[2], a[3], a[4], cfg.m0, cfg.k0, cfg.a0, cfg.b0)
        for t in range(T):
            acc[:, path[t]] -= blk[:, t]
            lp = np.empty(K)
            for k in range(K):
                e = ev(acc[:, k] + blk[:, t]) - ev(acc[:, k])
                tr = logpi0[k] if t == 0 else logPi[path[t - 1], k]
                if t < T - 1:
                    tr += logPi[k, path[t + 1]]
                lp[k] = tr + e
            w = np.exp(lp - lp.max())
            k_new = int(categorical(w[None, :], rng.uniform(1))[0])
            path[t] = k_new
            acc[:, k_new] += blk[:, t]
        z = np.repeat(path[None, :], J, axis=0)
        n0, n = self.counts(path[None, :], K)
        m = self.sample_tables(n0, n)
        s.beta = rng.dirichlet(s.gamma / K + m.sum(axis=0))
        s.pi0 = rng.dirichlet(s.alpha * s.beta + n0)
        for j in range(K):
            s.Pi[j] = rng.dirichlet(s.alpha * s.beta + n[j])
        self.sample_emissions(Y, z, None, Wt)
        if cfg.resample_hyper:
            self.sample_hyper(n0, n, m)
        sig2 = s.sig2[z] / Wt
        ll = float(np.sum(-0.5 * (LOG2PI + np.log(sig2)) - (Y - s.mu[z]) ** 2 / (2.0 * sig2)))
        self.log.n_states.append(int(np.unique(path).size))
        self.log.loglik.append(ll)
        self.log.alpha.append(s.alpha)
        self.log.gamma.append(s.gamma)
        return path

    # ------------------------------------------------------------ initialisation
    def init_params_from_assignment(self, Y: np.ndarray, z: np.ndarray, leaf=None) -> None:
        """Deterministic parameter initialisation from a hard assignment (posterior means)."""
        cfg, s = self.cfg, self.state
        K = cfg.K
        obs = ~np.isnan(Y)
        for k in range(K):
            sel = obs & (z == k)
            nk = int(sel.sum())
            if nk > 0:
                yk = Y[sel]
                kn = cfg.k0 + nk
                s.mu[k] = (cfg.k0 * cfg.m0 + yk.sum()) / kn
                ss = float(np.sum((yk - yk.mean()) ** 2))
                s.sig2[k] = (cfg.b0 + 0.5 * ss) / (cfg.a0 + 0.5 * nk - 1.0 + 1e-12)
        if leaf is not None:
            W, Tt = leaf
            zl = z[:, -1]
            for k in range(K):
                sel = zl == k
                if np.any(sel):
                    t = Tt[sel].ravel()
                    w = W[sel].ravel()
                    ln = cfg.l0 + t @ t
                    s.ra[k] = (cfg.l0 * cfg.r0 + t @ w) / ln
                    res = w - s.ra[k] * t
                    s.rs2[k] = (cfg.d0 + 0.5 * res @ res) / (cfg.c0 + 0.5 * w.size - 1.0)
        n0, n = self.counts(z, K)
        s.pi0 = (n0 + 1.0) / (n0 + 1.0).sum()
        s.Pi = (n + 1.0) / (n + 1.0).sum(axis=1, keepdims=True)
        used = np.bincount(z.ravel(), minlength=K).astype(np.float64)
        s.beta = (used + s.gamma / K) / (used + s.gamma / K).sum()

    def crp_seat(self, y_new: np.ndarray, Y_old: np.ndarray, z_old: np.ndarray) -> np.ndarray:
        """Seat new observations one by one with the CRP conditionals (Eq. (7)-(10))."""
        cfg, s, rng = self.cfg, self.state, self.rng
        K = cfg.K
        obs = ~np.isnan(Y_old)
        cnt = np.bincount(z_old[obs], minlength=K).astype(np.float64)
        sy = np.bincount(z_old[obs], weights=Y_old[obs], minlength=K)
        prior_var = cfg.b0 / max(cfg.a0 - 1.0, 1e-3)
        z_new = np.empty(y_new.size, dtype=np.int64)
        for i, x in enumerate(y_new):
            ntot = cnt.sum()
            w = np.zeros(K)
            occ = cnt > 0
            kn = cfg.k0 + cnt
            mk = (cfg.k0 * cfg.m0 + sy) / kn
            vk = s.sig2 * (1.0 + 1.0 / kn)
            w[occ] = cnt[occ] / (ntot + s.alpha) * np.exp(
                -0.5 * (x - mk[occ]) ** 2 / vk[occ]) / np.sqrt(vk[occ])
            free = np.flatnonzero(~occ)
            if free.size:
                v0 = prior_var * (1.0 + 1.0 / cfg.k0)
                w[free[0]] = s.alpha / (ntot + s.alpha) * math.exp(
                    -0.5 * (x - cfg.m0) ** 2 / v0) / math.sqrt(v0)
            if w.sum() <= 0:
                w[np.argmin(np.abs(mk - x))] = 1.0
            k = int(categorical(w[None, :], rng.uniform(1))[0])
            z_new[i] = k
            cnt[k] += 1.0
            sy[k] += x
        return z_new

    # ------------------------------------------------------------------- summaries
    def snapshot(self) -> HDPHMMState:
        return self.state.copy()


def two_state_assignment(Y: np.ndarray, threshold: float) -> np.ndarray:
    """Two-state (blue/red) start: state 0 = large ("blue"), state 1 = small ("red")."""
    z = np.where(np.nan_to_num(Y, nan=-np.inf) >= threshold, 0, 1).astype(np.int64)
    return z
