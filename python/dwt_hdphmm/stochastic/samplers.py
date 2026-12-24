"""Gibbs samplers for the HDP-HMM on forests (front end of the C kernel).

===============  =====================================================  =================================
sampler          one sweep                                              target
===============  =====================================================  =================================
``blocked``      all states in one upward-downward pass, tables,        weak limit, K states
                 beta, transition rows, emissions, concentrations
``single-site``  as ``blocked``, but each state given its neighbours    weak limit, K states
``sticky``       ``blocked`` with a self-transition bias rho            sticky weak limit, K states
``finite``       ``blocked`` with Dirichlet(c) rows, no HDP             Bayesian HMM with K states
``direct``       direct assignment: rows and emissions integrated out   exact HDP (sequences only)
``beam``         slice variables + upward-downward pass                 exact HDP
===============  =====================================================  =================================

Every sampler accepts an inverse temperature per sweep (``temps``; blocked family only), which raises the
likelihood to that power: annealing schedules and the replicas of :func:`parallel_tempering` use it.
"""

from __future__ import annotations

import ctypes as ct
import time
from dataclasses import dataclass, field

import numpy as np

from .forest import Observations, Prior, Theta
from .kernel import KMAX, Cfg, KernelRNG, lib, ptr

SAMPLERS = ("blocked", "single-site", "sticky", "finite", "direct", "beam")


@dataclass
class State:
    """Complete state of a sampler (input and output of :func:`gibbs`)."""

    z: np.ndarray
    hyper: np.ndarray                     # (S = alpha + kappa, rho, gamma)
    beta: np.ndarray
    pi0: np.ndarray
    Pi: np.ndarray
    mu: np.ndarray
    sig2: np.ndarray
    ra: np.ndarray
    rs2: np.ndarray

    def copy(self) -> "State":
        return State(*(np.array(getattr(self, f), copy=True) for f in self.__dataclass_fields__))


@dataclass
class Run:
    """Traces and kept draws of one chain."""

    sampler: str
    K: int
    loglik: np.ndarray                    # log p(y | theta) at the start of each sweep (blocked family)
    cloglik: np.ndarray                   # log p(y | z, theta) of the new states (direct: theta integrated out)
    n_states: np.ndarray                  # occupied states
    n_states_1pct: np.ndarray             # states holding at least 1 % of the nodes
    hyper: np.ndarray                     # (sweeps, 3)
    purity: np.ndarray | None             # segmentation error against the truth
    merges: np.ndarray | None             # which true states share a sampled state (decimal digits)
    z: np.ndarray | None                  # (kept, n) uint8
    theta: Theta | None                   # kept parameter draws
    state: State = field(repr=False, default=None)
    seconds: float = 0.0

    @property
    def sweeps(self) -> int:
        return self.cloglik.size


# =============================================================================== initial states
def cluster_1d(y: np.ndarray, K: int, rng: KernelRNG, iters: int = 20) -> np.ndarray:
    """k-means++ seeds and Lloyd iterations on the observed values; missing values get label 0."""
    ok = ~np.isnan(y)
    v = y[ok]
    c = np.empty(K)
    c[0] = v[rng.integers(v.size)[0]]
    d = (v - c[0]) ** 2
    for k in range(1, K):
        cum = np.cumsum(d)
        c[k] = v[min(int(np.searchsorted(cum, rng.uniform()[0] * cum[-1])), v.size - 1)] if cum[-1] > 0 else v[0]
        d = np.minimum(d, (v - c[k]) ** 2)
    c.sort()
    for _ in range(iters):
        lab = np.searchsorted((c[1:] + c[:-1]) / 2.0, v)
        n = np.bincount(lab, minlength=K)
        new = np.where(n > 0, np.bincount(lab, weights=v, minlength=K) / np.maximum(n, 1), c)
        if np.array_equal(new, c):
            break
        c = np.sort(new)
    out = np.zeros(y.size, dtype=np.int32)
    out[ok] = np.searchsorted((c[1:] + c[:-1]) / 2.0, v)
    return out


def initial_state(obs: Observations, K: int, prior: Prior, z: np.ndarray, hyper=(1.0, 0.0, 1.0)) -> State:
    """Parameters at their posterior means given the assignment ``z`` (as HDPHMM.init_params_from_assignment)."""
    z = np.asarray(z, dtype=np.int32).copy()
    ok = ~np.isnan(obs.y)
    cnt = np.bincount(z[ok], minlength=K).astype(float)
    sy = np.bincount(z[ok], weights=obs.y[ok], minlength=K)
    syy = np.bincount(z[ok], weights=obs.y[ok] ** 2, minlength=K)
    kn = prior.k0 + cnt
    mu = (prior.k0 * prior.m0 + sy) / kn
    an = prior.a0 + 0.5 * cnt
    sig2 = (prior.b0 + 0.5 * np.maximum(prior.k0 * prior.m0 ** 2 + syy - kn * mu ** 2, 0.0)) / (an - 1.0)
    ra, rs2 = np.full(K, prior.r0), np.full(K, prior.d0 / (prior.c0 - 1.0))
    if obs.C:
        lf = ~np.isnan(obs.sww)
        c = obs.C * np.bincount(z[lf], minlength=K).astype(float)
        stt, stw, sww = (np.bincount(z[lf], weights=a[lf], minlength=K) for a in (obs.stt, obs.stw, obs.sww))
        ln = prior.l0 + stt
        ra = (prior.l0 * prior.r0 + stw) / ln
        rs2 = (prior.d0 + 0.5 * np.maximum(sww + prior.l0 * prior.r0 ** 2 - ln * ra ** 2, 0.0)) / (prior.c0 + 0.5 * c - 1.0)
    par = obs.forest.parent
    n0 = np.bincount(z[par < 0], minlength=K).astype(float)
    ch = par >= 0
    nn = np.bincount(z[par[ch]] * K + z[ch], minlength=K * K).reshape(K, K).astype(float)
    used = np.bincount(z, minlength=K).astype(float)
    beta = (used + hyper[2] / K) / (used + hyper[2] / K).sum()
    return State(z, np.array(hyper, dtype=np.float64), beta, (n0 + 1.0) / (n0 + 1.0).sum(),
                 (nn + 1.0) / (nn + 1.0).sum(axis=1, keepdims=True), mu, sig2, ra, rs2)


def start(obs: Observations, K: int, prior: Prior, kind, rng: KernelRNG) -> State:
    """Initial state: "clusters" (1-D k-means, K groups), "one" state, "random" labels, or an array of labels."""
    if isinstance(kind, str):
        if kind == "clusters":
            z = cluster_1d(obs.y, K, rng)
        elif kind == "one":
            z = np.zeros(obs.n, dtype=np.int32)
        elif kind == "random":
            z = rng.integers(K, obs.n).astype(np.int32)
        else:
            raise ValueError(kind)
    else:
        z = np.asarray(kind, dtype=np.int32)
    return initial_state(obs, K, prior, z)


# ===================================================================================== samplers
def gibbs(obs: Observations, sampler: str = "blocked", K: int = 12, prior: Prior | None = None, sweeps: int = 1000,
          burn: int = 0, thin: int = 1, rng: KernelRNG | None = None, init="clusters", state: State | None = None,
          fix_hyper: bool = False, hyper=None, c_dir: float = 1.0, temps=None, z_true=None, stop_error: float | None = None,
          keep_z: bool = True, keep_theta: bool = True, k_out: int = 20) -> Run:
    """Run one chain.  ``K`` is the truncation level (capacity 40 for ``direct`` and ``beam``)."""
    if sampler not in SAMPLERS:
        raise ValueError(f"unknown sampler {sampler!r}")
    prior = prior or Prior.scaled(obs.y)
    rng = rng or KernelRNG(2022)
    hdp = sampler in ("direct", "beam")
    if sampler == "direct" and not obs.forest.is_sequences:
        raise ValueError("the direct-assignment sampler works on sequences")
    if hdp and (obs.C or temps is not None):
        raise ValueError(f"{sampler}: Gaussian emissions at temperature 1 only")
    if state is None:
        state = start(obs, K, prior, init, rng)
        if hyper is not None:
            state.hyper[:] = hyper
        if sampler == "sticky" and hyper is None:
            state.hyper[1] = 0.5
    cap = 40 if hdp else K
    if cap > KMAX:
        raise ValueError(f"at most {KMAX} states")
    kout = k_out if hdp else K
    cfg = Cfg(n=obs.n, K=cap, sweeps=sweeps, burn=burn, thin=thin, update=int(sampler == "single-site"),
              trans_prior=int(sampler == "finite"), sticky=int(sampler == "sticky"), fix_hyper=int(fix_hyper), leaf=obs.C,
              ktrue=0, stop=0, kout=kout, m0=prior.m0, k0=prior.k0, a0=prior.a0, b0=prior.b0, r0=prior.r0, l0=prior.l0,
              c0=prior.c0, d0=prior.d0, a_S=prior.a_S, b_S=prior.b_S, a_g=prior.a_g, b_g=prior.b_g, a_rho=prior.a_rho,
              b_rho=prior.b_rho, c_dir=c_dir, stop_err=0.0)
    if z_true is not None:
        z_true = np.ascontiguousarray(z_true, dtype=np.int32)
        cfg.ktrue = int(z_true.max()) + 1
        if stop_error is not None:
            cfg.stop, cfg.stop_err = 1, stop_error
    kept = max(0, -(-(sweeps - burn) // thin))
    ll, cll, occ = np.full(sweeps, np.nan), np.empty(sweeps), np.empty((sweeps, 2), dtype=np.int32)
    hyp = np.empty((sweeps, 3))
    pur = None if z_true is None else np.empty(sweeps)
    mac = None if z_true is None else np.empty(sweeps, dtype=np.int64)
    Z = np.empty((kept, obs.n), dtype=np.uint8) if keep_z and kept else None
    Th = np.empty((kept, kout * kout + 5 * kout)) if keep_theta and kept else None
    if temps is not None:
        temps = np.ascontiguousarray(np.broadcast_to(np.asarray(temps, dtype=np.float64), (sweeps,)))
    s, so, r, c = state.copy(), lib(), ct.byref(rng.c), ct.byref(cfg)
    if hdp:
        s = _expand(s, cap, prior)
    t0 = time.perf_counter()
    tail = [ptr(a) for a in (cll, occ, hyp, pur, mac, Z, Th)]
    if sampler == "direct":
        done = so.da_run(c, ptr(obs.forest.parent), ptr(obs.y), r, ptr(s.z), ptr(s.hyper), ptr(s.beta), ptr(z_true), *tail)
    elif sampler == "beam":
        done = so.beam_run(c, ptr(obs.forest.parent), ptr(obs.y), r, ptr(s.z), ptr(s.hyper), ptr(s.beta), ptr(s.pi0),
                           ptr(s.Pi), ptr(s.mu), ptr(s.sig2), ptr(z_true), *tail)
    else:
        done = so.gibbs_run(c, *obs.args(), ptr(temps), r, ptr(s.z), ptr(s.hyper), ptr(s.beta), ptr(s.pi0), ptr(s.Pi),
                            ptr(s.mu), ptr(s.sig2), ptr(s.ra), ptr(s.rs2), ptr(z_true), ptr(ll), *tail)
    sec = time.perf_counter() - t0
    m = max(0, -(-(done - burn) // thin))
    cut = lambda a: None if a is None else a[:done]
    return Run(sampler, kout, cut(ll), cut(cll), occ[:done, 0].copy(), occ[:done, 1].copy(), cut(hyp), cut(pur), cut(mac),
               None if Z is None else Z[:m], None if Th is None else Theta(kout, Th[:m]) if m else None, s, sec)


def _expand(s: State, cap: int, prior: Prior) -> State:
    """State of the exact-HDP samplers: occupied states 0..k-1 followed by the remaining mass, stride ``cap``."""
    lab = np.unique(s.z)
    k = lab.size
    if k >= cap:
        raise ValueError("too many states in the initial assignment")
    remap = np.zeros(int(lab.max()) + 1, dtype=np.int32)
    remap[lab] = np.arange(k)
    z = remap[s.z]
    beta = np.zeros(cap + 1)
    beta[:k] = s.beta[lab] / s.beta[lab].sum() * 0.95
    beta[k] = 0.05
    pi0, Pi = np.zeros(cap), np.zeros((cap, cap))
    pi0[:k], pi0[k] = 0.95 * s.pi0[lab] / s.pi0[lab].sum(), 0.05
    P = s.Pi[np.ix_(lab, lab)]
    Pi[:k, :k], Pi[:k, k] = 0.95 * P / P.sum(axis=1, keepdims=True), 0.05
    mu, sig2 = np.full(cap, prior.m0), np.full(cap, prior.b0)
    mu[:k], sig2[:k] = s.mu[lab], s.sig2[lab]
    return State(z, s.hyper, beta, pi0, Pi, mu, sig2, np.zeros(cap), np.ones(cap))


# =========================================================================== parallel tempering
@dataclass
class TemperedRun:
    temps: np.ndarray                     # inverse temperatures, temps[0] = 1
    cold: Run                             # traces of the chain at temperature 1
    swap_rate: np.ndarray                 # accepted swaps per neighbouring pair
    replica: np.ndarray                   # (iterations, R) replica at every temperature
    seconds: float


def parallel_tempering(obs: Observations, temps, sampler: str = "blocked", K: int = 12, prior: Prior | None = None,
                       sweeps: int = 1000, rng: KernelRNG | None = None, init="clusters", z_true=None,
                       stop_error: float | None = None, **kw) -> TemperedRun:
    """Replica exchange: R chains on p(theta, z) p(y | z, theta)^b, neighbouring temperatures swap states.

    A swap of replicas a and b is accepted with probability min(1, exp((b_a - b_b)(l_b - l_a))),
    l = log p(y | z, theta) of the current state, so the chain at b = 1 keeps the posterior as its law.
    """
    temps = np.asarray(temps, dtype=np.float64)
    R = temps.size
    prior = prior or Prior.scaled(obs.y)
    rng = rng or KernelRNG(2022)
    st = [start(obs, K, prior, init, rng) for _ in range(R)]
    rec = {k: [] for k in ("cloglik", "n_states", "n_states_1pct", "hyper", "purity", "merges")}
    acc, tried, rep, hist = np.zeros(R - 1), np.zeros(R - 1), np.arange(R), []
    t0 = time.perf_counter()
    for it in range(sweeps):
        ll = np.empty(R)
        for a in range(R):
            run = gibbs(obs, sampler, K, prior, 1, 0, 1, rng, state=st[a], temps=[temps[a]], z_true=z_true,
                        keep_z=False, keep_theta=False, **kw)
            st[a] = run.state
            ll[a] = _data_loglik(obs, run.state)
            if a == 0:
                cold = run
        for k in rec:
            v = getattr(cold, k)
            if v is not None:
                rec[k].append(v[0])
        for a in range(it % 2, R - 1, 2):                              # even and odd pairs in turn
            tried[a] += 1
            if np.log(rng.uniform()[0]) < (temps[a] - temps[a + 1]) * (ll[a + 1] - ll[a]):
                st[a], st[a + 1] = st[a + 1], st[a]
                rep[a], rep[a + 1] = rep[a + 1], rep[a]
                acc[a] += 1
        hist.append(rep.copy())
        if stop_error is not None and rec["purity"][-1] < stop_error:
            break
    arr = {k: np.array(v) if v else None for k, v in rec.items()}
    cold = Run(sampler, K, np.full(len(hist), np.nan), arr["cloglik"], arr["n_states"], arr["n_states_1pct"], arr["hyper"],
               arr["purity"], arr["merges"], None, None, st[0], time.perf_counter() - t0)
    return TemperedRun(temps, cold, acc / np.maximum(tried, 1), np.array(hist), cold.seconds)


def _data_loglik(obs: Observations, s: State) -> float:
    """log p(y | z, theta) of a state (temperature 1)."""
    ok = ~np.isnan(obs.y)
    z = s.z[ok]
    d = obs.y[ok] - s.mu[z]
    v = float(np.sum(-0.5 * np.log(2 * np.pi * s.sig2[z]) - d * d / (2 * s.sig2[z])))
    if obs.C:
        lf = ~np.isnan(obs.sww)
        z = s.z[lf]
        a, s2 = s.ra[z], s.rs2[z]
        v += float(np.sum(-0.5 * obs.C * np.log(2 * np.pi * s2)
                          - (obs.sww[lf] - 2 * a * obs.stw[lf] + a * a * obs.stt[lf]) / (2 * s2)))
    return v
