"""Twelve synthetic stochastic processes with known states and known likelihood (docs/17).

Each :class:`Process` draws N observation sequences together with their hidden states and evaluates the
exact log-likelihood and the exact state posterior under the process that generated them, so that every
learner is scored against the best that any method could do.

===========  ==================  ===============================================================
key          family              process
===========  ==================  ===============================================================
persistent   ergodic chain       4 states, 3 s.d. apart, self-transition 0.95
switching    ergodic chain       the same emissions, states drawn independently at every step
cyclic       ergodic chain       4 states visited in order (0.90); states 2 and 4 emit the same law
rare         weak information    2 common states and one that holds about 1 % of the time
overlap      weak information    3 persistent states only 1.2 s.d. apart
many         weak information    8 states with sparse random transitions, a new matrix per replicate
transient    not stationary      5 states left to right, the last one absorbing; 20 short sequences
drift        not stationary      3 states whose self-transition falls from 0.99 to 0.60 along the sequence
semimarkov   outside the model   3 states with dwell times 1 + Poisson(19) instead of geometric ones
heavytail    outside the model   3 persistent states with Student-t (3 d.f.) noise
arnoise      outside the model   3 persistent states with AR(1) noise, coefficient 0.7
hdp          nonparametric       parameters of every replicate drawn from the HDP-HMM prior itself
===========  ==================  ===============================================================
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
from scipy.special import gammaln, logsumexp

from .forest import Forest, Theta, simulate_states
from .kernel import KernelRNG

LOG2PI = math.log(2.0 * math.pi)


# ================================================================== exact inference in the true process
def _log(x):
    with np.errstate(divide="ignore"):
        return np.log(x)


def forward_backward(log_p0, log_P, log_E):
    """Log-likelihood and state marginals of N sequences.

    log_p0 (K,); log_P (K, K), or (T-1, K, K) for time-varying transitions; log_E (N, T, K), or a pair
    (first (N, K), rest (N, T-1, K, K)) when the emission depends on two successive states.
    """
    pairwise = isinstance(log_E, tuple)
    first, rest = log_E if pairwise else (log_E[:, 0], log_E[:, 1:])
    N, K = first.shape
    T = rest.shape[1] + 1
    step = lambda t: (log_P if log_P.ndim == 2 else log_P[t]) + (rest[:, t] if pairwise else rest[:, t][:, None, :])
    la = np.empty((T, N, K))
    la[0] = log_p0 + first
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, :, None] + step(t - 1), axis=1)
    lb = np.zeros((N, K))
    ll = logsumexp(la[-1], axis=1)
    G = np.empty((N, T, K))
    G[:, -1] = np.exp(la[-1] - ll[:, None])
    for t in range(T - 2, -1, -1):
        lb = logsumexp(step(t) + lb[:, None, :], axis=2)
        G[:, t] = np.exp(la[t] + lb - ll[:, None])
    return ll, G


@dataclass
class Sample:
    """One data set: observations, hidden states and the exact quantities of the generating process."""

    Y: np.ndarray                         # (N, T)
    Z: np.ndarray                         # (N, T) hidden states
    loglik: np.ndarray                    # (N,) log-likelihood under the true process
    marginals: np.ndarray                 # (N, T, K) exact state posterior


@dataclass
class Process:
    key: str
    label: str
    family: str
    K: int
    N: int = 4
    T: int = 500
    theta: Theta | None = None            # parameters when the process is a Gaussian HMM
    draw: object = field(repr=False, default=None)        # (N, T, rng) -> (Y, Z)
    exact: object = field(repr=False, default=None)       # (Y) -> (loglik, marginals)

    def sample(self, rng: KernelRNG, N: int | None = None, T: int | None = None) -> Sample:
        Y, Z = self.draw(N or self.N, T or self.T, rng)
        ll, G = self.exact(Y)
        return Sample(Y, Z, ll, G)


# ==================================================================================== building blocks
def sticky_matrix(K: int, stay: float) -> np.ndarray:
    P = np.full((K, K), (1.0 - stay) / (K - 1))
    np.fill_diagonal(P, stay)
    return P


def gauss_loglik(Y, mu, sd):
    return -0.5 * LOG2PI - np.log(sd) - 0.5 * ((Y[..., None] - mu) / sd) ** 2


def hmm_process(key, label, family, p0, P, mu, sd, **kw) -> Process:
    """A Gaussian hidden Markov model (the class every learner assumes)."""
    p0, P, mu, sd = (np.asarray(a, dtype=np.float64) for a in (p0, P, mu, sd))
    lp0, lP = _log(p0), _log(P)

    def draw(N, T, rng):
        z = simulate_states(Forest.sequences(N, T), p0, P, rng).reshape(N, T)
        return mu[z] + sd[z] * rng.normal((N, T)), z

    return Process(key, label, family, mu.size, theta=Theta.pack(p0, P, mu, sd ** 2), draw=draw,
                   exact=lambda Y: forward_backward(lp0, lP, gauss_loglik(Y, mu, sd)), **kw)


# ===================================================================================== the processes
def persistent():
    return hmm_process("persistent", "persistent", "ergodic chain", np.full(4, 0.25), sticky_matrix(4, 0.95),
                       [-4.5, -1.5, 1.5, 4.5], np.ones(4))


def switching():
    return hmm_process("switching", "fast switching", "ergodic chain", np.full(4, 0.25), np.full((4, 4), 0.25),
                       [-4.5, -1.5, 1.5, 4.5], np.ones(4))


def cyclic():
    P = 0.05 * np.eye(4) + 0.90 * np.roll(np.eye(4), 1, axis=1) + 0.05 * np.roll(np.eye(4), 2, axis=1)
    return hmm_process("cyclic", "cyclic, two states alike", "ergodic chain", np.full(4, 0.25), P,
                       [-2.0, 0.0, 2.0, 0.0], np.full(4, 0.8))


def rare():
    P = np.array([[0.95, 0.045, 0.005], [0.045, 0.95, 0.005], [0.25, 0.25, 0.50]])
    return hmm_process("rare", "rare state", "weak information", [0.5, 0.5, 0.0], P, [-1.5, 1.5, 4.5], np.ones(3))


def overlap():
    return hmm_process("overlap", "overlapping states", "weak information", np.full(3, 1 / 3), sticky_matrix(3, 0.95),
                       [-1.2, 0.0, 1.2], np.ones(3))


def many(rng: KernelRNG):
    """Eight states; each row keeps 0.85 and spreads the rest over the others with Dirichlet(0.3) weights."""
    K = 8
    P = np.zeros((K, K))
    for j in range(K):
        P[j, np.arange(K) != j] = 0.15 * rng.dirichlet(np.full(K - 1, 0.3))[0]
        P[j, j] = 0.85
    return hmm_process("many", "eight states", "weak information", np.full(K, 1 / K), P, 2.5 * (np.arange(K) - 3.5), np.ones(K))


def transient():
    P = 0.95 * np.eye(5) + 0.05 * np.roll(np.eye(5), 1, axis=1)
    P[4] = [0, 0, 0, 0, 1.0]
    return hmm_process("transient", "left to right", "not stationary", [1.0, 0, 0, 0, 0], P, [0.0, 3.0, -3.0, 1.5, -1.5],
                       np.ones(5), N=20, T=100)


def drift():
    mu, sd, K = np.array([-2.0, 0.0, 2.0]), np.ones(3), 3
    lp0 = np.full(K, -math.log(K))

    def matrices(T):
        stay = np.linspace(0.99, 0.60, T - 1)
        return np.stack([sticky_matrix(K, s) for s in stay])

    def draw(N, T, rng):
        P = np.cumsum(matrices(T), axis=2)
        z = np.empty((N, T), dtype=np.int32)
        u = rng.uniform((N, T))
        z[:, 0] = np.minimum((u[:, 0] * K).astype(int), K - 1)
        for t in range(1, T):
            z[:, t] = np.minimum((P[t - 1][z[:, t - 1]] < u[:, t, None]).sum(axis=1), K - 1)
        return mu[z] + sd[z] * rng.normal((N, T)), z

    return Process("drift", "drifting transitions", "not stationary", K, draw=draw,
                   exact=lambda Y: forward_backward(lp0, _log(matrices(Y.shape[1])), gauss_loglik(Y, mu, sd)))


def semimarkov(rate: float = 19.0, dmax: int = 60):
    """Dwell times 1 + Poisson(rate); exact inference on the pairs (state, remaining time)."""
    mu, sd, K = np.array([-2.0, 0.0, 2.0]), np.ones(3), 3
    d = np.arange(dmax)
    pd = np.exp(d * math.log(rate) - rate - gammaln(d + 1))
    pd /= pd.sum()                                                     # P(dwell = d + 1)
    cpd = np.cumsum(pd)

    def draw(N, T, rng):
        z = np.empty((N, T), dtype=np.int32)
        for i in range(N):
            t, k = 0, int(rng.integers(K)[0])
            while t < T:
                L = int(np.searchsorted(cpd, rng.uniform()[0])) + 1
                z[i, t:t + L] = k
                t += L
                k = (k + 1 + int(rng.integers(K - 1)[0])) % K
        return mu[z] + sd[z] * rng.normal((N, T)), z

    def exact(Y):
        N, T = Y.shape
        E = np.exp(gauss_loglik(Y, mu, sd))                            # (N, T, K)
        fwd = np.empty((T, N, K, dmax))                                # remaining time r = 1 .. dmax at index r - 1
        ll = np.zeros(N)
        a = np.broadcast_to(pd / K, (N, K, dmax)) * E[:, 0, :, None]
        scale = np.empty((T, N))
        for t in range(T):
            if t:
                end = a[:, :, 0]
                a = np.concatenate([a[:, :, 1:], np.zeros((N, K, 1))], axis=2) \
                    + ((end.sum(axis=1, keepdims=True) - end) / (K - 1))[:, :, None] * pd
                a = a * E[:, t, :, None]
            scale[t] = a.sum(axis=(1, 2))
            a = a / scale[t][:, None, None]
            fwd[t] = a
        ll = np.log(scale).sum(axis=0)
        G = np.empty((N, T, K))
        b = np.ones((N, K, dmax))
        G[:, -1] = fwd[-1].sum(axis=2)
        for t in range(T - 2, -1, -1):
            eb = E[:, t + 1, :, None] * b / scale[t + 1][:, None, None]
            new = (eb * pd).sum(axis=2)                                # a new segment of state k starts at t + 1
            b = np.concatenate([((new.sum(axis=1, keepdims=True) - new) / (K - 1))[:, :, None], eb[:, :, :-1]], axis=2)
            G[:, t] = (fwd[t] * b).sum(axis=2)
        return ll, G / G.sum(axis=2, keepdims=True)

    return Process("semimarkov", "semi-Markov dwell times", "outside the model", K, draw=draw, exact=exact)


def heavytail(nu: float = 3.0):
    mu, sd, K = np.array([-3.0, 0.0, 3.0]), np.full(3, 0.7), 3
    P = sticky_matrix(K, 0.95)
    p0 = np.full(K, 1 / K)
    c = math.lgamma((nu + 1) / 2) - math.lgamma(nu / 2) - 0.5 * math.log(nu * math.pi)

    def draw(N, T, rng):
        z = simulate_states(Forest.sequences(N, T), p0, P, rng).reshape(N, T)
        t = rng.normal((N, T)) / np.sqrt(rng.gamma(nu / 2, (N, T)) / (nu / 2))
        return mu[z] + sd[z] * t, z

    lE = lambda Y: c - np.log(sd) - (nu + 1) / 2 * np.log1p(((Y[..., None] - mu) / sd) ** 2 / nu)
    return Process("heavytail", "heavy-tailed noise", "outside the model", K, draw=draw,
                   exact=lambda Y: forward_backward(_log(p0), _log(P), lE(Y)))


def arnoise(phi: float = 0.7):
    mu, sd, K = np.array([-3.0, 0.0, 3.0]), 1.0, 3
    P = sticky_matrix(K, 0.98)
    p0 = np.full(K, 1 / K)
    si = sd * math.sqrt(1 - phi ** 2)                                  # innovation s.d., marginal s.d. = 1

    def draw(N, T, rng):
        z = simulate_states(Forest.sequences(N, T), p0, P, rng).reshape(N, T)
        e = rng.normal((N, T))
        x = np.empty((N, T))
        x[:, 0] = sd * e[:, 0]
        for t in range(1, T):
            x[:, t] = phi * x[:, t - 1] + si * e[:, t]
        return mu[z] + x, z

    def exact(Y):
        first = gauss_loglik(Y[:, 0], mu, np.full(K, sd))
        r = Y[..., None] - mu                                          # (N, T, K)
        d = r[:, 1:, None, :] - phi * r[:, :-1, :, None]               # (N, T-1, K_prev, K)
        rest = -0.5 * LOG2PI - math.log(si) - 0.5 * (d / si) ** 2
        return forward_backward(_log(p0), _log(P), (first, rest))

    return Process("arnoise", "autocorrelated noise", "outside the model", K, draw=draw, exact=exact)


def hdp(rng: KernelRNG, alpha: float = 4.0, gamma: float = 5.0, K: int = 40, spread: float = 4.0):
    """Parameters from the HDP-HMM prior (40-state weak limit): beta ~ Dir(gamma/K), rows ~ Dir(alpha beta)."""
    beta = rng.dirichlet(np.full(K, gamma / K))[0]
    p0 = rng.dirichlet(alpha * beta)[0]
    P = np.vstack([rng.dirichlet(alpha * beta)[0] for _ in range(K)])
    mu = spread * rng.normal(K)
    sd = 1.0 / np.sqrt(rng.gamma(4.0, K) / 3.0)                        # variance IG(4, 3): mean 1
    return hmm_process("hdp", "drawn from the HDP prior", "nonparametric", p0, P, mu, sd)


PROCESSES = {"persistent": persistent, "switching": switching, "cyclic": cyclic, "rare": rare, "overlap": overlap,
             "many": many, "transient": transient, "drift": drift, "semimarkov": semimarkov, "heavytail": heavytail,
             "arnoise": arnoise, "hdp": hdp}
RANDOM = ("many", "hdp")                  # a new parameter draw for every replicate
FAMILIES = ("ergodic chain", "weak information", "not stationary", "outside the model", "nonparametric")


def make(key: str, rng: KernelRNG | None = None) -> Process:
    return PROCESSES[key](rng) if key in RANDOM else PROCESSES[key]()


# ============================================================================= process functionals
def stationary(P: np.ndarray) -> np.ndarray:
    """Stationary distribution: the left eigenvector of eigenvalue 1."""
    K = P.shape[0]
    A = np.vstack([P.T - np.eye(K), np.ones(K)])
    v = np.linalg.lstsq(A, np.concatenate([np.zeros(K), [1.0]]), rcond=None)[0]
    v = np.maximum(v, 0.0)
    return v / v.sum()


def second_eigenvalue(P: np.ndarray) -> float:
    ev = np.sort(np.abs(np.linalg.eigvals(P)))[::-1]
    return float(ev[1]) if ev.size > 1 else 0.0


def relaxation_time(P: np.ndarray) -> float:
    """1 / (1 - |lambda_2|): steps after which the memory of the initial state has decayed by 1/e."""
    return 1.0 / max(1.0 - second_eigenvalue(P), 1e-12)


def entropy_rate(P: np.ndarray, nu: np.ndarray | None = None) -> float:
    """Entropy rate of a stationary Markov chain in nats per step."""
    nu = stationary(P) if nu is None else nu
    with np.errstate(divide="ignore", invalid="ignore"):
        h = np.where(P > 0, -P * np.log(P), 0.0).sum(axis=1)
    return float(nu @ h)


def model_acf(theta: Theta, lags: int) -> np.ndarray:
    """Autocorrelation of the observed process implied by every parameter set, lags 0..lags -> (S, lags + 1)."""
    out = np.empty((len(theta), lags + 1))
    for s in range(len(theta)):
        P, mu, s2 = theta.Pi[s], theta.mu[s], theta.sig2[s]
        nu = stationary(P)
        m = nu @ mu
        v = mu - m
        c0 = nu @ (v * v) + nu @ s2
        out[s, 0] = 1.0
        for h in range(1, lags + 1):
            v = P @ v
            out[s, h] = (nu * (mu - m)) @ v / c0
    return out


def sample_acf(Y: np.ndarray, lags: int) -> np.ndarray:
    """Empirical autocorrelation of N sequences (common mean)."""
    Y = np.atleast_2d(Y)
    x = Y - Y.mean()
    c0 = np.mean(x * x)
    return np.array([1.0] + [np.mean(x[:, h:] * x[:, :-h]) / c0 for h in range(1, lags + 1)])
