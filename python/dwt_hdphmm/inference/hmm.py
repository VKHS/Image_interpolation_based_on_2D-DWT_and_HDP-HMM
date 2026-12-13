"""Message passing on the single frequency chain and the partition law of an HMM posterior.

All routines take log potentials: ``log_pi0`` (K,), ``log_A`` (K, K) and ``log_L`` (T, K).
They serve EM (true parameters), variational Bayes (expected log parameters) and the
FFBS-based samplers.  :func:`partition_law` turns a chain posterior into a law over the
Bell(T) partitions of the bins, so that point-estimate and variational engines can be
compared with the exact posterior in the same currency as the samplers.
"""

from __future__ import annotations

import numpy as np
from scipy.special import logsumexp

from ..rng import categorical
from .core import set_partitions


def forward_backward(log_pi0, log_A, log_L):
    """Smoothed marginals r (T, K), pairwise marginals xi (T-1, K, K) and log normaliser."""
    log_pi0 = np.asarray(log_pi0, dtype=np.float64)
    log_A = np.asarray(log_A, dtype=np.float64)
    log_L = np.asarray(log_L, dtype=np.float64)
    T, K = log_L.shape
    la = np.empty((T, K))
    la[0] = log_pi0 + log_L[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + log_A, axis=0) + log_L[t]
    lb = np.zeros((T, K))
    for t in range(T - 2, -1, -1):
        lb[t] = logsumexp(log_A + (log_L[t + 1] + lb[t + 1])[None, :], axis=1)
    logZ = float(logsumexp(la[-1]))
    r = np.exp(la + lb - logZ)
    xi = np.empty((max(T - 1, 0), K, K))
    for t in range(T - 1):
        xi[t] = np.exp(la[t][:, None] + log_A + (log_L[t + 1] + lb[t + 1])[None, :] - logZ)
    return r, xi, logZ


def viterbi(log_pi0, log_A, log_L):
    """Most probable path and its log score."""
    log_L = np.asarray(log_L, dtype=np.float64)
    T, K = log_L.shape
    d = np.asarray(log_pi0, dtype=np.float64) + log_L[0]
    bp = np.zeros((T, K), dtype=np.int64)
    for t in range(1, T):
        s = d[:, None] + log_A
        bp[t] = np.argmax(s, axis=0)
        d = s[bp[t], np.arange(K)] + log_L[t]
    path = np.empty(T, dtype=np.int64)
    path[-1] = int(np.argmax(d))
    for t in range(T - 1, 0, -1):
        path[t - 1] = bp[t, path[t]]
    return path, float(d.max())


def ffbs(log_pi0, log_A, log_L, rng):
    """Forward filtering, backward sampling of one path; uniforms consumed for t = T-1 .. 0."""
    log_L = np.asarray(log_L, dtype=np.float64)
    T, K = log_L.shape
    la = np.empty((T, K))
    la[0] = log_pi0 + log_L[0]
    for t in range(1, T):
        la[t] = logsumexp(la[t - 1][:, None] + log_A, axis=0) + log_L[t]
    path = np.empty(T, dtype=np.int64)
    w = np.exp(la[-1] - la[-1].max())
    path[-1] = int(categorical(w[None, :], rng.uniform(1))[0])
    for t in range(T - 2, -1, -1):
        lw = la[t] + log_A[:, path[t + 1]]
        w = np.exp(lw - lw.max())
        path[t] = int(categorical(w[None, :], rng.uniform(1))[0])
    return path, float(logsumexp(la[-1]))


# ===================================================================== partition law
_CANON: dict = {}


def _rgs_lookup(T: int):
    parts = set_partitions(T)
    code = parts @ (T ** np.arange(T - 1, -1, -1))
    lut = np.full(T ** T, -1, dtype=np.int32)
    lut[code] = np.arange(parts.shape[0])
    return parts, lut


def _path_to_partition(K: int, T: int):
    """Partition index of every path in [K]^T (cached; K^T entries)."""
    key = (K, T)
    if key not in _CANON:
        parts, lut = _rgs_lookup(T)
        N = K ** T
        idx = np.empty(N, dtype=np.int32)
        chunk = 1 << 20
        powK = K ** np.arange(T - 1, -1, -1)
        powT = T ** np.arange(T - 1, -1, -1)
        for s in range(0, N, chunk):
            n = np.arange(s, min(N, s + chunk), dtype=np.int64)
            z = (n[:, None] // powK[None, :]) % K
            canon = np.empty_like(z)
            nb = np.zeros(z.shape[0], dtype=np.int64)
            for t in range(T):
                lab = np.full(z.shape[0], -1, dtype=np.int64)
                for u in range(t):
                    m = (lab < 0) & (z[:, u] == z[:, t])
                    lab[m] = canon[m, u]
                new = lab < 0
                lab[new] = nb[new]
                nb[new] += 1
                canon[:, t] = lab
            idx[s:s + n.size] = lut[canon @ powT]
        _CANON[key] = (parts, idx)
    return _CANON[key]


def partition_law(log_pi0, log_A, log_L, tol: float = 1e-10, max_paths: int = 5_000_000,
                  n_mc: int = 200_000, seed: int = 7):
    """Law over canonical partitions of the chain posterior p(z) ∝ pi0 A L.

    States whose smoothed marginal never exceeds ``tol`` are dropped (their total mass is
    below T * K * tol); the remaining K_eff^T paths are enumerated exactly.  When
    K_eff^T > ``max_paths`` the law is estimated from ``n_mc`` FFBS draws instead
    (``exact`` flag in the third output).
    """
    log_pi0 = np.asarray(log_pi0, dtype=np.float64)
    log_A = np.asarray(log_A, dtype=np.float64)
    log_L = np.asarray(log_L, dtype=np.float64)
    T, K = log_L.shape
    r, _, _ = forward_backward(log_pi0, log_A, log_L)
    keep = np.flatnonzero(r.max(axis=0) > tol)
    Ke = keep.size
    parts = set_partitions(T)
    if Ke ** T <= max_paths:
        lp0 = log_pi0[keep]
        lA = log_A[np.ix_(keep, keep)]
        lL = log_L[:, keep]
        lp = lp0 + lL[0]
        for t in range(1, T):
            last = np.arange(lp.size) % Ke
            lp = (lp[:, None] + lA[last, :] + lL[t][None, :]).ravel()
        _, idx = _path_to_partition(Ke, T)
        w = np.exp(lp - logsumexp(lp))
        law = np.bincount(idx, weights=w, minlength=parts.shape[0])
        exact = True
    else:
        from ..rng import PortableRNG
        rng = PortableRNG(seed)
        law = np.zeros(parts.shape[0])
        _, lut = _rgs_lookup(T)
        powT = T ** np.arange(T - 1, -1, -1)
        from .core import canonical
        for _ in range(n_mc):
            p, _ = ffbs(log_pi0, log_A, log_L, rng)
            law[lut[np.array(canonical(p)) @ powT]] += 1.0
        law /= law.sum()
        exact = False
    nz = law > 0
    return parts[nz], law[nz] / law[nz].sum(), exact


def coassignment_from_pairwise(log_pi0, log_A, log_L) -> np.ndarray:
    """P(z_s = z_t) for every pair of nodes, exactly, from the chain posterior."""
    log_L = np.asarray(log_L, dtype=np.float64)
    T = log_L.shape[0]
    r, xi, _ = forward_backward(log_pi0, log_A, log_L)
    C = np.eye(T)
    # the chain posterior is Markov: P(z_s = i, z_t = j | Y) = r_s(i) [K_s ... K_{t-1}]_ij with the
    # posterior transition kernels K_u(i, j) = P(z_{u+1} = j | z_u = i, Y) = xi_u(i, j) / r_u(i)
    for s in range(T):
        P = np.diag(r[s])
        for t in range(s + 1, T):
            P = P @ (xi[t - 1] / np.maximum(r[t - 1][:, None], 1e-300))
            C[s, t] = C[t, s] = float(np.trace(P))
    return C
