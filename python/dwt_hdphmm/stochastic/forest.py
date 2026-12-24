"""Data and parameters of a hidden Markov model on a forest.

A :class:`Forest` stores the parent of every node (-1 for roots, parents before children).  Sequences
and wavelet quad-trees are both forests, so one kernel serves the synthetic processes, the sequences
of chapter 10 and the wavelet coefficients of an image.

:class:`Observations` attaches the data: one Gaussian observation ``y`` per node (NaN = missing) and,
optionally, ``C`` regression pairs ``(w, t)`` at some nodes, ``w ~ N(ra_k t, rs2_k)`` - the level-0
coefficients of the inter-scale model.  :class:`Theta` holds one or many parameter sets.
"""

from __future__ import annotations

import ctypes as ct
from dataclasses import dataclass, field

import numpy as np

from .kernel import KernelRNG, lib, ptr


@dataclass
class Forest:
    parent: np.ndarray                    # (n,) int32, parent[i] < i, -1 for roots
    tree: np.ndarray = None               # (n,) int32 index of the tree of every node
    n_trees: int = 0

    def __post_init__(self):
        self.parent = np.ascontiguousarray(self.parent, dtype=np.int32)
        n = self.parent.size
        if np.any(self.parent >= np.arange(n)):
            raise ValueError("parents must precede their children")
        if self.tree is None:
            tree = np.empty(n, dtype=np.int32)
            roots = self.parent < 0
            tree[roots] = np.arange(int(roots.sum()))
            if self.is_sequences:
                tree = np.cumsum(roots).astype(np.int32) - 1
            else:
                for i in np.flatnonzero(~roots):
                    tree[i] = tree[self.parent[i]]
            self.tree = tree
        self.tree = np.ascontiguousarray(self.tree, dtype=np.int32)
        self.n_trees = int(self.tree.max()) + 1 if n else 0

    @property
    def n(self) -> int:
        return self.parent.size

    @property
    def is_sequences(self) -> bool:
        """True when every node's parent is the node before it (N sequences stored one after another)."""
        i = np.arange(self.parent.size)
        return bool(np.all((self.parent == i - 1) | (self.parent < 0)))

    @staticmethod
    def sequences(N: int, T: int) -> "Forest":
        """N sequences of length T."""
        par = np.arange(N * T, dtype=np.int32) - 1
        par[::T] = -1
        return Forest(par)


@dataclass
class Observations:
    forest: Forest
    y: np.ndarray                         # (n,) Gaussian observation, NaN = missing
    stt: np.ndarray | None = None         # (n,) sum_c t_c^2      of the regression pairs of a node
    stw: np.ndarray | None = None         # (n,) sum_c t_c w_c
    sww: np.ndarray | None = None         # (n,) sum_c w_c^2      (NaN = no regression at this node)
    C: int = 0                            # regression pairs per node

    def __post_init__(self):
        f8 = lambda a: None if a is None else np.ascontiguousarray(a, dtype=np.float64)
        self.y = f8(np.ravel(self.y))
        self.stt, self.stw, self.sww = f8(self.stt), f8(self.stw), f8(self.sww)
        if self.y.size != self.forest.n:
            raise ValueError("one observation per node is needed")

    @staticmethod
    def sequences(Y: np.ndarray) -> "Observations":
        """Data of N sequences given as an (N, T) array."""
        Y = np.atleast_2d(np.asarray(Y, dtype=np.float64))
        return Observations(Forest.sequences(*Y.shape), Y.ravel())

    @property
    def n(self) -> int:
        return self.forest.n

    @property
    def n_observed(self) -> int:
        """Number of scalar observations (Gaussian nodes and regression pairs)."""
        m = int(np.count_nonzero(~np.isnan(self.y)))
        return m + (self.C * int(np.count_nonzero(~np.isnan(self.sww))) if self.C else 0)

    def without_leaves(self) -> "Observations":
        """The same nodes with the regression data hidden (prediction)."""
        return Observations(self.forest, self.y)

    def args(self):
        """Pointers in the order of the kernel: parent, y, stt, stw, sww."""
        return ptr(self.forest.parent), ptr(self.y), ptr(self.stt), ptr(self.stw), ptr(self.sww)


@dataclass
class Prior:
    """Normal-inverse-gamma emissions, Gamma concentrations, Beta self-transition bias."""

    m0: float = 0.0
    k0: float = 0.05
    a0: float = 2.0
    b0: float = 1.0
    r0: float = 0.0
    l0: float = 1.0
    c0: float = 2.0
    d0: float = 1.0
    a_S: float = 1.0
    b_S: float = 1.0
    a_g: float = 1.0
    b_g: float = 1.0
    a_rho: float = 1.0
    b_rho: float = 1.0

    @staticmethod
    def scaled(y: np.ndarray, var_share: float = 0.1, **kw) -> "Prior":
        """Weak prior on the scale of the data: mean of y, prior state variance ``var_share`` Var(y) (six decimals)."""
        y = y[~np.isnan(y)]
        return Prior(m0=round(float(np.mean(y)), 6), b0=max(round(float(var_share * np.var(y)), 6), 1e-6), **kw)


@dataclass
class Theta:
    """S parameter sets, stored as the kernel expects them: (S, K + K^2 + 4K)."""

    K: int
    flat: np.ndarray = field(repr=False)

    def __post_init__(self):
        self.flat = np.ascontiguousarray(np.atleast_2d(self.flat), dtype=np.float64)

    @staticmethod
    def pack(pi0, Pi, mu, sig2, ra=None, rs2=None) -> "Theta":
        pi0, Pi, mu, sig2 = (np.asarray(a, dtype=np.float64) for a in (pi0, Pi, mu, sig2))
        K = mu.shape[-1]
        S = 1 if mu.ndim == 1 else mu.shape[0]
        ra = np.zeros((S, K)) if ra is None else np.reshape(ra, (S, K))
        rs2 = np.ones((S, K)) if rs2 is None else np.reshape(rs2, (S, K))
        return Theta(K, np.hstack([pi0.reshape(S, K), Pi.reshape(S, K * K), mu.reshape(S, K), sig2.reshape(S, K), ra, rs2]))

    def __len__(self):
        return self.flat.shape[0]

    def __getitem__(self, i) -> "Theta":
        return Theta(self.K, self.flat[np.atleast_1d(np.arange(len(self))[i])])

    def _part(self, a, b):
        return self.flat[:, a:b]

    @property
    def pi0(self):
        return self._part(0, self.K)

    @property
    def Pi(self):
        return self._part(self.K, self.K + self.K ** 2).reshape(-1, self.K, self.K)

    @property
    def mu(self):
        k, o = self.K, self.K + self.K ** 2
        return self._part(o, o + k)

    @property
    def sig2(self):
        k, o = self.K, 2 * self.K + self.K ** 2
        return self._part(o, o + k)

    @property
    def ra(self):
        k, o = self.K, 3 * self.K + self.K ** 2
        return self._part(o, o + k)

    @property
    def rs2(self):
        k, o = self.K, 4 * self.K + self.K ** 2
        return self._part(o, o + k)


# ================================================================== evaluation of parameter sets
def loglik_trees(obs: Observations, th: Theta) -> np.ndarray:
    """log p(observations of tree r | parameter set s) -> (S, n_trees)."""
    out = np.empty((len(th), obs.forest.n_trees))
    lib().eval_loglik(obs.n, *obs.args(), obs.C, th.K, len(th), ptr(th.flat), ptr(obs.forest.tree),
                      obs.forest.n_trees, ptr(out))
    return out


def smooth(obs: Observations, th: Theta, marginals: bool = True) -> dict:
    """Posterior marginals P(z_i = k | y), E[ra(z_i) | y], expected transition counts, averaged over the sets."""
    n, K = obs.n, th.K
    G = np.empty((n, K)) if marginals else None
    gain, X, ll = np.empty(n), np.empty((K, K)), np.empty(len(th))
    lib().eval_smooth(n, *obs.args(), obs.C, K, len(th), ptr(th.flat), ptr(G), ptr(gain), ptr(X), ptr(ll))
    return {"marginals": G, "gain": gain, "counts": X, "loglik": ll}


def expected(obs: Observations, th: Theta, values: np.ndarray) -> np.ndarray:
    """E[values[s, z_i] | y] averaged over the parameter sets -> (n,); for data without regression pairs."""
    if obs.C:
        raise ValueError("hide the regression pairs first (Observations.without_leaves)")
    flat = th.flat.copy()
    o = 3 * th.K + th.K ** 2
    flat[:, o:o + th.K] = values
    return smooth(obs, Theta(th.K, flat), marginals=False)["gain"]


def viterbi(obs: Observations, th: Theta) -> tuple[np.ndarray, float]:
    """Most probable states and their joint log score (first parameter set)."""
    z = np.zeros(obs.n, dtype=np.int32)
    s = lib().eval_viterbi(obs.n, *obs.args(), obs.C, th.K, ptr(th.flat), ptr(z))
    return z, float(s)


def simulate_states(forest: Forest, pi0, Pi, rng: KernelRNG) -> np.ndarray:
    """One realisation of the hidden Markov process on the forest."""
    pi0 = np.ascontiguousarray(pi0, dtype=np.float64)
    Pi = np.ascontiguousarray(Pi, dtype=np.float64)
    z = np.empty(forest.n, dtype=np.int32)
    lib().sim_states(forest.n, ptr(forest.parent), pi0.size, ptr(pi0), ptr(Pi), ct.byref(rng.c), ptr(z))
    return z
