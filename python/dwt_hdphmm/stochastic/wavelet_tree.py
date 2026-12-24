"""Hidden Markov trees on the wavelet coefficients of an image (docs/18).

The inter-scale model of the method follows every level-1 coefficient up to its level-3 ancestor and treats the
paths as independent chains (interscale.py).  The paths share their coarse nodes: a level-3 coefficient has four
children at level 2 and sixteen at level 1.  The process behind the chains is therefore a Markov chain indexed by a
tree - each child draws its state from the row of its parent - the hidden Markov tree of Crouse, Nowak & Baraniuk
(1998), who trained it by EM.  This module builds both forests from the same coefficients:

    tree    every coefficient is one node; a level-1 node carries a leaf with the 2 x 2 level-0 pairs (w, t)
    chains  one chain 3 -> 2 -> 1 -> 0 per level-1 coefficient, coarse nodes repeated (the repository's model)

and simulates images from a tree with known states and gains.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from scipy.special import logsumexp

from ..dwt import idwt2, wavedec2, waverec2
from ..interscale import children, residual_details, upsample_parent
from ..transband import ORIENTATIONS, transband
from .forest import Forest, Observations, Theta, expected, loglik_trees, simulate_states
from .kernel import KernelRNG

DIGITS = 6      # coefficients enter the samplers rounded to 1e-6, so that the last bits of BLAS cannot change a run


# ================================================================================ features of an image
@dataclass
class Bands:
    """Coefficients of one orientation of one image: log2(1 + |W|) at levels 3, 2, 1; shapes T; targets W0."""

    y3: np.ndarray
    y2: np.ndarray
    y1: np.ndarray
    T: np.ndarray                         # trans-band expansion of level 1, (2 n1, 2 m1)
    W: np.ndarray | None = None           # true level-0 band of the residual, (2 n1, 2 m1)


def image_bands(X: np.ndarray, h: np.ndarray, Y: np.ndarray | None = None, mode: str = "symmetric") -> dict[str, Bands]:
    dec = wavedec2(X, h, 3, mode)
    W0 = residual_details(X, Y, h, mode) if Y is not None else (None,) * 3
    lg = lambda B: np.log2(1.0 + np.abs(B))
    return {name: Bands(lg(dec[3][o]), lg(dec[2][o]), lg(dec[1][o]), transband(dec[1][o], name), W0[o])
            for o, name in enumerate(ORIENTATIONS)}


# ==================================================================================== the two forests
@dataclass
class Layout:
    """Node numbers of every image in a forest: arrays of the shape of levels 3, 2, 1 and of the leaves."""

    forest: Forest
    i3: list
    i2: list
    i1: list
    leaf: list


def tree_layout(shapes) -> Layout:
    """Quad-trees of images whose level-1 bands have the given shapes; all level-3 nodes first, then 2, 1, leaves."""
    shapes = [tuple(s) for s in shapes]
    parent, idx, start = [], [[], [], [], []], 0
    for lev, div in enumerate((4, 2, 1, 1)):
        for j, (n1, m1) in enumerate(shapes):
            n, m = n1 // div, m1 // div
            a = np.arange(start, start + n * m).reshape(n, m)
            start += n * m
            if lev == 0:
                parent.append(np.full(n * m, -1))
            else:
                up = idx[lev - 1][j]
                r, c = np.arange(n)[:, None], np.arange(m)[None, :]
                parent.append((up if lev == 3 else up[r // 2, c // 2]).ravel())
            idx[lev].append(a)
    par = np.concatenate(parent)
    return Layout(Forest(par), *idx)


def _regression(bands: list[Bands]):
    w = np.round(np.vstack([children(b.W) for b in bands]), DIGITS)
    t = np.round(np.vstack([children(b.T) for b in bands]), DIGITS)
    return (t * t).sum(axis=1), (t * w).sum(axis=1), (w * w).sum(axis=1)


def standardisation(bands: list[Bands]) -> np.ndarray:
    """Mean and s.d. of the log-magnitudes at levels 3, 2, 1 -> (3, 2)."""
    cat = lambda k: np.concatenate([getattr(b, k).ravel() for b in bands])
    return np.round([[cat(k).mean(), cat(k).std() + 1e-6] for k in ("y3", "y2", "y1")], DIGITS)


def tree_data(bands: list[Bands], std: np.ndarray, with_leaves: bool = True) -> tuple[Observations, Layout]:
    lay = tree_layout([b.y1.shape for b in bands])
    y = np.full(lay.forest.n, np.nan)
    for l, (key, idx) in enumerate((("y3", lay.i3), ("y2", lay.i2), ("y1", lay.i1))):
        for b, i in zip(bands, idx):
            y[i.ravel()] = ((getattr(b, key) - std[l, 0]) / std[l, 1]).ravel()
    y = np.round(y, DIGITS)
    if not with_leaves:
        return Observations(lay.forest, y), lay
    leaf = np.concatenate([i.ravel() for i in lay.leaf])
    reg = [np.full(lay.forest.n, np.nan) for _ in range(3)]
    for a, v in zip(reg, _regression(bands)):
        a[leaf] = v
    return Observations(lay.forest, y, *reg, 4), lay


def chain_data(bands: list[Bands], std: np.ndarray, with_leaves: bool = True, per_image: int | None = 512) -> Observations:
    """The repository's chains: one per level-1 coefficient, at most ``per_image`` of them (regular subsampling)."""
    Ys, sel_all, off = [], [], 0
    for j, b in enumerate(bands):
        n1, m1 = b.y1.shape
        r, c = np.arange(n1)[:, None], np.arange(m1)[None, :]
        obs = np.stack([b.y3[r // 4, c // 4].ravel(), b.y2[r // 2, c // 2].ravel(), b.y1.ravel()], axis=1)
        N = obs.shape[0]
        step = 1 if per_image is None else max(1, int(np.ceil(N / per_image)))
        sel = np.arange(j % step, N, step)
        Ys.append(obs[sel])
        sel_all.append(off + sel)
        off += N
    Y = np.round((np.vstack(Ys) - std[:, 0]) / std[:, 1], DIGITS)
    N = Y.shape[0]
    y = np.hstack([Y, np.full((N, 1), np.nan)]).ravel()
    f = Forest.sequences(N, 4)
    if not with_leaves:
        return Observations(f, y)
    sel = np.concatenate(sel_all)
    reg = [np.full(4 * N, np.nan) for _ in range(3)]
    for a, v in zip(reg, _regression(bands)):
        a[3::4] = v[sel]
    return Observations(f, y, *reg, 4)


# ======================================================================================== prediction
def leaf_average(b: Bands, std: np.ndarray, th: Theta, values: np.ndarray, forest: str = "tree") -> np.ndarray:
    """E[values[s, z] | coarse coefficients] for the hidden state z of every leaf, averaged over the sets -> (n1, m1).

    On the tree the state of a leaf is informed by the whole tree; on the chains by its own three ancestors.
    """
    if forest == "tree":
        obs, lay = tree_data([b], std, with_leaves=False)
        return expected(obs, th, values)[lay.leaf[0]]
    return expected(chain_data([b], std, with_leaves=False, per_image=None), th, values)[3::4].reshape(b.y1.shape)


def gain_map(b: Bands, std: np.ndarray, th: Theta, forest: str = "tree") -> np.ndarray:
    """Expected gain of every level-1 coefficient given the LR image."""
    return leaf_average(b, std, th, th.ra, forest)


def spread_map(b: Bands, std: np.ndarray, th: Theta, forest: str = "tree") -> np.ndarray:
    """Predicted root mean square of every level-0 coefficient given the LR image -> (2 n1, 2 m1)."""
    a2, s2 = (leaf_average(b, std, th, v, forest) for v in (th.ra ** 2, th.rs2))
    return np.sqrt(upsample_parent(a2) * b.T ** 2 + upsample_parent(s2))


def detail_loss(bands: list[Bands], std: np.ndarray, th: Theta, forest: str = "tree") -> float:
    """-log p(level-0 coefficients | coarse coefficients, training data) per coefficient, in nats.

    p(leaves | coarse) = p(leaves, coarse) / p(coarse), each averaged over the parameter sets, one tree at a time.
    The chains give one factor per level-1 coefficient, so the two forests are scored on the same coefficients.
    """
    obs = tree_data(bands, std)[0] if forest == "tree" else chain_data(bands, std, per_image=None)
    mix = lambda o: logsumexp(loglik_trees(o, th), axis=0).sum()
    return float(-(mix(obs) - mix(obs.without_leaves())) / (obs.C * np.count_nonzero(~np.isnan(obs.sww))))


def interpolate(X: np.ndarray, h: np.ndarray, gains: dict[str, np.ndarray], bands: dict[str, Bands],
                mode: str = "symmetric") -> np.ndarray:
    """Inverse 2D-DWT with the LR image as LL band and the level-0 bands G (up 2) * T."""
    LH, HL, HH = (upsample_parent(gains[o]) * bands[o].T for o in ORIENTATIONS)
    return idwt2(2.0 * X, LH, HL, HH, h, mode)


# ================================================================================ synthetic wavelet trees
@dataclass
class TreeProcess:
    """A hidden Markov tree with known parameters that generates pairs of LR and HR images.

    States run down the quad-tree with ``pi0`` and ``Pi``.  A node of level l with state k has the magnitude
    log2(1 + |W|) = mean_l + sd_l y, y ~ N(mu_k, sd_k^2), and a random sign; the four level-0 coefficients below a
    leaf with state k are w = gain_k t + noise_k e.  With an orthonormal filter and periodic extension the coefficients
    of the LR image are exactly the drawn ones, so that ``theta()`` is the true model of what a learner sees.
    """

    pi0: np.ndarray
    Pi: np.ndarray
    mu: np.ndarray
    sd: np.ndarray
    gain: np.ndarray
    noise: np.ndarray
    level: dict = field(repr=False, default=None)          # orientation -> (3, 2) mean, s.d. of the log-magnitudes

    @property
    def K(self) -> int:
        return self.mu.size

    def theta(self) -> Theta:
        return Theta.pack(self.pi0, self.Pi, self.mu, self.sd ** 2, self.gain, self.noise ** 2)

    def sample(self, n: int, h: np.ndarray, LL3: np.ndarray, rng: KernelRNG, mode: str = "periodic") -> "TreeSample":
        """One pair: LR image (n x n) with three-level details drawn from the tree, HR image (2n x 2n)."""
        lay = tree_layout([(n // 2, n // 2)])
        details, states = {1: [], 2: [], 3: []}, {}
        for o in ORIENTATIONS:
            z = simulate_states(lay.forest, self.pi0, self.Pi, rng)
            y = self.mu[z] + self.sd[z] * rng.normal(lay.forest.n)
            sign = np.where(rng.uniform(lay.forest.n) < 0.5, -1.0, 1.0)
            for l, idx in ((3, lay.i3[0]), (2, lay.i2[0]), (1, lay.i1[0])):
                m, s = self.level[o][3 - l]
                mag = np.maximum(2.0 ** (m + s * y[idx]) - 1.0, 0.0)
                details[l].append(sign[idx] * mag)
            states[o] = {3: z[lay.i3[0]], 2: z[lay.i2[0]], 1: z[lay.i1[0]], 0: z[lay.leaf[0]]}
        X = waverec2({"LL": LL3, **{l: tuple(details[l]) for l in (1, 2, 3)}}, h, mode)
        dec = wavedec2(X, h, 1, mode)
        W0 = []
        for j, o in enumerate(ORIENTATIONS):
            T = transband(dec[1][j], o)
            k = upsample_parent(states[o][0])
            W0.append(self.gain[k] * T + self.noise[k] * rng.normal(T.shape))
        return TreeSample(X, idwt2(2.0 * X, *W0, h, mode), states)


@dataclass
class TreeSample:
    X: np.ndarray                         # LR image
    Y: np.ndarray                         # HR image
    states: dict                          # orientation -> {level: states}


def base_band(n: int, rng: KernelRNG, mean: float = 128.0, sd: float = 35.0) -> np.ndarray:
    """LL3 band of an n x n image: a smooth 1/f^2 Gaussian field with the given grey-level mean and s.d."""
    m = n // 8
    f = np.fft.fftfreq(m)
    k = np.hypot(f[:, None], f[None, :])
    k[0, 0] = np.inf
    g = np.fft.ifft2(np.fft.fft2(rng.normal((m, m))) / k).real
    g = (g - g.mean()) / g.std()
    return 8.0 * (mean + sd * g)
