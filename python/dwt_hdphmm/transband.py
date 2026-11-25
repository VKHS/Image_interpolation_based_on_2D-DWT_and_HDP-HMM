"""Trans-band computation (Sect. 2-E, Figs. 7-9 of the paper).

The three level-1 detail sub-bands of the LR image (size n x m) are carried to
level 0 (size 2n x 2m, the detail sub-bands of the HR image) by a
direction-aware 2x expansion:

* LH (horizontal edges, "continuous row-wise peaks"): cubic spline row-wise
  (along the edge) and *curvature-preserving curve fitting* column-wise
  (across the edge, where the coefficients form hills with two-sided slopes).
* HL: the transposed rule (curve fitting row-wise, spline column-wise).
* HH: cubic spline in both directions.

Geometry.  With the symmetric (half-sample) filter bank, level-1 coefficient
k is centred between level-0 samples 2k and 2k+1, so level-0 sample p sits at
the level-1 coordinate ``u_p = p/2 - 1/4``: every level-0 sample is a new
("blue", Fig. 8) position at offset -1/4 or +1/4 from its parent.  The literal
grid-aligned reading of Fig. 8 (parents copied to even positions) is
available as ``alignment="grid"`` for the ablation study.

Curvature-preserving curve fitting (CPCF).  On the gap [i, i+1] the fill is the
quadratic through the two end samples whose second derivative is the minmod of
the neighbouring second differences:

    kappa_i = minmod(d_i, d_{i+1}),   d_i = v_{i-1} - 2 v_i + v_{i+1},
    q(s)    = v_i + s (v_{i+1} - v_i) + (kappa_i / 2) s (s - 1),   s in [0, 1].

Where the hill is consistently concave (top) or convex (tails) the curvature
is maintained; across an inflection (the steep flank) the fill is linear, so no
overshoot or ringing is produced.  Linear data are reproduced exactly, and so
are quadratic data.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.interpolate import CubicSpline


def eval_positions(n: int, alignment: str = "centered") -> np.ndarray:
    p = np.arange(2 * n, dtype=np.float64)
    if alignment == "centered":
        return p / 2.0 - 0.25
    if alignment == "grid":
        return p / 2.0
    raise ValueError(alignment)


@lru_cache(maxsize=64)
def spline_matrix(n: int, alignment: str = "centered") -> np.ndarray:
    """(2n x n) matrix of the not-a-knot cubic spline evaluated at the level-0 positions."""
    x = np.arange(n, dtype=np.float64)
    S = CubicSpline(x, np.eye(n), bc_type="not-a-knot", axis=0)(eval_positions(n, alignment))
    S.setflags(write=False)
    return S


def minmod(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.where(a * b > 0, np.sign(a) * np.minimum(np.abs(a), np.abs(b)), 0.0)


def cpcf_expand(V: np.ndarray, axis: int = 0, alignment: str = "centered") -> np.ndarray:
    """Curvature-preserving 2x expansion of ``V`` along ``axis``."""
    V = np.moveaxis(np.asarray(V, dtype=np.float64), axis, 0)
    n = V.shape[0]
    # half-sample symmetric padding by two samples: Vp[j] = V[j - 2]
    Vp = np.concatenate([V[1:2], V[0:1], V, V[-1:], V[-2:-1]], axis=0)
    # second differences d_i for i = -1..n  ->  d[i + 1]
    d = Vp[0:-2] - 2.0 * Vp[1:-1] + Vp[2:]
    out = np.empty((2 * n,) + V.shape[1:])
    if alignment == "centered":
        # p = 2k+1: gap [k, k+1], s = 1/4 ;  p = 2k: gap [k-1, k], s = 3/4
        for parity, s, shift in ((1, 0.25, 0), (0, 0.75, -1)):
            i = np.arange(n) + shift                # left end of the gap
            v0 = Vp[i + 2]
            v1 = Vp[i + 3]
            kap = minmod(d[i + 1], d[i + 2])
            out[parity::2] = v0 + s * (v1 - v0) + 0.5 * kap * s * (s - 1.0)
    else:  # grid: even positions inherit the parent, odd positions are mid-gap (s = 1/2)
        out[0::2] = V
        i = np.arange(n)
        v0 = Vp[i + 2]
        v1 = Vp[i + 3]
        kap = minmod(d[i + 1], d[i + 2])
        out[1::2] = v0 + 0.5 * (v1 - v0) - 0.125 * kap
    return np.moveaxis(out, 0, axis)


def spline_expand(V: np.ndarray, axis: int = 0, alignment: str = "centered") -> np.ndarray:
    V = np.asarray(V, dtype=np.float64)
    S = spline_matrix(V.shape[axis], alignment)
    if axis == 0:
        return S @ V
    return V @ S.T


def transband(B: np.ndarray, orientation: str, mode: str = "paper",
              alignment: str = "centered") -> np.ndarray:
    """Expand one level-1 detail sub-band to level-0 size.

    mode = "paper"  : the paper's rule (spline along edges, CPCF across edges, HH spline^2)
    mode = "spline" : cubic spline in both directions for every orientation (ablation)
    """
    if mode == "spline" or orientation == "HH":
        return spline_expand(spline_expand(B, 1, alignment), 0, alignment)
    if orientation == "LH":   # row-wise spline (along the horizontal edge), column-wise CPCF
        return cpcf_expand(spline_expand(B, 1, alignment), 0, alignment)
    if orientation == "HL":   # column-wise spline, row-wise CPCF
        return cpcf_expand(spline_expand(B, 0, alignment), 1, alignment)
    raise ValueError(orientation)


ORIENTATIONS = ("LH", "HL", "HH")


def transband_all(details1, mode: str = "paper", alignment: str = "centered"):
    """(LH1, HL1, HH1) -> (T_LH, T_HL, T_HH) at level-0 size."""
    return tuple(transband(B, o, mode, alignment) for B, o in zip(details1, ORIENTATIONS))
