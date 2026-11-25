"""Separable 2D-DWT written as explicit analysis matrices.

One analysis stage of a length-n signal x with filter f (even length L) is

    y[k] = sum_{t=0}^{L-1} f[t] * x_ext[2k + t - (L/2 - 1)],   k = 0..n/2-1,

i.e. the filter window of output k is centred at 2k + 1/2 (pixel-centre
alignment, the alignment of bicubic and box down-sampling).  ``x_ext`` is the
half-sample symmetric extension (x[-1] = x[0], x[n] = x[n-1]) or, for the
non-symmetric Daubechies baseline, the periodic extension.  Collecting the
coefficients in a matrix ``A_f`` (n/2 x n) gives

    analysis :  LL = A_h X A_h^T,  LH = A_g X A_h^T,  HL = A_h X A_g^T,  HH = A_g X A_g^T
    synthesis:  X  = A_h^T LL A_h + A_g^T LH A_h + A_h^T HL A_g + A_g^T HH A_g

(left multiplication filters columns = column-wise / vertical filtering,
right multiplication filters rows = row-wise / horizontal filtering).  The
naming follows the paper: LH is low-pass row-wise and high-pass column-wise,
so it responds to horizontal edges ("continuous row-wise peaks").

Synthesis is the transpose of analysis (orthogonal-style filter bank).  With
Haar (symmetric mode) or any orthonormal filter (periodic mode) the pair is a
perfect-reconstruction transform; with the learned symmetric filters it is the
interpolation operator that the training stage optimises.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np

from .filters import qmf


def extend_index(idx: np.ndarray, n: int, mode: str) -> np.ndarray:
    """Map (possibly out-of-range) indices into 0..n-1."""
    if mode == "symmetric":           # half-sample symmetric, period 2n
        idx = np.mod(idx, 2 * n)
        return np.where(idx >= n, 2 * n - 1 - idx, idx)
    if mode == "periodic":
        return np.mod(idx, n)
    raise ValueError(f"unknown extension mode {mode!r}")


@lru_cache(maxsize=256)
def _analysis_matrix_cached(f_bytes: bytes, L: int, n: int, mode: str) -> np.ndarray:
    f = np.frombuffer(f_bytes, dtype=np.float64)
    if n % 2:
        raise ValueError("signal length must be even")
    K = n // 2
    off = L // 2 - 1
    k = np.arange(K)[:, None]
    t = np.arange(L)[None, :]
    idx = extend_index(2 * k + t - off, n, mode)
    A = np.zeros((K, n))
    rows = np.broadcast_to(k, idx.shape)
    vals = np.broadcast_to(f[None, :], idx.shape)
    np.add.at(A, (rows.ravel(), idx.ravel()), vals.ravel())
    A.setflags(write=False)
    return A


def analysis_matrix(f, n: int, mode: str = "symmetric") -> np.ndarray:
    f = np.ascontiguousarray(f, dtype=np.float64)
    return _analysis_matrix_cached(f.tobytes(), f.size, int(n), mode)


def dwt2(X: np.ndarray, h, mode: str = "symmetric"):
    """One-level 2D-DWT -> (LL, LH, HL, HH)."""
    X = np.asarray(X, dtype=np.float64)
    g = qmf(h)
    R, C = X.shape
    Ahr, Agr = analysis_matrix(h, R, mode), analysis_matrix(g, R, mode)
    Ahc, Agc = analysis_matrix(h, C, mode), analysis_matrix(g, C, mode)
    XL = X @ Ahc.T                      # row-wise LPF
    XH = X @ Agc.T                      # row-wise HPF
    return Ahr @ XL, Agr @ XL, Ahr @ XH, Agr @ XH


def idwt2(LL, LH, HL, HH, h, mode: str = "symmetric") -> np.ndarray:
    """Inverse of :func:`dwt2` (transpose operator). Any detail band may be None (= zero)."""
    g = qmf(h)
    R, C = 2 * LL.shape[0], 2 * LL.shape[1]
    Ahr, Agr = analysis_matrix(h, R, mode), analysis_matrix(g, R, mode)
    Ahc, Agc = analysis_matrix(h, C, mode), analysis_matrix(g, C, mode)
    low = Ahr.T @ LL
    high = np.zeros_like(low)
    if LH is not None:
        low = low + Agr.T @ LH
    if HL is not None:
        high = high + Ahr.T @ HL
    if HH is not None:
        high = high + Agr.T @ HH
    return low @ Ahc + high @ Agc


def wavedec2(X: np.ndarray, h, levels: int = 3, mode: str = "symmetric") -> dict:
    """Multi-level decomposition.

    Returns ``{"LL": LL_J, 1: (LH1, HL1, HH1), 2: (...), ..., J: (...)}`` where
    level 1 is the finest level of X.
    """
    out = {}
    A = np.asarray(X, dtype=np.float64)
    for j in range(1, levels + 1):
        A, LH, HL, HH = dwt2(A, h, mode)
        out[j] = (LH, HL, HH)
    out["LL"] = A
    return out


def waverec2(coeffs: dict, h, mode: str = "symmetric") -> np.ndarray:
    levels = max(k for k in coeffs if isinstance(k, int))
    A = coeffs["LL"]
    for j in range(levels, 0, -1):
        LH, HL, HH = coeffs[j]
        A = idwt2(A, LH, HL, HH, h, mode)
    return A


def wzp(X: np.ndarray, h, mode: str = "symmetric") -> np.ndarray:
    """Wavelet zero padding: inverse DWT of (LL = 2 X, zero details).

    With orthonormal normalisation (sum h = sqrt(2)) the LL band of an image is
    twice its down-sampled version, hence LL_0 = 2 * LR (the LR image taken as
    the level-0 LL sub-band, Fig. 2 / Fig. 9 of the paper).
    """
    X = np.asarray(X, dtype=np.float64)
    return idwt2(2.0 * X, None, None, None, h, mode)


def subband_mosaic(coeffs: dict, normalise: bool = True) -> np.ndarray:
    """Classic square layout of a multi-level decomposition (LH top-right, HL bottom-left)."""
    levels = max(k for k in coeffs if isinstance(k, int))
    A = coeffs["LL"].copy()
    if normalise:
        A = (A - A.min()) / max(np.ptp(A), 1e-12)
    for j in range(levels, 0, -1):
        LH, HL, HH = coeffs[j]
        def nz(B):
            if not normalise:
                return B
            s = np.percentile(np.abs(B), 99.5) + 1e-12
            return np.clip(np.abs(B) / s, 0, 1)
        top = np.hstack([A, nz(LH)])
        bot = np.hstack([nz(HL), nz(HH)])
        A = np.vstack([top, bot])
    return A
