"""Wavelet filters: the Daub-8 frequency-domain start and the symmetric filter bank.

Representation used throughout the method
-----------------------------------------
The lowpass (scaling) filter ``h`` is a symmetric, even-length (type-II
linear-phase) FIR filter of length ``L = 2M``.  It is fully described by its
*half filter* ``c = (c_0, ..., c_{M-1})`` with

    h = [c_{M-1}, ..., c_1, c_0, c_0, c_1, ..., c_{M-1}],

or, equivalently, by ``M`` samples of its real amplitude response
(the *frequency-domain wavelet coefficients* of the paper)

    A(w) = 2 * sum_m c_m cos(w (m + 1/2)),      A_k = A(pi k / M),  k = 0..M-1.

The map ``A = D c`` with ``D[k, m] = 2 cos(pi k (m + 1/2) / M)`` is a scaled
DCT-II and is invertible, so ``c`` and ``A`` carry the same information.
``A(pi) = 0`` holds automatically, hence the 2M-point grid
``w = 2 pi (q - M) / (2M)``, q = 0..2M-1 used in the paper (16 points for
Daub-8, DC at position 9 in 1-based numbering) is reproduced exactly by the M
free samples, their mirror images and the zero at -pi.

The highpass (wavelet) filter follows from the quadrature-mirror relation
``g[n] = (-1)^n h[L-1-n]`` ("by the mother function the scaling function is
obtained", Sect. 2-B of the paper); for symmetric ``h`` it is antisymmetric.
"""

from __future__ import annotations

from math import comb

import numpy as np

SQRT2 = np.sqrt(2.0)


# --------------------------------------------------------------------------- Daubechies
def daubechies_magnitude(omega, N: int = 8) -> np.ndarray:
    """|H(w)| of the Daubechies scaling filter with N vanishing moments (2N taps).

    Closed form (Daubechies 1988):
        |H(w)|^2 = 2 cos^{2N}(w/2) * sum_{k=0}^{N-1} C(N-1+k, k) sin^{2k}(w/2),
    normalised so that |H(0)| = sqrt(2).  ``N = 8`` is the paper's Daub-8.
    """
    omega = np.asarray(omega, dtype=np.float64)
    y = np.sin(omega / 2.0) ** 2
    P = np.zeros_like(y)
    for k in range(N):
        P = P + comb(N - 1 + k, k) * y ** k
    H2 = 2.0 * np.cos(omega / 2.0) ** (2 * N) * P
    return np.sqrt(np.maximum(H2, 0.0))


def daubechies_filter(N: int = 8) -> np.ndarray:
    """Time-domain extremal-phase Daubechies scaling filter (2N taps, sum = sqrt(2)).

    Spectral factorisation of the closed-form product filter: the roots y_i of
    P(y) are mapped to z through y = (2 - z - 1/z) / 4 and the root inside the
    unit circle is kept.  Used only by the asymmetric (non-symmetrised) Daub-8
    baseline of the ablation study.
    """
    coeffs = np.array([comb(N - 1 + k, k) for k in range(N)], dtype=np.float64)
    y_roots = np.roots(coeffs[::-1])
    poly = np.array([1.0 + 0j])
    for _ in range(N):
        poly = np.convolve(poly, [1.0, 1.0])
    for y in y_roots:
        b = 2.0 - 4.0 * y
        disc = np.sqrt(b * b - 4.0 + 0j)
        z1 = (b + disc) / 2.0
        z2 = (b - disc) / 2.0
        z = z1 if abs(z1) < 1.0 else z2
        poly = np.convolve(poly, [1.0, -z])
    h = np.real(poly)
    return h * SQRT2 / h.sum()


# ----------------------------------------------------------------- symmetric filter bank
def dct_design_matrix(M: int) -> np.ndarray:
    """D[k, m] = 2 cos(pi k (m + 1/2) / M): amplitude samples A = D @ c."""
    k = np.arange(M)[:, None]
    m = np.arange(M)[None, :]
    return 2.0 * np.cos(np.pi * k * (m + 0.5) / M)


def half_to_amplitude(c) -> np.ndarray:
    c = np.asarray(c, dtype=np.float64)
    return dct_design_matrix(c.size) @ c


def amplitude_to_half(A) -> np.ndarray:
    A = np.asarray(A, dtype=np.float64)
    return np.linalg.solve(dct_design_matrix(A.size), A)


def half_to_full(c) -> np.ndarray:
    """Half filter (centre outwards) -> symmetric full filter of length 2M."""
    c = np.asarray(c, dtype=np.float64)
    return np.concatenate([c[::-1], c])


def full_to_half(h) -> np.ndarray:
    h = np.asarray(h, dtype=np.float64)
    M = h.size // 2
    return 0.5 * (h[M:] + h[M - 1::-1])  # symmetrising projection


def qmf(h) -> np.ndarray:
    """Quadrature-mirror highpass g[n] = (-1)^n h[L-1-n]."""
    h = np.asarray(h, dtype=np.float64)
    n = np.arange(h.size)
    return ((-1.0) ** n) * h[::-1]


def daub8_start(M: int = 8, N: int = 8) -> np.ndarray:
    """Half filter whose amplitude samples equal the Daub-8 magnitude on the paper's grid.

    "It takes the normalized wavelet coefficients of Daub-8 in the frequency
    domain as the starting point" (Sect. 2-D).  The M samples
    A_k = |H_db8(pi k / M)| are imposed exactly; the resulting filter is the
    symmetrised (linear-phase) counterpart of Daub-8.
    """
    w = np.pi * np.arange(M) / M
    return amplitude_to_half(daubechies_magnitude(w, N))


def paper_grid_amplitude(c) -> tuple[np.ndarray, np.ndarray]:
    """Return (positions 1..2M, amplitude) on the paper's 2M-point grid (DC at M+1).

    Position q (1-based) corresponds to w = 2 pi (q - 1 - M) / (2M).
    """
    c = np.asarray(c, dtype=np.float64)
    M = c.size
    A = half_to_amplitude(c)
    full = np.zeros(2 * M)
    full[M:] = A                     # q-1 = M .. 2M-1  ->  w = 0 .. (M-1) pi / M
    full[1:M] = A[1:][::-1]          # mirror, w < 0
    full[0] = 0.0                    # w = -pi
    return np.arange(1, 2 * M + 1), full


def frequency_response(h, n_points: int = 1024) -> tuple[np.ndarray, np.ndarray]:
    """Complex frequency response H(w) on [0, pi]."""
    h = np.asarray(h, dtype=np.float64)
    w = np.linspace(0.0, np.pi, n_points)
    n = np.arange(h.size)
    H = np.exp(-1j * np.outer(w, n)) @ h
    return w, H


def haar() -> np.ndarray:
    return np.array([1.0, 1.0]) / SQRT2
