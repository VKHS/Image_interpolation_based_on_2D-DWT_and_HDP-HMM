"""Wavelet decomposition and coefficient-design side examples (docs/12_wavelets_and_filter_design.md)."""

from __future__ import annotations

import numpy as np

from ..dwt import analysis_matrix, dwt2, idwt2
from ..filters import SQRT2, amplitude_to_half, half_to_full, qmf
from ..metrics import psnr


# ------------------------------------------------------------------- 1-D transform
def upsample2(x: np.ndarray) -> np.ndarray:
    out = np.zeros(2 * x.size)
    out[::2] = x
    return out


def dwt1(x: np.ndarray, h: np.ndarray, mode: str = "symmetric"):
    """One analysis stage of a 1-D signal: (approximation, detail) with the matrix operators."""
    n = x.size
    return analysis_matrix(tuple(h), n, mode) @ x, analysis_matrix(tuple(qmf(h)), n, mode) @ x


def wavedec1(x: np.ndarray, h: np.ndarray, levels: int, mode: str = "symmetric"):
    """Multi-level 1-D decomposition -> (approximation, [d_1, ..., d_levels]) (d_1 finest)."""
    a = np.asarray(x, dtype=np.float64)
    details = []
    for _ in range(levels):
        a, d = dwt1(a, h, mode)
        details.append(d)
    return a, details


def test_signal(n: int = 1024) -> np.ndarray:
    """Piecewise test signal: smooth sine | step | chirp | narrow bump, sampled on [0, 1)."""
    t = np.arange(n) / n
    x = np.where(t < 0.3, np.sin(2 * np.pi * 2.0 * t), 0.0)
    x = np.where((t >= 0.3) & (t < 0.45), 1.2, x)
    seg = (t >= 0.45) & (t < 0.8)
    tc = (t - 0.45) / 0.35
    x = np.where(seg, 0.8 * np.sin(2 * np.pi * (4.0 * tc + 30.0 * tc * tc)), x)
    x = x + 1.5 * np.exp(-0.5 * ((t - 0.9) / 0.004) ** 2)
    return x


# --------------------------------------------------------------- cascade algorithm
def cascade(h: np.ndarray, n_iter: int = 8):
    """Scaling function phi and wavelet psi by the cascade algorithm.

    x_{i+1} = (x_i upsampled by 2) * h, starting from x_0 = [1]; phi(k / 2^i) ~ 2^(i/2) x_i[k].
    After n steps x_n = (h up 2^(n-1)) * ... * (h up 2) * h: the first step sets the coarsest scale.
    The wavelet psi(t) = sum_k sqrt(2) g[k] phi(2t - k) takes g at the coarsest scale, so its
    iteration starts from x_1 = g instead of x_1 = h.
    Returns t (in units of the integer grid), phi and psi, with support [0, L-1].
    """
    h = np.asarray(h, dtype=np.float64)
    phi = h.copy()
    psi = qmf(h)
    for _ in range(n_iter - 1):
        phi = np.convolve(upsample2(phi), h)
        psi = np.convolve(upsample2(psi), h)
    scale = 2.0 ** (n_iter / 2.0)
    t = np.arange(phi.size) / 2.0 ** n_iter
    return t, phi * scale, psi * scale


def vanishing_moments(g: np.ndarray, p_max: int = 10) -> np.ndarray:
    """Normalised moments sum_n n^p g[n] / sum_n n^p |g[n]| for p = 0..p_max (0 = vanishing)."""
    n = np.arange(g.size, dtype=np.float64) - (g.size - 1) / 2.0
    out = []
    for p in range(p_max + 1):
        num = float(np.sum(n ** p * g))
        den = float(np.sum(np.abs(n ** p * g))) + 1e-300
        out.append(num / den)
    return np.array(out)


def filter_bank_transfer(h: np.ndarray, n: int = 1024):
    """Distortion T(w) = (|H(w)|^2 + |G(w)|^2) / 2 and alias |A(w)| = |H(w)H*(w+pi) + G(w)G*(w+pi)| / 2
    of the two-channel bank (analysis = correlation with h, g; synthesis = the transposes)."""
    w = np.linspace(0.0, np.pi, n)
    g = qmf(h)
    k = np.arange(h.size)
    E = np.exp(-1j * np.outer(w, k))
    Ep = np.exp(-1j * np.outer(w + np.pi, k))
    H, G = E @ h, E @ g
    Hp, Gp = Ep @ h, Ep @ g
    T = 0.5 * (np.abs(H) ** 2 + np.abs(G) ** 2)
    A = 0.5 * np.abs(H * np.conj(Hp) + G * np.conj(Gp))
    return w, T, A


def reconstruction_psnr(img: np.ndarray, h: np.ndarray, mode: str = "symmetric") -> float:
    """PSNR of synthesis(analysis(img)) — perfect reconstruction gives infinity."""
    LL, LH, HL, HH = dwt2(img, h, mode)
    rec = idwt2(LL, LH, HL, HH, h, mode)
    err = np.mean((rec - img) ** 2)
    return float("inf") if err < 1e-24 else float(10 * np.log10(255.0 ** 2 / err))


# ------------------------------------------------------------ interpolation kernels
def wzp_kernel(h: np.ndarray):
    """1-D interpolation kernel of wavelet zero padding: weight sqrt(2) h[t] at LR distance d_t.

    With pixel-centre alignment the HR sample p sits at LR coordinate p/2 - 1/4, and tap t of the
    synthesis filter links it to the LR sample at distance d_t = t/2 - (L - 1)/4 (L = 16: -3.75 ... 3.75).
    """
    h = np.asarray(h, dtype=np.float64)
    L = h.size
    d = np.arange(L) / 2.0 - (L - 1) / 4.0
    return d, SQRT2 * h


def keys_kernel(x: np.ndarray, a: float = -0.5) -> np.ndarray:
    """Keys cubic convolution kernel (MATLAB bicubic: a = -0.5)."""
    ax = np.abs(np.asarray(x, dtype=np.float64))
    out = np.where(ax <= 1, (a + 2) * ax ** 3 - (a + 3) * ax ** 2 + 1, 0.0)
    return np.where((ax > 1) & (ax < 2), a * ax ** 3 - 5 * a * ax ** 2 + 8 * a * ax - 4 * a, out)


def lanczos_kernel(x: np.ndarray, a: int = 3) -> np.ndarray:
    x = np.asarray(x, dtype=np.float64)
    return np.where(np.abs(x) < a, np.sinc(x) * np.sinc(x / a), 0.0)


def design_from_amplitudes(a: np.ndarray) -> np.ndarray:
    """Symmetric 16-tap filter whose normalised amplitude at pi k / 8 is a[k] (a[0] = 1 keeps the DC)."""
    return half_to_full(amplitude_to_half(SQRT2 * np.asarray(a, dtype=np.float64)))


# ------------------------------------------------------------- PSNR landscapes
class WZPEvaluator:
    """Fast WZP evaluation of many filters on one gallery: A(c) = sum_m c_m B_m is linear in the
    half filter, so the basis matrices B_m are built once per LR size."""

    def __init__(self, pairs, M: int = 8, mode: str = "symmetric"):
        self.pairs = [(np.asarray(X, dtype=np.float64), np.asarray(Y, dtype=np.float64)) for X, Y in pairs]
        self.M = M
        self.mode = mode
        self._basis = {}
        for X, _ in self.pairs:
            for n in X.shape:
                if 2 * n not in self._basis:
                    self._basis[2 * n] = [analysis_matrix(tuple(half_to_full(np.eye(M)[m])), 2 * n, mode)
                                          for m in range(M)]

    def outputs(self, c: np.ndarray):
        for X, Y in self.pairs:
            Ar = sum(c[m] * B for m, B in enumerate(self._basis[2 * X.shape[0]]))
            Ac = sum(c[m] * B for m, B in enumerate(self._basis[2 * X.shape[1]]))
            yield Ar.T @ (2.0 * X) @ Ac, Y

    def mean_psnr(self, c: np.ndarray) -> float:
        return float(np.mean([psnr(Y, out) for out, Y in self.outputs(c)]))

    def mean_psnr_amplitudes(self, a: np.ndarray) -> float:
        return self.mean_psnr(amplitude_to_half(SQRT2 * np.asarray(a, dtype=np.float64)))


def amplitude_landscape(ev: WZPEvaluator, a_center: np.ndarray, bins, grid1, grid2) -> np.ndarray:
    """Mean gallery PSNR on a grid of two amplitudes (all other amplitudes at a_center)."""
    out = np.empty((len(grid2), len(grid1)))
    for i, v2 in enumerate(grid2):
        for j, v1 in enumerate(grid1):
            a = np.array(a_center, dtype=np.float64)
            a[bins[0]] = v1
            a[bins[1]] = v2
            out[i, j] = ev.mean_psnr_amplitudes(a)
    return out


def one_at_a_time(ev: WZPEvaluator, a_center: np.ndarray, deltas) -> np.ndarray:
    """PSNR change when one amplitude bin k = 1..M-1 is moved by delta (rows: bins, columns: deltas)."""
    base = ev.mean_psnr_amplitudes(a_center)
    out = np.empty((len(a_center) - 1, len(deltas)))
    for k in range(1, len(a_center)):
        for j, d in enumerate(deltas):
            a = np.array(a_center, dtype=np.float64)
            a[k] += d
            out[k - 1, j] = ev.mean_psnr_amplitudes(a) - base
    return out


# ------------------------------------------------------------- sub-band statistics
def subband_statistics(img: np.ndarray, h: np.ndarray, levels: int = 3):
    """Energy share, kurtosis and parent-child log-magnitude correlation of every detail sub-band."""
    from ..dwt import wavedec2
    dec = wavedec2(np.asarray(img, dtype=np.float64), h, levels)
    total = float(np.sum(dec["LL"] ** 2)) + sum(float(np.sum(b ** 2)) for j in range(1, levels + 1)
                                                for b in dec[j])
    rows = []
    for j in range(1, levels + 1):
        for o, name in enumerate(("LH", "HL", "HH")):
            b = dec[j][o]
            m = b - b.mean()
            kurt = float(np.mean(m ** 4) / (np.mean(m ** 2) ** 2 + 1e-300))
            pc = float("nan")
            if j < levels:
                parent = dec[j + 1][o]
                child = np.abs(b[: 2 * parent.shape[0], : 2 * parent.shape[1]])
                par = np.kron(np.abs(parent), np.ones((2, 2)))
                pc = float(np.corrcoef(np.log1p(par).ravel(), np.log1p(child).ravel())[0, 1])
            rows.append({"level": j, "band": name, "energy_share": float(np.sum(b ** 2)) / total,
                         "kurtosis": kurt, "parent_child_corr": pc})
    return rows
