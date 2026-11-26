"""Measurements of what an interpolator does to an image (docs/13_effect_gallery.md)."""

from __future__ import annotations

import math

import numpy as np


def mtf_slanted_edge(img: np.ndarray, oversample: int = 4, margin: int = 16):
    """Modulation transfer function from a near-vertical slanted edge (ISO 12233 method).

    1. per row, the edge position is the centroid of the horizontal derivative;
    2. a straight line is fitted to these positions;
    3. every pixel is projected onto the edge normal and binned at 1/oversample pixel -> the
       edge spread function (ESF);
    4. its derivative, Hamming-windowed, is the line spread function (LSF);
    5. |FFT(LSF)|, normalised at zero frequency, is the MTF.
    Returns frequencies (cycles per pixel, up to 1) and the MTF.
    """
    F = np.asarray(img, dtype=np.float64)[margin:-margin, margin:-margin]
    H, W = F.shape
    d = np.abs(np.diff(F, axis=1))
    cols = np.arange(W - 1) + 0.5
    pos = (d * cols[None, :]).sum(axis=1) / np.maximum(d.sum(axis=1), 1e-12)
    rows = np.arange(H)
    slope, icpt = np.polyfit(rows, pos, 1)
    cos_t = 1.0 / math.sqrt(1.0 + slope * slope)
    yy, xx = np.mgrid[0:H, 0:W]
    dist = (xx + 0.5 - (slope * yy + icpt)) * cos_t
    half = min(W // 2 - 2, 24)
    edges = np.arange(-half, half + 1e-9, 1.0 / oversample)
    idx = np.digitize(dist.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < edges.size - 1)
    sums = np.bincount(idx[ok], weights=F.ravel()[ok], minlength=edges.size - 1)
    cnts = np.bincount(idx[ok], minlength=edges.size - 1)
    esf = sums / np.maximum(cnts, 1)
    empty = cnts == 0
    if empty.any():                                 # fill rare empty bins by interpolation
        x = np.arange(esf.size)
        esf[empty] = np.interp(x[empty], x[~empty], esf[~empty])
    lsf = np.gradient(esf)
    if lsf.sum() < 0:
        lsf = -lsf
    lsf = lsf * np.hamming(lsf.size)
    n = lsf.size
    mtf = np.abs(np.fft.rfft(lsf))
    mtf = mtf / mtf[0]
    freq = np.fft.rfftfreq(n, d=1.0 / oversample)
    return freq, mtf


def mtf50(freq: np.ndarray, mtf: np.ndarray) -> float:
    """First frequency at which the MTF falls below 0.5 (linear interpolation)."""
    below = np.where(mtf < 0.5)[0]
    if below.size == 0:
        return float("nan")
    i = below[0]
    if i == 0:
        return float(freq[0])
    f0, f1, m0, m1 = freq[i - 1], freq[i], mtf[i - 1], mtf[i]
    return float(f0 + (0.5 - m0) * (f1 - f0) / (m1 - m0))


def radial_power_spectrum(img: np.ndarray, n_bins: int = 48):
    """Azimuthally averaged power spectrum (Hann-windowed) -> bin centres (cycles/pixel), power."""
    F = np.asarray(img, dtype=np.float64)
    F = F - F.mean()
    H, W = F.shape
    win = np.outer(np.hanning(H), np.hanning(W))
    P = np.abs(np.fft.fftshift(np.fft.fft2(F * win))) ** 2
    fy = np.fft.fftshift(np.fft.fftfreq(H))[:, None]
    fx = np.fft.fftshift(np.fft.fftfreq(W))[None, :]
    r = np.sqrt(fy * fy + fx * fx)
    edges = np.linspace(0.0, 0.5, n_bins + 1)
    idx = np.digitize(r.ravel(), edges) - 1
    ok = (idx >= 0) & (idx < n_bins)
    p = np.bincount(idx[ok], weights=P.ravel()[ok], minlength=n_bins) / \
        np.maximum(np.bincount(idx[ok], minlength=n_bins), 1)
    return 0.5 * (edges[:-1] + edges[1:]), p


def grating_modulation(img: np.ndarray, freqs, groups, H: int | None = None):
    """Amplitude of each sinusoidal grating of ``targets.sine_gratings`` (least-squares fit of
    a + b cos + c sin along the grating direction, averaged over its rows/columns).

    Returns two arrays (top: vertical bars, bottom: horizontal bars) of fitted amplitudes."""
    F = np.asarray(img, dtype=np.float64)
    H = H or F.shape[0]
    top, bot = [], []
    for f, (c0, c1) in zip(freqs, groups):
        pad = 4
        x = np.arange(c0 + pad, c1 - pad)
        block = F[pad:H // 2 - pad, c0 + pad:c1 - pad]
        A = np.stack([np.ones_like(x, dtype=float), np.cos(2 * np.pi * f * (x + 0.5 - c0)),
                      np.sin(2 * np.pi * f * (x + 0.5 - c0))], axis=1)
        coef = np.linalg.lstsq(A, block.T, rcond=None)[0]
        top.append(float(np.mean(np.hypot(coef[1], coef[2]))))
        y = np.arange(H // 2 + pad, H - pad)
        block = F[H // 2 + pad:H - pad, c0 + pad:c1 - pad]
        A = np.stack([np.ones_like(y, dtype=float), np.cos(2 * np.pi * f * (y + 0.5 - H / 2)),
                      np.sin(2 * np.pi * f * (y + 0.5 - H / 2))], axis=1)
        coef = np.linalg.lstsq(A, block, rcond=None)[0]
        bot.append(float(np.mean(np.hypot(coef[1], coef[2]))))
    return np.array(top), np.array(bot)


def ramp_reproduction_error(interp, n: int = 128, slope: float = 1.0, margin: int = 24):
    """Error of ``interp`` (LR -> 2x HR) on a horizontal linear ramp of ``slope`` grey levels per HR pixel.

    The ramp is down-sampled with the bicubic degradation without rounding (a bicubic-reduced ramp is
    again an exact ramp), interpolated, and compared with the HR ramp away from the borders.
    Returns (mean error on even columns, mean error on odd columns, max |error|).  An interpolator
    that reproduces first-degree polynomials gives (0, 0, 0); a filter whose response has only a
    first-order zero at pi gives an error that alternates between the two output phases.
    """
    from ..imageio_utils import degrade
    hr = np.tile(slope * np.arange(n, dtype=np.float64), (n, 1))
    out = np.asarray(interp(degrade(hr, quantize=False)), dtype=np.float64)
    e = (out - hr)[n // 2, margin:-margin]
    return float(e[0::2].mean()), float(e[1::2].mean()), float(np.abs(e).max())


def white_noise_gain(interp, n: int = 256, seed: int = 2022, margin: int = 32) -> float:
    """Variance of the HR output when the LR input is unit-variance white noise (portable RNG).

    For a linear interpolator this is the factor by which LR noise (for instance 8-bit rounding
    noise, variance 1/12) is carried into the HR image.
    """
    from ..rng import PortableRNG
    z = PortableRNG(seed).normal(n * n).reshape(n, n)
    out = np.asarray(interp(z), dtype=np.float64)[margin:-margin, margin:-margin]
    return float(out.var())
