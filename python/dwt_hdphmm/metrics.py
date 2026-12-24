"""Quality metrics: PSNR, SSIM, FSIM, EPSNR (image and sub-band).

All metrics take float images on the 0..255 scale.  Implementations follow the
original definitions and are mirrored in ``matlab/metrics``:

* PSNR  - 10 log10(255^2 / MSE).
* SSIM  - Wang et al. 2004 (11x11 Gaussian window, sigma 1.5, K = (0.01, 0.03),
          mean over the 'valid' region).
* FSIM  - Zhang et al. 2011: phase congruency (log-Gabor bank, 4 scales x 4
          orientations, Kovesi noise compensation) and Scharr gradient magnitude,
          T1 = 0.85, T2 = 160, images averaged and down-sampled by
          F = max(1, round(min(rows, cols) / 256)).
* EPSNR - PSNR restricted to the edge pixels of the reference: Sobel gradient
          energy above 4x its mean (MATLAB's automatic Sobel threshold, no thinning).
          The sub-band EPSNR (Table 3 of the paper) compares an estimated level-0
          sub-band with the true one on the edge map pooled to the sub-band grid.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import convolve2d

PEAK = 255.0


def conv2_same(a: np.ndarray, k: np.ndarray) -> np.ndarray:
    """MATLAB ``conv2(a, k, 'same')`` (scipy centres even kernels differently)."""
    full = convolve2d(a, k, mode="full")
    r0, c0 = k.shape[0] // 2, k.shape[1] // 2
    return full[r0:r0 + a.shape[0], c0:c0 + a.shape[1]]


def mse(a: np.ndarray, b: np.ndarray, mask: np.ndarray | None = None) -> float:
    d = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    if mask is not None:
        d = d[mask]
    return float(np.mean(d * d)) if d.size else float("nan")           # an image without edges has no EPSNR


def psnr(ref: np.ndarray, test: np.ndarray, peak: float = PEAK, mask: np.ndarray | None = None) -> float:
    e = mse(ref, test, mask)
    return float("inf") if e == 0 else 10.0 * np.log10(peak * peak / e)


# ------------------------------------------------------------------------------ SSIM
def gaussian_window(size: int = 11, sigma: float = 1.5) -> np.ndarray:
    r = (size - 1) / 2.0
    x = np.arange(-r, r + 1)
    g = np.exp(-(x[:, None] ** 2 + x[None, :] ** 2) / (2.0 * sigma * sigma))
    return g / g.sum()


def ssim(ref: np.ndarray, test: np.ndarray, peak: float = PEAK) -> float:
    x = np.asarray(ref, dtype=np.float64)
    y = np.asarray(test, dtype=np.float64)
    w = gaussian_window()
    C1 = (0.01 * peak) ** 2
    C2 = (0.03 * peak) ** 2
    f = lambda a: convolve2d(a, w, mode="valid")
    mx, my = f(x), f(y)
    sxx = f(x * x) - mx * mx
    syy = f(y * y) - my * my
    sxy = f(x * y) - mx * my
    m = ((2 * mx * my + C1) * (2 * sxy + C2)) / ((mx * mx + my * my + C1) * (sxx + syy + C2))
    return float(m.mean())


# ------------------------------------------------------------------------------ FSIM
def _grid(rows: int, cols: int):
    xr = (np.arange(-(cols - 1) / 2, (cols - 1) / 2 + 1) / (cols - 1)) if cols % 2 else \
        (np.arange(-cols / 2, cols / 2) / cols)
    yr = (np.arange(-(rows - 1) / 2, (rows - 1) / 2 + 1) / (rows - 1)) if rows % 2 else \
        (np.arange(-rows / 2, rows / 2) / rows)
    return np.meshgrid(xr, yr)


def _lowpass(rows: int, cols: int, cutoff: float = 0.45, n: int = 15) -> np.ndarray:
    x, y = _grid(rows, cols)
    radius = np.sqrt(x * x + y * y)
    return np.fft.ifftshift(1.0 / (1.0 + (radius / cutoff) ** (2 * n)))


def phase_congruency(im: np.ndarray, nscale: int = 4, norient: int = 4, min_wavelength: float = 6.0,
                     mult: float = 2.0, sigma_onf: float = 0.55, dtheta_on_sigma: float = 1.2,
                     k: float = 2.0, epsilon: float = 1e-4) -> np.ndarray:
    """Phase congruency (Kovesi) with the parameters used by FSIM."""
    im = np.asarray(im, dtype=np.float64)
    rows, cols = im.shape
    imfft = np.fft.fft2(im)
    x, y = _grid(rows, cols)
    radius = np.fft.ifftshift(np.sqrt(x * x + y * y))
    theta = np.fft.ifftshift(np.arctan2(-y, x))
    radius[0, 0] = 1.0
    sint, cost = np.sin(theta), np.cos(theta)
    lp = _lowpass(rows, cols)
    theta_sigma = np.pi / norient / dtheta_on_sigma
    log_gabor = []
    for s in range(nscale):
        wavelength = min_wavelength * mult ** s
        fo = 1.0 / wavelength
        lg = np.exp(-(np.log(radius / fo)) ** 2 / (2.0 * np.log(sigma_onf) ** 2)) * lp
        lg[0, 0] = 0.0
        log_gabor.append(lg)
    energy_all = np.zeros((rows, cols))
    an_all = np.zeros((rows, cols))
    for o in range(norient):
        angl = o * np.pi / norient
        ds = sint * np.cos(angl) - cost * np.sin(angl)
        dc = cost * np.cos(angl) + sint * np.sin(angl)
        dtheta = np.abs(np.arctan2(ds, dc))
        spread = np.exp(-dtheta ** 2 / (2.0 * theta_sigma ** 2))
        sumE = np.zeros((rows, cols))
        sumO = np.zeros((rows, cols))
        sumAn = np.zeros((rows, cols))
        EO = []
        ifft_filters = []
        EM_n = 0.0
        for s in range(nscale):
            filt = log_gabor[s] * spread
            ifft_filters.append(np.real(np.fft.ifft2(filt)) * np.sqrt(rows * cols))
            eo = np.fft.ifft2(imfft * filt)
            EO.append(eo)
            sumAn += np.abs(eo)
            sumE += eo.real
            sumO += eo.imag
            if s == 0:
                EM_n = float(np.sum(filt * filt))
        xenergy = np.sqrt(sumE ** 2 + sumO ** 2) + epsilon
        meanE = sumE / xenergy
        meanO = sumO / xenergy
        energy = np.zeros((rows, cols))
        for eo in EO:
            E, O = eo.real, eo.imag
            energy += E * meanE + O * meanO - np.abs(E * meanO - O * meanE)
        median_e2n = np.median(np.abs(EO[0]) ** 2)
        mean_e2n = -median_e2n / np.log(0.5)
        noise_power = mean_e2n / EM_n
        est_sum_an2 = np.zeros((rows, cols))
        for f in ifft_filters:
            est_sum_an2 += f * f
        est_sum_aiaj = np.zeros((rows, cols))
        for si in range(nscale - 1):
            for sj in range(si + 1, nscale):
                est_sum_aiaj += ifft_filters[si] * ifft_filters[sj]
        est_noise_energy2 = 2 * noise_power * est_sum_an2.sum() + 4 * noise_power * est_sum_aiaj.sum()
        tau = np.sqrt(est_noise_energy2 / 2.0)
        est_noise_energy = tau * np.sqrt(np.pi / 2.0)
        est_noise_sigma = np.sqrt((2.0 - np.pi / 2.0) * tau * tau)
        T = (est_noise_energy + k * est_noise_sigma) / 1.7
        energy = np.maximum(energy - T, 0.0)
        energy_all += energy
        an_all += sumAn
    return energy_all / an_all


def fsim(ref: np.ndarray, test: np.ndarray) -> float:
    Y1 = np.asarray(ref, dtype=np.float64)
    Y2 = np.asarray(test, dtype=np.float64)
    rows, cols = Y1.shape
    F = max(1, int(np.floor(min(rows, cols) / 256.0 + 0.5)))
    if F > 1:
        ker = np.ones((F, F)) / (F * F)
        Y1 = conv2_same(Y1, ker)[0::F, 0::F]
        Y2 = conv2_same(Y2, ker)[0::F, 0::F]
    PC1 = phase_congruency(Y1)
    PC2 = phase_congruency(Y2)
    dx = np.array([[3, 0, -3], [10, 0, -10], [3, 0, -3]]) / 16.0
    dy = dx.T
    G1 = np.sqrt(conv2_same(Y1, dx) ** 2 + conv2_same(Y1, dy) ** 2)
    G2 = np.sqrt(conv2_same(Y2, dx) ** 2 + conv2_same(Y2, dy) ** 2)
    T1, T2 = 0.85, 160.0
    S_pc = (2 * PC1 * PC2 + T1) / (PC1 ** 2 + PC2 ** 2 + T1)
    S_g = (2 * G1 * G2 + T2) / (G1 ** 2 + G2 ** 2 + T2)
    PCm = np.maximum(PC1, PC2)
    return float(np.sum(S_pc * S_g * PCm) / np.sum(PCm))


# ----------------------------------------------------------------------------- EPSNR
def sobel_edge_mask(im: np.ndarray, scale: float = 4.0) -> np.ndarray:
    """Sobel edge map with MATLAB's automatic threshold (gradient energy > 4 x mean)."""
    im = np.asarray(im, dtype=np.float64)
    k = np.array([[1, 2, 1], [0, 0, 0], [-1, -2, -1]]) / 8.0
    p = np.pad(im, 1, mode="edge")
    by = convolve2d(p, k, mode="valid")
    bx = convolve2d(p, k.T, mode="valid")
    b = bx * bx + by * by
    return b > scale * b.mean()


def epsnr(ref: np.ndarray, test: np.ndarray) -> float:
    """Edge PSNR of an interpolated image (edges of the reference HR image)."""
    return psnr(ref, test, mask=sobel_edge_mask(ref))


def pool_mask(mask: np.ndarray) -> np.ndarray:
    """2x2 OR-pooling of an HR edge map onto the level-0 sub-band grid."""
    return mask[0::2, 0::2] | mask[0::2, 1::2] | mask[1::2, 0::2] | mask[1::2, 1::2]


def subband_epsnr(true_band: np.ndarray, est_band: np.ndarray, hr: np.ndarray) -> float:
    """EPSNR of an estimated level-0 sub-band (Table 3 of the paper)."""
    return psnr(true_band, est_band, mask=pool_mask(sobel_edge_mask(hr)))


def all_metrics(ref: np.ndarray, test: np.ndarray, with_fsim: bool = True) -> dict:
    out = {"PSNR": psnr(ref, test), "SSIM": ssim(ref, test), "EPSNR": epsnr(ref, test)}
    if with_fsim:
        out["FSIM"] = fsim(ref, test)
    return out
