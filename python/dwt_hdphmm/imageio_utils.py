"""Image loading, luminance conversion, quantisation and LR generation."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from .resize import imresize


def round_half_up(x: np.ndarray) -> np.ndarray:
    """MATLAB ``round`` for non-negative inputs (numpy rounds half to even)."""
    return np.floor(np.asarray(x, dtype=np.float64) + 0.5)


def to_uint8_range(x: np.ndarray) -> np.ndarray:
    """Clip to [0, 255] and round (an 8-bit output image, kept as float64)."""
    return round_half_up(np.clip(x, 0.0, 255.0))


def rgb_to_y(rgb: np.ndarray) -> np.ndarray:
    """ITU-R BT.601 luma on the 0..255 scale: Y = 0.299 R + 0.587 G + 0.114 B."""
    rgb = np.asarray(rgb, dtype=np.float64)
    return 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]


def rgb_to_ycbcr(rgb: np.ndarray) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    Y = 0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
    Cb = 128.0 - 0.168736 * rgb[..., 0] - 0.331264 * rgb[..., 1] + 0.5 * rgb[..., 2]
    Cr = 128.0 + 0.5 * rgb[..., 0] - 0.418688 * rgb[..., 1] - 0.081312 * rgb[..., 2]
    return np.stack([Y, Cb, Cr], axis=-1)


def ycbcr_to_rgb(ycc: np.ndarray) -> np.ndarray:
    Y, Cb, Cr = ycc[..., 0], ycc[..., 1] - 128.0, ycc[..., 2] - 128.0
    R = Y + 1.402 * Cr
    G = Y - 0.344136 * Cb - 0.714136 * Cr
    B = Y + 1.772 * Cb
    return np.stack([R, G, B], axis=-1)


def load_gray(path: str | Path) -> np.ndarray:
    """Load an image as float64 luminance in [0, 255]."""
    im = np.asarray(Image.open(path))
    if im.ndim == 3:
        im = rgb_to_y(im[..., :3])
        im = round_half_up(im)
    return im.astype(np.float64)


def load_rgb(path: str | Path) -> np.ndarray:
    im = np.asarray(Image.open(path))
    if im.ndim == 2:
        im = np.stack([im] * 3, axis=-1)
    return im[..., :3].astype(np.float64)


def save_gray(path: str | Path, x: np.ndarray) -> None:
    Image.fromarray(to_uint8_range(x).astype(np.uint8)).save(path)


def crop_to_multiple(x: np.ndarray, m: int = 16) -> np.ndarray:
    """Centre-crop so that both dimensions are multiples of ``m``."""
    R, C = x.shape[:2]
    r, c = (R // m) * m, (C // m) * m
    r0, c0 = (R - r) // 2, (C - c) // 2
    return x[r0:r0 + r, c0:c0 + c]


def degrade(hr: np.ndarray, method: str = "bicubic", quantize: bool = True) -> np.ndarray:
    """Create the LR image of an LR-HR pair (factor 2).

    * ``bicubic`` - MATLAB ``imresize(HR, 0.5, 'bicubic')`` with antialiasing
      (the standard super-resolution degradation, default).
    * ``average`` - 2x2 block mean (the Haar LL band divided by 2).
    """
    hr = np.asarray(hr, dtype=np.float64)
    if hr.shape[0] % 2 or hr.shape[1] % 2:
        raise ValueError("HR dimensions must be even")
    if method == "bicubic":
        lr = imresize(hr, 0.5, "bicubic")
    elif method == "average":
        lr = 0.25 * (hr[0::2, 0::2] + hr[1::2, 0::2] + hr[0::2, 1::2] + hr[1::2, 1::2])
    else:
        raise ValueError(f"unknown degradation {method!r}")
    return to_uint8_range(lr) if quantize else lr
