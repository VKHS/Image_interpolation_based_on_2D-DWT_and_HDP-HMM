"""MATLAB-compatible ``imresize`` written as separable resampling matrices.

The weights reproduce MATLAB's ``imresize`` (kernel definitions, coordinate
mapping ``u = x/scale + 0.5 (1 - 1/scale)``, antialiasing for down-scaling and
symmetric index folding at the borders).  ``imresize(X, s, m) = W_r X W_c^T``.
The same construction is used by ``matlab/core/dh_resize_matrix.m`` so that both
languages produce the same LR images and the same bicubic baseline without the
Image Processing Toolbox.
"""

from __future__ import annotations

from functools import lru_cache

import numpy as np


def _cubic(x):
    ax = np.abs(x)
    ax2 = ax * ax
    ax3 = ax2 * ax
    return (1.5 * ax3 - 2.5 * ax2 + 1.0) * (ax <= 1) + \
        (-0.5 * ax3 + 2.5 * ax2 - 4.0 * ax + 2.0) * ((ax > 1) & (ax <= 2))


def _triangle(x):
    return (x + 1.0) * ((x >= -1) & (x < 0)) + (1.0 - x) * ((x >= 0) & (x <= 1))


def _box(x):
    return ((x >= -0.5) & (x < 0.5)).astype(np.float64)


def _lanczos3(x):
    eps = np.finfo(np.float64).eps
    f = (3.0 * np.sin(np.pi * x) * np.sin(np.pi * x / 3.0) + eps) / (np.pi ** 2 * x * x / 3.0 + eps)
    return f * (np.abs(x) < 3)


KERNELS = {
    "nearest": (_box, 1.0),
    "bilinear": (_triangle, 2.0),
    "bicubic": (_cubic, 4.0),
    "lanczos3": (_lanczos3, 6.0),
}


@lru_cache(maxsize=128)
def resize_matrix(in_len: int, out_len: int, scale: float, method: str = "bicubic",
                  antialias: bool = True) -> np.ndarray:
    """(out_len x in_len) resampling matrix identical to MATLAB's ``contributions``."""
    kernel, width = KERNELS[method]
    if method == "nearest":
        antialias = False
    if scale < 1 and antialias:
        def h(x):
            return scale * kernel(scale * x)
        width = width / scale
    else:
        h = kernel
    x = np.arange(1, out_len + 1, dtype=np.float64)[:, None]
    u = x / scale + 0.5 * (1.0 - 1.0 / scale)
    left = np.floor(u - width / 2.0)
    P = int(np.ceil(width)) + 2
    ind = left + np.arange(P)[None, :]
    w = h(u - ind)
    w = w / np.sum(w, axis=1, keepdims=True)
    aux = np.concatenate([np.arange(1, in_len + 1), np.arange(in_len, 0, -1)])
    ind = aux[np.mod(ind.astype(np.int64) - 1, aux.size)] - 1
    W = np.zeros((out_len, in_len))
    rows = np.broadcast_to(np.arange(out_len)[:, None], ind.shape)
    np.add.at(W, (rows.ravel(), ind.ravel()), w.ravel())
    W.setflags(write=False)
    return W


def imresize(X: np.ndarray, scale: float, method: str = "bicubic", antialias: bool = True) -> np.ndarray:
    X = np.asarray(X, dtype=np.float64)
    R, C = X.shape
    oR, oC = int(np.ceil(R * scale)), int(np.ceil(C * scale))
    Wr = resize_matrix(R, oR, float(scale), method, antialias)
    Wc = resize_matrix(C, oC, float(scale), method, antialias)
    return Wr @ X @ Wc.T
