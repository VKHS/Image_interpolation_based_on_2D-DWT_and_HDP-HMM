"""Reference interpolators used in the comparisons and the ablation study."""

from __future__ import annotations

import numpy as np

from .dwt import wzp
from .filters import daub8_start, daubechies_filter, half_to_full
from .resize import imresize


def resize_x2(X: np.ndarray, method: str) -> np.ndarray:
    """MATLAB-compatible imresize(X, 2, method)."""
    return imresize(X, 2.0, method)


def wzp_daub8_symmetric(X: np.ndarray) -> np.ndarray:
    """Wavelet zero padding with the symmetrised Daub-8 start filter (no learning)."""
    return wzp(X, half_to_full(daub8_start()), "symmetric")


def wzp_daub8_asymmetric(X: np.ndarray) -> np.ndarray:
    """Wavelet zero padding with the original (non-symmetric, orthonormal) Daub-8, periodic mode."""
    return wzp(X, daubechies_filter(8), "periodic")


BASELINES = {
    "nearest": lambda X: resize_x2(X, "nearest"),
    "bilinear": lambda X: resize_x2(X, "bilinear"),
    "bicubic": lambda X: resize_x2(X, "bicubic"),
    "lanczos3": lambda X: resize_x2(X, "lanczos3"),
    "wzp_db8": wzp_daub8_asymmetric,
    "wzp_db8sym": wzp_daub8_symmetric,
}
