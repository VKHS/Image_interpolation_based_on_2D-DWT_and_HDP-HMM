"""Pilot data: the frequency-coefficient problems of the real LR-HR galleries and per-image diagnostics.

``fold_problem(fold, J)`` reproduces the observations of the filter learner: the gallery of
a fold is drawn from the images of the *other* folds (fold S = the synthetic charts, whose
gallery uses all natural images), every pair gets its highest-PSNR filter by
Levenberg-Marquardt from the Daub-8 start, and the normalised amplitudes of bins 1..7 with
their Laplace precisions form (Y, W).  An engine's posterior amplitudes are turned back into
the symmetric 16-tap filter and scored by wavelet zero padding on the fold's test images
(the trans-band / inter-scale stage changes PSNR by at most 0.004 dB, docs/06).
"""

from __future__ import annotations

import numpy as np

from ..datasets import FOLDS, SYNTHETIC, gallery, load_test_image, training_images_for
from ..dwt import wzp
from ..evaluation import evaluate
from ..filter_learning import FilterLearningConfig, lm_fit
from ..filters import SQRT2, amplitude_to_half, daub8_start, half_to_amplitude, half_to_full
from ..imageio_utils import degrade
from .core import Problem

PILOT_FOLDS = ["A", "B", "C", "D", "S"]


def problem_from_pairs(pairs, cfg: FilterLearningConfig | None = None, name: str = "") -> Problem:
    """(Y, W) of a list of LR-HR pairs: LM fits from Daub-8, normalised amplitudes, Laplace precisions."""
    cfg = cfg or FilterLearningConfig()
    c0 = daub8_start(cfg.half_length)
    Y, V = [], []
    for X, Yhr in pairs:
        c, _, cov = lm_fit(X, Yhr, c0, cfg.lm_iters, cfg.mode)
        Y.append(half_to_amplitude(c)[1:] / SQRT2)
        V.append(np.maximum(np.diag(cov) / 2.0, 1e-300))
    Y, V = np.array(Y), np.array(V)
    W = np.median(V) / V if cfg.precision_weights else np.ones_like(V)
    return Problem(Y, W, cfg.hdp, name=name)


def test_images(fold: str) -> list[str]:
    return list(SYNTHETIC) if fold == "S" else list(FOLDS[fold])


def fold_problem(fold: str, J: int = 30, seed: int = 7) -> Problem:
    pairs = gallery(training_images_for(fold), J, seed=seed)[0]
    return problem_from_pairs(pairs, name=f"fold {fold}, J = {J}")


def amplitude_to_filter(a: np.ndarray) -> np.ndarray:
    """Posterior amplitudes of bins 1..7 -> symmetric full filter (DC amplitude 1, sum h = sqrt 2)."""
    return half_to_full(amplitude_to_half(SQRT2 * np.concatenate([[1.0], np.asarray(a, dtype=np.float64)])))


def image_diagnostics(a: np.ndarray, names, with_fsim: bool = False) -> list[dict]:
    """Per-image quality of wavelet zero padding with the filter of amplitudes ``a``."""
    h = amplitude_to_filter(a)
    out = []
    for n in names:
        hr = load_test_image(n)
        r = evaluate(hr, wzp(degrade(hr), h), with_fsim=with_fsim, with_subbands=True)
        r["image"] = n
        out.append(r)
    return out
