"""Test images, cross-validation folds and LR-HR training galleries.

The paper trains the statistical model on a small gallery of LR-HR pairs
(Ga.1 ... Ga.5 = 10 ... 50 pairs) and stresses that "original input samples
should not be used for the test".  The bundled protocol enforces this with a
4-fold split of the natural test images: the gallery of a test image is drawn
only from the images of the other folds.  The two synthetic charts are tested
with a gallery drawn from all natural images.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .imageio_utils import degrade, load_gray
from .rng import PortableRNG

ROOT = Path(__file__).resolve().parents[2]
IMAGE_DIR = ROOT / "data" / "test_images"

FOLDS = {
    "A": ["camera", "brick", "rocket", "hubble"],
    "B": ["astronaut", "grass", "text", "retina"],
    "C": ["chelsea", "gravel", "coins"],
    "D": ["coffee", "ihc", "horse"],
}
SYNTHETIC = ["zoneplate", "siemens"]
NATURAL = [n for f in FOLDS.values() for n in f]
ALL_TEST = NATURAL + SYNTHETIC

# Extended test set (docs/13_effect_gallery.md): never used for training; interpolated with the
# fold-S model, whose gallery comes from the fourteen photographs above.
EXTENDED_DIR = IMAGE_DIR / "extended"
EXTENDED_PHOTOS = ["cell", "clock"]
EXTENDED_SYNTHETIC = ["slanted_edge", "gratings", "dead_leaves", "fractal_noise", "checkerboard",
                      "phantom", "blobs", "document"]
EXTENDED = EXTENDED_PHOTOS + EXTENDED_SYNTHETIC


def image_path(name: str) -> Path:
    if name in EXTENDED:
        return EXTENDED_DIR / f"{name}.png"
    return IMAGE_DIR / f"{name}.png"


def load_test_image(name: str) -> np.ndarray:
    return load_gray(image_path(name))


def fold_of(name: str) -> str:
    if name in EXTENDED:
        return "S"
    for f, names in FOLDS.items():
        if name in names:
            return f
    return "S"


def training_images_for(fold: str) -> list[str]:
    """Images allowed in the gallery of a test image from ``fold``."""
    if fold == "S":
        return list(NATURAL)
    return [n for f, names in FOLDS.items() if f != fold for n in names]


def gallery(names: list[str], n_pairs: int, patch: int = 128, seed: int = 7,
            degradation: str = "bicubic", min_std: float = 4.0, images: list | None = None):
    """Draw ``n_pairs`` HR patches (round robin over ``names``) and their LR versions.

    Patch positions come from the portable RNG (identical in MATLAB).  Nearly
    flat patches (standard deviation < ``min_std``) are redrawn.  ``images``
    optionally supplies the HR images directly (default: bundled test images).
    """
    rng = PortableRNG(seed)
    if images is None:
        images = [load_test_image(n) for n in names]
    pairs, info = [], []
    j = 0
    attempts = 0
    while len(pairs) < n_pairs:
        k = j % len(images)
        im = images[k]
        R, C = im.shape
        u = rng.uniform(2)
        r0 = int(np.floor(u[0] * (R - patch + 1)))
        c0 = int(np.floor(u[1] * (C - patch + 1)))
        r0, c0 = 2 * (r0 // 2), 2 * (c0 // 2)
        hr = im[r0:r0 + patch, c0:c0 + patch]
        attempts += 1
        if hr.std() < min_std and attempts < 50 * n_pairs:
            j += 1
            continue
        pairs.append((degrade(hr, degradation), hr.copy()))
        info.append((names[k], r0, c0))
        j += 1
    return pairs, info
