"""Synthetic image data of the inference study: procedural image families, their galleries and test images.

Five *synthetic folds* mirror the five pilot folds of ``pilot.py`` with images whose generating
process is known and reproducible:

=====  ==============  ============================================  ==========================================
fold   family          gallery images (data/synthetic/)              test images
=====  ==============  ============================================  ==========================================
DL     dead leaves     6 instances, power-law disc radii             2 new instances
FN     fractal noise   6 Gaussian fields with spectrum 1/f^2         2 new instances
BL     blobs           6 thresholded smooth random fields            2 new instances
CH     charts          checkerboards, gratings, slanted edges,       the bundled zone plate and Siemens star
                       a zone plate (0.30 cycles/px), a 24-spoke star (the test images of pilot fold S)
MX     mixed           all 26 gallery images above                   the 8 synthetic images of the extended
                                                                     test set (docs/13)
=====  ==============  ============================================  ==========================================

Every family member is drawn with the portable generator from a fixed seed, written once to
``data/synthetic/<name>.png`` (``python python/scripts/prepare_test_images.py --synthetic-only``)
and listed in ``data/synthetic/manifest.csv``.  A gallery of J = 30 LR-HR pairs (128 x 128 HR
patches, bicubic degradation) is drawn from the gallery images of a fold exactly as for the
pilot folds, and turned into the observations (Y, W) of the filter learner by ``problem_from_pairs``.
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np
from PIL import Image

from ..datasets import EXTENDED_SYNTHETIC, ROOT, SYNTHETIC, gallery, load_test_image
from ..dwt import wzp
from ..evaluation import evaluate
from ..examples import targets as T
from ..imageio_utils import degrade, load_gray
from ..rng import PortableRNG
from .core import Problem
from .pilot import amplitude_to_filter, problem_from_pairs

SYNTH_DIR = ROOT / "data" / "synthetic"
SYNTH_FOLDS = ["DL", "FN", "BL", "CH", "MX"]
FOLD_LABEL = {"DL": "dead leaves", "FN": "fractal noise", "BL": "blobs", "CH": "charts", "MX": "mixed"}

_GRATINGS_A = [0.02, 0.06, 0.10, 0.14, 0.18, 0.22, 0.26, 0.30]
_GRATINGS_B = [0.035, 0.07, 0.105, 0.14, 0.175, 0.21, 0.245, 0.28]


def _spec(name, fold, role, kind, seed=None, **params):
    return {"name": name, "fold": fold, "role": role, "kind": kind, "seed": seed, "params": params}


SPECS = (
    [_spec(f"dl_{i:02d}", "DL", "gallery", "dead_leaves", 1100 + i, size=256, rmax=48.0) for i in range(1, 7)]
    + [_spec(f"dl_test_{i}", "DL", "test", "dead_leaves", 1200 + i, size=256, rmax=48.0) for i in (1, 2)]
    + [_spec(f"fn_{i:02d}", "FN", "gallery", "fractal_noise", 2100 + i, size=256, beta=2.0) for i in range(1, 7)]
    + [_spec(f"fn_test_{i}", "FN", "test", "fractal_noise", 2200 + i, size=256, beta=2.0) for i in (1, 2)]
    + [_spec(f"bl_{i:02d}", "BL", "gallery", "blobs", 3100 + i, size=256, scale=10.0) for i in range(1, 7)]
    + [_spec(f"bl_test_{i}", "BL", "test", "blobs", 3200 + i, size=256, scale=10.0) for i in (1, 2)]
    + [_spec("ch_checker_10", "CH", "gallery", "rotated_checkerboard", size=256, period=10.0, angle_deg=7.0),
       _spec("ch_checker_18", "CH", "gallery", "rotated_checkerboard", size=256, period=18.0, angle_deg=25.0),
       _spec("ch_gratings_a", "CH", "gallery", "sine_gratings", H=256, W=256, freqs=_GRATINGS_A),
       _spec("ch_gratings_b", "CH", "gallery", "sine_gratings", H=256, W=256, freqs=_GRATINGS_B),
       _spec("ch_edge_3", "CH", "gallery", "slanted_edge", size=256, angle_deg=3.0),
       _spec("ch_edge_12", "CH", "gallery", "slanted_edge", size=256, angle_deg=12.0, low=80.0, high=170.0),
       _spec("ch_zone_30", "CH", "gallery", "zone_plate", n=256, fmax=0.30),
       _spec("ch_star_24", "CH", "gallery", "siemens_star", n=256, spokes=24)]
    + [_spec(n, "CH", "test", "bundled") for n in SYNTHETIC]
    + [_spec(n, "MX", "test", "bundled") for n in EXTENDED_SYNTHETIC]
)
BY_NAME = {s["name"]: s for s in SPECS}


def train_names(fold: str) -> list[str]:
    """Gallery images of a synthetic fold (MX: the gallery images of the four families)."""
    if fold == "MX":
        return [s["name"] for s in SPECS if s["role"] == "gallery"]
    return [s["name"] for s in SPECS if s["fold"] == fold and s["role"] == "gallery"]


def test_names(fold: str) -> list[str]:
    return [s["name"] for s in SPECS if s["fold"] == fold and s["role"] == "test"]


ALL_TEST = [n for f in SYNTH_FOLDS for n in test_names(f)]


def render(name: str) -> np.ndarray:
    """Draw one family member from its seed (float64, 0..255)."""
    s = BY_NAME[name]
    p = dict(s["params"])
    k = s["kind"]
    if k == "bundled":
        return load_test_image(name)
    if k in ("dead_leaves", "blobs"):
        size = p.pop("size")
        return getattr(T, k)(size, PortableRNG(s["seed"]), **p).astype(np.float64)
    if k == "fractal_noise":
        return T.fractal_noise(p["size"], p["beta"], PortableRNG(s["seed"])).astype(np.float64)
    if k == "sine_gratings":
        return T.sine_gratings(p["H"], p["W"], np.asarray(p["freqs"]))[0].astype(np.float64)
    return getattr(T, k)(**p).astype(np.float64)


def image_path(name: str) -> Path:
    return SYNTH_DIR / f"{name}.png"


def load_image(name: str) -> np.ndarray:
    """A synthetic image: the bundled test images from data/test_images, the others from data/synthetic
    (drawn from their seed when the PNG has not been written)."""
    if BY_NAME[name]["kind"] == "bundled":
        return load_test_image(name)
    path = image_path(name)
    return load_gray(path) if path.exists() else render(name)


def write_images(out: Path = SYNTH_DIR) -> list[dict]:
    """Write every generated family member to ``out`` and the manifest of all synthetic images."""
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for s in SPECS:
        if s["kind"] == "bundled":
            im = load_test_image(s["name"])
            path = "data/test_images/" + ("extended/" if s["name"] in EXTENDED_SYNTHETIC else "") + f"{s['name']}.png"
        else:
            im = render(s["name"])
            Image.fromarray(im.astype(np.uint8)).save(out / f"{s['name']}.png")
            path = f"data/synthetic/{s['name']}.png"
        rows.append({"name": s["name"], "fold": s["fold"], "family": FOLD_LABEL[s["fold"]], "role": s["role"],
                     "generator": s["kind"], "seed": "" if s["seed"] is None else s["seed"],
                     "parameters": json.dumps(s["params"]), "rows": im.shape[0], "cols": im.shape[1], "path": path})
    with open(out / "manifest.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return rows


def synthetic_fold_problem(fold: str, J: int = 30, seed: int = 7) -> tuple[Problem, list]:
    """(Y, W) of a gallery of J pairs from the gallery images of a synthetic fold, and the patch list."""
    names = train_names(fold)
    pairs, info = gallery(names, J, seed=seed, images=[load_image(n) for n in names])
    return problem_from_pairs(pairs, name=f"synthetic fold {fold}, J = {J}"), info


def image_diagnostics(a: np.ndarray, names, with_fsim: bool = False) -> list[dict]:
    """Per-image quality of wavelet zero padding with the filter of amplitudes ``a`` (synthetic images)."""
    h = amplitude_to_filter(a)
    out = []
    for n in names:
        hr = load_image(n)
        r = evaluate(hr, wzp(degrade(hr), h), with_fsim=with_fsim, with_subbands=True)
        r["image"] = n
        out.append(r)
    return out
