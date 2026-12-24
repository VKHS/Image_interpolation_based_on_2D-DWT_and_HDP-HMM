"""End-to-end model: training on LR-HR pairs and 2x interpolation of an LR image.

Training (Fig. 3, upper part)
    pairs -> [filter learning: HDP-HMM over the frequency-domain wavelet coefficients]
          -> learned LPF h and HPF g (QMF)
          -> [inter-scale HDP-HMM over coarse-to-fine chains with trans-band targets]

Interpolation (Fig. 3 lower part, Fig. 9)
    LR X -> 3-level 2D-DWT with (h, g) -> LH_j, HL_j, HH_j, j = 1..3
         -> trans-band computation of LH_1, HL_1, HH_1 -> level-0 shapes T
         -> inter-scale gains G -> LH_0, HL_0, HH_0 = G * T
         -> inverse 2D-DWT of (LL_0 = 2X, LH_0, HL_0, HH_0) -> HR image (2x)
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np
import scipy.io as sio
from PIL import Image

from .dwt import idwt2, wavedec2
from .filter_learning import FilterLearningConfig, FilterLearningResult, learn_filter
from .filters import half_to_full, qmf
from .hdphmm import HDPHMMState
from .imageio_utils import degrade, rgb_to_ycbcr, to_uint8_range, ycbcr_to_rgb
from .interscale import InterscaleConfig, InterscaleModel, OrientationModel, predict_details, train_interscale
from .resize import imresize
from .rng import PortableRNG
from .transband import ORIENTATIONS


@dataclass
class Config:
    seed: int = 2022
    degradation: str = "bicubic"
    filter: FilterLearningConfig = field(default_factory=FilterLearningConfig)
    interscale: InterscaleConfig = field(default_factory=InterscaleConfig)
    learn_filter: bool = True            # False -> keep the (symmetrised) Daub-8 start

    @staticmethod
    def paper() -> "Config":
        """The paper's sampling budget: 10,000 posterior samples per cycle."""
        cfg = Config()
        cfg.filter.sweeps_per_pair = 10000
        cfg.filter.final_sweeps = 10000
        return cfg

    @staticmethod
    def fast() -> "Config":
        """Small budget for smoke tests."""
        cfg = Config()
        cfg.filter.sweeps_per_pair = 10
        cfg.filter.final_sweeps = 40
        cfg.filter.lm_iters = 4
        cfg.interscale.sweeps = 20
        cfg.interscale.burn_in = 10
        cfg.interscale.thin = 5
        cfg.interscale.max_chains_per_pair = 256
        return cfg


@dataclass
class Model:
    c: np.ndarray                                 # learned half filter
    interscale: InterscaleModel
    cfg: Config
    filter_result: FilterLearningResult | None = None
    train_seconds: float = 0.0

    @property
    def h(self) -> np.ndarray:
        return half_to_full(self.c)

    @property
    def g(self) -> np.ndarray:
        return qmf(self.h)

    def decompose(self, X: np.ndarray, levels: int = 3) -> dict:
        return wavedec2(X, self.h, levels, self.cfg.interscale.mode)

    def interpolate(self, X: np.ndarray, return_parts: bool = False, Y_true: np.ndarray | None = None):
        """2x interpolation of the LR image X (float, 0..255). Returns the HR estimate (not rounded)."""
        X = np.asarray(X, dtype=np.float64)
        bands, gains, shapes = predict_details(X, self.h, self.interscale, Y_true)
        Y = idwt2(2.0 * X, bands[0], bands[1], bands[2], self.h, self.cfg.interscale.mode)
        if return_parts:
            return Y, {"bands": bands, "gains": gains, "shapes": shapes}
        return Y

    def __call__(self, X: np.ndarray) -> np.ndarray:
        return to_uint8_range(self.interpolate(X))

    # ------------------------------------------------------------------ persistence
    def to_dict(self) -> dict:
        d = {"c": self.c, "h": self.h, "g": self.g, "seed": self.cfg.seed,
             "degradation": self.cfg.degradation,
             "gain_model": self.cfg.interscale.gain_model,
             "transband_mode": self.cfg.interscale.transband_mode,
             "alignment": self.cfg.interscale.alignment}
        for name in ORIENTATIONS:
            om = self.interscale.orient[name]
            S = len(om.samples)
            K = om.samples[0].beta.size if S else 0
            d[f"{name}_mean"] = om.mean
            d[f"{name}_std"] = om.std
            d[f"{name}_const_gain"] = om.constant_gain
            if S:
                d[f"{name}_pi0"] = np.stack([s.pi0 for s in om.samples])
                d[f"{name}_Pi"] = np.stack([s.Pi for s in om.samples])
                d[f"{name}_mu"] = np.stack([s.mu for s in om.samples])
                d[f"{name}_sig2"] = np.stack([s.sig2 for s in om.samples])
                d[f"{name}_ra"] = np.stack([s.ra for s in om.samples])
            else:
                d[f"{name}_pi0"] = np.zeros((0, K))
            d[f"{name}_nsamples"] = S
        return d

    def save(self, path: str | Path) -> None:
        """Save as .mat (readable by the MATLAB implementation) or .npz."""
        path = Path(path)
        d = self.to_dict()
        if path.suffix == ".mat":
            sio.savemat(path, d)
        else:
            np.savez(path, **d)

    @staticmethod
    def pretrained() -> "Model":
        """The general-purpose model that comes with the package: 30 pairs from fourteen photographs, bicubic degradation."""
        return Model.load(Path(__file__).with_name("data") / "dwt_hdphmm_bicubic_x2.npz")

    @staticmethod
    def load(path: str | Path) -> "Model":
        path = Path(path)
        if path.suffix == ".mat":
            raw = sio.loadmat(path, squeeze_me=False)
            get = lambda k: np.asarray(raw[k])
            sval = lambda k: str(np.asarray(raw[k]).squeeze())
        else:
            raw = np.load(path, allow_pickle=False)
            get = lambda k: np.asarray(raw[k])
            sval = lambda k: str(raw[k])
        cfg = Config()
        cfg.degradation = sval("degradation")
        cfg.interscale.gain_model = sval("gain_model")
        cfg.interscale.transband_mode = sval("transband_mode")
        cfg.interscale.alignment = sval("alignment")
        orient = {}
        for name in ORIENTATIONS:
            S = int(np.asarray(get(f"{name}_nsamples")).squeeze())
            samples = []
            if S:
                pi0, Pi, mu = get(f"{name}_pi0"), get(f"{name}_Pi"), get(f"{name}_mu")
                sig2, ra = get(f"{name}_sig2"), get(f"{name}_ra")
                pi0, mu, sig2, ra = [np.atleast_2d(a) for a in (pi0, mu, sig2, ra)]
                if Pi.ndim == 2:
                    Pi = Pi[None]
                for i in range(S):
                    K = pi0.shape[1]
                    samples.append(HDPHMMState(np.full(K, 1.0 / K), pi0[i], Pi[i], mu[i], sig2[i], ra[i],
                                               np.ones(K), 1.0, 1.0))
            orient[name] = OrientationModel(np.ravel(get(f"{name}_mean")), np.ravel(get(f"{name}_std")),
                                            samples, float(np.asarray(get(f"{name}_const_gain")).squeeze()),
                                            [], [])
        return Model(np.ravel(get("c")), InterscaleModel(orient, cfg.interscale), cfg)


def interpolate_image(model: Model, im: np.ndarray) -> np.ndarray:
    """2x interpolation of a grayscale (H x W) or colour (H x W x 3) image on the 0..255 scale, any size."""
    R, C = im.shape[:2]                                                # three exact DWT levels need multiples of 8
    pad = ((0, (-R) % 8), (0, (-C) % 8)) + (((0, 0),) if im.ndim == 3 else ())
    im = np.pad(im, pad, mode="symmetric")
    if im.ndim == 2:
        out = model(im)
    else:
        ycc = rgb_to_ycbcr(im)
        chroma = [imresize(ycc[..., k], 2.0, "bicubic") for k in (1, 2)]
        out = to_uint8_range(ycbcr_to_rgb(np.stack([model.interpolate(ycc[..., 0]), *chroma], axis=-1)))
    return out[: 2 * R, : 2 * C]


def upscale(image, save_to: str | Path | None = None, model: Model | None = None) -> np.ndarray:
    """Double the size of an image with the learned filter bank.

    >>> upscale("photo.jpg", "photo_x2.png")       # from file to file
    >>> big = upscale(array)                       # (H, W) or (H, W, 3), 0 ... 255

    ``image`` is a file name, a PIL image or an array.  Colour images are interpolated in YCbCr: the luminance with the
    model, the chrominance with bicubic interpolation.  Returns the uint8 array and writes it when ``save_to`` is given.
    """
    if isinstance(image, (str, Path)):
        image = Image.open(image)
    if isinstance(image, Image.Image):
        image = image.convert("L" if image.mode in ("1", "L", "LA", "I", "I;16", "F") else "RGB")
    x = np.asarray(image, dtype=np.float64)
    if x.ndim == 3 and x.shape[2] == 4:
        x = x[..., :3]
    if x.ndim not in (2, 3) or (x.ndim == 3 and x.shape[2] != 3):
        raise ValueError(f"expected an (H, W) or (H, W, 3) image, got shape {x.shape}")
    out = interpolate_image(model or Model.pretrained(), x).astype(np.uint8)
    if save_to is not None:
        Image.fromarray(out).save(save_to)
    return out


def make_pairs(hr_images, degradation: str = "bicubic"):
    """LR-HR pairs (the "binary sets" of the paper)."""
    return [(degrade(hr, degradation), np.asarray(hr, dtype=np.float64)) for hr in hr_images]


def train(pairs, cfg: Config | None = None, verbose: bool = False) -> Model:
    """Train the filter bank and the inter-scale model on LR-HR pairs."""
    cfg = cfg or Config()
    rng = PortableRNG(cfg.seed)
    t0 = time.perf_counter()
    if cfg.learn_filter:
        if verbose:
            print(f"[1/2] filter learning on {len(pairs)} LR-HR pairs")
        fres = learn_filter(pairs, cfg.filter, rng, verbose)
        c = fres.c
    else:
        from .filters import daub8_start
        fres = None
        c = daub8_start(cfg.filter.half_length)
    if verbose:
        print("[2/2] inter-scale HDP-HMM")
    ism = train_interscale(pairs, half_to_full(c), cfg.interscale, rng, verbose)
    return Model(c, ism, cfg, fres, time.perf_counter() - t0)


def config_summary(cfg: Config) -> str:
    d = asdict(cfg)
    return json.dumps(d, indent=2, default=float)
