"""Image interpolation based on 2D-DWT and HDP-HMM - reference implementation
by Abdolvahab Khalili Sadaghiani of the method of the article

A. Khalili Sadaghiani and B. Forouzandeh, "Image interpolation based on 2D-DWT
and HDP-HMM", Pattern Analysis and Applications 25:361-377 (2022),
doi:10.1007/s10044-022-01057-4.

Quick start
-----------
>>> from dwt_hdphmm import Config, make_pairs, train, upscale
>>> upscale("photo.jpg", "photo_x2.png")   # 2x with the bundled model
>>> model = train(make_pairs(hr_patches), Config())
>>> hr_estimate = model(lr_image)          # 8-bit range, float64
"""

from .baselines import BASELINES
from .dwt import dwt2, idwt2, wavedec2, waverec2, wzp
from .filters import daub8_start, daubechies_filter, daubechies_magnitude, half_to_full, qmf
from .hdphmm import HDPHMM, HDPHMMConfig
from .imageio_utils import degrade, load_gray, save_gray, to_uint8_range
from .metrics import all_metrics, epsnr, fsim, psnr, ssim, subband_epsnr
from .model import Config, Model, make_pairs, train, upscale
from .rng import PortableRNG
from .transband import transband, transband_all

__version__ = "1.2.0"

__all__ = [
    "BASELINES", "Config", "HDPHMM", "HDPHMMConfig", "Model", "PortableRNG", "all_metrics",
    "daub8_start", "daubechies_filter", "daubechies_magnitude", "degrade", "dwt2", "epsnr",
    "fsim", "half_to_full", "idwt2", "load_gray", "make_pairs", "psnr", "qmf", "save_gray",
    "ssim", "subband_epsnr", "to_uint8_range", "train", "transband", "transband_all",
    "upscale", "wavedec2", "waverec2", "wzp",
]
