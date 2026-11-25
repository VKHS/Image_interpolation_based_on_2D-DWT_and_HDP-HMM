"""Evaluation helpers shared by the experiment scripts and the tests."""

from __future__ import annotations

import time

import numpy as np

from .dwt import dwt2
from .filters import daub8_start, half_to_full
from .imageio_utils import to_uint8_range
from .metrics import epsnr, fsim, pool_mask, psnr, sobel_edge_mask, ssim

H_REF = half_to_full(daub8_start())   # fixed reference filter for sub-band EPSNR


def subband_epsnr_all(hr: np.ndarray, out: np.ndarray, h_ref: np.ndarray = H_REF) -> dict:
    """EPSNR of the level-0 sub-bands LH0, HL0, HH0 of an output image (Table 3 protocol).

    Both the reference and the output are decomposed with the same fixed
    filter bank so that every method (including non-wavelet ones) is measured
    identically.
    """
    _, lh_t, hl_t, hh_t = dwt2(hr, h_ref)
    _, lh_o, hl_o, hh_o = dwt2(out, h_ref)
    m = pool_mask(sobel_edge_mask(hr))
    return {"EPSNR_LH": psnr(lh_t, lh_o, mask=m), "EPSNR_HL": psnr(hl_t, hl_o, mask=m),
            "EPSNR_HH": psnr(hh_t, hh_o, mask=m)}


def evaluate(hr: np.ndarray, out: np.ndarray, with_fsim: bool = True, with_subbands: bool = True) -> dict:
    out = to_uint8_range(out)
    r = {"PSNR": psnr(hr, out), "SSIM": ssim(hr, out), "EPSNR": epsnr(hr, out)}
    if with_fsim:
        r["FSIM"] = fsim(hr, out)
    if with_subbands:
        r.update(subband_epsnr_all(hr, out))
    return r


def timed(fn, *args, repeat: int = 1):
    """Run ``fn(*args)`` and return (result, best wall time in seconds)."""
    best = np.inf
    res = None
    for _ in range(repeat):
        t0 = time.perf_counter()
        res = fn(*args)
        best = min(best, time.perf_counter() - t0)
    return res, best
