"""PSNR, SSIM, FSIM and EPSNR sanity checks."""

import numpy as np
from scipy.ndimage import gaussian_filter

from dwt_hdphmm.metrics import conv2_same, epsnr, fsim, phase_congruency, psnr, sobel_edge_mask, ssim


def test_psnr_known_value():
    a = np.zeros((10, 10))
    b = np.full((10, 10), 1.0)
    np.testing.assert_allclose(psnr(a, b), 20 * np.log10(255.0))


def test_identity_and_monotonicity(smooth_image):
    x = smooth_image
    assert abs(ssim(x, x) - 1.0) < 1e-12
    assert abs(fsim(x, x) - 1.0) < 1e-12
    b1 = gaussian_filter(x, 0.8)
    b2 = gaussian_filter(x, 1.6)
    assert ssim(x, b1) > ssim(x, b2)
    assert fsim(x, b1) > fsim(x, b2)
    assert 0.0 < fsim(x, b2) < 1.0


def test_phase_congruency_peaks_on_a_step():
    im = np.zeros((64, 64))
    im[:, 32:] = 100.0
    pc = phase_congruency(im)
    assert pc.shape == im.shape
    row = pc[32]
    inner = row[8:56]                       # the periodic FFT adds a second step at the border
    assert 8 + np.argmax(inner) in (31, 32) and inner.max() > 0.6
    assert row[32] > 2.5 * row[22]


def test_edge_mask_and_epsnr():
    im = np.zeros((32, 32))
    im[:, 16:] = 200.0
    m = sobel_edge_mask(im)
    assert m[:, 15:17].all() and not m[:, :12].any()
    noisy = im + 2.0
    np.testing.assert_allclose(epsnr(im, noisy), 20 * np.log10(255.0 / 2.0))


def test_conv2_same_is_matlab_aligned():
    a = np.zeros((5, 5))
    a[0, 0] = 1.0
    out = conv2_same(a, np.ones((2, 2)) / 4)
    assert out[0, 0] == 0.25 and out[0, 1] == 0.0 and out[1, 1] == 0.0
