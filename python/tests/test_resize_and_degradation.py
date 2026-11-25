"""MATLAB-compatible imresize matrices and LR generation."""

import numpy as np

from dwt_hdphmm.imageio_utils import degrade, round_half_up
from dwt_hdphmm.resize import imresize, resize_matrix


def test_bicubic_downscale_weights_match_matlab_contributions():
    W = resize_matrix(16, 8, 0.5, "bicubic", True)
    expected = np.array([-0.0234375, -0.0703125, 0.2265625, 0.8671875,
                         0.8671875, 0.2265625, -0.0703125, -0.0234375]) / 2.0
    np.testing.assert_allclose(W[4, 5:13], expected, atol=1e-12)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-12)


def test_upscale_preserves_constants_and_border_folding():
    for m in ("nearest", "bilinear", "bicubic", "lanczos3"):
        Y = imresize(np.full((10, 12), 50.0), 2.0, m)
        assert Y.shape == (20, 24)
        np.testing.assert_allclose(Y, 50.0, atol=1e-9)
    W = resize_matrix(8, 16, 2.0, "bicubic", True)
    np.testing.assert_allclose(W.sum(axis=1), 1.0, atol=1e-12)
    assert np.argmax(W[0]) == 0 and W[0, 0] > 0.9      # folded border weights land on pixel 0


def test_degradation_models():
    rng = np.random.default_rng(3)
    hr = np.floor(rng.random((32, 32)) * 256)
    lr = degrade(hr, "average")
    np.testing.assert_allclose(lr, round_half_up(0.25 * (hr[0::2, 0::2] + hr[1::2, 0::2] +
                                                          hr[0::2, 1::2] + hr[1::2, 1::2])))
    lr = degrade(hr, "bicubic")
    assert lr.shape == (16, 16) and lr.min() >= 0 and lr.max() <= 255
    assert np.all(lr == np.round(lr))


def test_round_half_up_is_matlab_round():
    np.testing.assert_array_equal(round_half_up(np.array([0.5, 1.5, 2.5, 2.4999])), [1, 2, 3, 2])
