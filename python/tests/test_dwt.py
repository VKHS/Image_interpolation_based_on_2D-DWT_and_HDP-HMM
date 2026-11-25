"""Matrix 2D-DWT: perfect reconstruction, orientation naming, wavelet zero padding."""

import numpy as np

from dwt_hdphmm.dwt import analysis_matrix, dwt2, idwt2, wavedec2, waverec2, wzp
from dwt_hdphmm.filters import daub8_start, daubechies_filter, haar, half_to_full
from dwt_hdphmm.metrics import psnr


def test_haar_symmetric_and_db8_periodic_are_perfect_reconstruction(rand_image):
    for h, mode in ((haar(), "symmetric"), (daubechies_filter(8), "periodic")):
        rec = idwt2(*dwt2(rand_image, h, mode), h, mode)
        np.testing.assert_allclose(rec, rand_image, atol=1e-9)
        coeffs = wavedec2(rand_image[:32, :32], h, 3, mode)
        np.testing.assert_allclose(waverec2(coeffs, h, mode), rand_image[:32, :32], atol=1e-9)


def test_symmetrised_daub8_is_near_perfect_reconstruction(rand_image):
    h = half_to_full(daub8_start())
    rec = idwt2(*dwt2(rand_image, h), h)
    assert psnr(rand_image, rec) > 60.0


def test_analysis_matrix_rows_and_orthogonality():
    A = analysis_matrix(daubechies_filter(8), 32, "periodic")
    G = analysis_matrix(np.array([(-1) ** n for n in range(16)]) * daubechies_filter(8)[::-1], 32, "periodic")
    W = np.vstack([A, G])
    np.testing.assert_allclose(W @ W.T, np.eye(32), atol=1e-12)
    S = analysis_matrix(half_to_full(daub8_start()), 32, "symmetric")
    np.testing.assert_allclose(S.sum(axis=1), np.sqrt(2.0), atol=1e-12)


def test_LH_responds_to_horizontal_edges():
    X = np.zeros((32, 32))
    X[16:, :] = 100.0                         # horizontal edge
    _, LH, HL, HH = dwt2(X, half_to_full(daub8_start()))
    assert np.sum(LH ** 2) > 1e3 * max(np.sum(HL ** 2), 1e-12)
    _, LH, HL, _ = dwt2(X.T, half_to_full(daub8_start()))
    assert np.sum(HL ** 2) > 1e3 * max(np.sum(LH ** 2), 1e-12)


def test_wzp_preserves_constants_and_doubles_size():
    h = half_to_full(daub8_start())
    X = np.full((16, 24), 77.0)
    Y = wzp(X, h)
    assert Y.shape == (32, 48)
    np.testing.assert_allclose(Y, 77.0, atol=1e-9)
