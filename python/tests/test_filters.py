"""Daub-8 start, symmetric filter representation and QMF relation."""

import numpy as np

from dwt_hdphmm.filters import (SQRT2, amplitude_to_half, daub8_start, daubechies_filter,
                                daubechies_magnitude, frequency_response, half_to_amplitude,
                                half_to_full, paper_grid_amplitude, qmf)


def test_daubechies8_orthonormal_and_vanishing_moments():
    h = daubechies_filter(8)
    assert h.size == 16
    np.testing.assert_allclose(h.sum(), SQRT2, atol=1e-12)
    for k in range(8):
        np.testing.assert_allclose(np.dot(h[: 16 - 2 * k], h[2 * k:]), 1.0 if k == 0 else 0.0, atol=1e-10)
    g = qmf(h)
    n = np.arange(16.0) / 15.0
    for p in range(8):                       # 8 vanishing moments (scaled index for conditioning)
        assert abs(np.dot(g, n ** p)) < 1e-9


def test_closed_form_magnitude_matches_time_domain_filter():
    h = daubechies_filter(8)
    w, H = frequency_response(h, 257)
    np.testing.assert_allclose(np.abs(H), daubechies_magnitude(w, 8), atol=1e-10)


def test_daub8_start_reproduces_the_paper_grid():
    c = daub8_start()
    A = half_to_amplitude(c)
    np.testing.assert_allclose(A, daubechies_magnitude(np.pi * np.arange(8) / 8), atol=1e-12)
    pos, full = paper_grid_amplitude(c)
    assert pos[0] == 1 and pos[-1] == 16
    np.testing.assert_allclose(full[8], SQRT2, atol=1e-12)       # DC at position 9
    assert full[0] == 0.0                                          # -pi
    np.testing.assert_allclose(full[4], 1.0, atol=1e-12)           # |H(pi/2)| = 1 (power complementarity)
    np.testing.assert_allclose(full[1:8], full[9:16][::-1], atol=1e-12)


def test_half_amplitude_roundtrip_and_symmetry():
    rng = np.random.default_rng(1)
    c = rng.normal(size=8)
    np.testing.assert_allclose(amplitude_to_half(half_to_amplitude(c)), c, atol=1e-12)
    h = half_to_full(c)
    np.testing.assert_allclose(h, h[::-1])
    w, H = frequency_response(h, 3)
    assert abs(H[-1]) < 1e-12                  # type-II: zero at pi


def test_qmf_of_symmetric_filter_is_antisymmetric_highpass():
    h = half_to_full(daub8_start())
    g = qmf(h)
    np.testing.assert_allclose(g, -g[::-1], atol=1e-15)
    assert abs(g.sum()) < 1e-12
    np.testing.assert_allclose(np.dot(g, (-1.0) ** np.arange(16)), h.sum(), atol=1e-12)
