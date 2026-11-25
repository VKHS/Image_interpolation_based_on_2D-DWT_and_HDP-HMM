"""Portable RNG: exact MINSTD stream, transparent buffering, distribution moments."""

import numpy as np

from dwt_hdphmm.rng import MINSTD_M, PortableRNG, categorical


def test_minstd_reference_value():
    # C++ std::minstd_rand (a = 48271, seed 1): the 10000th output is 399268537
    r = PortableRNG(1)
    u = r.uniform(10000)
    assert r.state == 399268537
    assert round(u[-1] * MINSTD_M) == 399268537
    assert round(u[0] * MINSTD_M) == 48271


def test_buffering_is_transparent():
    a = PortableRNG(2022).uniform(8)
    r = PortableRNG(2022)
    b = np.concatenate([r.uniform(3), r.uniform(5)])
    np.testing.assert_array_equal(a, b)
    big = PortableRNG(5).uniform(10000)
    r = PortableRNG(5)
    parts = np.concatenate([r.uniform(1)] + [r.uniform(4999), r.uniform(5000)])
    np.testing.assert_array_equal(big, parts)


def test_uniform_range_and_mean():
    u = PortableRNG(3).uniform(200000)
    assert u.min() > 0 and u.max() < 1
    assert abs(u.mean() - 0.5) < 3e-3


def test_normal_moments():
    z = PortableRNG(4).normal(100000)
    assert abs(z.mean()) < 0.015
    assert abs(z.std() - 1.0) < 0.015


def test_gamma_moments():
    r = PortableRNG(9)
    for a in (0.3, 1.0, 2.5, 30.0):
        g = np.array([r.gamma(a) for _ in range(20000)])
        assert abs(g.mean() - a) < 0.05 * max(a, 1.0)
        assert abs(g.var() - a) < 0.12 * max(a, 1.0)


def test_dirichlet_and_beta():
    r = PortableRNG(10)
    d = np.array([r.dirichlet([1.0, 2.0, 7.0]) for _ in range(5000)])
    np.testing.assert_allclose(d.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(d.mean(axis=0), [0.1, 0.2, 0.7], atol=0.01)
    tiny = r.dirichlet(np.full(12, 1e-3))
    assert np.all(np.isfinite(tiny)) and abs(tiny.sum() - 1) < 1e-12
    b = np.array([r.beta(2.0, 6.0) for _ in range(20000)])
    assert abs(b.mean() - 0.25) < 0.01


def test_categorical_inverse_cdf():
    P = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    u = np.array([0.45, 0.99, 0.01])
    np.testing.assert_array_equal(categorical(P, u), [1, 0, 2])
