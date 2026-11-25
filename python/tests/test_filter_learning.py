"""Filter learning: identifiability of the highest-PSNR filter and the HDP-HMM posterior."""

import numpy as np

from dwt_hdphmm.dwt import wzp
from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter, lm_fit, wzp_and_jacobian
from dwt_hdphmm.filters import SQRT2, amplitude_to_half, daub8_start, half_to_amplitude, half_to_full
from dwt_hdphmm.rng import PortableRNG


def true_filter():
    A = np.array([1.0, 1.02, 1.08, 1.25, 0.9, 0.15, 0.01, 0.0]) * SQRT2
    return amplitude_to_half(A)


def synthetic_pairs(n=4, size=24, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    c = true_filter()
    pairs = []
    for _ in range(n):
        X = rng.random((size, size)) * 200
        Y = wzp(X, half_to_full(c)) + noise * rng.normal(size=(2 * size, 2 * size))
        pairs.append((X, Y))
    return pairs


def test_jacobian_matches_finite_differences():
    X = np.random.default_rng(1).random((8, 10)) * 100
    c = daub8_start()
    _, J = wzp_and_jacobian(X, c)
    eps = 1e-6
    for m in (0, 3, 7):
        d = np.zeros_like(c)
        d[m] = eps
        fd = (wzp(X, half_to_full(c + d)) - wzp(X, half_to_full(c - d))).ravel() / (2 * eps)
        np.testing.assert_allclose(J[:, m], fd, atol=1e-6)


def test_lm_recovers_the_generating_filter():
    X, Y = synthetic_pairs(1)[0]
    c, sse, cov = lm_fit(X, Y, daub8_start(), n_iter=20)
    np.testing.assert_allclose(c, true_filter(), atol=1e-7)
    assert sse < 1e-8 and cov.shape == (7, 7)
    np.testing.assert_allclose(half_to_amplitude(c)[0], SQRT2, atol=1e-12)   # DC normalisation


def test_hdp_hmm_posterior_filter_is_close_to_the_truth():
    pairs = synthetic_pairs(5, noise=2.0, seed=2)
    cfg = FilterLearningConfig(sweeps_per_pair=20, final_sweeps=200, lm_iters=10)
    res = learn_filter(pairs, cfg, PortableRNG(3))
    a_true = half_to_amplitude(true_filter()) / SQRT2
    a_post = half_to_amplitude(res.c) / SQRT2
    assert np.max(np.abs(a_post - a_true)) < 0.03
    assert res.pair_estimates.shape == (5, 8) and res.posterior_amplitude.shape == (5, 8)
    assert len(res.n_states_trace) == 4 * 20 + 200
    # the two near-zero stopband bins end up tied in one state
    assert res.state_paths[0, 5] == res.state_paths[0, 6]


def test_pooled_least_squares_variant():
    pairs = synthetic_pairs(2, seed=4)
    res = learn_filter(pairs, FilterLearningConfig(use_hdp=False, lm_iters=10), PortableRNG(1))
    np.testing.assert_allclose(res.c, true_filter(), atol=1e-6)
