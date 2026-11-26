"""Side examples of docs/10-13: Gibbs sampling, Dirichlet processes, wavelets, effect measurements."""

import numpy as np
import pytest

from dwt_hdphmm import BASELINES, wzp
from dwt_hdphmm.datasets import EXTENDED, image_path, load_test_image
from dwt_hdphmm.diagnostics import autocorr
from dwt_hdphmm.examples import dp as D
from dwt_hdphmm.examples import effects as E
from dwt_hdphmm.examples import gibbs as G
from dwt_hdphmm.examples import targets as T
from dwt_hdphmm.examples import wavelets as W
from dwt_hdphmm import degrade
from dwt_hdphmm.filters import SQRT2, daub8_start, daubechies_filter, half_to_amplitude, half_to_full, haar, qmf
from dwt_hdphmm.rng import PortableRNG


# --------------------------------------------------------------------------- Gibbs
def test_bivariate_gibbs_is_ar1_with_coefficient_rho_squared():
    rho = 0.9
    d, path = G.gibbs_bivariate_normal(rho, 20000, PortableRNG(3))
    assert path.shape == (40001, 2) and d.shape == (20001, 2)
    ac = autocorr(d[1000:, 0], 3)
    np.testing.assert_allclose(ac[1:], rho ** (2 * np.arange(1, 4)), atol=0.03)
    assert abs(d[1000:, 0].std() - 1.0) < 0.1


def test_gmm_gibbs_recovers_separated_components():
    y, _ = G.simulate_mixture(400, [0.4, 0.6], [-2.0, 2.0], [0.8, 0.8], PortableRNG(5))
    tr = G.gmm_gibbs(y, 2, 300, PortableRNG(6), init_means=[-2.0, 2.0])
    mu = np.sort(tr["mu"][100:].mean(axis=0))
    np.testing.assert_allclose(mu, [-2.0, 2.0], atol=0.2)


def test_label_errors():
    zt = np.array([0, 0, 1, 1, 2, 2])
    assert G.matched_hamming(zt, np.array([2, 2, 0, 0, 1, 1])) == 0.0      # relabelled
    assert G.purity_error(zt, np.array([0, 3, 1, 1, 2, 2])) == 0.0         # split state
    assert G.matched_hamming(zt, np.array([0, 3, 1, 1, 2, 2])) == pytest.approx(1 / 6)


# ------------------------------------------------------------------- Dirichlet processes
def test_stick_breaking_weights():
    w = D.stick_breaking(2.0, 200, PortableRNG(1))
    assert np.all(w >= 0) and w.sum() <= 1.0 + 1e-12 and w.sum() > 0.999
    rng = PortableRNG(100)       # one stream: consecutive seeds give nearly equal first draws
    W_ = np.array([D.stick_breaking(2.0, 10, rng) for _ in range(800)])
    np.testing.assert_allclose(W_.mean(axis=0)[:4], D.expected_stick_weights(2.0, 4), atol=0.03)


def test_crp_table_count_matches_expectation():
    n, alpha = 200, 3.0
    rng = PortableRNG(10)
    K = [D.crp(n, alpha, rng)[1][-1] for _ in range(300)]
    assert abs(np.mean(K) - D.expected_tables(n, alpha)[-1]) < 0.6


def test_crt_pmf_is_a_distribution_with_the_right_mean():
    for n, a in ((1, 0.5), (10, 1.0), (50, 10.0)):
        p = D.crt_pmf(n, a)
        assert p.shape == (n + 1,) and p[0] == 0.0 and np.all(p >= 0)
        np.testing.assert_allclose(p.sum(), 1.0, atol=1e-12)
        np.testing.assert_allclose(np.arange(n + 1) @ p, sum(a / (a + i) for i in range(n)), atol=1e-9)
    np.testing.assert_allclose(D.crt_pmf(1, 0.5), [0.0, 1.0])
    rng = PortableRNG(7)
    draws = [D.crt_sample(30, 2.0, rng) for _ in range(3000)]
    np.testing.assert_allclose(np.mean(draws), np.arange(31) @ D.crt_pmf(30, 2.0), atol=0.15)


def test_hdp_groups_share_the_atoms_of_g0():
    theta, beta, pis = D.hdp_draws(5.0, 8.0, 3, 80, PortableRNG(61))
    assert theta.shape == (80,) and pis.shape == (3, 80)
    np.testing.assert_allclose(beta.sum(), 1.0)
    np.testing.assert_allclose(pis.sum(axis=1), 1.0)


def test_weak_limit_prior_and_hdp_hmm_prior():
    b = D.weak_limit_weights(3.0, 12, PortableRNG(83))
    np.testing.assert_allclose(b.sum(), 1.0)
    beta, Pi = D.hdp_hmm_prior_transitions(20.0, 1.0, 12, PortableRNG(101))
    np.testing.assert_allclose(Pi.sum(axis=1), 1.0)
    assert np.abs(Pi - beta).sum(axis=1).mean() < 1.0      # large alpha: rows follow beta


# ------------------------------------------------------------------------------ wavelets
def test_cascade_haar_and_daubechies():
    t, phi, psi = W.cascade(haar(), 6)
    np.testing.assert_allclose(phi[t < 1], 1.0, atol=1e-12)
    np.testing.assert_allclose(psi[t < 0.5], 1.0, atol=1e-12)
    np.testing.assert_allclose(psi[(t >= 0.5) & (t < 1)], -1.0, atol=1e-12)
    for h in (daubechies_filter(4), half_to_full(daub8_start())):
        t, phi, psi = W.cascade(h, 8)
        dt = t[1] - t[0]
        np.testing.assert_allclose(phi.sum() * dt, 1.0, atol=1e-6)      # integral of phi = 1
        assert abs(psi.sum() * dt) < 1e-6                              # integral of psi = 0


def test_vanishing_moments_and_bank_transfer():
    m = W.vanishing_moments(qmf(daubechies_filter(4)), 5)
    assert np.all(np.abs(m[:4]) < 1e-9) and abs(m[4]) > 1e-6          # Daub-4: four vanishing moments
    w, Tr, A = W.filter_bank_transfer(daubechies_filter(8))
    np.testing.assert_allclose(Tr, 1.0, atol=1e-10)
    assert A.max() < 1e-12
    w, Tr, A = W.filter_bank_transfer(half_to_full(daub8_start()))
    assert A.max() < 1e-12                                              # QMF: alias-free for any h


def test_multilevel_1d_decomposition_shapes():
    x = W.test_signal(1024)
    a, ds = W.wavedec1(x, haar(), 4)
    assert a.size == 64 and [d.size for d in ds] == [512, 256, 128, 64]
    # Haar is orthonormal in symmetric mode: energy is preserved
    np.testing.assert_allclose(np.sum(a ** 2) + sum(np.sum(d ** 2) for d in ds), np.sum(x ** 2), rtol=1e-10)


def test_design_from_amplitudes_round_trip_and_kernel():
    a = half_to_amplitude(daub8_start()) / SQRT2
    np.testing.assert_allclose(W.design_from_amplitudes(a), half_to_full(daub8_start()), atol=1e-12)
    d, k = W.wzp_kernel(half_to_full(daub8_start()))
    np.testing.assert_allclose(d[[0, -1]], [-3.75, 3.75])
    # each output phase sums to one (DC gain 1 of the interpolator)
    np.testing.assert_allclose([k[0::2].sum(), k[1::2].sum()], [1.0, 1.0], atol=1e-12)
    np.testing.assert_allclose(W.keys_kernel(np.array([0.0, 1.0, 2.0])), [1.0, 0.0, 0.0])


def test_wzp_evaluator_matches_direct_wzp():
    from dwt_hdphmm.metrics import psnr
    rng = np.random.default_rng(0)
    pairs = [(rng.random((16, 16)) * 255, rng.random((32, 32)) * 255) for _ in range(2)]
    ev = W.WZPEvaluator(pairs)
    c = daub8_start()
    direct = np.mean([psnr(Y, wzp(X, half_to_full(c))) for X, Y in pairs])
    np.testing.assert_allclose(ev.mean_psnr(c), direct, atol=1e-9)


# ------------------------------------------------------------------- targets and effects
def test_targets_shapes_and_range():
    assert T.slanted_edge(64).shape == (64, 64)
    g, freqs, groups = T.sine_gratings(64, 128)
    assert g.shape == (64, 128) and len(freqs) == len(groups)
    for im in (T.slanted_edge(64), g, T.rotated_checkerboard(64), T.shepp_logan(64, ss=2)):
        assert im.min() >= 0 and im.max() <= 255


def test_extended_images_are_bundled():
    for name in EXTENDED:
        assert image_path(name).exists(), name
        im = load_test_image(name)
        assert im.shape[0] % 16 == 0 and im.shape[1] % 16 == 0


def test_mtf_of_the_hr_edge_and_of_bicubic():
    hr = T.slanted_edge(128).astype(float)
    f, m = E.mtf_slanted_edge(hr)
    assert m[0] == pytest.approx(1.0)
    m50_hr = E.mtf50(f, m)
    fb, mb = E.mtf_slanted_edge(BASELINES["bicubic"](degrade(hr)))
    assert E.mtf50(fb, mb) < m50_hr                    # down-sampling + bicubic blurs


def test_ramp_reproduction_and_noise_gain():
    e0, e1, emax = E.ramp_reproduction_error(BASELINES["bicubic"])
    assert emax < 1e-9                                  # Keys reproduces polynomials of degree <= 2
    e0, e1, emax = E.ramp_reproduction_error(lambda a: wzp(a, half_to_full(daub8_start())))
    assert emax > 1e-3 and np.sign(e0) == -np.sign(e1)  # one vanishing moment: alternating error
    g_bic = E.white_noise_gain(BASELINES["bicubic"], n=96, margin=16)
    g_start = E.white_noise_gain(lambda a: wzp(a, half_to_full(daub8_start())), n=96, margin=16)
    assert 0.55 < g_bic < 0.75 and 0.9 < g_start < 1.1
