"""HDP-HMM blocked Gibbs sampler: recovery on synthetic chains, CRT bounds, CRP seating."""

import numpy as np

from dwt_hdphmm.hdphmm import HDPHMM, HDPHMMConfig, two_state_assignment
from dwt_hdphmm.rng import PortableRNG


def simulate(n_seq=300, T=4, seed=0):
    """Two-state chains (blue = large, red = small) with sticky transitions."""
    rng = np.random.default_rng(seed)
    P = np.array([[0.85, 0.15], [0.10, 0.90]])
    mu = np.array([2.0, -1.0])
    z = np.empty((n_seq, T), dtype=int)
    z[:, 0] = rng.random(n_seq) < 0.5
    for t in range(1, T):
        z[:, t] = (rng.random(n_seq) < P[z[:, t - 1], 1]).astype(int)
    Y = mu[z] + 0.3 * rng.normal(size=z.shape)
    return Y, z, mu


def test_sampler_recovers_states_and_means():
    Y, z_true, mu = simulate()
    cfg = HDPHMMConfig(K=8, m0=0.0, k0=0.01, a0=2.0, b0=0.05)
    m = HDPHMM(cfg, PortableRNG(1))
    z = two_state_assignment(Y, 0.5)
    m.init_params_from_assignment(Y, z)
    for _ in range(60):
        z = m.sweep(Y)
    used = np.unique(z)
    assert 2 <= used.size <= 4                       # nonparametric: ~2 occupied states
    means = sorted(m.state.mu[k] for k in used if np.sum(z == k) > 0.05 * z.size)
    np.testing.assert_allclose([means[0], means[-1]], [-1.0, 2.0], atol=0.1)
    # states agree with the truth up to relabelling
    big = z == np.argmax([np.sum(z == k) * (m.state.mu[k] > 0.5) for k in range(cfg.K)])
    agree = np.mean(big == (z_true == 0))
    assert agree > 0.97


def test_ffbs_is_exact_for_separated_emissions():
    cfg = HDPHMMConfig(K=3)
    m = HDPHMM(cfg, PortableRNG(2))
    m.state.mu[:] = [-10.0, 0.0, 10.0]
    m.state.sig2[:] = 0.01
    Y = np.array([[-10.0, 0.0, 10.0, 10.0], [10.0, 10.0, -10.0, 0.0]])
    z = m.ffbs(m.emission_loglik(Y))
    np.testing.assert_array_equal(z, [[0, 1, 2, 2], [2, 2, 0, 1]])


def test_crt_tables_are_bounded_by_customers():
    m = HDPHMM(HDPHMMConfig(K=4), PortableRNG(3))
    n0 = np.array([5.0, 0.0, 1.0, 0.0])
    n = np.array([[3, 0, 0, 1], [0, 0, 0, 0], [7, 2, 0, 0], [0, 0, 0, 9]], dtype=float)
    tables = m.sample_tables(n0, n)
    cnt = np.vstack([n0, n])
    assert np.all(tables <= cnt) and np.all(tables[cnt > 0] >= 1) and np.all(tables[cnt == 0] == 0)


def test_crp_seating_matches_equation_9_special_case():
    # Eq. (9): with m0 = 0, k0 = 1 and unit variance the predictive mean is n*xbar/(n+1)
    cfg = HDPHMMConfig(K=4, m0=0.0, k0=1.0, a0=2.0, b0=1.0)
    m = HDPHMM(cfg, PortableRNG(4))
    m.state.sig2[:] = 1.0
    Y_old = np.array([[3.0, 3.2, 2.8]])
    z_old = np.zeros((1, 3), dtype=int)
    n, xbar = 3, 3.0
    mk = n * xbar / (n + 1)
    # a point at the predictive mean of cluster 0 is (almost surely) seated there
    z = m.crp_seat(np.array([mk]), Y_old, z_old)
    assert z[0] == 0
    # a far point opens the first empty table
    z = m.crp_seat(np.array([-40.0]), Y_old, z_old)
    assert z[0] == 1


def test_shared_path_collapsed_sweep_ties_only_indistinguishable_nodes():
    rng = np.random.default_rng(5)
    base = np.array([1.0, 1.0, 0.9, 0.2, 0.0, 0.0])
    Y = base[None, :] + 0.01 * rng.normal(size=(20, 6))
    m = HDPHMM(HDPHMMConfig(K=6, m0=0.5, k0=0.01, a0=2.0, b0=1e-4), PortableRNG(6))
    seed = two_state_assignment(Y[:1], 0.5)
    m.init_params_from_assignment(Y[:1], seed)
    path = seed[0].copy()
    for _ in range(30):
        path = m.sweep_shared_collapsed(Y, path)
    assert path[0] == path[1] and path[4] == path[5]          # equal values are tied
    assert len({path[0], path[2], path[3], path[4]}) == 4     # distinct values get their own state
    np.testing.assert_allclose(m.state.mu[path], base, atol=0.02)


def test_nig_evidence_matches_numerical_integration():
    from scipy import integrate, stats
    from dwt_hdphmm.hdphmm import nig_log_evidence
    y = np.array([0.3, 0.5, 0.1])
    m0, k0, a0, b0 = 0.2, 0.5, 2.0, 0.3

    def joint(mu, s2):
        prior = stats.invgamma.pdf(s2, a0, scale=b0) * stats.norm.pdf(mu, m0, np.sqrt(s2 / k0))
        return prior * np.prod(stats.norm.pdf(y, mu, np.sqrt(s2)))
    val, _ = integrate.dblquad(lambda mu, s2: joint(mu, s2), 1e-4, 5.0, -4.0, 4.0)
    np.testing.assert_allclose(nig_log_evidence(3, y.sum(), (y * y).sum(), m0, k0, a0, b0), np.log(val), atol=2e-3)


def test_weighted_evidence_reduces_to_unweighted_and_downweights_outliers():
    from dwt_hdphmm.hdphmm import nig_log_evidence, nig_log_evidence_w
    y = np.array([1.0, 1.02, 0.97, 1.01])
    args = (0.5, 1e-3, 2.0, 4e-4)
    np.testing.assert_allclose(nig_log_evidence_w(4, 4.0, y.sum(), (y * y).sum(), 0.0, *args),
                               nig_log_evidence(4, y.sum(), (y * y).sum(), *args), rtol=1e-12)
    # an outlier with a tiny precision weight barely changes the evidence ratio of a tight cluster
    y2 = np.append(y, 0.6)
    w = np.array([1, 1, 1, 1, 1e-4])
    tight = nig_log_evidence_w(5, w.sum(), (w * y2).sum(), (w * y2 * y2).sum(), np.log(w).sum(), *args)
    loose = nig_log_evidence(5, y2.sum(), (y2 * y2).sum(), *args)
    assert tight > loose
