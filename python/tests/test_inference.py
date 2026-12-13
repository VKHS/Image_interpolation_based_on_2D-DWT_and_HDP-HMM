"""Inference engines (docs/14): exact enumeration, samplers, EM, VB, SVA, checkpoints."""

import itertools
import math

import numpy as np
import pytest
from scipy.special import gammaln

from dwt_hdphmm.hdphmm import HDPHMMConfig
from dwt_hdphmm.inference import REFERENCE, compare, run
from dwt_hdphmm.inference.core import (Problem, canonical, franchise_terms, log_prior_partition, log_stirling1,
                                       set_partitions, tv_distance)
from dwt_hdphmm.inference.hmm import coassignment_from_pairwise, ffbs, forward_backward, partition_law
from dwt_hdphmm.inference.optim import SVA, em_fit, sva_cost
from dwt_hdphmm.inference.synthetic import FILTER_PRIOR, simulate
from dwt_hdphmm.inference.variational import c_dir
from dwt_hdphmm.rng import PortableRNG


def _weights(J=30, T=7, seed=3):
    r = np.random.default_rng(seed)
    return np.exp(r.normal(0.0, 0.8, size=(J, T)))


# a prior centred on the data keeps every sampler (also the uncollapsed ones, whose new states are
# drawn from the prior) mixing fast, so that 4000 sweeps test correctness rather than mixing speed
TEST_PRIOR = HDPHMMConfig(K=12, alpha=1.0, gamma=1.0, m0=0.92, k0=0.5, a0=2.0, b0=1e-3)


@pytest.fixture(scope="module")
def ambiguous():
    """Three nearby levels observed by five pairs: a posterior spread over many partitions."""
    return simulate("S3", 5, PortableRNG(11), _weights(), prior=TEST_PRIOR)[0]


@pytest.fixture(scope="module")
def exact_refs(ambiguous):
    return {k: run(k, ambiguous) for k in ("exact", "exact-hdp", "exact-hdp-fixed")}


# ----------------------------------------------------------------------- combinatorics
def test_bell_numbers_and_stirling():
    assert [set_partitions(T).shape[0] for T in range(1, 8)] == [1, 2, 5, 15, 52, 203, 877]
    assert round(math.exp(log_stirling1(4, 2))) == 11 and round(math.exp(log_stirling1(5, 3))) == 35
    for n in range(1, 8):
        assert round(sum(math.exp(log_stirling1(n, m)) for m in range(1, n + 1))) == math.factorial(n)


@pytest.mark.parametrize("K", [12, None])
def test_partition_prior_is_normalised(K):
    for T in (4, 7):
        lp = np.array([float(log_prior_partition(franchise_terms(p), 0.7, 2.3, K)) for p in set_partitions(T)])
        assert np.exp(lp).sum() == pytest.approx(1.0, abs=1e-10)


def test_weak_limit_prior_matches_monte_carlo():
    """p(partition | alpha, gamma) of the weak limit against labelled paths with beta integrated by MC."""
    T, K, alpha, gamma = 3, 3, 1.3, 0.7
    r = np.random.default_rng(0)
    B = r.dirichlet(np.full(K, gamma / K), size=200000)
    mc = {}
    for path in itertools.product(range(K), repeat=T):
        cnt = np.zeros((K + 1, K))
        cnt[0, path[0]] += 1
        for a, b in zip(path[:-1], path[1:]):
            cnt[1 + a, b] += 1
        lp = np.zeros(B.shape[0])
        for row in cnt:
            if row.sum() > 0:
                lp += gammaln(alpha) - gammaln(alpha + row.sum()) + np.sum(
                    gammaln(alpha * B + row) - gammaln(alpha * B), axis=1)
        key = canonical(path)
        mc[key] = mc.get(key, 0.0) + np.exp(lp).mean()
    for p in set_partitions(T):
        ex = math.exp(float(log_prior_partition(franchise_terms(p), alpha, gamma, K)))
        assert mc[tuple(p)] == pytest.approx(ex, rel=0.03, abs=2e-3)


def test_weak_limit_converges_to_hdp():
    for p in set_partitions(5):
        tm = franchise_terms(p)
        a = float(log_prior_partition(tm, 1.1, 0.8, 200000))
        b = float(log_prior_partition(tm, 1.1, 0.8, None))
        assert a == pytest.approx(b, abs=1e-4)


# ------------------------------------------------------------------------------ exact
def test_exact_matches_direct_sum(ambiguous):
    post = run("exact-hdp-fixed", ambiguous)
    parts = set_partitions(ambiguous.T)
    lj = np.array([float(log_prior_partition(franchise_terms(p), 1.0, 1.0, None)) + ambiguous.partition_log_evidence(p)
                   for p in parts])
    w = np.exp(lj - lj.max())
    w /= w.sum()
    assert tv_distance(parts, w, post.partitions, post.weights) < 1e-12
    assert post.log_evidence == pytest.approx(float(lj.max() + np.log(np.exp(lj - lj.max()).sum())))


def test_exact_amplitude_moments(ambiguous, exact_refs):
    post = exact_refs["exact"]
    assert np.all(post.amp_sd > 0) and np.all(np.isfinite(post.amp_mean))
    assert np.allclose(np.diag(post.coassign), 1.0)
    assert post.n_states_pmf.sum() == pytest.approx(1.0)


# --------------------------------------------------------------------------- HMM tools
def test_partition_law_and_coassignment_match_sampling():
    r = np.random.default_rng(5)
    T, K = 5, 4
    lp0 = np.log(r.dirichlet(np.ones(K)))
    lA = np.log(r.dirichlet(np.ones(K), size=K))
    lL = r.normal(0, 1.5, size=(T, K))
    parts, w, exact = partition_law(lp0, lA, lL)
    assert exact and w.sum() == pytest.approx(1.0)
    rng = PortableRNG(9)
    cnt = {}
    for _ in range(20000):
        p, _ = ffbs(lp0, lA, lL, rng)
        key = canonical(p)
        cnt[key] = cnt.get(key, 0) + 1
    keys = list(cnt)
    assert tv_distance(np.array(keys), np.array([cnt[k] for k in keys]) / 20000, parts, w) < 0.03
    C = coassignment_from_pairwise(lp0, lA, lL)
    C2 = sum(ww * (pp[:, None] == pp[None, :]) for pp, ww in zip(parts, w))
    assert np.allclose(C, C2, atol=1e-9)
    rr, _, _ = forward_backward(lp0, lA, lL)
    assert np.allclose(rr.sum(axis=1), 1.0)


# --------------------------------------------------------------------------- samplers
@pytest.mark.parametrize("name", ["gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam", "split-merge"])
def test_samplers_reach_their_exact_target(ambiguous, exact_refs, name):
    post = run(name, ambiguous, iters=4000, burn=500, init="all distinct")
    c = compare(post, exact_refs[REFERENCE[name]])
    assert c["tv_partition"] < 0.15
    assert c["max_abs_amp_mean"] < 0.01


@pytest.mark.parametrize("name", ["gibbs-ffbs", "split-merge", "svi"])
def test_checkpoint_resume_is_bit_identical(ambiguous, tmp_path, name):
    from dwt_hdphmm.inference import make_engine
    kw = {"iters": 60} if name == "svi" else {"iters": 60, "burn": 10}
    full = make_engine(name, **kw).fit(ambiguous, rng=PortableRNG(4))
    ck = tmp_path / f"{name}.npz"
    assert make_engine(name, **kw).fit(ambiguous, rng=PortableRNG(4), checkpoint=ck, stop_after=25) is None
    resumed = make_engine(name, **kw).fit(ambiguous, rng=PortableRNG(999), checkpoint=ck, resume=True)
    for k, v in full.trace.items():
        assert np.array_equal(np.asarray(v), np.asarray(resumed.trace[k]), equal_nan=True), k
    assert np.array_equal(full.amp_mean, resumed.amp_mean)


# ------------------------------------------------------------- EM, VB, SVA: objectives
def test_em_objective_is_monotone(ambiguous):
    for K in (2, 3, 5):
        tr = em_fit(ambiguous, K, PortableRNG(K))["trace"]
        assert np.all(np.diff(tr) > -1e-8 * np.abs(tr[1:]))


def test_vb_elbo_is_monotone_and_memo_bound_holds(ambiguous, exact_refs):
    vb = run("vb", ambiguous)
    e = vb.trace["elbo"]
    assert np.all(np.diff(e) > -1e-6)
    memo = run("memo-vb", ambiguous)
    assert memo.log_evidence <= exact_refs["exact-hdp-fixed"].log_evidence + 1e-9


def test_surrogate_dirichlet_bound():
    r = np.random.default_rng(1)
    for K in (1, 3, 8):
        beta = r.dirichlet(np.ones(K + 1), size=200)
        assert np.all(c_dir(beta) >= np.sum(np.log(beta), axis=1) - 1e-12)     # alpha = 1


def test_sva_objective_decreases_to_a_local_minimum(ambiguous):
    post = SVA().fit(ambiguous)
    tr = post.trace["objective"]
    assert np.all(np.diff(tr) <= 1e-12)
    assert post.extra["objective"] >= post.extra["exact_min"] - 1e-9
    lam = post.extra["lambda"], post.extra["lambda1"], post.extra["lambda2"]
    assert sva_cost(ambiguous, post.map_partition(), *lam) == pytest.approx(post.extra["objective"])


def test_point_engines_return_a_law(ambiguous):
    for name in ("em", "hard-em", "sva", "svi"):
        post = run(name, ambiguous, **({"iters": 80} if name == "svi" else {}))
        assert post.weights.sum() == pytest.approx(1.0)
        assert post.amp_mean.shape == (7,)


# ------------------------------------------------------------------------ pipeline
def test_filter_learning_with_an_engine():
    from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter
    r = np.random.default_rng(2)
    from dwt_hdphmm.imageio_utils import degrade
    pairs = []
    for _ in range(3):
        hr = np.clip(128 + 40 * r.standard_normal((32, 32)).cumsum(axis=1) / 6, 0, 255)
        pairs.append((degrade(hr), hr))
    cfg = FilterLearningConfig(lm_iters=3, engine="exact")
    res = learn_filter(pairs, cfg, PortableRNG(1))
    assert res.c.shape == (8,) and np.all(np.isfinite(res.c))
    assert res.posterior_amplitude.shape == (3, 8) and res.posterior_amplitude[0, 0] == 1.0


def test_problem_rows_and_stats():
    Y = np.arange(14.0).reshape(2, 7) / 10
    pb = Problem(Y, np.ones((2, 7)), FILTER_PRIOR)
    assert np.allclose(pb.sw, 2.0) and np.allclose(pb.swy, Y.sum(axis=0))
    sub = pb.rows([1])
    assert sub.J == 1 and np.allclose(sub.swy, Y[1])
