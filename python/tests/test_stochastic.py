"""Tests of the stochastic-process study (docs/16-18): the C kernel, the samplers, EM, the exact partition chain,
the synthetic processes and the wavelet trees.  All seeds are fixed, so every tolerance is met or missed for good."""

import hashlib
import math
import os
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.special import gammaln, logsumexp

pytestmark = pytest.mark.skipif(not any(shutil.which(c) for c in ("cc", "gcc", "clang")), reason="needs a C compiler")

from dwt_hdphmm.inference.core import Problem  # noqa: E402
from dwt_hdphmm.inference.synthetic import FILTER_PRIOR  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402
from dwt_hdphmm.stochastic import chain as C  # noqa: E402
from dwt_hdphmm.stochastic import dynamics as D  # noqa: E402
from dwt_hdphmm.stochastic import kernel as KN  # noqa: E402
from dwt_hdphmm.stochastic import metrics as M  # noqa: E402
from dwt_hdphmm.stochastic import processes as P  # noqa: E402
from dwt_hdphmm.stochastic import reference as REF  # noqa: E402
from dwt_hdphmm.stochastic import wavelet_tree as WT  # noqa: E402
from dwt_hdphmm.stochastic.em import em_fit, em_run, random_start  # noqa: E402
from dwt_hdphmm.stochastic.exact import empirical_partition_law, exact_partition_law  # noqa: E402
from dwt_hdphmm.stochastic.forest import (Forest, Observations, Prior, Theta, expected, loglik_trees,  # noqa: E402
                                          simulate_states, smooth, viterbi)
from dwt_hdphmm.stochastic.kernel import KernelRNG  # noqa: E402
from dwt_hdphmm.stochastic.samplers import gibbs, initial_state, parallel_tempering  # noqa: E402

TREE = np.array([-1, 0, 0, 0, 0, 1, 1, 2, 3, 3, -1, 10, 10, 11])


def random_theta(K, rng, leaves=False):
    kw = dict(ra=rng.normal(K), rs2=0.5 + rng.uniform(K)) if leaves else {}
    return Theta.pack(rng.dirichlet(np.ones(K))[0], rng.dirichlet(np.ones(K), K), 2.0 * rng.normal(K), 0.3 + rng.uniform(K), **kw)


def small_problem(leaves=False, seed=3):
    """A forest of two trees with a missing value and, optionally, regression pairs at two of its leaves."""
    rng = KernelRNG(seed)
    y = 2.0 * rng.normal(TREE.size)
    y[4] = np.nan
    reg, C_ = [None] * 3, 0
    if leaves:
        t, w = rng.normal((TREE.size, 4)), rng.normal((TREE.size, 4))
        on = np.isin(np.arange(TREE.size), (5, 13))
        reg = [np.where(on, v.sum(axis=1), np.nan) for v in (t * t, t * w, w * w)]
        C_ = 4
    return Observations(Forest(TREE), y, *reg, C_), rng


def brute_force(obs, th):
    """log p(y), marginals and the best configuration by enumeration of all K^n state configurations."""
    par, n, K = obs.forest.parent, obs.n, th.K
    L = REF.node_loglik(obs, th.mu[0], th.sig2[0], th.ra[0], th.rs2[0])
    grid = np.array(np.unravel_index(np.arange(K ** n), (K,) * n)).T
    lp = L[np.arange(n), grid].sum(axis=1)
    for i in range(n):
        lp += np.log(th.pi0[0][grid[:, i]] if par[i] < 0 else th.Pi[0][grid[:, par[i]], grid[:, i]])
    ll = logsumexp(lp)
    w = np.exp(lp - ll)
    marg = np.array([[w[grid[:, i] == k].sum() for k in range(K)] for i in range(n)])
    return ll, marg, grid[np.argmax(lp)], lp.max()


# ============================================================================================ kernel
def test_elementary_functions_of_the_kernel():
    x = np.linspace(-700, 700, 20001)
    assert np.abs(KN.eval_math("exp", x) / np.exp(x) - 1).max() < 4e-16
    x = np.exp(np.linspace(-600, 600, 20001))
    assert np.abs(KN.eval_math("log", x) - np.log(x)).max() < 1.2e-13
    x = np.exp(np.linspace(-7, 12, 20001))
    assert np.abs(KN.eval_math("lgamma", x) - gammaln(x)).max() / 1e6 < 1e-14
    x = np.linspace(0, 1, 10001)
    assert np.abs(KN.eval_math("cos2pi", x) - np.cos(2 * np.pi * x)).max() < 1e-15


def _digest(library):
    """A run that uses every part of the kernel, as bytes."""
    keep, KN._LIB = KN._LIB, library
    try:
        obs, _ = small_problem(leaves=True)
        out = [gibbs(obs, s, 5, Prior(), 60, 0, 1, KernelRNG(5, i)).theta.flat for i, s in enumerate(("blocked", "single-site", "sticky", "finite"))]
        seq = Observations.sequences(KernelRNG(6).normal((2, 30)))
        out += [gibbs(seq, s, 5, Prior(), 40, 0, 1, KernelRNG(7, i)).theta.flat for i, s in enumerate(("direct", "beam"))]
        out.append(em_fit(obs, 3, Prior(), KernelRNG(8), restarts=2, max_iter=50).theta.flat)
        return b"".join(a.tobytes() for a in out)
    finally:
        KN._LIB = keep


def test_kernel_is_bit_identical_for_every_compiler_and_optimisation(tmp_path):
    base = _digest(KN.lib())
    strict = ["-std=c11", "-ffp-contract=off", "-shared", "-fPIC"]
    for i, (cc, extra) in enumerate([("gcc", ["-O0"]), ("gcc", ["-O2"]), ("clang", ["-O0"]), ("clang", ["-O3"])]):
        if shutil.which(cc):
            so = KN.compile_kernel(tmp_path / f"k{i}.so", cc, strict + extra)
            assert _digest(KN.load(so)) == base, (cc, extra)


def test_no_result_depends_on_uninitialised_memory(tmp_path):
    """The compiler fills every uninitialised variable of the kernel, and the C library all fresh memory, with a pattern."""
    base, found = _digest(KN.lib()), 0
    for cc in ("gcc", "clang"):
        for fill in ("zero", "pattern"):
            so = tmp_path / f"{cc}_{fill}.so"
            try:
                KN.compile_kernel(so, cc, ["-std=c11", "-O1", "-ffp-contract=off", f"-ftrivial-auto-var-init={fill}", "-shared", "-fPIC"])
            except (RuntimeError, OSError):                            # no such compiler, or too old for the option
                continue
            assert _digest(KN.load(so)) == base, (cc, fill)
            found += 1
    code = (f"import sys, hashlib; sys.path[:0] = [{str(Path(__file__).parent)!r}, {str(Path(__file__).parents[1])!r}]; "
            "import test_stochastic as T; print(hashlib.sha256(T._digest(T.KN.lib())).hexdigest())")
    out = [subprocess.run([sys.executable, "-c", code], env={**os.environ, "MALLOC_PERTURB_": q}, capture_output=True, text=True, check=True).stdout.strip()
           for q in ("85", "170")]
    assert set(out) == {hashlib.sha256(base).hexdigest()}
    if not found:
        pytest.skip("no compiler with -ftrivial-auto-var-init")


@pytest.mark.parametrize("leaves", [False, True])
def test_messages_against_enumeration(leaves):
    obs, rng = small_problem(leaves)
    obs = Observations(Forest(TREE[:9]), obs.y[:9], *(None if a is None else a[:9] for a in (obs.stt, obs.stw, obs.sww)), obs.C)
    th = random_theta(3, rng, leaves)
    ll, marg, best, score = brute_force(obs, th)
    s = smooth(obs, th)
    assert abs(loglik_trees(obs, th).sum() - ll) < 1e-10
    assert np.abs(s["marginals"] - marg).max() < 1e-12
    z, v = viterbi(obs, th)
    assert np.array_equal(z, best) and abs(v - score) < 1e-10
    bare = obs.without_leaves()
    f = np.array([[1.0, -2.0, 5.0]])
    assert np.allclose(expected(bare, th, f), brute_force(bare, th)[1] @ f[0], atol=1e-12)


# =========================================================================================== samplers
@pytest.mark.parametrize("sampler", ["blocked", "single-site", "sticky", "direct", "beam"])
def test_samplers_hit_the_exact_law(sampler):
    parent = [-1, 0, 1, 2, -1, 4] if sampler == "direct" else [-1, 0, 0, 1, 1, 2]
    obs = Observations(Forest(np.array(parent)), np.array([-1.1, -0.7, 0.9, 1.2, -0.8, 0.3]))
    prior, hyper = Prior(m0=0.0, k0=0.3, a0=2.0, b0=0.5), ((1.5, 0.4, 2.0) if sampler == "sticky" else None)
    parts, law, _ = exact_partition_law(obs, prior, None if sampler in ("direct", "beam") else 8, hyper=hyper)
    kw = {"hyper": hyper, "fix_hyper": True} if hyper else {}
    run = gibbs(obs, sampler, 8, prior, 120000, 0, 1, KernelRNG(17), keep_theta=False, **kw)
    freq = empirical_partition_law(run.z[200:], parts)
    assert 0.5 * np.abs(freq - law).sum() < 0.035
    assert abs(run.n_states[200:].mean() - law @ (parts.max(axis=1) + 1)) < 0.05


@pytest.mark.parametrize("sticky", [False, True])
def test_reference_sweep_follows_the_kernel(sticky):
    obs, _ = small_problem(leaves=True)
    prior, K, seed = Prior(), 5, 2022
    st = initial_state(obs, K, prior, np.arange(obs.n) % 3, hyper=(1.0, 0.3 if sticky else 0.0, 1.0))
    run = gibbs(obs, "sticky" if sticky else "blocked", K, prior, 25, 0, 1, KernelRNG(seed, kind=1), state=st.copy())
    rng = PortableRNG(seed)
    for s in range(25):
        REF.blocked_sweep(obs, st, prior, rng, sticky)
        assert np.array_equal(st.z, run.z[s]), s
    assert np.allclose(st.mu, run.theta.mu[-1], rtol=1e-12) and np.allclose(st.Pi, run.theta.Pi[-1], rtol=1e-11)


def test_tempering_keeps_the_posterior():
    obs = Observations(Forest(np.array([-1, 0, 1, 2, 3])), np.array([-1.1, -0.7, 0.9, 1.2, 1.0]))
    prior = Prior(m0=0.0, k0=0.3, a0=2.0, b0=0.5)
    parts, law, _ = exact_partition_law(obs, prior, 6)
    r = parallel_tempering(obs, [1.0, 0.4, 0.1], "blocked", 6, prior, 6000, KernelRNG(23))
    assert abs(r.cold.n_states[100:].mean() - law @ (parts.max(axis=1) + 1)) < 0.1
    assert np.all(r.swap_rate > 0.2)


# ================================================================================================ EM
def test_em_climbs_and_matches_the_reference_step():
    p = P.make("persistent")
    s = p.sample(KernelRNG(1), 2, 200)
    obs, prior = Observations.sequences(s.Y), Prior.scaled(s.Y.ravel())
    th = random_start(obs, 4, prior, KernelRNG(2))
    f = em_run(obs, th, prior, "em", 500, 1e-12)
    assert np.all(np.diff(f.trace) > -1e-8)
    step = em_run(obs, th, prior, "em", 1, 0.0).theta
    pi0, Pi, mu, s2, ll = REF.em_step(obs, th.pi0[0], th.Pi[0], th.mu[0], th.sig2[0], prior)
    assert abs(ll - loglik_trees(obs, th).sum()) < 1e-8
    for a, b in ((pi0, step.pi0[0]), (Pi, step.Pi[0]), (mu, step.mu[0]), (s2, step.sig2[0])):
        assert np.allclose(a, b, rtol=1e-10)


def test_em_rate_is_the_autocorrelation_of_gibbs():
    p = P.hmm_process("two", "", "", [0.5, 0.5], P.sticky_matrix(2, 0.9), [-1.0, 1.0], [1.0, 1.0])
    s = p.sample(KernelRNG(4), 10, 500)
    obs, pi0 = Observations.sequences(s.Y), np.array([0.5, 0.5])
    prior = Prior.scaled(obs.y)
    v = D.to_vector(em_run(obs, p.theta, prior, "em", 5000, 1e-14).theta)[0]
    for _ in range(300):
        v = D.em_map(obs, v, 2, prior, pi0)
    assert np.abs(D.score(obs, v, 2, prior, pi0)).max() < 1e-6
    rate = D.spectrum(D.em_rate_matrix(obs, v, 2, prior, pi0))[0]
    run = gibbs(obs, "finite", 2, prior, 12000, 1000, 1, KernelRNG(5), state=initial_state(obs, 2, prior, s.Z.ravel()), keep_z=False)
    assert abs(D.spectrum(D.var1_matrix(D.to_vector(run.theta)))[0] - rate) < 0.04
    H = D.observed_information(obs, v, 2, prior, pi0)
    assert np.allclose(H, H.T, atol=1e-3 * np.abs(H).max()) and np.all(np.linalg.eigvalsh(H) > 0)
    cov, inside = D.wald_covariance(H)
    assert inside and np.allclose(cov, np.linalg.inv(H), rtol=1e-8)


def test_wald_covariance_holds_unseen_transitions_fixed():
    # three states, and the data never go from the first to the third: maximum likelihood puts that transition at zero
    Pi = np.array([[0.9, 0.1, 0.0], [0.05, 0.9, 0.05], [0.05, 0.05, 0.9]])
    p = P.hmm_process("three", "", "", [0.4, 0.3, 0.3], Pi, [-6.0, 0.0, 6.0], [1.0, 1.0, 1.0])
    s = p.sample(KernelRNG(8), 5, 200)
    obs = Observations.sequences(s.Y)
    prior = Prior.scaled(obs.y)
    th = em_run(obs, p.theta, prior, "em", 5000, 1e-14).theta
    assert th.Pi[0, 0, 2] < 1e-8
    H = D.observed_information(obs, D.to_vector(th)[0], 3, prior, th.pi0[0])
    cov, inside = D.wald_covariance(H)
    assert not inside
    free = np.arange(12) != 7                                          # 3 means, 3 log variances, then the log-odds 1->2, 1->3, ...
    assert np.allclose(cov[np.ix_(free, free)], np.linalg.inv(H[np.ix_(free, free)]), rtol=1e-5, atol=1e-9)
    assert np.abs(cov[7]).max() < 1e-6


# =================================================================================== partition chain
@pytest.fixture(scope="module")
def chain7():
    rng = np.random.default_rng(5)
    Y = np.array([1.0, 1.0, 1.02, 1.04, 0.5, 0.45, 0.4]) + 0.05 * rng.normal(size=(3, 7))
    return C.PartitionChain(C.log_target(Problem(Y, np.ones_like(Y), FILTER_PRIOR)))


def test_partition_chain_is_stationary_and_its_updates_reversible(chain7):
    K = chain7.kernel()
    assert np.allclose(K.sum(axis=1), 1) and np.abs(chain7.pi @ K - chain7.pi).max() < 1e-14
    F = chain7.pi[:, None] * chain7.kernel("palindromic")
    assert np.abs(F - F.T).max() < 1e-14
    ev = chain7.random_scan_eigenvalues()
    assert abs(ev[0] - 1) < 1e-10 and ev[-1] > -1e-10 and abs(chain7.second_random() - ev[1]) < 1e-8
    top = np.sort(np.abs(np.linalg.eigvals(K)))[::-1]
    assert abs(chain7.second_systematic() - top[1]) < 1e-6
    Q, S = C.split_merge(chain7)
    F = (chain7.pi[:, None] * Q.toarray())
    assert np.abs(F - F.T).max() < 1e-14 and np.abs(np.asarray(Q.sum(axis=1)) - 1).max() < 1e-12


def test_partition_chain_functionals(chain7):
    K, pi = chain7.kernel(), chain7.pi
    f = chain7.parts.max(axis=1) + 1.0
    acf = C.autocorrelation(K, pi, f, 400)
    var = pi @ (f - pi @ f) ** 2
    assert abs(C.asymptotic_variance(K, pi, f)[0] / var - (1 + 2 * acf[1:].sum())) < 1e-6
    top = np.arange(pi.size) == np.argmax(pi)
    h = C.hitting_times(K, top)
    assert np.allclose(h[~top], 1 + (K @ h)[~top]) and h[top][0] == 0
    tv = chain7.tv_profile([0, 876], 30)
    assert np.all(np.diff(tv, axis=1) < 1e-12)
    t = chain7.mixing_time(0.1)
    worst = lambda s: 0.5 * np.abs(np.linalg.matrix_power(K, s) - pi).sum(axis=1).max()
    assert worst(t) <= 0.1 and (t == 1 or worst(t - 1) > 0.1)
    end, sweeps = C.coordinate_ascent(chain7, count=True)
    assert np.all(pi[end] >= pi) and sweeps.min() == 1
    uni = np.full(pi.size, 1 / pi.size)
    assert 0.5 * np.abs(C.annealing_law(chain7.log_pi, np.ones(400), uni) - pi).sum() < 1e-6


# ======================================================================================== processes
def test_process_likelihoods_against_enumeration():
    """Semi-Markov, autoregressive and drifting processes: exact likelihood of five steps by summation over the paths."""
    T, K = 5, 3
    Z = np.array(np.unravel_index(np.arange(K ** T), (K,) * T)).T
    ar, dr = P.arnoise(), P.drift()
    y = np.array([[-2.5, -3.1, 0.4, 0.2, 2.7]])
    mu, A, phi = np.array([-3.0, 0.0, 3.0]), P.sticky_matrix(3, 0.98), 0.7
    x = y - mu[Z]
    s = math.sqrt(1 - phi ** 2)
    norm = lambda r, sd: -0.5 * math.log(2 * math.pi) - math.log(sd) - 0.5 * (r / sd) ** 2
    lp = -math.log(3) + norm(x[:, 0], 1.0) + sum(np.log(A[Z[:, t - 1], Z[:, t]]) + norm(x[:, t] - phi * x[:, t - 1], s) for t in range(1, T))
    ll, G = ar.exact(y)
    assert abs(ll[0] - logsumexp(lp)) < 1e-10 and np.allclose(G.sum(axis=2), 1)
    mu2, stay = np.array([-2.0, 0.0, 2.0]), np.linspace(0.99, 0.60, T - 1)
    lp = -math.log(3) + norm(y - mu2[Z], 1.0).sum(axis=1)
    lp = lp + sum(np.log(P.sticky_matrix(3, stay[t - 1])[Z[:, t - 1], Z[:, t]]) for t in range(1, T))
    assert abs(dr.exact(y)[0][0] - logsumexp(lp)) < 1e-10
    # semi-Markov with short dwell times: enumerate the segmentations of the path
    sm = P.semimarkov(rate=2.0)
    d = np.arange(60)
    pd = np.exp(d * math.log(2.0) - 2.0 - gammaln(d + 1))
    pd /= pd.sum()
    tail = 1.0 - np.concatenate([[0.0], np.cumsum(pd)])                # P(dwell > d)
    total = []
    for z in Z:
        cut = [0] + [t for t in range(1, T) if z[t] != z[t - 1]] + [T]
        L = np.diff(cut)
        lp = -math.log(3) - math.log(2) * (len(L) - 1) + np.log(pd[L[:-1] - 1]).sum() + math.log(tail[L[-1] - 1])
        total.append(lp + norm(y[0] - mu2[z], 1.0).sum())
    assert abs(sm.exact(y)[0][0] - logsumexp(total)) < 1e-9


@pytest.mark.parametrize("key", list(P.PROCESSES))
def test_processes_know_their_own_law(key):
    """The true process predicts its own data better than a Gaussian fitted to them, and its posterior is calibrated."""
    p = P.make(key, KernelRNG(3))
    s = p.sample(KernelRNG(4))
    assert s.Y.shape == (p.N, p.T) and np.allclose(s.marginals.sum(axis=2), 1, atol=1e-9)
    white = -0.5 * s.Y.size * (np.log(2 * np.pi * s.Y.var()) + 1)
    assert s.loglik.sum() > white
    top, hit = s.marginals.max(axis=2), s.marginals.argmax(axis=2) == s.Z
    assert abs(top.mean() - hit.mean()) < 0.025


def test_model_autocorrelation_and_losses():
    p = P.make("cyclic")
    s = p.sample(KernelRNG(9), 40, 2000)
    assert np.abs(P.model_acf(p.theta, 12)[0] - P.sample_acf(s.Y, 12)).max() < 0.03
    obs = Observations.sequences(s.Y)
    assert abs(M.predictive_loss(obs, p.theta) + s.loglik.sum() / obs.n) < 1e-10
    two = Theta(p.K, np.vstack([p.theta.flat, p.theta.flat + 1e-3]))
    mix, one = M.predictive_losses(obs, two)
    assert mix <= one
    z = s.Z.ravel()
    assert M.matched_error(z, (z + 1) % 4) == 0 and M.purity_error(z, z * 0) > 0.5


# ==================================================================================== wavelet trees
def _tree_process():
    lev = {o: np.array([[4.0, 1.5], [3.0, 1.5], [2.0, 1.5]]) for o in ("LH", "HL", "HH")}
    return WT.TreeProcess(np.array([0.5, 0.5]), np.array([[0.95, 0.05], [0.15, 0.85]]), np.array([-0.8, 0.9]), np.array([0.4, 0.5]),
                          np.array([0.0, 1.0]), np.array([0.5, 4.0]), lev)


def test_wavelet_tree_sample_is_an_exact_draw_of_the_model():
    from dwt_hdphmm.filters import daubechies_filter
    h, p, rng = daubechies_filter(8), _tree_process(), KernelRNG(31)
    s = p.sample(32, h, WT.base_band(32, rng), rng)
    b = WT.image_bands(s.X, h, s.Y, "periodic")["LH"]
    g = p.gain[s.states["LH"][0]]
    k = np.repeat(np.repeat(s.states["LH"][0], 2, 0), 2, 1)
    r = (b.W - WT.upsample_parent(g) * b.T) / p.noise[k]
    assert abs(r.std() - 1) < 0.08 and abs(r.mean()) < 0.08              # residual of the true regression
    truth = {o: p.gain[s.states[o][0]] for o in ("LH", "HL", "HH")}
    bands = WT.image_bands(s.X, h, s.Y, "periodic")
    err = lambda G: np.mean((WT.interpolate(s.X, h, G, bands, "periodic") - s.Y) ** 2)
    zero = {o: 0.0 * v for o, v in truth.items()}
    bayes = {o: WT.gain_map(bands[o], p.level[o], p.theta(), "tree") for o in truth}
    assert err(truth) < err(bayes) < err(zero)


def test_tree_layout_and_detail_loss():
    lay = WT.tree_layout([(4, 4), (8, 4)])
    par = lay.forest.parent
    assert np.count_nonzero(par < 0) == 1 + 2 and lay.forest.n == (1 + 4 + 16 + 16) + (2 + 8 + 32 + 32)
    kids = np.bincount(par[par >= 0], minlength=lay.forest.n)
    assert np.all(kids[lay.i3[0]] == 4) and np.all(kids[lay.i1[1]] == 1) and np.all(kids[lay.leaf[0]] == 0)
    assert par[lay.i1[1][5, 2]] == lay.i2[1][2, 1] and par[lay.leaf[1][5, 2]] == lay.i1[1][5, 2]
    # one level-3 coefficient, two states: the loss of the details is a ratio of two enumerations
    rng = KernelRNG(8)
    b = WT.Bands(rng.normal((1, 1)), rng.normal((2, 2)), rng.normal((4, 4)), rng.normal((8, 8)), rng.normal((8, 8)))
    std, th = np.array([[0.0, 1.0]] * 3), random_theta(2, rng, leaves=True)
    obs = WT.tree_data([b], std)[0]
    direct = -(loglik_trees(obs, th).sum() - loglik_trees(obs.without_leaves(), th).sum()) / 64
    assert abs(WT.detail_loss([b], std, th, "tree") - direct) < 1e-12
    # with one state the forests agree and every coefficient is N(gain t, s^2)
    one = Theta.pack([1.0], [[1.0]], [0.0], [1.0], [0.3], [2.0])
    w = -np.mean(-0.5 * np.log(2 * np.pi * 2.0) - (b.W - 0.3 * b.T) ** 2 / 4.0)
    for f in ("tree", "chains"):
        assert abs(WT.detail_loss([b], std, one, f) - w) < 1e-6          # the regressors are rounded to 1e-6
        assert np.allclose(WT.gain_map(b, std, one, f), 0.3)
        assert np.allclose(WT.spread_map(b, std, one, f), np.sqrt(0.09 * b.T ** 2 + 2.0))


def test_simulated_states_follow_the_transition_matrix():
    A = np.array([[0.9, 0.1], [0.3, 0.7]])
    f = Forest.sequences(50, 400)
    z = simulate_states(f, np.array([0.75, 0.25]), A, KernelRNG(12))
    ch = f.parent >= 0
    n = np.bincount(2 * z[f.parent[ch]] + z[ch], minlength=4).reshape(2, 2)
    assert np.abs(n / n.sum(axis=1, keepdims=True) - A).max() < 0.02
