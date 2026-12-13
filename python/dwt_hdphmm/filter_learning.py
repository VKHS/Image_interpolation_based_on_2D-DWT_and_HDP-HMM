"""Learning the 2D-DWT filter bank with the HDP-HMM (intra-scale stage, Sect. 2-B/2-D).

Pipeline per LR-HR pair ("binary set") j, processed sequentially:

1. **Highest-PSNR filter for the pair.**  The half filter ``c`` that maximises
   the PSNR of the wavelet-zero-padding reconstruction

        Y_hat(c) = A_c^T (2 X_j) A_c          (LR image as the LL_0 sub-band)

   is found by Levenberg-Marquardt (``Y_hat`` is bilinear in ``c``; the
   Jacobian is exact).  It starts from the current posterior filter
   (Daub-8 for the first pair).
2. **Frequency-domain wavelet coefficients.**  The estimate is mapped to its
   normalised amplitude samples ``a_j = D c_j / sqrt(2)`` on the paper's grid
   (DC -> 7 pi / 8): central/passband samples are large ("blue"), marginal /
   stopband samples are small ("red").
3. **Chinese-restaurant seating** of the first pair with Eq. (7)-(10); every
   pair enters with the precision of its own (Laplace) likelihood, so a patch
   that says little about a frequency bin carries little weight there.
4. **Blocked Gibbs cycle** of the HDP-HMM over all sequences seen so far; the
   chain runs along the frequency index, so the transition matrix holds the
   blue->blue, blue->red, red->blue, red->red probabilities of Fig. 5 (and of
   any further state the nonparametric prior opens).  Tied coefficients share
   one state ("tying the coefficients of the wavelet mother function to the
   clusters of HDP-HMM", Sect. 2-A).
5. **Posterior filter.**  The posterior mean amplitude at every grid position
   (cluster means averaged over the kept sweeps) is mapped back to a symmetric
   filter - the symmetrising step that follows every sampling operation.  It
   becomes the starting point of the next pair.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np

from .dwt import analysis_matrix, wzp
from .filters import (SQRT2, amplitude_to_half, daub8_start, dct_design_matrix,
                      half_to_amplitude, half_to_full)
from .hdphmm import HDPHMM, HDPHMMConfig, two_state_assignment
from .rng import PortableRNG


def _basis(M: int, n: int, mode: str):
    out = []
    for m in range(M):
        e = np.zeros(M)
        e[m] = 1.0
        out.append(analysis_matrix(half_to_full(e), n, mode))
    return out


def wzp_and_jacobian(X: np.ndarray, c: np.ndarray, mode: str = "symmetric"):
    """Return Y_hat = A^T (2X) A and its Jacobian with respect to the half filter."""
    M = c.size
    h = half_to_full(c)
    R, C = 2 * X.shape[0], 2 * X.shape[1]
    Ar = analysis_matrix(h, R, mode)
    Ac = analysis_matrix(h, C, mode)
    X2 = 2.0 * X
    P = X2 @ Ac
    Q = Ar.T @ X2
    Yh = Ar.T @ P
    Br = _basis(M, R, mode)
    Bc = _basis(M, C, mode)
    J = np.empty((R * C, M))
    for m in range(M):
        J[:, m] = (Br[m].T @ P + Q @ Bc[m]).ravel()
    return Yh, J


def lm_fit(X: np.ndarray, Y: np.ndarray, c0: np.ndarray, n_iter: int = 8,
           mode: str = "symmetric", lam: float = 1e-3):
    """Levenberg-Marquardt: highest-PSNR half filter for one LR-HR pair.

    The search runs over the amplitude samples A_1..A_{M-1}; the DC sample is
    held at A_0 = sqrt(2) (normalised scaling filter, sum h = sqrt(2)), which
    keeps the LR image a valid LL_0 sub-band (LL_0 = 2 X).
    Returns (c, sse, covariance of the free amplitudes) where the covariance is
    the Gauss-Newton (Laplace) approximation sigma^2 (J^T J)^{-1}.
    """
    c0 = np.asarray(c0, dtype=np.float64)
    M = c0.size
    Dinv = np.linalg.inv(dct_design_matrix(M))
    A = half_to_amplitude(c0)
    A[0] = SQRT2
    to_c = lambda AA: Dinv @ AA
    c = to_c(A)
    Yh, Jc = wzp_and_jacobian(X, c, mode)
    J = Jc @ Dinv[:, 1:]
    r = (Y - Yh).ravel()
    E = float(r @ r)
    for _ in range(n_iter):
        JTJ = J.T @ J
        g = J.T @ r
        Dg = np.diag(np.diag(JTJ))
        improved = False
        for _trial in range(12):
            delta = np.linalg.solve(JTJ + lam * Dg, g)
            An = A.copy()
            An[1:] += delta
            rn = (Y - wzp(X, half_to_full(to_c(An)), mode)).ravel()
            En = float(rn @ rn)
            if En < E:
                A, E = An, En
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
        c = to_c(A)
        Yh, Jc = wzp_and_jacobian(X, c, mode)
        J = Jc @ Dinv[:, 1:]
        r = (Y - Yh).ravel()
    sigma2 = E / max(r.size - (M - 1), 1)
    cov = sigma2 * np.linalg.pinv(J.T @ J)
    return to_c(A), E, cov


@dataclass
class FilterLearningConfig:
    half_length: int = 8                 # M: 2M = 16 taps, the Daub-8 grid
    lm_iters: int = 8
    sweeps_per_pair: int = 100           # Gibbs sweeps after each new pair
    final_sweeps: int = 1000             # sweeps of the last cycle (paper: 10,000)
    burn_in_frac: float = 0.5
    hdp: HDPHMMConfig = field(default_factory=lambda: HDPHMMConfig(
        K=12, alpha=1.0, gamma=1.0, m0=0.5, k0=1e-3, a0=2.0, b0=4e-4))
    use_hdp: bool = True                 # False -> plain pooled least squares (ablation)
    precision_weights: bool = True       # fuse pairs with their Laplace precisions (False: equal weights)
    two_state_threshold: float = 0.5     # blue if normalised amplitude >= 0.5
    mode: str = "symmetric"
    engine: str = "gibbs"                # "gibbs": the sequential sampler below; any other name of
                                         # dwt_hdphmm.inference.ENGINES (exact, vb, em, beam, ...) is run
                                         # once on all pairs (docs/14_inference_engines.md)
    engine_options: dict = field(default_factory=dict)


@dataclass
class FilterLearningResult:
    c: np.ndarray                         # learned half filter
    c_start: np.ndarray                   # Daub-8 start
    pair_estimates: np.ndarray            # (J, M) highest-PSNR half filters
    pair_amplitudes: np.ndarray           # (J, M) normalised amplitude sequences
    posterior_amplitude: np.ndarray       # (J, M) posterior amplitude after each pair
    posterior_sd: np.ndarray              # (M,) posterior s.d. of the final amplitude
    state_paths: np.ndarray               # (J, M-1) final (shared) state path of bins 1..M-1
    n_states_trace: list
    loglik_trace: list
    alpha_trace: list
    gamma_trace: list
    final_state: object
    seconds: float


def learn_filter(pairs, cfg: FilterLearningConfig, rng: PortableRNG, verbose: bool = False
                 ) -> FilterLearningResult:
    """Sequential HDP-HMM learning of the wavelet filter bank from LR-HR pairs."""
    t0 = time.perf_counter()
    M = cfg.half_length
    c_start = daub8_start(M)
    a_start = half_to_amplitude(c_start) / SQRT2
    J = len(pairs)
    est = np.empty((J, M))
    amps = np.empty((J, M))
    post_amp = np.empty((J, M))

    if not cfg.use_hdp:
        # pooled least squares over all pairs: stack normal equations around the running estimate
        c = c_start.copy()
        for j, (X, Y) in enumerate(pairs):
            cj, _, _ = lm_fit(X, Y, c, cfg.lm_iters, cfg.mode)
            est[j] = cj
            amps[j] = half_to_amplitude(cj) / SQRT2
        c = _pooled_lm(pairs, est.mean(axis=0), cfg)
        post_amp[:] = half_to_amplitude(c) / SQRT2
        return FilterLearningResult(c, c_start, est, amps, post_amp, np.zeros(M),
                                    np.zeros((J, M - 1), dtype=int), [], [], [], [], None,
                                    time.perf_counter() - t0)

    if cfg.engine != "gibbs":
        return _learn_filter_engine(pairs, cfg, rng, verbose, t0)

    model = HDPHMM(cfg.hdp, rng)
    # two-state (blue / red) seed from the Daub-8 frequency-domain coefficients (bins 1..M-1;
    # the DC bin is the normalisation constraint and stays at 1)
    Y_seed = a_start[None, 1:].copy()
    z_seed = two_state_assignment(Y_seed, cfg.two_state_threshold)
    model.init_params_from_assignment(Y_seed, z_seed)
    Yseq = np.empty((0, M - 1))
    z = np.empty((0, M - 1), dtype=np.int64)
    path = z_seed[0].copy()
    c_cur = c_start.copy()
    sd = np.zeros(M)
    var = np.empty((J, M - 1))
    for j, (X, Y) in enumerate(pairs):
        cj, _, cov = lm_fit(X, Y, c_cur, cfg.lm_iters, cfg.mode)
        aj = half_to_amplitude(cj) / SQRT2
        est[j] = cj
        amps[j] = aj
        var[j] = np.maximum(np.diag(cov) / 2.0, 1e-300)      # Laplace variances of a_j (bins 1..M-1)
        if cfg.precision_weights:
            Wt = np.median(var[:j + 1]) / var[:j + 1]        # relative precisions, typical weight 1
        else:
            Wt = np.ones((j + 1, M - 1))
        if j == 0:
            # Chinese-restaurant seating (Eq. (7)-(10)) of the first pair against the two-state seed
            path = model.crp_seat(aj[1:], Y_seed, z_seed)
        else:
            path = z[0]
        Yseq = np.vstack([Yseq, aj[None, 1:]])
        n_sw = cfg.final_sweeps if j == J - 1 else cfg.sweeps_per_pair
        burn = int(cfg.burn_in_frac * n_sw)
        acc = np.zeros(M - 1)
        acc2 = np.zeros(M - 1)
        cnt = 0
        for it in range(n_sw):
            path = model.sweep_shared_collapsed(Yseq, path, Wt)
            if it >= burn:
                a_s = model.state.mu[path]
                acc += a_s
                acc2 += a_s * a_s
                cnt += 1
        a_post = np.concatenate([[1.0], acc / cnt])
        sd = np.concatenate([[0.0], np.sqrt(np.maximum(acc2 / cnt - (acc / cnt) ** 2, 0.0))])
        post_amp[j] = a_post
        z = np.repeat(path[None, :], Yseq.shape[0], axis=0)
        c_cur = amplitude_to_half(a_post * SQRT2)
        if verbose:
            print(f"  pair {j + 1:3d}/{J}: occupied states {model.log.n_states[-1]:2d}, "
                  f"alpha {model.state.alpha:.2f}, gamma {model.state.gamma:.2f}")
    return FilterLearningResult(
        c=c_cur, c_start=c_start, pair_estimates=est, pair_amplitudes=amps,
        posterior_amplitude=post_amp, posterior_sd=sd, state_paths=z,
        n_states_trace=list(model.log.n_states), loglik_trace=list(model.log.loglik),
        alpha_trace=list(model.log.alpha), gamma_trace=list(model.log.gamma),
        final_state=model.snapshot(), seconds=time.perf_counter() - t0)


def _learn_filter_engine(pairs, cfg: FilterLearningConfig, rng: PortableRNG, verbose: bool, t0: float
                         ) -> FilterLearningResult:
    """Filter learning with an alternative inference engine (docs/14_inference_engines.md).

    Every pair gets its highest-PSNR filter from the Daub-8 start; the engine then infers the
    shared frequency chain from all pairs at once, and the posterior mean amplitude defines the
    filter.  ``posterior_amplitude`` repeats the final posterior in every row.
    """
    from .inference import run
    from .inference.core import Problem
    M = cfg.half_length
    c_start = daub8_start(M)
    J = len(pairs)
    est = np.empty((J, M))
    amps = np.empty((J, M))
    var = np.empty((J, M - 1))
    for j, (X, Y) in enumerate(pairs):
        cj, _, cov = lm_fit(X, Y, c_start, cfg.lm_iters, cfg.mode)
        est[j] = cj
        amps[j] = half_to_amplitude(cj) / SQRT2
        var[j] = np.maximum(np.diag(cov) / 2.0, 1e-300)
    Wt = np.median(var) / var if cfg.precision_weights else np.ones_like(var)
    post = run(cfg.engine, Problem(amps[:, 1:], Wt, cfg.hdp, "training pairs"), rng=rng, **cfg.engine_options)
    a_post = np.concatenate([[1.0], post.amp_mean])
    if verbose:
        print(f"  engine {cfg.engine}: MAP partition {post.map_partition()} "
              f"(p = {post.weights.max():.3f}), {post.seconds:.2f} s")
    tr = post.trace or {}
    return FilterLearningResult(
        c=amplitude_to_half(a_post * SQRT2), c_start=c_start, pair_estimates=est, pair_amplitudes=amps,
        posterior_amplitude=np.repeat(a_post[None, :], J, axis=0),
        posterior_sd=np.concatenate([[0.0], post.amp_sd]),
        state_paths=np.repeat(np.array(post.map_partition())[None, :], J, axis=0),
        n_states_trace=list(tr.get("n_states", tr.get("K", []))), loglik_trace=list(tr.get("logp", tr.get("elbo", []))),
        alpha_trace=list(tr.get("alpha", [])), gamma_trace=list(tr.get("gamma", [])), final_state=post,
        seconds=time.perf_counter() - t0)


def _pooled_lm(pairs, c0, cfg: FilterLearningConfig, n_iter: int = 10):
    """Least-squares filter over all pairs jointly (ablation baseline, no Bayesian model).

    Same parameterisation as :func:`lm_fit` (free amplitudes, DC held at sqrt(2)).
    """
    M = np.asarray(c0).size
    Dinv = np.linalg.inv(dct_design_matrix(M))
    A = half_to_amplitude(np.asarray(c0, dtype=np.float64))
    A[0] = SQRT2
    lam = 1e-3

    def total(AA):
        h = half_to_full(Dinv @ AA)
        e = 0.0
        for X, Y in pairs:
            r = Y - wzp(X, h, cfg.mode)
            e += float(np.sum(r * r))
        return e

    E = total(A)
    for _ in range(n_iter):
        JTJ = np.zeros((M - 1, M - 1))
        g = np.zeros(M - 1)
        for X, Y in pairs:
            Yh, Jc = wzp_and_jacobian(X, Dinv @ A, cfg.mode)
            Jm = Jc @ Dinv[:, 1:]
            r = (Y - Yh).ravel()
            JTJ += Jm.T @ Jm
            g += Jm.T @ r
        Dg = np.diag(np.diag(JTJ))
        improved = False
        for _trial in range(12):
            An = A.copy()
            An[1:] += np.linalg.solve(JTJ + lam * Dg, g)
            En = total(An)
            if En < E:
                A, E = An, En
                lam = max(lam / 3.0, 1e-12)
                improved = True
                break
            lam *= 4.0
        if not improved:
            break
    return Dinv @ A
