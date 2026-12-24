"""Generate the golden test vectors used by the MATLAB test suite (matlab/tests/golden/*.mat).

Every MATLAB function is checked against the Python reference on fixed inputs.
Because both implementations use the same portable random number generator and
consume it in the same order, even the Gibbs sampler is compared sweep by sweep.

Run from the repository root:  python python/scripts/make_golden.py   (inference engines only:
python python/scripts/make_golden.py inference; the study of chapters 16-18 only: ... stochastic)
"""

from __future__ import annotations

import copy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import scipy.io as sio  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm import Config, degrade, train  # noqa: E402
from dwt_hdphmm.datasets import gallery  # noqa: E402
from dwt_hdphmm.dwt import analysis_matrix, dwt2, idwt2, wavedec2, wzp  # noqa: E402
from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter, lm_fit  # noqa: E402
from dwt_hdphmm.filters import (daub8_start, daubechies_filter, daubechies_magnitude, dct_design_matrix,  # noqa: E402
                                half_to_amplitude, half_to_full, haar, paper_grid_amplitude, qmf)
from dwt_hdphmm.hdphmm import HDPHMM, HDPHMMConfig, two_state_assignment  # noqa: E402
from dwt_hdphmm.interscale import InterscaleConfig, chain_observations, predict_details, train_interscale  # noqa: E402
from dwt_hdphmm.metrics import epsnr, fsim, phase_congruency, psnr, sobel_edge_mask, ssim  # noqa: E402
from dwt_hdphmm.resize import resize_matrix  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402
from dwt_hdphmm.transband import cpcf_expand, spline_matrix, transband  # noqa: E402

OUT = ROOT / "matlab" / "tests" / "golden"


ONLY: set = set()   # file names to write (empty: all), from the command line


def save(name: str, **d) -> None:
    if ONLY and name not in ONLY:
        return
    OUT.mkdir(parents=True, exist_ok=True)
    sio.savemat(OUT / f"{name}.mat", d, do_compression=True)
    print(f"wrote {name}.mat")


def state_dict(st, prefix=""):
    """A snapshot of the sampler state: copies, because the sweeps update Pi, mu, ... in place."""
    return {prefix + k: np.array(getattr(st, k), dtype=np.float64, copy=True)
            for k in ("beta", "pi0", "Pi", "mu", "sig2", "ra", "rs2", "alpha", "gamma")}


def cfg_dict(c: HDPHMMConfig):
    return {k: float(v) if not isinstance(v, bool) else bool(v) for k, v in c.__dict__.items()}


def main() -> None:
    # ------------------------------------------------------------------ RNG
    r = PortableRNG(2022)
    u = r.uniform(1000)
    nrm = r.normal(200)
    shapes = np.array([0.3, 1.0, 2.5, 30.0, 1e-3])
    lg = np.array([r.log_gamma(a) for a in shapes])
    dirv = r.dirichlet([0.5, 1.0, 2.0, 1e-3])
    bet = r.beta(2.0, 5.0)
    save("golden_rng", seed=2022, u=u, nrm=nrm, shapes=shapes, lg=lg, dirv=dirv, bet=bet,
         final_state=float(r.state), n_drawn=float(r.n_drawn))

    # -------------------------------------------------------------- filters
    c = daub8_start()
    pos, grid = paper_grid_amplitude(c)
    save("golden_filters", c_start=c, A_start=half_to_amplitude(c), h_sym=half_to_full(c), g_sym=qmf(half_to_full(c)),
         db8=daubechies_filter(8), mag=daubechies_magnitude(np.linspace(0, np.pi, 33), 8), grid=grid,
         D=dct_design_matrix(8))

    # ------------------------------------------------------------------ DWT
    rng = np.random.default_rng(11)
    X = np.floor(rng.random((32, 48)) * 256)
    hs = half_to_full(c)
    LL, LH, HL, HH = dwt2(X, hs)
    LLh, LHh, HLh, HHh = dwt2(X, haar())
    LLp, LHp, HLp, HHp = dwt2(X, daubechies_filter(8), "periodic")
    X64 = np.floor(rng.random((64, 64)) * 256)
    dec = wavedec2(X64, hs, 3)
    save("golden_dwt", X=X, LL=LL, LH=LH, HL=HL, HH=HH, LLh=LLh, LHh=LHh, HLh=HLh, HHh=HHh,
         LLp=LLp, LHp=LHp, HLp=HLp, HHp=HHp, rec=idwt2(LL, LH, HL, HH, hs),
         A32=analysis_matrix(hs, 32), P32=analysis_matrix(daubechies_filter(8), 32, "periodic"),
         X64=X64, LL3=dec["LL"], LH1=dec[1][0], HL2=dec[2][1], HH3=dec[3][2],
         Xs=X[:16, :24], wzp_out=wzp(X[:16, :24], hs))

    # --------------------------------------------------------------- resize
    hr = np.floor(rng.random((32, 32)) * 256)
    save("golden_resize", Wd=resize_matrix(16, 8, 0.5, "bicubic", True),
         Wu_bicubic=resize_matrix(8, 16, 2.0, "bicubic", True),
         Wu_nearest=resize_matrix(8, 16, 2.0, "nearest", True),
         Wu_bilinear=resize_matrix(8, 16, 2.0, "bilinear", True),
         Wu_lanczos3=resize_matrix(8, 16, 2.0, "lanczos3", True),
         hr=hr, lr_bicubic=degrade(hr, "bicubic"), lr_average=degrade(hr, "average"),
         lr_bicubic_noq=degrade(hr, "bicubic", quantize=False))

    # ------------------------------------------------------------ trans-band
    B = rng.normal(size=(8, 12)) * 10
    v = rng.normal(size=(9, 1))
    save("golden_transband", B=B, S8=spline_matrix(8), S8g=spline_matrix(8, "grid"),
         T_LH=transband(B, "LH"), T_HL=transband(B, "HL"), T_HH=transband(B, "HH"),
         T_LHg=transband(B, "LH", alignment="grid"), T_LHs=transband(B, "LH", mode="spline"),
         v=v, cp=cpcf_expand(v, 0), cpg=cpcf_expand(v, 0, "grid"))

    # -------------------------------------------------------------- metrics
    y, x = np.mgrid[0:64, 0:80]
    im1 = np.floor(128 + 60 * np.sin(x / 7.0) * np.cos(y / 9.0) + 40 * (x > 40))
    im2 = np.clip(np.floor(im1 + rng.normal(size=im1.shape) * 6), 0, 255)
    big1 = np.kron(im1, np.ones((8, 8)))[:520, :600]
    big2 = np.clip(big1 + np.kron(im2 - im1, np.ones((8, 8)))[:520, :600], 0, 255)
    save("golden_metrics", im1=im1, im2=im2, psnr=psnr(im1, im2), ssim=ssim(im1, im2), fsim=fsim(im1, im2),
         epsnr=epsnr(im1, im2), mask=sobel_edge_mask(im1).astype(np.float64), pc=phase_congruency(im1),
         big1=big1, big2=big2, fsim_big=fsim(big1, big2))

    # --------------------------------------------------------------- HDP-HMM
    g = np.random.default_rng(5)
    Y = g.normal(size=(60, 4))
    Y[:, :2] += 2.0 * (g.random((60, 1)) < 0.5)
    cfg = HDPHMMConfig(K=6, m0=0.0, k0=0.01, a0=2.0, b0=0.1)
    m = HDPHMM(cfg, PortableRNG(77))
    z0 = two_state_assignment(Y, 0.5)
    m.init_params_from_assignment(Y, z0)
    init = state_dict(m.state, "init_")
    sweeps = {}
    for it in range(3):
        z = m.sweep(Y)
        sweeps.update({f"z{it + 1}": z + 1})          # 1-based for MATLAB
        sweeps.update(state_dict(m.state, f"s{it + 1}_"))
    # leaf regression variant
    W = g.normal(size=(60, 4)) * 3
    Tt = g.normal(size=(60, 4)) * 3
    W += 0.8 * Tt
    Yl = np.hstack([Y[:, :3], np.full((60, 1), np.nan)])
    cfgl = HDPHMMConfig(K=5, m0=0.0, k0=0.01, a0=2.0, b0=0.1, leaf=True, r0=0.0, l0=1.0, c0=2.0, d0=1.0)
    ml = HDPHMM(cfgl, PortableRNG(78))
    zl = two_state_assignment(Yl[:, :3], 0.5)
    zl = np.hstack([zl, zl[:, 2:3]])
    ml.init_params_from_assignment(Yl, zl, (W, Tt))
    initl = state_dict(ml.state, "linit_")
    leafs = {}
    for it in range(2):
        z = ml.sweep(Yl, (W, Tt))
        leafs.update({f"lz{it + 1}": z + 1})
        leafs.update(state_dict(ml.state, f"l{it + 1}_"))
    # collapsed shared-path sweep
    Ys = np.array([[1.0, 1.02, 0.9, 0.3, 0.01, 0.0]]) + 0.01 * g.normal(size=(5, 6))
    cfgs = HDPHMMConfig(K=6, m0=0.5, k0=0.01, a0=2.0, b0=4e-4)
    ms = HDPHMM(cfgs, PortableRNG(79))
    seed = two_state_assignment(Ys[:1], 0.5)
    ms.init_params_from_assignment(Ys[:1], seed)
    shared = {"sinit_path": seed[0] + 1}
    shared.update(state_dict(ms.state, "sinit_"))
    path = seed[0].copy()
    for it in range(3):
        path = ms.sweep_shared_collapsed(Ys, path)
        shared[f"spath{it + 1}"] = path + 1
        shared.update(state_dict(ms.state, f"ss{it + 1}_"))
    # CRP seating and CRT tables
    mc = HDPHMM(cfgs, PortableRNG(80))
    mc.init_params_from_assignment(Ys[:1], seed)
    crp = mc.crp_seat(Ys[1], Ys[:1], seed) + 1
    mt = HDPHMM(HDPHMMConfig(K=4), PortableRNG(81))
    n0 = np.array([5.0, 0.0, 1.0, 0.0])
    nn = np.array([[3, 0, 0, 1], [0, 0, 0, 0], [7, 2, 0, 0], [0, 0, 0, 9]], dtype=float)
    tables = mt.sample_tables(n0, nn)
    save("golden_hdphmm", Y=Y, cfg=cfg_dict(cfg), z0=z0 + 1, Yl=Yl, W=W, Tt=Tt, cfgl=cfg_dict(cfgl), zl0=zl + 1,
         Ys=Ys, cfgs=cfg_dict(cfgs), crp=crp, n0=n0, nn=nn, tables=tables,
         **init, **sweeps, **initl, **leafs, **shared)

    # ----------------------------------------------------------- filter learning
    pairs = []
    gg = np.random.default_rng(9)
    for _ in range(3):
        hr = np.floor(np.clip(np.cumsum(gg.normal(size=(32, 32)) * 8, axis=1) + 128, 0, 255))
        pairs.append((degrade(hr), hr))
    c_lm, sse, cov = lm_fit(pairs[0][0], pairs[0][1], daub8_start(), 6)
    fcfg = FilterLearningConfig(sweeps_per_pair=5, final_sweeps=20, lm_iters=4)
    res = learn_filter(pairs, fcfg, PortableRNG(2022))
    save("golden_filter_learning", X1=pairs[0][0], Y1=pairs[0][1], X2=pairs[1][0], Y2=pairs[1][1],
         X3=pairs[2][0], Y3=pairs[2][1], c_lm=c_lm, sse=sse, cov=cov, c=res.c,
         post_amp=res.posterior_amplitude, est=res.pair_estimates, n_states=np.array(res.n_states_trace, float),
         alpha_trace=np.array(res.alpha_trace), gamma_trace=np.array(res.gamma_trace),
         path=res.state_paths[0] + 1)

    # ---------------------------------------------------------------- inter-scale
    icfg = InterscaleConfig(sweeps=6, burn_in=2, thin=2, max_chains_per_pair=100)
    icfg.hdp = copy.deepcopy(icfg.hdp)
    icfg.hdp.K = 6
    h = half_to_full(res.c)
    ism = train_interscale(pairs, h, icfg, PortableRNG(2023))
    d = {"h": h, "icfg_K": 6.0, "sweeps": 6.0, "burn_in": 2.0, "thin": 2.0, "max_chains": 100.0}
    for name, om in ism.orient.items():
        d[f"{name}_mean"] = om.mean
        d[f"{name}_std"] = om.std
        d[f"{name}_cg"] = om.constant_gain
        d[f"{name}_ns"] = float(len(om.samples))
        d[f"{name}_ra"] = np.stack([s.ra for s in om.samples])
        d[f"{name}_mu"] = np.stack([s.mu for s in om.samples])
        d[f"{name}_Pi"] = np.stack([s.Pi for s in om.samples])
        d[f"{name}_z"] = om.final_z + 1
    Xt = pairs[2][0]
    bands, gains, shapes = predict_details(Xt, h, ism)
    dec = wavedec2(Xt, h, 3)
    save("golden_interscale", X1=pairs[0][0], Y1=pairs[0][1], X2=pairs[1][0], Y2=pairs[1][1],
         X3=pairs[2][0], Y3=pairs[2][1], obs_LH=chain_observations(dec, 0),
         bLH=bands[0], bHL=bands[1], bHH=bands[2], gLH=gains[0], **d)

    # ------------------------------------------------------------------ pipeline
    gal, info = gallery(["camera", "brick"], 3, patch=64, seed=3)
    model = train(gal, Config.fast())
    lr = degrade(gal[0][1])
    save("golden_pipeline", gallery_r0=np.array([i[1] for i in info], float),
         gallery_c0=np.array([i[2] for i in info], float), c=model.c, out=model.interpolate(lr),
         lr=lr, hr0=gal[0][1])


def inference_golden() -> None:
    """Golden vectors of the inference engines ported to MATLAB (exact enumeration, EM, SVA)."""
    from dwt_hdphmm.inference.core import franchise_terms, log_prior_partition, set_partitions
    from dwt_hdphmm.inference.exact import ExactEnumeration
    from dwt_hdphmm.inference.optim import em_fit, sva_cost, sva_default_lambdas
    from dwt_hdphmm.inference.synthetic import FILTER_PRIOR, simulate
    W0 = np.exp(np.random.default_rng(3).normal(0.0, 0.8, size=(30, 7)))
    pb, _ = simulate("S3", 5, PortableRNG(11), W0, prior=FILTER_PRIOR)
    parts = set_partitions(7)
    lp_wl = np.array([float(log_prior_partition(franchise_terms(p), 0.7, 2.3, 12)) for p in parts])
    lp_hdp = np.array([float(log_prior_partition(franchise_terms(p), 0.7, 2.3, None)) for p in parts])
    ex = ExactEnumeration("weak-limit", "integrate", grid=41).fit(pb)
    exh = ExactEnumeration("hdp", "fixed", alpha=1.0, gamma=1.0).fit(pb)
    order = {tuple(p): i for i, p in enumerate(parts)}
    w_full = np.zeros(len(parts))
    w_full[[order[tuple(p)] for p in ex.partitions]] = ex.weights
    wh_full = np.zeros(len(parts))
    wh_full[[order[tuple(p)] for p in exh.partitions]] = exh.weights
    em = em_fit(pb, 3, PortableRNG(5))
    lam = sva_default_lambdas(pb)
    costs = np.array([sva_cost(pb, p, *lam) for p in parts])
    save("golden_inference", Y=pb.Y, W=pb.W, cfg=cfg_dict(FILTER_PRIOR), partitions=parts.astype(float),
         lp_wl=lp_wl, lp_hdp=lp_hdp, ex_weights=w_full, ex_logZ=ex.log_evidence, ex_mean=ex.amp_mean,
         ex_sd=ex.amp_sd, ex_coassign=ex.coassign, ex_alpha=np.array(ex.alpha), ex_gamma=np.array(ex.gamma),
         exh_weights=wh_full, exh_logZ=exh.log_evidence, em_trace=em["trace"], em_mu=em["mu"], em_s2=em["s2"],
         em_pi0=em["pi0"], em_A=em["A"], sva_lambda=np.array(lam), sva_costs=costs,
         sva_argmin=parts[int(np.argmin(costs))].astype(float))


def stochastic_golden() -> None:
    """Forest sampler, EM on a forest and the exact partition chain (docs/16-18) for the MATLAB counterparts."""
    from dwt_hdphmm.inference.core import Problem
    from dwt_hdphmm.inference.synthetic import FILTER_PRIOR
    from dwt_hdphmm.stochastic import chain as C
    from dwt_hdphmm.stochastic.forest import Forest, Observations, Prior
    from dwt_hdphmm.stochastic.reference import blocked_sweep, em_step
    from dwt_hdphmm.stochastic.samplers import initial_state
    r = np.random.default_rng(7)
    parent = np.array([-1, 0, 0, 0, 0, 1, 1, 2, 3, 3, -1, 10, 10, 11, 12, 13])
    y = np.round(r.normal(size=parent.size) * 1.5, 6)
    y[4] = np.nan
    t, w = np.round(r.normal(size=(parent.size, 4)), 6), np.round(r.normal(size=(parent.size, 4)), 6)
    on = np.isin(np.arange(parent.size), (5, 14, 15))
    stt, stw, sww = (np.where(on, a.sum(axis=1), np.nan) for a in (t * t, t * w, w * w))
    prior, K = Prior(), 5
    out = {"parent": parent + 1.0, "y": y, "stt": stt, "stw": stw, "sww": sww, "z0": np.arange(parent.size) % 3 + 1.0,
           "prior": {k: float(v) for k, v in prior.__dict__.items()}}
    for tag, sticky, leaf in (("blocked", False, True), ("sticky", True, False)):
        obs = Observations(Forest(parent), y, *((stt, stw, sww, 4) if leaf else ()))
        st = initial_state(obs, K, prior, np.arange(parent.size) % 3, hyper=(1.0, 0.3 if sticky else 0.0, 1.0))
        keep = {k: np.array(getattr(st, k), dtype=float, copy=True) for k in ("hyper", "beta", "pi0", "Pi", "mu", "sig2", "ra", "rs2")}
        rng, Z, ll = PortableRNG(2022), [], []
        for _ in range(20):
            ll.append(blocked_sweep(obs, st, prior, rng, sticky))
            Z.append(st.z + 1.0)
        out |= {f"{tag}_{k}": v for k, v in keep.items()}
        out |= {f"{tag}_Z": np.array(Z).T, f"{tag}_ll": np.array(ll), f"{tag}_mu_end": st.mu, f"{tag}_Pi_end": st.Pi, f"{tag}_hyper_end": st.hyper}
    obs = Observations(Forest(parent), y)
    st = initial_state(obs, 3, prior, np.arange(parent.size) % 3)
    out |= {f"em_{k}0": np.array(getattr(st, k), dtype=float, copy=True) for k in ("pi0", "Pi", "mu", "sig2")}
    q, tr = (st.pi0, st.Pi, st.mu, st.sig2), []
    for _ in range(12):
        *q, ll = em_step(obs, *q, prior)
        tr.append(ll)
    out |= {"em_pi0": q[0], "em_Pi": q[1], "em_mu": q[2], "em_sig2": q[3], "em_trace": np.array(tr)}
    # exact chain of a small gallery
    Y = np.round(np.array([1.0, 1.0, 1.02, 1.04, 0.5, 0.45, 0.4]) + 0.05 * r.normal(size=(3, 7)), 6)
    pb = Problem(Y, np.ones_like(Y), FILTER_PRIOR)
    lp = C.log_target(pb)
    ch = C.PartitionChain(lp)
    Km = ch.kernel()
    seed, top = ch.index([0, 0, 0, 0, 1, 1, 1]), int(np.argmax(ch.pi))
    f = ch.parts.max(axis=1) + 1.0
    save("golden_stochastic", **out, pc_Y=Y, pc_W=np.ones_like(Y), pc_cfg=cfg_dict(FILTER_PRIOR), pc_log_pi=lp, pc_lambda2=ch.second_systematic(),
         pc_seed=seed + 1.0, pc_top=top + 1.0, pc_hit=C.hitting_times(Km, np.arange(ch.size) == top), pc_tv=ch.tv_profile([seed], 8)[0],
         pc_row=Km[seed], pc_variance=C.asymptotic_variance(Km, ch.pi, f)[0])


if __name__ == "__main__":
    # python make_golden.py                 every golden file
    # python make_golden.py hdphmm ...      only golden_hdphmm.mat, ... (names without the golden_ prefix)
    names = sys.argv[1:]
    ONLY.update(f"golden_{n}" for n in names)
    if not names or set(names) - {"inference", "stochastic"}:
        main()
    if not names or "inference" in names:
        inference_golden()
    if not names or "stochastic" in names:
        stochastic_golden()
