"""Wavelet-tree stages of run_stochastic.py (docs/18).

trees       stage 5: synthetic wavelet trees with known states and gains.  Ten sets of 16 training pairs, nested
            galleries of J = 1, 2, 4, 8, 16 pairs, two test images each; every learner against the exact bounds
images      stage 6: (a) the level-0 coefficients of 42 test images predicted by hidden Markov trees and chains trained
            by Gibbs sampling and by EM, (b) the complete method with every combination
galleries   stage 6: the filter learner on nested galleries of J = 1 ... 16 pairs, ten galleries per fold, ten folds

Run them through run_stochastic.py, which passes the number of processes and the --quick switch on.
"""

from __future__ import annotations

import time

import numpy as np
import pandas as pd

from dwt_hdphmm import BASELINES, degrade, wzp
from dwt_hdphmm.datasets import EXTENDED, gallery, load_test_image, training_images_for
from dwt_hdphmm.evaluation import evaluate, timed
from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter
from dwt_hdphmm.filters import daubechies_filter, half_to_full
from dwt_hdphmm.imageio_utils import to_uint8_range
from dwt_hdphmm.inference import run
from dwt_hdphmm.inference import synthetic_images as SI
from dwt_hdphmm.inference.core import Problem, partition_label
from dwt_hdphmm.inference.pilot import PILOT_FOLDS, amplitude_to_filter, problem_from_pairs, test_images
from dwt_hdphmm.metrics import psnr
from dwt_hdphmm.rng import PortableRNG
from dwt_hdphmm.stochastic import wavelet_tree as WT
from dwt_hdphmm.stochastic.em import criterion, em_fit
from dwt_hdphmm.stochastic.forest import Prior
from dwt_hdphmm.stochastic.kernel import KernelRNG
from dwt_hdphmm.stochastic.samplers import gibbs
from dwt_hdphmm.transband import ORIENTATIONS

import run_stochastic as R

PRIOR = Prior(m0=0.0, k0=0.01, a0=2.0, b0=0.05, r0=0.0, l0=1.0, c0=2.0, d0=1.0)      # as interscale.InterscaleConfig
K_MAX = 12
SWEEPS = dict(sweeps=600, burn=300, thin=10)


# ================================================================================ learning one orientation
LEARNERS = {"chains, Gibbs": ("chains", "gibbs"), "tree, Gibbs": ("tree", "gibbs"),
            "chains, EM + BIC": ("chains", "bic"), "tree, EM + BIC": ("tree", "bic"),
            "chains, EM two states": ("chains", 2), "tree, EM two states": ("tree", 2)}


def learn(bands, std, forest: str, how, rng: KernelRNG, Ks=range(1, K_MAX + 1), restarts: int = 5, max_iter: int = 500):
    """Parameter sets of one hidden Markov model on trees or chains -> (Theta, states in use, seconds).

    ``how``: "gibbs" (HDP, truncation 12), "gibbs24" (truncation 24), "bic" (EM, number of states by BIC: ``Ks`` is
    walked through until three values in a row bring no improvement) or the number of states of an EM fit.
    """
    obs = WT.tree_data(bands, std)[0] if forest == "tree" else WT.chain_data(bands, std)
    t0 = time.perf_counter()
    if str(how).startswith("gibbs"):
        r = gibbs(obs, "blocked", int(how[5:] or K_MAX), PRIOR, SWEEPS["sweeps"], SWEEPS["burn"], SWEEPS["thin"], rng, keep_z=False)
        return r.theta, float(r.n_states_1pct[SWEEPS["burn"]:].mean()), time.perf_counter() - t0
    kw = dict(restarts=restarts, max_iter=max_iter, tol=1e-6)
    if how != "bic":
        f = em_fit(obs, how, PRIOR, rng, **kw)
        return f.theta, float(f.K), time.perf_counter() - t0
    best, score, worse = None, np.inf, 0
    for K in Ks:
        f = em_fit(obs, K, PRIOR, rng, **kw)
        c = criterion(f, obs)
        if c < score:
            best, score, worse = f, c, 0
        else:
            worse += 1
            if worse == 3:
                break
    return best.theta, float(best.K), time.perf_counter() - t0


# ======================================================================================= stage 5
# Three states with the transition matrix, means and spreads of a tree fitted to the natural gallery (rounded; the
# large state is narrowed and the levels lowered so that the images stay in the grey scale).  Gains and noise are set
# by hand: in photographs no state has a gain (stage 6), and a learner of gains has to be tested where there are some.
LEVEL = {"LH": np.array([[4.4, 1.9], [3.2, 1.9], [2.0, 1.6]]), "HL": np.array([[4.4, 1.9], [3.2, 1.9], [2.0, 1.6]]),
         "HH": np.array([[4.0, 1.8], [2.7, 1.7], [1.4, 1.2]])}
TRUTH = WT.TreeProcess(pi0=np.full(3, 1 / 3), Pi=np.array([[0.97, 0.03, 0.0], [0.08, 0.90, 0.02], [0.0, 0.16, 0.84]]),
                       mu=np.array([-0.9, 0.1, 1.1]), sd=np.array([0.4, 0.6, 0.6]), gain=np.array([0.0, 0.6, 1.2]),
                       noise=np.array([0.8, 4.0, 10.0]), level=LEVEL)
TREE_J = [1, 2, 4, 8, 16]
TREE_LEARNERS = {**LEARNERS, "tree, EM true K": ("tree", 3), "chains, EM true K": ("chains", 3)}


def _trees(task):
    j, rep = task
    J, h, mode = TREE_J[j], daubechies_filter(8), "periodic"
    rng = KernelRNG(20, R.stream(rep))                                 # the galleries of all sizes are nested
    pairs = [TRUTH.sample(64, h, WT.base_band(64, rng), rng, mode) for _ in range(max(TREE_J))][:J]
    tests = [TRUTH.sample(128, h, WT.base_band(128, rng), rng, mode) for _ in range(2)]
    B = [WT.image_bands(s.X, h, s.Y, mode) for s in pairs]
    Bt = [WT.image_bands(s.X, h, s.Y, mode) for s in tests]
    std = {o: WT.standardisation([b[o] for b in B]) for o in ORIENTATIONS}
    G, loss, info = {}, {}, {}
    true_gain = [{o: TRUTH.gain[s.states[o][0]] for o in ORIENTATIONS} for s in tests]
    G["true states"] = true_gain
    G["no details"] = [{o: np.zeros_like(b[o].y1) for o in ORIENTATIONS} for b in Bt]
    c = {o: sum(np.sum(b[o].T * b[o].W) for b in B) / sum(np.sum(b[o].T ** 2) for b in B) for o in ORIENTATIONS}
    G["constant gain"] = [{o: np.full_like(b[o].y1, c[o]) for o in ORIENTATIONS} for b in Bt]
    for f in ("tree", "chains"):
        name = f"true parameters, {f}"
        G[name] = [{o: WT.gain_map(b[o], LEVEL[o], TRUTH.theta(), f) for o in ORIENTATIONS} for b in Bt]
        loss[name] = [np.mean([WT.detail_loss([b[o]], LEVEL[o], TRUTH.theta(), f) for o in ORIENTATIONS]) for b in Bt]
    thetas = {}
    for i, (name, (f, how)) in enumerate(TREE_LEARNERS.items()):
        fit = {o: learn([b[o] for b in B], std[o], f, how, KernelRNG(21, R.stream(rep, j, i, q)))
               for q, o in enumerate(ORIENTATIONS)}
        thetas[name] = fit
        G[name] = [{o: WT.gain_map(b[o], std[o], fit[o][0], f) for o in ORIENTATIONS} for b in Bt]
        loss[name] = [np.mean([WT.detail_loss([b[o]], std[o], fit[o][0], f) for o in ORIENTATIONS]) for b in Bt]
        info[name] = (np.mean([fit[o][1] for o in ORIENTATIONS]), sum(fit[o][2] for o in ORIENTATIONS))
        if f == "chains" and how == "gibbs":                           # learned on chains, predicted on the tree
            m = name + ", tree prediction"
            G[m] = [{o: WT.gain_map(b[o], std[o], fit[o][0], "tree") for o in ORIENTATIONS} for b in Bt]
            loss[m] = [np.mean([WT.detail_loss([b[o]], std[o], fit[o][0], "tree") for o in ORIENTATIONS]) for b in Bt]
            info[m] = info[name]
    rows = []
    for name, g in G.items():
        for t, s in enumerate(tests):
            out = WT.interpolate(s.X, h, g[t], Bt[t], mode)
            err = np.concatenate([(g[t][o] - true_gain[t][o]).ravel() for o in ORIENTATIONS])
            rows.append({"J": J, "rep": rep, "image": t, "learner": name, "psnr": 10 * np.log10(255.0 ** 2 / np.mean((out - s.Y) ** 2)),
                         "gain_rmse": float(np.sqrt(np.mean(err ** 2))), "detail_loss": loss[name][t] if name in loss else np.nan,
                         "states": info[name][0] if name in info else np.nan, "seconds": info[name][1] if name in info else np.nan})
    keep = None
    if rep == 0 and J == 4:                                            # maps for the figure
        o = "LH"
        keep = {"X": tests[0].X, "Y": tests[0].Y, "h": h, **{f"state{l}": tests[0].states[o][l] for l in (3, 2, 1, 0)},
                "y1": Bt[0][o].y1, "y2": Bt[0][o].y2, "y3": Bt[0][o].y3, "T": Bt[0][o].T, "W": Bt[0][o].W,
                **{f"gain|{n}": g[0][o] for n, g in G.items()},
                **{f"out|{n}": WT.interpolate(tests[0].X, h, G[n][0], Bt[0], mode) for n in G},
                "ra|tree, Gibbs": thetas["tree, Gibbs"][o][0].ra}
    return rows, keep


def truth_table() -> list[dict]:
    """The parameters behind the synthetic trees."""
    p = TRUTH
    return [{"state": k + 1, "start": p.pi0[k], **{f"to_{q + 1}": p.Pi[k, q] for q in range(p.K)}, "mean": p.mu[k], "sd": p.sd[k],
             "gain": p.gain[k], "noise": p.noise[k]} for k in range(p.K)]


def trees():
    reps = 1 if R.QUICK else 10
    sizes = [2, 0] if R.QUICK else [4, 3, 2, 1, 0]
    rows, keep = [], {}
    for r, k in R.pmap(_trees, [(j, rep) for j in sizes for rep in range(reps)]):
        rows += r
        keep.update(k or {})
    R.save(truth_table(), "tree_truth")
    R.save(rows, "tree_runs")
    np.savez_compressed(R.RES / "tree_example.npz", **{k: np.asarray(v, dtype=np.float32) for k, v in keep.items()})


# ======================================================================================= stage 6: images
ALL_FOLDS = [*PILOT_FOLDS, *SI.SYNTH_FOLDS]


def fold_images(fold: str):
    """(names of the gallery images, their loader, names of the test images) of a natural or synthetic fold."""
    if fold in SI.SYNTH_FOLDS:
        return SI.train_names(fold), SI.load_image, SI.test_names(fold)
    return training_images_for(fold), load_test_image, test_images(fold) + (list(EXTENDED) if fold == "S" else [])


def fold_gallery(fold: str, J: int, seed: int = 7):
    names, load, _ = fold_images(fold)
    return gallery(names, J, seed=seed, images=[load(n) for n in names])[0]


def reliability(pred: np.ndarray, w: np.ndarray, bins: int = 10):
    """(predicted, observed) root mean square of the coefficients in equal-count classes of the prediction."""
    q = np.argsort(pred.ravel(), kind="stable")
    return [(float(np.sqrt(np.mean(pred.ravel()[i] ** 2))), float(np.sqrt(np.mean(w.ravel()[i] ** 2)))) for i in np.array_split(q, bins)]


def _images(task):
    fi, fold = task
    names, load, tests = fold_images(fold)
    pairs = fold_gallery(fold, 8 if R.QUICK else 30)
    if R.QUICK:
        tests = tests[:1]
    filt, sec_f = {}, {}
    for key, eng in (("Gibbs", "gibbs"), ("EM", "em")):
        t0 = time.perf_counter()
        filt[key] = half_to_full(learn_filter(pairs, FilterLearningConfig(engine=eng), PortableRNG(2022)).c)
        sec_f[key] = time.perf_counter() - t0
    models, trees, rel, maps = {}, [], [], {}
    data = {n: (load(n), degrade(load(n))) for n in tests}

    def train_all(key, learners):
        h = filt[key]
        B = [WT.image_bands(X, h, Y) for X, Y in pairs]
        std = {o: WT.standardisation([b[o] for b in B]) for o in ORIENTATIONS}
        c = {o: sum(np.sum(b[o].T * b[o].W) for b in B) / sum(np.sum(b[o].T ** 2) for b in B) for o in ORIENTATIONS}
        out = {}
        for i, (name, (f, how)) in enumerate(learners.items()):
            out[name] = (f, {o: learn([b[o] for b in B], std[o], f, how, KernelRNG(22, R.stream(fi, key == "EM", i, q)),
                                      (1, 2, 3, 4, 5, 6, 8, 10, 12), restarts=2, max_iter=200) for q, o in enumerate(ORIENTATIONS)})
        models[key] = (h, std, c, out)

    train_all("Gibbs", {**LEARNERS, "tree, Gibbs, 24 states": ("tree", "gibbs24"), "one state": ("tree", 1)})
    train_all("EM", {"tree, EM + BIC": LEARNERS["tree, EM + BIC"]})

    # ---- (a) prediction of the level-0 coefficients of the test images
    h, std, c, out = models["Gibbs"]
    Bt = {n: WT.image_bands(lr, h, hr) for n, (hr, lr) in data.items()}
    for name, (f, fit) in out.items():
        for o in ORIENTATIONS:
            th, states, sec = fit[o]
            for n, b in Bt.items():
                sp = WT.spread_map(b[o], std[o], th, f)
                g = WT.gain_map(b[o], std[o], th, f)
                w = b[o].W
                r = pd.Series(sp.ravel()).corr(pd.Series(np.abs(w).ravel()), method="spearman") if np.ptp(sp) > 0 else 0.0
                trees.append({"fold": fold, "image": n, "orientation": o, "learner": name, "states": states, "seconds": sec,
                              "detail_loss": WT.detail_loss([b[o]], std[o], th, f), "rank_correlation": r,
                              "rms_observed": np.sqrt(np.mean(w ** 2)), "rms_predicted": np.sqrt(np.mean(sp ** 2)),
                              "gain_mean": g.mean(), "gain_max": np.abs(g).max(), "constant_gain": c[o]})
                rel += [{"fold": fold, "image": n, "orientation": o, "learner": name, "class": q + 1, "predicted": a, "observed": e}
                        for q, (a, e) in enumerate(reliability(sp, w))]
                if o == "LH" and n in ("camera", "chelsea", "dl_test_1") and name in ("tree, Gibbs", "chains, Gibbs", "tree, EM two states"):
                    maps.update({f"{n}|spread|{name}": sp, f"{n}|W": w, f"{n}|y1": b[o].y1})

    # ---- (b) complete interpolation
    rows = []

    def details(key, name):
        h, std, c, out = models[key]

        def fn(lr):
            b = WT.image_bands(lr, h)
            if name == "constant":
                g = {o: np.full_like(b[o].y1, c[o]) for o in ORIENTATIONS}
            else:
                f, fit = out[name]
                g = {o: WT.gain_map(b[o], std[o], fit[o][0], f) for o in ORIENTATIONS}
            return WT.interpolate(lr, h, g, b)
        return fn

    train = lambda key, name: sec_f[key] + sum(models[key][3][name][1][o][2] for o in ORIENTATIONS)
    methods = {"bicubic": (BASELINES["bicubic"], 0.0),
               "filter by Gibbs, no details": (lambda x: wzp(x, filt["Gibbs"]), sec_f["Gibbs"]),
               "filter by EM, no details": (lambda x: wzp(x, filt["EM"]), sec_f["EM"]),
               "filter by Gibbs, constant gain": (details("Gibbs", "constant"), sec_f["Gibbs"]),
               **{f"filter by Gibbs, {k}": (details("Gibbs", k), train("Gibbs", k)) for k in LEARNERS},
               "filter by EM, tree, EM + BIC": (details("EM", "tree, EM + BIC"), train("EM", "tree, EM + BIC"))}
    for n, (hr, lr) in data.items():
        for name, (fn, sec) in methods.items():
            y, t = timed(fn, lr)
            r = evaluate(hr, to_uint8_range(y), with_subbands=False)
            mse = float(np.mean((np.clip(y, 0, 255) - hr) ** 2))       # before rounding: resolves differences below 0.001 dB
            rows.append({"fold": fold, "image": n, "method": name, **r, "psnr_unrounded": 10 * np.log10(255.0 ** 2 / mse),
                         "seconds": t, "train_seconds": sec})
    return rows, trees, rel, maps


def images():
    folds = list(enumerate(ALL_FOLDS))
    if R.QUICK:
        folds = [folds[0], folds[5]]
    rows, trees, rel, maps = [], [], [], {}
    for a, b, c, d in R.pmap(_images, folds):
        rows += a
        trees += b
        rel += c
        maps.update(d)
        print(f"   {len(rows)} interpolated images", flush=True)
    R.save(rows, "image_methods")
    R.save(trees, "image_trees")
    R.save(rel, "image_reliability", digits=5)
    np.savez_compressed(R.RES / "image_maps.npz", **{k: np.asarray(v, dtype=np.float16) for k, v in maps.items()})


# ===================================================================================== stage 6: galleries
GALLERY_J = [1, 2, 3, 4, 6, 8, 12, 16]
GALLERY_ENGINES = {"exact": {}, "gibbs-repo": {"iters": 1000, "burn": 500}, "em": {}, "em-k12": {}, "hard-em": {}}


def _gallery_problem(task):
    """Highest-PSNR filters of the 16 pairs of one gallery."""
    fold, seed = task
    pb = problem_from_pairs(fold_gallery(fold, max(GALLERY_J), seed=100 + seed))
    return fold, seed, pb.Y, pb.W


def _galleries(task):
    fi, fold, seed, Y, W, ref = task
    _, load, tests = fold_images(fold)
    if fold == "S":
        tests = [t for t in tests if t not in EXTENDED]
    ims = [(n, load(n)) for n in tests]
    ims = [(n, hr, degrade(hr)) for n, hr in ims]
    score = lambda a: [psnr(hr, to_uint8_range(wzp(lr, amplitude_to_filter(a)))) for _, hr, lr in ims]
    best = score(ref)
    rows = []
    prior = FilterLearningConfig().hdp
    for j, J in enumerate(GALLERY_J):
        pb = Problem(Y[:J], W[:J] / np.median(W[:J]), prior)
        for e, (name, kw) in enumerate(GALLERY_ENGINES.items()):
            post = run(name, pb, rng=PortableRNG(1 + 1000 * fi + 100 * seed + 10 * j + e), **kw)
            a = post.amp_mean
            for (n, _, _), p, b in zip(ims, score(a), best):
                rows.append({"fold": fold, "gallery": seed, "J": J, "engine": name, "image": n, "psnr": p, "psnr_reference": b,
                             "amplitude_rmse": float(np.sqrt(np.mean((a - ref) ** 2))),
                             "map_partition": partition_label(post.map_partition()), "p_map": float(post.weights.max()),
                             "states": float(np.arange(1, pb.T + 1) @ post.n_states_pmf), "seconds": post.seconds})
    return rows


def gallery_reference(problems) -> np.ndarray:
    """Posterior mean of the amplitudes from all galleries of a fold together, by enumeration."""
    Y, W = (np.vstack(x) for x in zip(*problems))
    return run("exact", Problem(Y, W, FilterLearningConfig().hdp)).amp_mean


def galleries():
    folds, seeds = (ALL_FOLDS[4:6], 2) if R.QUICK else (ALL_FOLDS, 10)
    P: dict = {}
    for fold, seed, Y, W in R.pmap(_gallery_problem, [(f, s) for f in folds for s in range(seeds)]):
        P[(fold, seed)] = (Y, W)
    ref = {f: gallery_reference([P[(f, s)] for s in range(seeds)]) for f in folds}
    rows = [r for x in R.pmap(_galleries, [(ALL_FOLDS.index(f), f, s, *P[(f, s)], ref[f]) for f in folds for s in range(seeds)]) for r in x]
    R.save(rows, "galleries")
    R.save([{"fold": f, **{f"a{t + 1}": a for t, a in enumerate(ref[f])}} for f in folds], "gallery_reference")
    np.savez_compressed(R.RES / "gallery_problems.npz", **{f"{f}|{s}|{k}": v for (f, s), (Y, W) in P.items() for k, v in (("Y", Y), ("W", W))})
