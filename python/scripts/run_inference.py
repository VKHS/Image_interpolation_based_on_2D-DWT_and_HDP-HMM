"""Comparison of the inference engines of the filter learner (docs/15_inference_comparison.md).

    python python/scripts/run_inference.py all      # or one of: problems pilot bank synthfolds synthetic mixing
                                                    #   sva pairs vbinit

problems   (Y, W) of the pilot galleries (folds A-D and S, J = 30) and of the bank-size study
pilot      every engine on every fold: posterior summaries against the exact posteriors, per-image
           quality of the learned filter, posterior-predictive PSNR intervals, checkpoints
bank       fold A with J = 1, 2, 4, 8, 16, 30 LR-HR pairs
synthfolds every engine on the five synthetic-image folds (dead leaves, fractal noise, blobs, charts,
           mixed; data/synthetic/): posterior summaries, per-image quality, posterior-predictive PSNR,
           checkpoints, and the filter learned on the natural gallery of fold S for comparison
synthetic  S1-S3 with J = 2, 10, 30 (6 replicates each) and S4 (40 prior draws, J = 10): posterior
           summaries against the truth, the image-level error of every engine's filter against the
           true filter on the 16 synthetic test images, every problem (Y, W, truth), and checkpoints
           of the first replicate of every scenario and size (S4: the first two draws)
mixing     four chains per sampler from four starts (fold A, and S3 with J = 10)
sva        lambda_2 path of small-variance asymptotics; EM information-criterion curves
pairs      per-pair residuals and leave-one-pair-out influence on the exact posterior
vbinit     mean-field VB started from seven states and from one state

Outputs: results/inference/*.csv, *.npz and results/inference/checkpoints/{fold_*, synthetic_folds/fold_*,
synthetic/<scenario>_J<J>_r<rep>}/<engine>.npz.
"""

from __future__ import annotations

import argparse
import sys
import time
from multiprocessing import Pool
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm.datasets import load_test_image  # noqa: E402
from dwt_hdphmm.diagnostics import ess, split_rhat  # noqa: E402
from dwt_hdphmm.dwt import wzp  # noqa: E402
from dwt_hdphmm.filters import SQRT2, daub8_start, half_to_amplitude  # noqa: E402
from dwt_hdphmm.imageio_utils import degrade, to_uint8_range  # noqa: E402
from dwt_hdphmm.inference import FAMILY, REFERENCE, adjusted_rand_index, compare, run  # noqa: E402
from dwt_hdphmm.inference.core import (Problem, canonical, collect_partitions, partition_label,  # noqa: E402
                                       tv_distance)
from dwt_hdphmm.inference.optim import SVA, sva_default_lambdas  # noqa: E402
from dwt_hdphmm.inference.pilot import (PILOT_FOLDS, amplitude_to_filter, fold_problem,  # noqa: E402
                                        image_diagnostics, test_images)
from dwt_hdphmm.inference import synthetic_images as SI  # noqa: E402
from dwt_hdphmm.inference.synthetic import FILTER_PRIOR, simulate  # noqa: E402
from dwt_hdphmm.metrics import psnr  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402

RES = ROOT / "results" / "inference"
CK = RES / "checkpoints"
EXACT = ["exact", "exact-hdp", "exact-hdp-fixed"]
SAMPLERS = ["gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam", "split-merge"]
ENGINES = SAMPLERS + ["em", "em-k12", "hard-em", "sva", "sva-exact", "vb", "svi", "memo-vb"]
BUDGET = {"pilot": {"iters": 3000, "burn": 1000}, "synthetic": {"iters": 2000, "burn": 500}}
BANK_SIZES = [1, 2, 4, 8, 16, 30]
INITS = ["two-state seed", "one state", "all distinct", "random"]
A_DAUB8 = half_to_amplitude(daub8_start())[1:] / SQRT2


# ------------------------------------------------------------------------- helpers
def engine_kwargs(name: str, budget: str) -> dict:
    return dict(BUDGET[budget]) if name in SAMPLERS else {}


def run_suite(pb: Problem, budget: str, seed: int, ck_dir: Path | None = None, engines=ENGINES):
    """Exact references and every engine on one problem -> dict name -> Posterior."""
    posts = {}
    for k in EXACT:
        posts[k] = run(k, pb, checkpoint=None if ck_dir is None else ck_dir / f"{k}.npz")
    for i, name in enumerate(engines):
        ck = None if ck_dir is None else ck_dir / f"{name}.npz"
        posts[name] = run(name, pb, rng=PortableRNG(seed + 101 * i), checkpoint=ck, **engine_kwargs(name, budget))
    return posts


def summary_row(pb: Problem, name: str, post, posts, truth=None) -> dict:
    ref = posts[REFERENCE[name]]
    main = posts["exact"]
    c = compare(post, ref)
    cm = compare(post, main)
    T = pb.T
    row = {"engine": name, "family": FAMILY[name], "reference": REFERENCE[name], "seconds": post.seconds,
           "iterations": post.iterations, **c, "tv_main": cm["tv_partition"], "rms_amp_main": cm["rms_amp_mean"],
           "max_amp_main": cm["max_abs_amp_mean"], "map_partition": partition_label(post.map_partition()),
           "p_map": float(post.weights.max()), "n_states_mean": float(np.arange(1, T + 1) @ post.n_states_pmf),
           "log_evidence": post.log_evidence, "alpha_mean": post.alpha[0], "gamma_mean": post.gamma[0],
           "p_tie67": float(post.coassign[5, 6]) if T == 7 else np.nan}
    row.update({f"a{t + 1}": post.amp_mean[t] for t in range(T)})
    row.update({f"sd{t + 1}": post.amp_sd[t] for t in range(T)})
    if truth is not None:
        lab = np.array(canonical(truth["partition"]))
        laws = dict(zip(map(tuple, post.partitions), post.weights))
        amp = truth["amplitude"]
        sd = post.amp_sd
        err = np.abs(post.amp_mean - amp)
        Ct = (lab[:, None] == lab[None, :]).astype(float)
        off = ~np.eye(T, dtype=bool)
        row.update(ari_map=adjusted_rand_index(post.map_partition(), lab), p_true=float(laws.get(tuple(lab), 0.0)),
                   amp_rmse_truth=float(np.sqrt(np.mean(err ** 2))),
                   cover50=float(np.mean(err <= 0.6745 * sd)), cover90=float(np.mean(err <= 1.6449 * sd)),
                   coassign_err_truth=float(np.mean(np.abs(post.coassign - Ct)[off])),
                   n_blocks_true=int(lab.max()) + 1)
    return row


def posterior_store(posts) -> dict:
    out = {}
    for name, p in posts.items():
        o = np.argsort(-p.weights)[:40]
        out.update({f"{name}|amp_mean": p.amp_mean, f"{name}|amp_sd": p.amp_sd, f"{name}|coassign": p.coassign,
                    f"{name}|n_states": p.n_states_pmf, f"{name}|parts": p.partitions[o].astype(np.int8),
                    f"{name}|weights": p.weights[o], f"{name}|seconds": p.seconds})
        for k, v in (p.trace or {}).items():
            if k in ("elbo", "objective", "n_states", "alpha", "gamma", "logp", "K", "rho"):
                out[f"{name}|trace_{k}"] = np.asarray(v, dtype=np.float64)
        if "post_alpha_gamma" in p.extra:
            out[f"{name}|alpha_grid"] = p.extra["alpha_grid"]
            out[f"{name}|gamma_grid"] = p.extra["gamma_grid"]
            out[f"{name}|post_alpha_gamma"] = p.extra["post_alpha_gamma"]
        if "criterion_curve" in p.extra:
            out[f"{name}|criterion_curve"] = p.extra["criterion_curve"]
    return out


def predictive_draws(pb: Problem, post, n: int, seed: int) -> np.ndarray:
    """Amplitude draws from a partition law (blocks' NIG posteriors) -> (n, T)."""
    r = np.random.default_rng(seed)
    idx = r.choice(post.weights.size, size=n, p=post.weights)
    out = np.empty((n, pb.T))
    for i, k in enumerate(idx):
        lab = post.partitions[k]
        for c in np.unique(lab):
            sel = lab == c
            mn, kn, an, bn = pb.nig_post(pb.block_stats(sel))
            s2 = bn / r.gamma(an)
            out[i, sel] = mn + np.sqrt(s2 / kn) * r.standard_normal()
    return out


def predictive_images(pb: Problem, post, names, seed: int, load) -> tuple[list[dict], dict]:
    """PSNR of 200 filters drawn from the posterior on every test image: one row of quantiles per image, and all values."""
    draws, rows, values = predictive_draws(pb, post, 200, seed), [], {}
    for n in names:
        hr = load(n)
        lr = degrade(hr)
        vals = np.array([psnr(hr, to_uint8_range(wzp(lr, amplitude_to_filter(d)))) for d in draws])
        values[n] = vals
        rows.append({"image": n, "mean": vals.mean(), "sd": vals.std(), "q05": np.percentile(vals, 5),
                     "q50": np.percentile(vals, 50), "q95": np.percentile(vals, 95),
                     "psnr_posterior_mean_filter": psnr(hr, to_uint8_range(wzp(lr, amplitude_to_filter(post.amp_mean))))})
    return rows, values


def load_problems() -> dict:
    z = np.load(RES / "pilot_problems.npz")
    out = {}
    for k in z.files:
        if k.startswith("Y_"):
            key = k[2:]
            fold, J = key.split("_J")
            out[(fold, int(J))] = Problem(z[k], z["W_" + key], FILTER_PRIOR, name=f"fold {fold}, J = {J}")
    return out


# ------------------------------------------------------------------------ problems
def run_problems():
    RES.mkdir(parents=True, exist_ok=True)
    arrays = {}
    for fold in PILOT_FOLDS:
        pb = fold_problem(fold, 30)
        arrays[f"Y_{fold}_J30"], arrays[f"W_{fold}_J30"] = pb.Y, pb.W
        print(f"fold {fold}: J = {pb.J}")
    for J in BANK_SIZES[:-1]:
        pb = fold_problem("A", J)
        arrays[f"Y_A_J{J}"], arrays[f"W_A_J{J}"] = pb.Y, pb.W
    np.savez_compressed(RES / "pilot_problems.npz", **arrays)


# --------------------------------------------------------------------------- pilot
def run_pilot():
    probs = load_problems()
    rows, img_rows, pred_rows, store = [], [], [], {}
    for f_i, fold in enumerate(PILOT_FOLDS):
        pb = probs[(fold, 30)]
        t0 = time.perf_counter()
        posts = run_suite(pb, "pilot", 2022 + 1000 * f_i, CK / f"fold_{fold}")
        for name, post in posts.items():
            rows.append({"fold": fold, "J": pb.J, **summary_row(pb, name, post, posts)})
        names = test_images(fold)
        amps = {name: post.amp_mean for name, post in posts.items()}
        amps["daub8-start"] = A_DAUB8
        for name, a in amps.items():
            for r in image_diagnostics(a, names):
                img_rows.append({"fold": fold, "engine": name, **r})
        pred, vals = predictive_images(pb, posts["exact"], names, 31 + f_i, load_test_image)
        pred_rows += [{"fold": fold, **r} for r in pred]
        store.update({f"pred|{fold}|{n}": v for n, v in vals.items()})
        store.update({f"{fold}|{k}": v for k, v in posterior_store(posts).items()})
        store[f"{fold}|Y"], store[f"{fold}|W"] = pb.Y, pb.W
        print(f"fold {fold}: {time.perf_counter() - t0:.0f} s")
    pd.DataFrame(rows).to_csv(RES / "pilot_runs.csv", index=False, float_format="%.6g")
    pd.DataFrame(img_rows).to_csv(RES / "pilot_images.csv", index=False, float_format="%.6f")
    pd.DataFrame(pred_rows).to_csv(RES / "pilot_predictive.csv", index=False, float_format="%.6f")
    np.savez_compressed(RES / "pilot_posteriors.npz", **store)


# ----------------------------------------------------------------- synthetic folds
def run_synthfolds():
    """Every engine on the five synthetic-image folds, exactly as run_pilot (data/synthetic/)."""
    nat = np.load(RES / "pilot_posteriors.npz")["S|exact|amp_mean"]   # learned on the natural gallery of fold S
    rows, img_rows, pred_rows, store, arrays, patches = [], [], [], {}, {}, []
    for f_i, fold in enumerate(SI.SYNTH_FOLDS):
        t0 = time.perf_counter()
        pb, info = SI.synthetic_fold_problem(fold, 30)
        arrays[f"Y_{fold}"], arrays[f"W_{fold}"] = pb.Y, pb.W
        patches += [{"fold": fold, "pair": j + 1, "image": n, "row": r0, "col": c0} for j, (n, r0, c0) in enumerate(info)]
        posts = run_suite(pb, "pilot", 5022 + 1000 * f_i, CK / "synthetic_folds" / f"fold_{fold}")
        for name, post in posts.items():
            rows.append({"fold": fold, "J": pb.J, **summary_row(pb, name, post, posts)})
        names = SI.test_names(fold)
        amps = {name: post.amp_mean for name, post in posts.items()}
        amps["daub8-start"] = A_DAUB8
        amps["natural-S"] = nat
        for name, a in amps.items():
            for r in SI.image_diagnostics(a, names):
                img_rows.append({"fold": fold, "engine": name, **r})
        pred, vals = predictive_images(pb, posts["exact"], names, 61 + f_i, SI.load_image)
        pred_rows += [{"fold": fold, **r} for r in pred]
        store.update({f"pred|{fold}|{n}": v for n, v in vals.items()})
        store.update({f"{fold}|{k}": v for k, v in posterior_store(posts).items()})
        store[f"{fold}|Y"], store[f"{fold}|W"] = pb.Y, pb.W
        print(f"synthetic fold {fold}: {time.perf_counter() - t0:.0f} s")
    np.savez_compressed(RES / "synthfold_problems.npz", **arrays)
    pd.DataFrame(patches).to_csv(RES / "synthfold_patches.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "synthfold_runs.csv", index=False, float_format="%.6g")
    pd.DataFrame(img_rows).to_csv(RES / "synthfold_images.csv", index=False, float_format="%.6f")
    pd.DataFrame(pred_rows).to_csv(RES / "synthfold_predictive.csv", index=False, float_format="%.6f")
    np.savez_compressed(RES / "synthfold_posteriors.npz", **store)


# ---------------------------------------------------------------------------- bank
def run_bank():
    probs = load_problems()
    rows, img_rows = [], []
    for j_i, J in enumerate(BANK_SIZES):
        pb = probs[("A", J)]
        t0 = time.perf_counter()
        posts = run_suite(pb, "pilot", 4044 + 100 * j_i)
        for name, post in posts.items():
            rows.append({"J": J, **summary_row(pb, name, post, posts)})
            for r in image_diagnostics(post.amp_mean, test_images("A")):
                img_rows.append({"J": J, "engine": name, **r})
        print(f"J = {J}: {time.perf_counter() - t0:.0f} s")
    pd.DataFrame(rows).to_csv(RES / "bank_runs.csv", index=False, float_format="%.6g")
    pd.DataFrame(img_rows).to_csv(RES / "bank_images.csv", index=False, float_format="%.6f")


# ------------------------------------------------------------------------ synthetic
SCEN_IDX = {"S1": 1, "S2": 2, "S3": 3, "S4": 4}


CK_REPS = {"S1": 1, "S2": 1, "S3": 1, "S4": 2}      # replicates whose runs keep their checkpoints
_TEST_IMAGES: dict = {}


def _synthetic_test_images() -> dict:
    """The 16 synthetic test images (HR, LR), loaded once per worker."""
    if not _TEST_IMAGES:
        for n in SI.ALL_TEST:
            hr = SI.load_image(n)
            _TEST_IMAGES[n] = (hr, degrade(hr))
    return _TEST_IMAGES


def image_error_rows(sc: str, J: int, rep: int, truth: dict, posts: dict) -> list[dict]:
    """Image-level error of every engine's posterior-mean filter against the true filter of a simulated
    problem: PSNR on each synthetic test image, its difference to the PSNR of the true filter, and the
    PSNR of the engine's output against the output of the true filter."""
    rows = []
    for n, (hr, lr) in _synthetic_test_images().items():
        ref = to_uint8_range(wzp(lr, amplitude_to_filter(truth["amplitude"])))
        p_true = psnr(hr, ref)
        for name, post in posts.items():
            out = to_uint8_range(wzp(lr, amplitude_to_filter(post.amp_mean)))
            p = psnr(hr, out)
            rows.append({"scenario": sc, "J": J, "rep": rep, "engine": name, "image": n, "psnr": p,
                         "psnr_true_filter": p_true, "dpsnr": p - p_true, "psnr_to_true_output": psnr(ref, out)})
    return rows


def _synthetic_task(args):
    sc, J, rep, W = args
    seed = 7000 + 1000 * SCEN_IDX[sc] + 10 * J + rep
    pb, truth = simulate(sc, J, PortableRNG(seed), W)
    ck = CK / "synthetic" / f"{sc}_J{J}_r{rep}" if rep < CK_REPS[sc] else None
    posts = run_suite(pb, "synthetic", seed, ck)
    rows = [{"scenario": sc, "J": J, "rep": rep, **summary_row(pb, name, post, posts, truth)}
            for name, post in posts.items()]
    tr = {"scenario": sc, "J": J, "rep": rep, "partition": partition_label(truth["partition"]),
          "alpha": truth["alpha"], "gamma": truth["gamma"], **{f"a{t + 1}": truth["amplitude"][t] for t in range(7)}}
    ex = None
    if rep == 0:
        ex = {"Y": pb.Y, "W": pb.W, "amplitude": truth["amplitude"], "partition": truth["partition"]}
        for name, post in posts.items():
            ex.update({f"{name}:coassign": post.coassign, f"{name}:mean": post.amp_mean, f"{name}:sd": post.amp_sd,
                       f"{name}:n_states": post.n_states_pmf})
    key = f"{sc}|J{J}|r{rep}"
    prob = {f"{key}|Y": pb.Y, f"{key}|W": pb.W, f"{key}|partition": truth["partition"],
            f"{key}|amplitude": truth["amplitude"], f"{key}|mu": truth["mu"], f"{key}|sd": truth["sd"],
            f"{key}|alpha": truth["alpha"], f"{key}|gamma": truth["gamma"]}
    return rows, tr, (sc, J, ex), image_error_rows(sc, J, rep, truth, posts), prob


def run_synthetic(workers: int = 2, reps: int = 6, prior_draws: int = 40):
    W = load_problems()[("A", 30)].W
    tasks = [(sc, J, r, W) for sc in ("S1", "S2", "S3") for J in (2, 10, 30) for r in range(reps)]
    tasks += [("S4", 10, r, W) for r in range(prior_draws)]
    rows, truths, examples, img_rows, problems = [], [], {}, [], {}
    t0 = time.perf_counter()
    with Pool(workers) as pool:
        for i, (rr, tr, (sc, J, ex), ir, prob) in enumerate(pool.imap_unordered(_synthetic_task, tasks)):
            rows += rr
            truths.append(tr)
            img_rows += ir
            problems.update(prob)
            if ex is not None:
                examples.update({f"{sc}|J{J}|{k}": v for k, v in ex.items()})
            if (i + 1) % 10 == 0:
                print(f"  {i + 1}/{len(tasks)} problems, {time.perf_counter() - t0:.0f} s")
    df = pd.DataFrame(rows).sort_values(["scenario", "J", "rep", "engine"])
    df.to_csv(RES / "synthetic_runs.csv", index=False, float_format="%.6g")
    pd.DataFrame(truths).sort_values(["scenario", "J", "rep"]).to_csv(RES / "synthetic_truth.csv", index=False,
                                                                      float_format="%.6g")
    np.savez_compressed(RES / "synthetic_examples.npz", **dict(sorted(examples.items())))                 # the pool returns in any order
    np.savez_compressed(RES / "synthetic_problems.npz", **dict(sorted(problems.items())))
    pd.DataFrame(img_rows).sort_values(["scenario", "J", "rep", "engine", "image"]).to_csv(
        RES / "synthetic_images.csv", index=False, float_format="%.4f")


# --------------------------------------------------------------------------- mixing
CHECKS = [25, 50, 100, 200, 400, 800, 1600, 3000]


def run_mixing(sweeps: int = 3000):
    probs = load_problems()
    W = probs[("A", 30)].W
    s3 = simulate("S3", 10, PortableRNG(9310), W)[0]
    rows, store = [], {}
    for label, pb in (("fold A", probs[("A", 30)]), ("S3, J = 10", s3)):
        refs = {k: run(k, pb) for k in EXACT}
        for name in SAMPLERS:
            ref = refs[REFERENCE[name]]
            chains = []
            for c, init in enumerate(INITS):
                post = run(name, pb, rng=PortableRNG(300 + 17 * c), init=init, iters=sweeps, burn=0)
                chains.append(post)
                for k in ("n_states", "alpha", "gamma", "logp"):
                    store[f"{label}|{name}|{c}|{k}"] = post.trace[k]
                store[f"{label}|{name}|{c}|path"] = post.trace["path"]
            half = slice(sweeps // 2, None)
            tv_run = []
            for n in CHECKS:
                parts, w = collect_partitions(np.vstack([ch.trace["path"][n // 10:n] for ch in chains]))
                tv_run.append(tv_distance(parts, w, ref.partitions, ref.weights))
            store[f"{label}|{name}|tv_running"] = np.array(tv_run)
            sec = np.mean([ch.seconds for ch in chains]) / sweeps
            for k in ("n_states", "alpha", "gamma", "logp"):
                X = np.array([ch.trace[k][half] for ch in chains], dtype=np.float64)
                e = ess(X) if np.ptp(X) > 0 else np.nan
                rows.append({"problem": label, "engine": name, "quantity": k,
                             "rhat": split_rhat(X) if np.ptp(X) > 0 else np.nan, "ess": e, "ms_per_sweep": 1000 * sec,
                             "ess_per_s": e / (sec * X.size) if np.isfinite(e) else np.nan, "tv_final": tv_run[-1]})
            print(f"{label} {name}: TV {tv_run[-1]:.3f}, {1000 * sec:.2f} ms/sweep")
        store[f"{label}|checks"] = np.array(CHECKS)
    pd.DataFrame(rows).to_csv(RES / "mixing.csv", index=False, float_format="%.6g")
    np.savez_compressed(RES / "mixing.npz", **store)


# ------------------------------------------------------------------------------ sva
def run_sva():
    probs = load_problems()
    W = probs[("A", 30)].W
    cases = [("fold A", probs[("A", 30)])]
    cases += [(f"{sc}, J = 10", simulate(sc, 10, PortableRNG(9000 + SCEN_IDX[sc]), W)[0]) for sc in ("S1", "S3")]
    rows = []
    for label, pb in cases:
        ex = run("exact", pb)
        lam, lam1, lam2_def = sva_default_lambdas(pb)
        laws = dict(zip(map(tuple, ex.partitions), ex.weights))
        for f in np.logspace(-3, 3, 37):
            post = SVA(lam=lam, lam1=lam1, lam2=f * lam2_def).fit(pb)
            part = post.map_partition()
            rows.append({"case": label, "lambda2_factor": f, "lambda2": f * lam2_def, "lambda": lam,
                         "lambda1": lam1, "n_blocks": int(max(part)) + 1, "partition": partition_label(part),
                         "objective": post.extra["objective"], "exact_min": post.extra["exact_min"],
                         "exact_argmin": partition_label(post.extra["exact_argmin"]),
                         "p_exact": laws.get(tuple(part), 0.0),
                         "rms_amp_vs_exact": float(np.sqrt(np.mean((post.amp_mean - ex.amp_mean) ** 2)))})
    pd.DataFrame(rows).to_csv(RES / "sva_path.csv", index=False, float_format="%.6g")
    z = np.load(RES / "pilot_posteriors.npz")
    crit = []
    for fold in PILOT_FOLDS:
        for K, score, ll in z[f"{fold}|em|criterion_curve"]:
            crit.append({"fold": fold, "engine": "em", "K": int(K), "criterion": score, "loglik": ll})
        for K, score, ll in z[f"{fold}|hard-em|criterion_curve"]:
            crit.append({"fold": fold, "engine": "hard-em", "K": int(K), "criterion": score, "loglik": ll})
    pd.DataFrame(crit).to_csv(RES / "em_criterion.csv", index=False, float_format="%.6g")


# --------------------------------------------------------------------------- vb init
def run_vbinit():
    """Mean-field VB from seven states and from one state (fold A, and the first S1 / S2 problems, J = 10)."""
    probs = load_problems()
    W = probs[("A", 30)].W
    cases = [("fold A", probs[("A", 30)])]
    cases += [(f"{sc}, J = 10", simulate(sc, 10, PortableRNG(7000 + 1000 * SCEN_IDX[sc] + 100), W)[0])
              for sc in ("S1", "S2")]
    rows = []
    for label, pb in cases:
        ex = run("exact-hdp-fixed", pb)
        for init in ("all distinct", "one state"):
            post = run("vb", pb, init=init)
            rows.append({"case": label, "init": init, "partition": partition_label(post.map_partition()),
                         "p_map": float(post.weights.max()), "objective": post.log_evidence,
                         "states_used": post.extra["states_used"], "iterations": post.iterations,
                         "exact_map": partition_label(ex.map_partition()), "exact_p_map": float(ex.weights.max()),
                         "exact_log_evidence": ex.log_evidence})
    pd.DataFrame(rows).to_csv(RES / "vb_init.csv", index=False, float_format="%.6g")
    print(pd.DataFrame(rows).to_string(index=False))


# ---------------------------------------------------------------------------- pairs
def run_pairs():
    probs = load_problems()
    rows = []
    for fold in PILOT_FOLDS:
        pb = probs[(fold, 30)]
        ex = run("exact", pb)
        lab = np.array(ex.map_partition())
        s2 = np.empty(pb.T)
        for c in np.unique(lab):
            sel = lab == c
            _, _, an, bn = pb.nig_post(pb.block_stats(sel))
            s2[sel] = bn / (an - 1.0)
        names = test_images(fold)
        ims = [(load_test_image(n),) for n in names]
        ims = [(hr, degrade(hr)) for (hr,) in ims]
        base = np.mean([psnr(hr, to_uint8_range(wzp(lr, amplitude_to_filter(ex.amp_mean)))) for hr, lr in ims])
        for j in range(pb.J):
            loo = run("exact", pb.rows([i for i in range(pb.J) if i != j]))
            p_loo = np.mean([psnr(hr, to_uint8_range(wzp(lr, amplitude_to_filter(loo.amp_mean)))) for hr, lr in ims])
            r = (pb.Y[j] - ex.amp_mean) * np.sqrt(pb.W[j] / s2)
            rows.append({"fold": fold, "pair": j, **{f"y{t + 1}": pb.Y[j, t] for t in range(pb.T)},
                         **{f"w{t + 1}": pb.W[j, t] for t in range(pb.T)},
                         **{f"res{t + 1}": r[t] for t in range(pb.T)},
                         **{f"loo_da{t + 1}": loo.amp_mean[t] - ex.amp_mean[t] for t in range(pb.T)},
                         "loo_dtie67": loo.coassign[5, 6] - ex.coassign[5, 6], "loo_dpsnr": p_loo - base,
                         "loo_map_changed": loo.map_partition() != ex.map_partition()})
        print(f"fold {fold}: pairs done")
    pd.DataFrame(rows).to_csv(RES / "pairs.csv", index=False, float_format="%.6g")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["problems", "pilot", "bank", "synthfolds", "synthetic", "mixing", "sva", "pairs",
                                     "vbinit", "all"])
    ap.add_argument("--workers", type=int, default=2)
    a = ap.parse_args()
    todo = ["problems", "pilot", "bank", "synthfolds", "synthetic", "mixing", "sva", "pairs", "vbinit"] \
        if a.what == "all" else [a.what]
    for w in todo:
        t0 = time.perf_counter()
        if w == "synthetic":
            run_synthetic(a.workers)
        else:
            {"problems": run_problems, "pilot": run_pilot, "bank": run_bank, "synthfolds": run_synthfolds,
             "mixing": run_mixing, "sva": run_sva, "pairs": run_pairs, "vbinit": run_vbinit}[w]()
        print(f"== {w} done in {time.perf_counter() - t0:.0f} s")
