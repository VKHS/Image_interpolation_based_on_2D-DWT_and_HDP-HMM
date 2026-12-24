"""Does this copy of the repository give the stored numbers?  (docs/19_reproducibility.md)

    python python/scripts/reproduce.py                        # = check: recompute a sample of every stored table and compare
    python python/scripts/reproduce.py check --seed 5         # another random sample
    python python/scripts/reproduce.py check --slow           # also the parts that take minutes each
    python python/scripts/reproduce.py check --only ladder regimes images
    python python/scripts/reproduce.py files                  # checksums of the stored files against results/MANIFEST.csv
    python python/scripts/reproduce.py figures                # redraw every figure and rewrite every table from the stored results
    python python/scripts/reproduce.py all                    # every experiment from scratch, in order, then ``compare``
    python python/scripts/reproduce.py compare                # results/ of the working tree against the committed files
    python python/scripts/reproduce.py list                   # which command makes which file, and how long it takes
    python python/scripts/reproduce.py manifest               # maintainers: write MANIFEST.csv and environment.json after a new run

``check`` never writes into results/.  It calls the functions of the experiment scripts on a random sample of their tasks
(every task has its own random stream, so it gives the same numbers alone as in the complete run), sends the output of the
older scripts to a temporary folder, and compares every value except run times with the stored one.  Exit status 1 when a
value differs by more than the tolerance.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import platform
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "results"
sys.path[:0] = [str(ROOT / "python"), str(HERE)]

TIMES = ("seconds", "train_seconds", "gibbs_seconds", "ms_per_sweep", "microseconds_per_sweep", "ess_per_s")       # never compared
TOLERANCE = 1e-6                                                       # relative, for values that pass through LAPACK

# ============================================================================================== catalogue
# command, minutes on two cores, chapter, {file: columns that identify a row}
CATALOGUE = [
    ("run_experiments.py main", 4, "6", {"main_results.csv": ["image", "method"]}),
    ("run_experiments.py ablation", 5, "6", {"ablation.csv": ["image", "variant"]}),
    ("run_experiments.py gallery", 25, "6", {"gallery_size.csv": ["image", "seed", "J", "learner"]}),
    ("run_experiments.py sweeps", 12, "6", {"sweeps.csv": ["image", "final_sweeps"]}),
    ("run_experiments.py degradation", 3, "6", {"degradation.csv": ["image", "test_degradation", "method"]}),
    ("run_experiments.py extended", 1, "13", {"extended_results.csv": ["image", "method"], "extended_mtf.csv": ["method", "freq"],
                                              "extended_gratings.csv": ["method", "orientation", "freq"]}),
    ("run_experiments.py stages", 1, "13", {"extended_stages.csv": ["image", "stage", "lr_quantised"]}),
    ("run_experiments.py models", 1, "4", {"../models/dwt_hdphmm_bicubic_x2.npz": None, "../models/dwt_hdphmm_bicubic_x2_foldA.npz": None}),
    ("run_gibbs_runs.py filter", 1, "10", {"gibbs_filter_diagnostics.csv": ["quantity"], "gibbs_filter_coassignment.csv": None,
                                           "gibbs/filter_chains.npz": None}),
    ("run_gibbs_runs.py truncation", 1, "10", {"gibbs_truncation.csv": ["K"]}),
    ("run_gibbs_runs.py prior", 1, "10", {"gibbs_prior_sensitivity.csv": ["setting"]}),
    ("run_gibbs_runs.py hmm", 1, "10", {"gibbs_hmm_samplers.csv": ["scheme", "chain"], "gibbs/hmm_runs.npz": None}),
    ("run_gibbs_runs.py interscale", 2, "10", {"gibbs_interscale_budget.csv": ["sweeps"], "gibbs/interscale_runs.npz": None}),
    ("run_inference.py problems", 1, "15", {"inference/pilot_problems.npz": None}),
    ("run_inference.py pilot", 7, "15", {"inference/pilot_runs.csv": ["fold", "engine"], "inference/pilot_images.csv": ["fold", "engine", "image"],
                                         "inference/pilot_predictive.csv": ["fold", "image"], "inference/pilot_posteriors.npz": None}),
    ("run_inference.py bank", 8, "15", {"inference/bank_runs.csv": ["J", "engine"], "inference/bank_images.csv": ["J", "engine", "image"]}),
    ("run_inference.py synthfolds", 6, "15", {"inference/synthfold_problems.npz": None, "inference/synthfold_patches.csv": ["fold", "pair"],
                                              "inference/synthfold_runs.csv": ["fold", "engine"],
                                              "inference/synthfold_images.csv": ["fold", "engine", "image"],
                                              "inference/synthfold_predictive.csv": ["fold", "image"], "inference/synthfold_posteriors.npz": None}),
    ("run_inference.py synthetic", 27, "15", {"inference/synthetic_runs.csv": ["scenario", "J", "rep", "engine"],
                                              "inference/synthetic_truth.csv": ["scenario", "J", "rep"],
                                              "inference/synthetic_images.csv": ["scenario", "J", "rep", "engine", "image"],
                                              "inference/synthetic_examples.npz": None, "inference/synthetic_problems.npz": None}),
    ("run_inference.py mixing", 5, "15", {"inference/mixing.csv": ["problem", "engine", "quantity"], "inference/mixing.npz": None}),
    ("run_inference.py sva", 1, "15", {"inference/sva_path.csv": ["case", "lambda2_factor"], "inference/em_criterion.csv": ["fold", "engine", "K"]}),
    ("run_inference.py pairs", 1, "15", {"inference/pairs.csv": ["fold", "pair"]}),
    ("run_inference.py vbinit", 1, "15", {"inference/vb_init.csv": ["case", "init"]}),
    ("run_stochastic.py validate", 32, "16", {"stochastic/validation_exact.csv": ["forest", "sampler"],
                                              "stochastic/validation_sbc.csv": ["sampler", "forest", "quantity", "sweeps_apart"],
                                              "stochastic/validation_long.csv": ["sampler", "quantity"]}),
    ("run_stochastic.py chain", 9, "16", {"stochastic/chain_spectrum.csv": ["group", "problem", "J", "rep"], "stochastic/chain_coexistence.csv": ["J", "delta"],
                                           "stochastic/chain_ridge.csv": ["J"], "stochastic/chain_clt.csv": ["quantity"],
                                           "stochastic/chain_clt_0.npz": None, "stochastic/chain_clt_1.npz": None,
                                           "stochastic/chain_temperature.csv": ["problem", "power"]}),
    ("run_stochastic.py chaintv", 15, "16", {"stochastic/chain_tv.csv": ["problem", "start", "sweep"]}),
    ("run_stochastic.py anneal", 1, "16", {"stochastic/chain_annealing.csv": ["problem", "sweeps"]}),
    ("run_stochastic.py rates", 14, "17", {"stochastic/em_gibbs_rates.csv": ["stay", "separation"]}),
    ("run_stochastic.py ladder", 12, "17", {"stochastic/ladder.csv": ["problem", "start", "algorithm"], "stochastic/ladder_traces.npz": None}),
    ("run_stochastic.py noise", 11, "17", {"stochastic/ladder_noise.csv": ["rows", "emissions", "start"]}),
    ("run_stochastic.py escape", 15, "16", {"stochastic/escape.csv": ["sampler", "chain"], "stochastic/escape_jumps.csv": ["sampler", "chain", "step"]}),
    ("run_stochastic.py processes", 61, "17", {"stochastic/processes.csv": ["process", "rep", "learner"], "stochastic/process_truth.csv": ["process", "rep"],
                                               "stochastic/process_traces.npz": None}),
    ("run_stochastic.py smoothing", 13, "17", {"stochastic/processes_smoothing.csv": ["process", "rep", "learner"]}),
    ("run_stochastic.py length", 90, "17", {"stochastic/length.csv": ["process", "n", "rep", "learner"]}),
    ("run_stochastic.py phase", 16, "17", {"stochastic/phase.csv": ["stay", "separation", "rep", "learner"]}),
    ("run_stochastic.py coverage", 15, "17", {"stochastic/coverage.csv": ["process", "n", "rep", "method", "functional"]}),
    ("run_stochastic.py trees", 40, "18", {"stochastic/tree_truth.csv": ["state"], "stochastic/tree_runs.csv": ["J", "rep", "image", "learner"],
                                           "stochastic/tree_example.npz": None}),
    ("run_stochastic.py galleries", 40, "18", {"stochastic/galleries.csv": ["fold", "gallery", "J", "engine", "image"],
                                               "stochastic/gallery_reference.csv": ["fold"], "stochastic/gallery_problems.npz": None}),
    ("run_stochastic.py images", 35, "18", {"stochastic/image_methods.csv": ["fold", "image", "method"],
                                            "stochastic/image_trees.csv": ["fold", "image", "orientation", "learner"],
                                            "stochastic/image_reliability.csv": ["fold", "image", "orientation", "learner", "class"],
                                            "stochastic/image_maps.npz": None}),
]
# learners of the benchmark, one file each in results/benchmark/: name in the table, function
BENCHMARK = {
    "gibbshmm.csv": ("GibbsHMM(), package default", "dwt_hdphmm.stochastic.benchmark:sticky_hdp"),
    "emhmm.csv": ("EMHMM(), package default", "dwt_hdphmm.stochastic.benchmark:em_bic"),
    "autoregression.csv": ("autoregression, order 3", "dwt_hdphmm.examples.learners.autoregression:autoregression"),
}
KEYS = {f: k for _, _, _, files in CATALOGUE for f, k in files.items()} | {f"benchmark/{f}": ["learner", "process", "rep"] for f in BENCHMARK}

# The seeds behind each command: K = KernelRNG (one stream per run), P = PortableRNG, G = seed that draws the training patches.
# docs/19, Sect. 19.2 says what each one is for.
SEEDS = {
    "run_experiments.py main": "G 7; P 2022", "run_experiments.py ablation": "G 7; P 2022", "run_experiments.py gallery": "G 7, 11, 13; P 2022",
    "run_experiments.py sweeps": "G 7; P 2022", "run_experiments.py degradation": "G 7; P 2022", "run_experiments.py extended": "G 7; P 2022",
    "run_experiments.py stages": "G 7; P 2022", "run_experiments.py models": "G 7; P 2022",
    "run_gibbs_runs.py filter": "G 7; P 101-104", "run_gibbs_runs.py truncation": "G 7; P 101", "run_gibbs_runs.py prior": "G 7; P 101",
    "run_gibbs_runs.py hmm": "P 7 (data), 500-503", "run_gibbs_runs.py interscale": "G 7; P 2022",
    "run_inference.py problems": "G 7", "run_inference.py pilot": "G 7; P 2022 + 1000 fold + 101 engine", "run_inference.py bank": "G 7; P 4044 + 100 size + 101 engine",
    "run_inference.py synthfolds": "P 5022 + 1000 fold + 101 engine", "run_inference.py synthetic": "P 7000 + 1000 scenario + 10 J + replicate (data), + 101 engine",
    "run_inference.py mixing": "P 9310 (data), 300 + 17 chain", "run_inference.py sva": "P 9001, 9003 (data)", "run_inference.py pairs": "G 7",
    "run_inference.py vbinit": "P 7000 + 1000 scenario + 100 (data)",
    "run_stochastic.py validate": "K 1, 2, 98", "run_stochastic.py chain": "K 3", "run_stochastic.py chaintv": "P, one seed per run", "run_stochastic.py anneal": "none, matrix products",
    "run_stochastic.py rates": "K 4", "run_stochastic.py ladder": "K 5, 4242", "run_stochastic.py noise": "K 5, 4242", "run_stochastic.py escape": "K 6",
    "run_stochastic.py processes": "K 7, 8, 9, 70", "run_stochastic.py smoothing": "K 7, 9", "run_stochastic.py length": "K 10, 11, 12",
    "run_stochastic.py phase": "K 13, 14, 15", "run_stochastic.py coverage": "K 16", "run_stochastic.py trees": "K 20, 21",
    "run_stochastic.py galleries": "G 100-109; P 1 + 1000 fold + 100 gallery + 10 J + engine", "run_stochastic.py images": "G 7; K 22; P 2022",
}


# ============================================================================================== comparison
def _text(x) -> str:
    """A key value as text, with the 7 significant digits that the files keep."""
    if isinstance(x, (float, np.floating)):
        return f"{x:.6g}"
    return str(x)


def number_format(file: str) -> tuple[str, int]:
    """How the numbers of a stored table were written: ("g", significant digits) or ("f", decimals)."""
    name = Path(file).name
    if name in ("synthetic_images.csv", "gibbs_filter_coassignment.csv"):
        return "f", 4
    if name in ("coverage.csv", "image_reliability.csv"):
        return "g", 5
    if file.startswith(("stochastic/", "benchmark/")):
        return "g", 7
    if file.startswith("inference/") and not name.endswith(("_images.csv", "_predictive.csv")):
        return "g", 6
    return "f", 6


def floor(y: np.ndarray) -> np.ndarray:
    """What a deviation is divided by: the value, but at least a thousandth of the largest one of its column."""
    finite = np.abs(y[np.isfinite(y)])
    return np.maximum(np.abs(y), max(1e-3 * finite.max(initial=0.0), 1e-9))        # below 1e-9 a value is a rounded zero


def deviations(new, old, fmt=("g", 7), column=None) -> tuple[np.ndarray, np.ndarray]:
    """For two columns: which values round to the stored ones, and the relative deviations beyond the rounding; ``column`` is the
    complete stored column when ``old`` holds only a sample of its rows."""
    a, b = pd.Series(new).reset_index(drop=True), pd.Series(old).reset_index(drop=True)
    if pd.api.types.is_numeric_dtype(b) and not pd.api.types.is_bool_dtype(b):
        x, y, (kind, d) = a.astype(float).to_numpy(), b.astype(float).to_numpy(), fmt
        same = np.array([float(f"{v:.{d}{kind}}") == w for v, w in zip(x, y)], dtype=bool) | (np.isnan(x) & np.isnan(y))
        with np.errstate(all="ignore"):
            half = np.full(y.size, 0.5 * 10.0 ** -d) if kind == "f" else 0.5 * 10.0 ** (np.floor(np.log10(np.abs(np.where(y == 0, 1e-300, y)))) - d + 1)
            least = 0.0 if column is None else 1e-3 * np.nanmax(np.abs(pd.Series(column).astype(float)), initial=0.0)
            rel = np.where(same, 0.0, np.maximum(np.abs(x - y) - half, 0.0) / np.maximum(floor(y), least))
        return same, np.where(np.isnan(rel), np.inf, rel)              # missing on one side only
    same = a.map(_text).to_numpy() == b.map(_text).to_numpy()
    return same, np.where(same, 0.0, np.inf)


def compare_values(new, old, fmt=("g", 7), column=None) -> tuple[int, int, float]:
    """(values compared, values that round to the stored ones, largest deviation) of two columns."""
    same, rel = deviations(new, old, fmt, column)
    return same.size, int(same.sum()), float(rel.max(initial=0.0))


def read_table(source, file: str) -> pd.DataFrame:
    # before version 3.1 pandas reads some numbers one unit off in the last digit unless told not to
    exact = {} if tuple(map(int, pd.__version__.split(".")[:2])) >= (3, 1) else {"float_precision": "round_trip"}
    return pd.read_csv(source, sep="|" if "benchmark/" in file else ",", **exact,
                       dtype={"final_pattern": str, "pattern": str, "partition": str, "map_partition": str})


def compare_table(new: pd.DataFrame, file: str, ignore=()) -> dict:
    """Rows of a recomputed table against the stored file; every recomputed row must be there."""
    keys, new = KEYS[file], new.reset_index(drop=True)
    if keys is None:                                                   # a matrix without a header
        old = pd.read_csv(RESULTS / file, header=None)
        res = [compare_values(new.iloc[:, c], old[c], number_format(file)) for c in old.columns]
        return {"rows": len(new), "values": sum(r[0] for r in res), "identical": sum(r[1] for r in res), "deviation": max(r[2] for r in res)}
    old = read_table(RESULTS / file, file)
    index = lambda d: pd.Index(["|".join(map(_text, r)) for r in d[keys].itertuples(index=False)])
    io_, in_ = index(old), index(new)
    if not io_.is_unique or not in_.is_unique:
        raise ValueError(f"{file}: the key columns {keys} do not identify a row")
    where = io_.get_indexer(in_)
    if (where < 0).any():
        raise ValueError(f"{file}: no stored row for {in_[where < 0][0]}")
    whole, old, n, same, worst, at = old, old.iloc[where].reset_index(drop=True), 0, 0, 0.0, ""
    for c in new.columns:
        if c in keys or c in TIMES or c in ignore or c not in old.columns:
            continue
        eq, d = deviations(new[c], old[c], number_format(file), whole[c])
        n, same = n + eq.size, same + int(eq.sum())
        if d.max(initial=0.0) > worst:
            q = int(np.argmax(d))
            worst, at = float(d[q]), f"{c} of {in_[q]}: {_text(new[c][q])}, stored {_text(old[c][q])}"
    return {"rows": len(new), "values": n, "identical": same, "deviation": worst, "at": at}


def compare_arrays(new: dict, file: str) -> dict:
    """Arrays against the entries of a stored .npz file: ``name`` or ``(name, row)``; the first part of an entry when the new
    array is shorter."""
    old, n, same, worst, at = np.load(RESULTS / file), 0, 0, 0.0, ""
    for k, v in new.items():
        k, row = k if isinstance(k, tuple) else (k, ...)
        v = np.asarray(v)
        w = old[k][row][tuple(slice(0, q) for q in v.shape)]
        v = v.astype(w.dtype)
        if v.dtype.kind == "f":
            x, y = v.astype(float).ravel(), w.astype(float).ravel()
            eq = (x == y) | (np.isnan(x) & np.isnan(y))
            d = np.where(eq, 0.0, np.abs(x - y) / floor(y))
        else:
            x, y = v.ravel(), w.ravel()
            eq = x == y
            d = np.where(eq, 0.0, np.inf)
        n, same = n + eq.size, same + int(eq.sum())
        if d.max(initial=0.0) > worst:
            q = int(np.argmax(d))
            worst, at = float(d[q]), f"{k}: {_text(x[q])}, stored {_text(y[q])}"
    return {"rows": len(new), "values": n, "identical": same, "deviation": worst, "at": at}


# ================================================================================================= checks
CHECKS: list = []
SAMPLE = 0                                                             # the number given with --seed


def check(name: str, slow: bool = False):
    """Register a check: a function (rng) -> (what was sampled, {file: table or dict of arrays}, columns to ignore)."""
    def deco(fn):
        CHECKS.append((name, slow, fn))
        return fn
    return deco


@contextlib.contextmanager
def redirected(module, folds=None, **values):
    """An experiment script that writes to a temporary folder and runs only what is asked for."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        values = {"RES": tmp, **values}
        if folds is not None:
            values["ALL_FOLDS"] = folds
        old = {k: getattr(module, k) for k in values}
        for k, v in values.items():
            setattr(module, k, v)
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                yield tmp
        finally:
            for k, v in old.items():
                setattr(module, k, v)


def read(folder: Path, *names) -> dict:
    return {n: pd.read_csv(folder / Path(n).name) for n in names}


_MODELS = tempfile.TemporaryDirectory()                                # models trained during this run, shared by the checks


def _experiments():
    import run_experiments as E
    E.CACHE = Path(_MODELS.name)
    E.OUTS = E.CACHE / "outputs"
    return E


def _bundled(E, fold: str) -> dict:
    """The model of a fold beside the one in models/, for the two folds that have one."""
    return {f"../models/{E.BUNDLED[fold]}.npz": E.main_model(fold).to_dict()} if fold in E.BUNDLED else {}


@check("images")
def _main(rng):
    E = _experiments()
    fold = str(rng.choice(E.ALL_FOLDS))
    with redirected(E, [fold]) as tmp:
        E.run_main()
        E.run_ablation()
        return f"fold {fold}: model trained again, 7 methods and 12 variants", {**read(tmp, "main_results.csv", "ablation.csv"), **_bundled(E, fold)}, ()


@check("images-galleries")
def _gallery(rng):
    E = _experiments()
    fold, J, seed, deg = str(rng.choice(E.ALL_FOLDS)), int(rng.choice([1, 2, 5, 10])), int(rng.choice([7, 11, 13])), str(rng.choice(E.ALL_FOLDS))
    with redirected(E, [fold]) as tmp:
        E.run_gallery((J,), (seed,))
        E.run_sweeps((100,))
        with redirected(E, [deg]) as t2:
            E.run_degradation()
            out = read(t2, "degradation.csv")
        out |= read(tmp, "gallery_size.csv", "sweeps.csv")
        return f"fold {fold}, {J} pairs, seed {seed}; 100 sweeps; degradation of fold {deg}", out, ()


@check("images-extended")
def _extended(rng):
    E = _experiments()
    with redirected(E) as tmp:
        E.run_extended()
        E.run_extended_stages()
        return "all ten images, model S trained again", read(tmp, "extended_results.csv", "extended_mtf.csv", "extended_gratings.csv", "extended_stages.csv"), ()


@check("gibbs")
def _gibbs(rng):
    import run_gibbs_runs as G
    K, k = int(rng.choice([2, 3, 4, 6, 8])), int(rng.integers(4))
    with redirected(G, TRACES=Path(_MODELS.name)) as tmp:
        G.run_truncation((K,))
        G.run_hmm(n_chains=1)
        Y, Wt = G.filter_data("A")
        ch = G.run_chain(Y, Wt, G.FilterLearningConfig().hdp, 101 + k, G.INITS[k], 300)
        h = np.load(Path(_MODELS.name) / "hmm_runs.npz")
        arrays = {f"{q}_{k}": ch[q] for q in ("paths", "amps", "amps0", "path0", "n_states", "loglik", "alpha", "gamma")}
        return (f"K = {K}; first chain of both HMM samplers; 300 sweeps of filter chain {k + 1}",
                {**read(tmp, "gibbs_truncation.csv", "gibbs_hmm_samplers.csv"), "gibbs/filter_chains.npz": {"Y": Y, "Wt": Wt, **arrays},
                 "gibbs/hmm_runs.npz": {q: h[q] for q in h.files}}, ("rhat_loglik", "ess_loglik"))


@check("gibbs-long", slow=True)
def _gibbs_long(rng):
    import run_gibbs_runs as G
    E = _experiments()
    model = E.main_model("A")
    with redirected(G, TRACES=Path(_MODELS.name)) as tmp:
        G.run_filter()
        G.run_prior()
        (tmp / "cache").mkdir()
        import pickle
        with open(tmp / "cache" / "v3_model_A.pkl", "wb") as f:
            pickle.dump(model, f)
        G.run_interscale()
        z = np.load(Path(_MODELS.name) / "interscale_runs.npz")
        return "four chains of the filter learner, eight priors, two budgets of the inter-scale model", {**read(tmp, "gibbs_filter_diagnostics.csv", "gibbs_prior_sensitivity.csv", "gibbs_interscale_budget.csv"),
                              "gibbs_filter_coassignment.csv": pd.read_csv(tmp / "gibbs_filter_coassignment.csv", header=None), **_bundled(E, "A"),
                              "gibbs/interscale_runs.npz": {k: z[k] for k in z.files}}, ()


def _inference(tmp: Path):
    """The stored inputs of the inference stages, where the redirected script looks for them."""
    for n in ("pilot_problems.npz", "pilot_posteriors.npz"):
        shutil.copy(RESULTS / "inference" / n, tmp / n)


def _posteriors(I, fold: str, posts: dict, values: dict) -> dict:
    """What a fold leaves in pilot_posteriors.npz or synthfold_posteriors.npz, run times apart."""
    return {**{f"{fold}|{k}": v for k, v in I.posterior_store(posts).items() if not k.endswith("|seconds")}, **{f"pred|{fold}|{n}": v for n, v in values.items()}}


@check("inference-pilot")
def _pilot(rng):
    import run_inference as I
    folds = list(I.PILOT_FOLDS)
    i = int(rng.integers(len(folds)))
    pb = I.fold_problem(folds[i], 30)
    out: dict = {"inference/pilot_problems.npz": {f"Y_{folds[i]}_J30": pb.Y, f"W_{folds[i]}_J30": pb.W}}
    with redirected(I, CK=Path(_MODELS.name) / "ck") as tmp:
        _inference(tmp)
        posts = I.run_suite(I.load_problems()[(folds[i], 30)], "pilot", 2022 + 1000 * i)
        rows = pd.DataFrame([{"fold": folds[i], **I.summary_row(pb, n, p, posts)} for n, p in posts.items()])
        images = pd.DataFrame([{"fold": folds[i], "engine": n, **r} for n, p in posts.items() for r in I.image_diagnostics(p.amp_mean, I.test_images(folds[i]))])
        pred, values = I.predictive_images(pb, posts["exact"], I.test_images(folds[i]), 31 + i, I.load_test_image)
    return (f"fold {folds[i]}: 30 filter fits, 17 engines, their filters on the test images",
            {**out, "inference/pilot_runs.csv": rows, "inference/pilot_images.csv": images, "inference/pilot_posteriors.npz": _posteriors(I, folds[i], posts, values),
             "inference/pilot_predictive.csv": pd.DataFrame([{"fold": folds[i], **r} for r in pred])}, ("log_evidence",))


@check("inference-small")
def _inference_small(rng):
    import run_inference as I
    j, fold = int(rng.integers(3)), str(rng.choice(I.SI.SYNTH_FOLDS))
    J = I.BANK_SIZES[j]
    with redirected(I, CK=Path(_MODELS.name) / "ck") as tmp:
        _inference(tmp)
        probs = I.load_problems()
        posts = I.run_suite(probs[("A", J)], "pilot", 4044 + 100 * j)
        bank = pd.DataFrame([{"J": J, **I.summary_row(probs[("A", J)], n, p, posts)} for n, p in posts.items()])
        bank_images = pd.DataFrame([{"J": J, "engine": n, **r} for n, p in posts.items() for r in I.image_diagnostics(p.amp_mean, I.test_images("A"))])
        cells = [(str(rng.choice(["S1", "S2", "S3"])), int(rng.choice([2, 10])), rep) for rep in (0, 1 + int(rng.integers(5)))]    # replicate 0 is stored in full
        runs = [I._synthetic_task((*c, probs[("A", 30)].W)) for c in cells]
        example = {f"{cells[0][0]}|J{cells[0][1]}|{k}": v for k, v in runs[0][2][2].items()}
        I.run_vbinit()
        vb = read(tmp, "inference/vb_init.csv")
    pb, info = I.SI.synthetic_fold_problem(fold, 30)
    patches = pd.DataFrame([{"fold": fold, "pair": q + 1, "image": n, "row": a, "col": b} for q, (n, a, b) in enumerate(info)])
    return (f"{J} pairs; simulated problems " + " and ".join("{}, J = {}, replicate {}".format(*c) for c in cells) + f"; synthetic fold {fold}",
            {"inference/bank_runs.csv": bank, "inference/bank_images.csv": bank_images, "inference/synthetic_runs.csv": pd.DataFrame([r for x in runs for r in x[0]]),
             "inference/synthetic_truth.csv": pd.DataFrame([x[1] for x in runs]), "inference/synthetic_images.csv": pd.DataFrame([r for x in runs for r in x[3]]),
             "inference/synthetic_problems.npz": runs[0][4] | runs[1][4], "inference/synthetic_examples.npz": example, **vb,
             "inference/synthfold_problems.npz": {f"Y_{fold}": pb.Y, f"W_{fold}": pb.W}, "inference/synthfold_patches.csv": patches}, ("log_evidence",))


@check("inference-long", slow=True)
def _inference_long(rng):
    import run_inference as I
    fold = str(rng.choice(I.SI.SYNTH_FOLDS))
    f_i = list(I.SI.SYNTH_FOLDS).index(fold)
    with redirected(I, CK=Path(_MODELS.name) / "ck") as tmp:
        _inference(tmp)
        I.run_mixing()
        I.run_sva()
        I.run_pairs()
        pb, _ = I.SI.synthetic_fold_problem(fold, 30)
        posts = I.run_suite(pb, "pilot", 5022 + 1000 * f_i)
        rows = pd.DataFrame([{"fold": fold, **I.summary_row(pb, n, p, posts)} for n, p in posts.items()])
        ims = pd.DataFrame([{"fold": fold, "engine": n, **r} for n, p in posts.items() for r in I.SI.image_diagnostics(p.amp_mean, I.SI.test_names(fold))])
        pred, values = I.predictive_images(pb, posts["exact"], I.SI.test_names(fold), 61 + f_i, I.SI.load_image)
        z = np.load(tmp / "mixing.npz")
        return (f"mixing, small-variance path and pairs completely; engines on the synthetic fold {fold}",
                {**read(tmp, "inference/mixing.csv", "inference/sva_path.csv", "inference/em_criterion.csv", "inference/pairs.csv"),
                 "inference/mixing.npz": {k: z[k] for k in z.files}, "inference/synthfold_runs.csv": rows, "inference/synthfold_images.csv": ims,
                 "inference/synthfold_predictive.csv": pd.DataFrame([{"fold": fold, **r} for r in pred]),
                 "inference/synthfold_posteriors.npz": _posteriors(I, fold, posts, values)},
                ("log_evidence",))


def pick(rng, items, n: int) -> list:
    """n different items in random order."""
    items = list(items)
    return [items[i] for i in rng.permutation(len(items))[:n]]


@check("chain")
def _chain(rng):
    import run_stochastic as R
    probs = R.chain_problems()
    pb = pick(rng, probs, 1)[0]
    J, J2 = pick(rng, [2, 3, 4, 6, 8, 10, 14, 20, 30, 45, 70, 100, 150, 220, 320], 1)[0], pick(rng, [3, 4, 6, 8, 10, 14, 20, 30, 45], 1)[0]
    deltas = sorted(pick(rng, np.round(np.linspace(0.0, 4.0, 81) * 0.03, 6), 3))
    cases = [("S3, J = 2", next(p for p in probs if p[0] == "synthetic S3" and p[2] == 2)[4]),
             ("fold A, J = 4", next(p for p in probs if p[0] == "nested fold A" and p[2] == 4)[4])]
    powers = pick(rng, np.round(2.0 ** np.arange(-6, 6.01, 0.25), 6), 2)
    label, q = cases[int(rng.integers(2))]
    return (f"{pb[0]} {pb[1]}, J = {pb[2]}; 3 separations at J = {J}; ridge at J = {J2}; {label} at 2 powers and 7 budgets",
            {"stochastic/chain_spectrum.csv": pd.DataFrame([R._chain_row(pb)]), "stochastic/chain_coexistence.csv": pd.DataFrame(R._coexistence((J, deltas))),
             "stochastic/chain_ridge.csv": pd.DataFrame([R._ridge(J2)]),
             "stochastic/chain_temperature.csv": pd.DataFrame([R.temperature_row(label, q, b) for b in powers]),
             "stochastic/chain_annealing.csv": pd.DataFrame(R._anneal((label, R.C.log_target(q), R.ANNEAL_N[:7])))},
            ("stationarity_error", "irreversible_flux"))


@check("chain-long", slow=True)
def _chain_long(rng):
    import run_stochastic as R
    i, j = int(rng.integers(3)), int(rng.integers(8))
    rate = pd.DataFrame([R._rates((i, j))])
    with redirected(R, JOBS=os.cpu_count() or 1) as tmp:
        R.chaintv()
        R.central_limit(next(p for p in R.chain_problems() if p[0] == "synthetic S3" and p[2] == 2)[4])
        clt = {f"stochastic/chain_clt_{q}.npz": dict(np.load(tmp / f"chain_clt_{q}.npz")) for q in (0, 1)}
        out = read(tmp, "stochastic/chain_tv.csv", "stochastic/chain_clt.csv")
    return (f"rates at stay = {R.RATE_STAY[i]}, separation {R.RATE_SEP[j]}; all 24,000 short runs; 4,000 chains for the central limit theorem",
            {"stochastic/em_gibbs_rates.csv": rate, **out, **clt}, ())


@check("ladder")
def _ladder(rng):
    import run_stochastic as R
    tasks = pick(rng, [(p, i, 2000) for p in ("four states", "eight states") for i in range(400)], 3)
    tasks[0] = (*tasks[0][:1], tasks[0][1] % 40, 2000)                 # the traces of the first forty starts are stored
    noise = pick(rng, [(v, i, 500) for v in range(len(R.NOISE)) for i in range(400)], 4)
    runs = [R._ladder(t) for t in dict.fromkeys(tasks)]
    traces = {(f"{p}|{a}|errors", i): np.round(e[:400], 4) for _, (p, i, tr) in runs for a, e in tr.items() if i < 40}
    return (f"{len(runs)} starts with five algorithms, {len(noise)} runs with other noise",
            {"stochastic/ladder.csv": pd.DataFrame([r for rows, _ in runs for r in rows]), "stochastic/ladder_traces.npz": traces,
             "stochastic/ladder_noise.csv": pd.DataFrame([R._noise(t) for t in noise])}, ())


@check("escape")
def _escape(rng):
    import run_stochastic as R
    runs = [R._escape((a, int(c), cap)) for a, cap in R.ESCAPE.items() for c in rng.integers(300, size=4)]
    jumps = pd.DataFrame([q for _, j in runs for q in j], columns=["sampler", "chain", "step", "pattern", "first_sweep", "sweeps"])
    jumps = jumps[jumps.sampler.isin(["blocked", "sticky"])].assign(pattern=lambda d: d.pattern.map("{:04d}".format))
    temps = np.round(0.5 ** np.arange(4), 4)
    rows = [r for r, _ in runs] + [R._tempering((int(rng.integers(200)), temps, 2000))]
    return "4 chains of each of six samplers, 1 of parallel tempering", {
        "stochastic/escape.csv": pd.DataFrame(rows).drop_duplicates(["sampler", "chain"]),
        "stochastic/escape_jumps.csv": jumps.drop_duplicates(["sampler", "chain", "step"])}, ()


@check("processes")
def _processes(rng):
    import run_stochastic as R
    key, rep = str(rng.choice(R.KEYS)), int(rng.choice([0, 1 + rng.integers(19)]))       # the traces of data set 0 are stored
    truth, rows, traces = R._process((key, rep))
    extra = [r for t in pick(rng, [(k, i) for k in R.KEYS for i in range(20)], 2) for r in R._smoothing(t)]
    return f"process '{key}', data set {rep}: twelve learners; the pseudo-count control on 2 data sets", {
        "stochastic/processes.csv": pd.DataFrame(rows), "stochastic/process_truth.csv": pd.DataFrame([truth]),
        **({"stochastic/process_traces.npz": traces} if traces else {}), "stochastic/processes_smoothing.csv": pd.DataFrame(extra)}, ()


@check("benchmark")
def _benchmark(rng):
    from dwt_hdphmm.stochastic import benchmark as B
    sets = [(str(rng.choice(B.KEYS)), int(rng.integers(B.REPLICATES))) for _ in range(2)]
    return f"{len(BENCHMARK)} learners on " + " and ".join(f"'{k}', data set {r}" for k, r in sets), {
        f"benchmark/{f}": pd.DataFrame([{"learner": name, **B.score(B.load(spec), k, r)} for k, r in sets]).drop_duplicates(["process", "rep"])
        for f, (name, spec) in BENCHMARK.items()}, ()


@check("regimes")
def _regimes(rng):
    import run_stochastic as R
    L = pick(rng, [(k, n, r) for k in R.LENGTH_KEYS for n in R.LENGTHS[:5] for r in range(20)], 3)
    P = pick(rng, [(i, j, r) for i in range(7) for j in range(7) for r in range(12)], 3)
    c = pick(rng, [(c, r) for c in range(len(R.COVER)) for r in range(300)], 4)
    return "3 lengths, 3 cells of the phase diagram, 4 data sets of the coverage study", {
        "stochastic/length.csv": pd.DataFrame([r for t in L for r in R._length(t)]), "stochastic/phase.csv": pd.DataFrame([r for t in P for r in R._phase(t)]),
        "stochastic/coverage.csv": pd.DataFrame([r for t in c for r in R._coverage(t)])}, ()


@check("validation", slow=True)
def _validation(rng):
    import run_stochastic as R
    i, name = pick(rng, enumerate(R.SMALL_FORESTS), 1)[0]
    s = str(rng.choice(["blocked", "single-site", "sticky", "beam"]))
    cell = pick(rng, R.SBC_CELLS, 1)[0]
    exact = pd.DataFrame([R._validate_exact((i, name, s, 250000))])
    with redirected(R, JOBS=os.cpu_count() or 1) as tmp:
        R.calibrate([cell])
        R.validate_long()
        out = read(tmp, "stochastic/validation_sbc.csv", "stochastic/validation_long.csv")
    return (f"{s} sampler on '{name}', 4 x 250,000 sweeps; calibration of the {cell[0]} sampler on {'trees' if cell[1] else 'sequences'}; 80 x 10^6 sweeps on seven nodes",
            {"stochastic/validation_exact.csv": exact, **out}, ())


@check("trees")
def _trees(rng):
    import run_stochastic_images as W
    j, rep = int(rng.integers(2)), int(rng.integers(10))
    rows, _ = W._trees((j, rep))
    return f"synthetic trees, J = {W.TREE_J[j]}, set {rep}: all learners", {"stochastic/tree_runs.csv": pd.DataFrame(rows),
                                                                      "stochastic/tree_truth.csv": pd.DataFrame(W.truth_table())}, ()


@check("trees-example", slow=True)
def _trees_example(rng):
    import run_stochastic_images as W
    rows, maps = W._trees((W.TREE_J.index(4), 0))
    return "synthetic trees, J = 4, set 0, with the maps drawn in chapter 18", {"stochastic/tree_runs.csv": pd.DataFrame(rows), "stochastic/tree_example.npz": maps}, ()


@check("galleries")
def _galleries(rng):
    import run_stochastic_images as W
    fold, seed = str(rng.choice(W.ALL_FOLDS)), int(rng.integers(10))
    z = np.load(RESULTS / "stochastic" / "gallery_problems.npz")
    ref = W.gallery_reference([(z[f"{fold}|{s}|Y"], z[f"{fold}|{s}|W"]) for s in range(10)])
    _, _, Y, Wt = W._gallery_problem((fold, seed))
    keep, W.GALLERY_J = W.GALLERY_J, W.GALLERY_J[:4]
    try:
        rows = W._galleries((W.ALL_FOLDS.index(fold), fold, seed, z[f"{fold}|{seed}|Y"], z[f"{fold}|{seed}|W"], ref))
    finally:
        W.GALLERY_J = keep
    return f"fold {fold}, gallery {seed}: 16 filter fits, five engines on 1 to 4 pairs", {
        "stochastic/gallery_problems.npz": {f"{fold}|{seed}|Y": Y, f"{fold}|{seed}|W": Wt}, "stochastic/galleries.csv": pd.DataFrame(rows),
        "stochastic/gallery_reference.csv": pd.DataFrame([{"fold": fold, **{f"a{t + 1}": a for t, a in enumerate(ref)}}])}, ()


@check("image-trees", slow=True)
def _image_trees(rng):
    import run_stochastic_images as W
    fi = SAMPLE % len(W.ALL_FOLDS)                                     # seven minutes each: one after the other
    fold = W.ALL_FOLDS[fi]
    rows, trees, rel, maps = W._images((fi, fold))
    return f"fold {fold}: the complete method with every combination", {
        "stochastic/image_methods.csv": pd.DataFrame(rows), "stochastic/image_trees.csv": pd.DataFrame(trees),
        "stochastic/image_reliability.csv": pd.DataFrame(rel), **({"stochastic/image_maps.npz": maps} if maps else {})}, ()


# =============================================================================================== commands
def run_checks(a) -> int:
    global SAMPLE
    SAMPLE = a.seed
    names = [n for n, _, _ in CHECKS]
    if a.only and set(a.only) - set(names):
        sys.exit(f"unknown check {sorted(set(a.only) - set(names))}; there are {' '.join(names)}")
    todo = [(n, f) for n, slow, f in CHECKS if (n in a.only if a.only else a.slow or not slow)]
    print(f"{len(todo)} check{'s' * (len(todo) > 1)}, sample {a.seed}, {machine()}\n", flush=True)
    print(f"{'stored file':42s} {'rows':>6s} {'values':>8s} {'identical':>9s}  {'largest deviation':18s} verdict")
    out, bad, t_all = [], 0, time.perf_counter()
    for i, (name, fn) in enumerate(todo):
        t0 = time.perf_counter()
        try:
            with contextlib.redirect_stdout(io.StringIO()):
                what, tables, ignore = fn(np.random.default_rng([a.seed, names.index(name)]))
        except FileNotFoundError as e:
            print(f"{name}: skipped, {e.filename} is missing", flush=True)
            continue
        sec = time.perf_counter() - t0
        print(f"-- {name} ({sec:.0f} s): {what}", flush=True)
        for file, t in tables.items():
            if not (RESULTS / file).exists():
                print(f"{file:42s} not stored, nothing to compare with")
                continue
            r = compare_arrays(t, file) if isinstance(t, dict) else compare_table(t, file, ignore)
            ok = r["deviation"] <= a.tolerance
            bad += not ok
            verdict = "identical" if r["identical"] == r["values"] else "within tolerance" if ok else "DIFFERS"
            print(f"{file:42s} {r['rows']:6d} {r['values']:8d} {100 * r['identical'] / max(r['values'], 1):8.1f}%  "
                  f"{'0' if r['deviation'] == 0 else format(r['deviation'], '.1e'):18s} {verdict}", flush=True)
            at = r.pop("at", "")
            if not ok:
                print(f"    {at}")
            out.append({"check": name, "file": file, "sample": what, **r, "verdict": verdict, "seconds": round(sec, 1)})
    n, same = sum(r["values"] for r in out), sum(r["identical"] for r in out)
    print(f"\n{n:,} values in {len(out)} files compared in {(time.perf_counter() - t_all) / 60:.1f} min: {n - same:,} differ in the last stored digits, "
          f"{bad} file{'s' if bad != 1 else ''} beyond the tolerance of {a.tolerance:g}")
    if a.save:
        t = pd.DataFrame(out)
        if a.only and Path(a.save).exists():                           # some of the checks again: replace their rows
            t = pd.concat([pd.read_csv(a.save).query("check not in @a.only"), t])
            t = t.sort_values("check", key=lambda c: c.map(names.index), kind="stable")
        t.to_csv(a.save, index=False, float_format="%.3g")
    return int(bad > 0)


def machine() -> str:
    import scipy
    return f"Python {platform.python_version()}, NumPy {np.__version__}, SciPy {scipy.__version__}, {platform.system()} {platform.machine()}"


def tracked() -> list[Path]:
    """Stored results, models and data: everything that a script reads and the repository keeps."""
    keep = lambda p: p.is_file() and "cache" not in p.parts and "quick" not in p.parts and ".partial" not in p.parts
    out = [p for d in ("results", "models", "data", "paper_results") for p in sorted((ROOT / d).rglob("*")) if keep(p)]
    return [p for p in out if p.name not in ("MANIFEST.csv", "environment.json", "README.md", "matlab_results.csv")]


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def write_manifest() -> int:
    """MANIFEST.csv: checksum of every stored file, the command, the seeds and the run time behind it, and who uses it."""
    from _uses import uses
    source = {os.path.normpath(f"results/{f}").replace(os.sep, "/"): (f"python python/scripts/{c}", minutes, SEEDS[c], chapter) for c, minutes, chapter, files in CATALOGUE for f in files}
    source |= {f"results/benchmark/{f}": (f'python -m dwt_hdphmm.stochastic.benchmark {spec} --name "{name}" --save results/benchmark/{f}', "", "number of the data set", "17")
               for f, (name, spec) in BENCHMARK.items()}
    paths = [p.relative_to(ROOT).as_posix() for p in tracked()]
    used, rows = uses(paths), []
    for rel in paths:
        made = source.get(rel, ("", "", "", ""))
        if "/checkpoints/" in rel:                                     # raw posteriors of the engines of chapter 15
            c = "run_inference.py " + ("synthetic" if "/synthetic/" in rel else "synthfolds" if "synthetic_folds" in rel else "pilot")
            made = (f"python python/scripts/{c}", next(m for k, m, _, _ in CATALOGUE if k == c), SEEDS[c], "15")
        elif rel == "results/reproduction_check.csv":
            made = ("python python/scripts/reproduce.py check --slow --save results/reproduction_check.csv", "", "sample 0", "19")
        elif rel.startswith("models/") and rel.endswith(".mat"):
            made = source[rel[:-4] + ".npz"]
        elif rel.startswith("data/") and not rel.endswith(".md"):
            made = ("python python/scripts/prepare_test_images.py" + (" --synthetic-only" if "/synthetic/" in rel else ""), 1, "in data/synthetic/manifest.csv" if "/synthetic/" in rel else "", "15" if "/synthetic/" in rel else "6")
        elif rel.startswith("paper_results/"):
            made = ("transcribed from the article", "", "", "6")
        p = ROOT / rel
        rows.append({"file": rel, "bytes": p.stat().st_size, "sha256": sha256(p), "made_by": made[0], "minutes": made[1], "seeds": made[2],
                     "chapter": made[3], "used_by": used[rel]})
    pd.DataFrame(rows).to_csv(RESULTS / "MANIFEST.csv", index=False)
    from importlib.metadata import PackageNotFoundError, version
    packages = {}
    for n in ("numpy", "scipy", "pillow", "pandas", "matplotlib", "scikit-image"):
        with contextlib.suppress(PackageNotFoundError):
            packages[n] = version(n)
    first = lambda *c: (subprocess.run(c, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True).stdout.splitlines() or [""])[0] if shutil.which(c[0]) else ""
    cpu = next((x.split(":", 1)[1].strip() for x in open("/proc/cpuinfo", encoding="utf-8") if x.startswith("model name")), "") if os.path.exists("/proc/cpuinfo") else ""
    env = {"python": platform.python_version(), "packages": packages, "compiler": first("cc", "--version"), "graphviz": first("dot", "-V") or None,
           "system": f"{platform.system()} {platform.machine()}", "c_library": " ".join(platform.libc_ver()), "processor": cpu, "cores": os.cpu_count()}
    (RESULTS / "environment.json").write_text(json.dumps(env, indent=2) + "\n", encoding="utf-8")
    print(f"wrote results/MANIFEST.csv ({len(rows)} files) and results/environment.json")
    return 0


def check_files() -> int:
    m = pd.read_csv(RESULTS / "MANIFEST.csv").set_index("file")
    here = {p.relative_to(ROOT).as_posix(): p for p in tracked()}
    wrong = [f for f in m.index if f in here and sha256(here[f]) != m.sha256[f]]
    gone, new = [f for f in m.index if f not in here], [f for f in here if f not in m.index]
    for title, fs in (("changed", wrong), ("missing", gone), ("not in the manifest", new)):
        for f in fs:
            print(f"{title}: {f}")
    print(f"{len(m) - len(wrong) - len(gone)} of {len(m)} stored files have the checksum of the manifest")
    return int(bool(wrong or gone))


def git(*args) -> str:
    return subprocess.run(["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=True).stdout


def compare_with_commit() -> int:
    """Every table under results/ against the committed version, value by value, run times apart."""
    changed = [f for f in git("diff", "--name-only", "HEAD", "--", "results").split() if f.endswith(".csv") and "MANIFEST" not in f]
    bad = 0
    for f in changed:
        new, old = read_table(ROOT / f, f), read_table(io.StringIO(git("show", f"HEAD:{f}")), f)
        if len(new) != len(old) or list(new.columns) != list(old.columns):
            print(f"{f}: {len(old)} -> {len(new)} rows, columns {'the same' if list(new.columns) == list(old.columns) else 'changed'}")
            bad += 1
            continue
        res = {c: compare_values(new[c], old[c], number_format(f.removeprefix("results/"))) for c in old.columns if c not in TIMES}
        worst = max(d for _, _, d in res.values())
        bad += worst > TOLERANCE
        print(f"{f}: {'only run times differ' if worst == 0 else f'largest relative deviation {worst:.1e} in ' + max(res, key=lambda c: res[c][2])}")
    print(f"{len(changed)} tables changed, {bad} beyond the tolerance of {TOLERANCE:g}")
    return int(bad > 0)


FIGURES = ["make_diagrams.py", "make_figures.py", "figures_gibbs.py", "figures_dp.py", "figures_wavelets.py", "figures_effects.py",
           "figures_inference.py", "figures_stochastic.py", "make_media.py", "make_animations.py", "make_tables.py"]


def call(command: str) -> None:
    t0 = time.perf_counter()
    print(f"== {command}", flush=True)
    subprocess.run([sys.executable, *command.split()], cwd=ROOT, check=True)
    print(f"== {command}: {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


def prepare_models() -> None:
    """The figures of chapters 5 to 13 also draw trained models and interpolated images, which are not stored: made once, in results/cache."""
    import run_experiments as E
    need = [f"model_{f}" for f in E.ALL_FOLDS] + ["pooledls_A"] + [f"filter_{d}_{f}" for d in ("bicubic", "average") for f in E.ALL_FOLDS]
    if E.OUTS.exists() and all((E.CACHE / f"{E.CACHE_TAG}_{k}.pkl").exists() for k in need):
        return
    print("== training the models that the older figures draw (once, about 10 min)", flush=True)
    with redirected(E):                                                # the stored tables stay as they are
        E.run_main()
        E.run_ablation()
        E.run_degradation()


def figures() -> int:
    prepare_models()
    before = {p: sha256(p) for p in (ROOT / "docs").rglob("*") if p.suffix in (".png", ".gif", ".md")} | {ROOT / "README.md": sha256(ROOT / "README.md")}
    for f in FIGURES:
        if f == "make_diagrams.py" and not shutil.which("dot"):
            print("== make_diagrams.py skipped: needs Graphviz (dot)")
            continue
        call(f"python/scripts/{f}")
    after = {p: sha256(p) for p in before if p.exists()}
    moved = [p for p in before if after.get(p) != before[p]]
    text = [p.relative_to(ROOT).as_posix() for p in moved if p.suffix == ".md"]
    n = sum(p.suffix != ".md" for p in before)
    print(f"{n - sum(p.suffix != '.md' for p in moved)} of {n} pictures are identical to the last bit (another version of Matplotlib or of a font changes some pixels)")
    print("every table in the documents is unchanged" if not text else f"tables changed in {', '.join(text)}")
    return int(bool(text))


def everything() -> int:
    for c, _, _, _ in CATALOGUE:
        call(f"python/scripts/{c}")
    for f, (name, spec) in BENCHMARK.items():
        print(f"== benchmark: {name}", flush=True)
        subprocess.run([sys.executable, "-m", "dwt_hdphmm.stochastic.benchmark", spec, "--name", name, "--save", f"results/benchmark/{f}"], cwd=ROOT, check=True,
                       env={**os.environ, "PYTHONPATH": str(ROOT / "python")})
    return compare_with_commit()


def show_list() -> int:
    print("| Command (python python/scripts/...) | minutes | chapter | seeds | files in results/ |\n|---|---|---|---|---|")
    for c, minutes, chapter, files in CATALOGUE:
        print(f"| `{c}` | {minutes} | {chapter} | {SEEDS[c]} | {', '.join(f'`{f}`' for f in files)} |")
    print(f"\n{sum(m for _, m, _, _ in CATALOGUE) / 60:.0f} hours in total on two cores")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", nargs="?", default="check", choices=["check", "files", "figures", "all", "compare", "list", "manifest"])
    ap.add_argument("--seed", type=int, default=0, help="which random sample to recompute")
    ap.add_argument("--slow", action="store_true", help="also the checks that take minutes each")
    ap.add_argument("--only", nargs="+", default=[], metavar="CHECK", help=f"of {', '.join(n for n, _, _ in CHECKS)}")
    ap.add_argument("--tolerance", type=float, default=TOLERANCE)
    ap.add_argument("--save", metavar="FILE.csv", help="write the comparison to a file")
    a = ap.parse_args()
    return {"check": lambda: run_checks(a), "files": check_files, "figures": figures, "all": everything, "compare": compare_with_commit,
            "list": show_list, "manifest": write_manifest}[a.what]()


if __name__ == "__main__":
    sys.exit(main())
