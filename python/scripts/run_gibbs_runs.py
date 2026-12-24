"""Gibbs-sampler test runs (docs/10_gibbs_sampling.md).

    python python/scripts/run_gibbs_runs.py all      # or: filter | truncation | prior | hmm | interscale

filter      four chains of the filter-learning sampler (fold-A gallery, 30 pairs) started from
            four different initialisations: traces, split R-hat, ESS, co-assignment of the bins
truncation  weak-limit truncation K = 2 ... 30: occupied states, posterior filter, PSNR
prior       sensitivity of the posterior filter to the NIG prior (k0, b0) and to fixed alpha/gamma
hmm         blocked (FFBS) against single-site state updates on synthetic HMM data
interscale  inter-scale HDP-HMM of fold A with the default (150 sweeps) and a 4x longer run

Outputs: results/gibbs_*.csv and results/gibbs/*.npz (traces for the figures).
"""

from __future__ import annotations

import argparse
import copy
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm import degrade, psnr, wzp  # noqa: E402
from dwt_hdphmm.datasets import FOLDS, gallery, load_test_image, training_images_for  # noqa: E402
from dwt_hdphmm.diagnostics import coassignment, ess, split_rhat  # noqa: E402
from dwt_hdphmm.examples.gibbs import matched_hamming, purity_error, simulate_hmm, single_site_sweep  # noqa: E402
from dwt_hdphmm.filter_learning import FilterLearningConfig, lm_fit  # noqa: E402
from dwt_hdphmm.filters import SQRT2, amplitude_to_half, daub8_start, half_to_amplitude, half_to_full  # noqa: E402
from dwt_hdphmm.hdphmm import HDPHMM, HDPHMMConfig, two_state_assignment  # noqa: E402
from dwt_hdphmm.imageio_utils import to_uint8_range  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402

RES = ROOT / "results"
TRACES = RES / "gibbs"
INITS = ["two-state seed", "one state", "seven states", "random"]


# ------------------------------------------------------------------------- data
def filter_data(fold: str = "A", J: int = 30):
    """Frequency-coefficient sequences (bins 1..7) and Laplace precision weights of the gallery."""
    pairs = gallery(training_images_for(fold), J)[0]
    cfg = FilterLearningConfig()
    c0 = daub8_start()
    Y, V = [], []
    for X, Yhr in pairs:
        c, _, cov = lm_fit(X, Yhr, c0, cfg.lm_iters)
        Y.append(half_to_amplitude(c)[1:] / SQRT2)
        V.append(np.maximum(np.diag(cov) / 2.0, 1e-300))
    Y, V = np.array(Y), np.array(V)
    return Y, np.median(V) / V


def initial_path(kind: str, rng: PortableRNG, K: int) -> np.ndarray:
    a_start = half_to_amplitude(daub8_start())[1:] / SQRT2
    if kind == "two-state seed":
        return two_state_assignment(a_start[None, :], 0.5)[0]
    if kind == "one state":
        return np.zeros(7, dtype=np.int64)
    if kind == "seven states":
        return np.arange(7, dtype=np.int64)
    return np.minimum((rng.uniform(7) * K).astype(np.int64), K - 1)


def run_chain(Y, Wt, hdp: HDPHMMConfig, seed: int, init: str, sweeps: int):
    """One chain of the collapsed shared-path sampler; returns per-sweep traces."""
    rng = PortableRNG(seed)
    model = HDPHMM(copy.deepcopy(hdp), rng)
    path = initial_path(init, rng, hdp.K)
    model.init_params_from_assignment(Y, np.repeat(path[None, :], Y.shape[0], axis=0))
    paths = np.empty((sweeps, 7), dtype=np.int64)
    amps = np.empty((sweeps, 7))
    amps0 = model.state.mu[path].copy()              # initial state (before the first sweep)
    path0 = path.copy()
    t0 = time.perf_counter()
    for it in range(sweeps):
        path = model.sweep_shared_collapsed(Y, path, Wt)
        paths[it] = path
        amps[it] = model.state.mu[path]
    sec = time.perf_counter() - t0
    return {"paths": paths, "amps": amps, "amps0": amps0, "path0": path0,
            "n_states": np.array(model.log.n_states),
            "loglik": np.array(model.log.loglik), "alpha": np.array(model.log.alpha),
            "gamma": np.array(model.log.gamma), "seconds": sec}


def wzp_psnr(a_post: np.ndarray, names) -> float:
    """Mean PSNR of wavelet zero padding with the filter of posterior amplitudes (bins 1..7)."""
    h = half_to_full(amplitude_to_half(SQRT2 * np.concatenate([[1.0], a_post])))
    vals = []
    for n in names:
        hr = load_test_image(n)
        vals.append(psnr(hr, to_uint8_range(wzp(degrade(hr), h))))
    return float(np.mean(vals))


# ----------------------------------------------------------------------- filter
def run_filter(sweeps: int = 3000, burn: int = 1000):
    TRACES.mkdir(parents=True, exist_ok=True)
    Y, Wt = filter_data("A")
    hdp = FilterLearningConfig().hdp
    chains = [run_chain(Y, Wt, hdp, 101 + i, init, sweeps) for i, init in enumerate(INITS)]
    np.savez_compressed(TRACES / "filter_chains.npz", Y=Y, Wt=Wt, inits=np.array(INITS),
                        **{f"{k}_{i}": ch[k] for i, ch in enumerate(chains)
                           for k in ("paths", "amps", "amps0", "path0", "n_states", "loglik", "alpha", "gamma")})
    rows = []
    post = slice(burn, sweeps)
    quantities = [(f"a{k + 1} (bin {k + 1}π/8)", lambda ch, k=k: ch["amps"][post, k]) for k in range(7)]
    quantities += [("occupied states", lambda ch: ch["n_states"][post].astype(float)),
                   ("alpha", lambda ch: ch["alpha"][post]), ("gamma", lambda ch: ch["gamma"][post]),
                   ("log-likelihood", lambda ch: ch["loglik"][post])]
    for name, get in quantities:
        X = np.array([get(ch) for ch in chains])
        rows.append({"quantity": name, "mean": X.mean(), "sd": X.std(ddof=1),
                     "q05": np.percentile(X, 5), "q95": np.percentile(X, 95),
                     "rhat": split_rhat(X), "ess": ess(X), "draws": X.size})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gibbs_filter_diagnostics.csv", index=False, float_format="%.6f")
    C = coassignment(np.vstack([ch["paths"][post] for ch in chains]))
    np.savetxt(RES / "gibbs_filter_coassignment.csv", C, delimiter=",", fmt="%.4f")
    print(df.round(4).to_string(index=False))
    print("seconds per chain:", [round(ch["seconds"], 1) for ch in chains])
    return df


def run_truncation(Ks=(2, 3, 4, 6, 8, 12, 20, 30), sweeps: int = 2000, burn: int = 1000):
    Y, Wt = filter_data("A")
    rows = []
    for K in Ks:
        hdp = copy.deepcopy(FilterLearningConfig().hdp)
        hdp.K = K
        ch = run_chain(Y, Wt, hdp, 101, "two-state seed", sweeps)
        a_post = ch["amps"][burn:].mean(axis=0)
        rows.append({"K": K, "occupied_states": ch["n_states"][burn:].mean(),
                     **{f"a{k + 1}": a_post[k] for k in range(7)},
                     "psnr_foldA": wzp_psnr(a_post, FOLDS["A"]), "ms_per_sweep": 1000 * ch["seconds"] / sweeps})
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gibbs_truncation.csv", index=False, float_format="%.6f")
    return df


def run_prior(sweeps: int = 2000, burn: int = 1000):
    Y, Wt = filter_data("A")
    base = FilterLearningConfig().hdp
    settings = [("default (k0 = 1e-3, b0 = 4e-4)", {})]
    settings += [(f"k0 = {v:g}", {"k0": v}) for v in (1e-4, 1e-2, 1e-1)]
    settings += [(f"b0 = {v:g}", {"b0": v}) for v in (1e-4, 1.6e-3, 6.4e-3)]
    settings += [("alpha, gamma fixed at 1", {"resample_hyper": False})]
    rows = []
    for label, change in settings:
        hdp = copy.deepcopy(base)
        for k, v in change.items():
            setattr(hdp, k, v)
        ch = run_chain(Y, Wt, hdp, 101, "two-state seed", sweeps)
        a_post = ch["amps"][burn:].mean(axis=0)
        rows.append({"setting": label, "occupied_states": ch["n_states"][burn:].mean(),
                     **{f"a{k + 1}": a_post[k] for k in range(7)},
                     "psnr_foldA": wzp_psnr(a_post, FOLDS["A"])})
        print({k: round(v, 4) if isinstance(v, float) else v for k, v in rows[-1].items()})
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gibbs_prior_sensitivity.csv", index=False, float_format="%.6f")
    return df


# -------------------------------------------------------------------------- HMM
def run_hmm(sweeps: int = 400, n_chains: int = 4):
    TRACES.mkdir(parents=True, exist_ok=True)
    K_true = 4
    stay = 0.97
    Pi = np.full((K_true, K_true), (1 - stay) / (K_true - 1))
    np.fill_diagonal(Pi, stay)
    means, sds = np.array([-4.5, -1.5, 1.5, 4.5]), np.full(K_true, 0.9)
    Yd, z_true = simulate_hmm(10, 300, np.full(K_true, 0.25), Pi, means, sds, PortableRNG(7))
    cfg = HDPHMMConfig(K=12, m0=0.0, k0=0.01, a0=2.0, b0=1.0)
    out, rows = {"Y": Yd, "z_true": z_true}, []
    for scheme in ("FFBS (blocked)", "single-site"):
        key = "ffbs" if scheme.startswith("FFBS") else "single"
        for c in range(n_chains):
            rng = PortableRNG(500 + c)
            hmm = HDPHMM(copy.deepcopy(cfg), rng)
            z = np.zeros_like(z_true)
            hmm.init_params_from_assignment(Yd, z)
            ham, pur = np.empty(sweeps), np.empty(sweeps)
            t0 = time.perf_counter()
            for it in range(sweeps):
                z = hmm.sweep(Yd, None, z) if key == "ffbs" else single_site_sweep(hmm, Yd, z)
                ham[it] = matched_hamming(z_true, z)
                pur[it] = purity_error(z_true, z)
            sec = time.perf_counter() - t0
            out[f"{key}_ham_{c}"] = ham
            out[f"{key}_pur_{c}"] = pur
            out[f"{key}_ll_{c}"] = np.array(hmm.log.loglik)
            out[f"{key}_ns_{c}"] = np.array(hmm.log.n_states)
            out[f"{key}_z_{c}"] = z
            rows.append({"scheme": scheme, "chain": c, "matched_error_last50": ham[-50:].mean(),
                         "purity_error_last50": pur[-50:].mean(),
                         "sweeps_to_purity_5pct": int(np.argmax(pur < 0.05)) if (pur < 0.05).any() else -1,
                         "states_last50": float(np.mean(hmm.log.n_states[-50:])),
                         "ms_per_sweep": 1000 * sec / sweeps})
            print(rows[-1])
    for key, scheme in (("ffbs", "FFBS (blocked)"), ("single", "single-site")):
        L = np.array([out[f"{key}_ll_{c}"][sweeps // 2:] for c in range(n_chains)])
        for r in rows:
            if r["scheme"] == scheme:
                r["rhat_loglik"] = split_rhat(L)
                r["ess_loglik"] = ess(L)
    np.savez_compressed(TRACES / "hmm_runs.npz", **out)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gibbs_hmm_samplers.csv", index=False, float_format="%.6f")
    return df


# ----------------------------------------------------------------- inter-scale sampler
def run_interscale(budgets=((150, 75, 15), (600, 300, 60))):
    """Inter-scale HDP-HMM of fold A trained with the default and with a four times longer run."""
    import pickle
    from dwt_hdphmm.interscale import InterscaleConfig, predict_details, train_interscale
    from dwt_hdphmm.model import Model
    with open(RES / "cache" / "v3_model_A.pkl", "rb") as fh:
        base = pickle.load(fh)
    pairs = gallery(training_images_for("A"), 30)[0]
    rows, traces = [], {}
    for sweeps, burn, thin in budgets:
        cfg = InterscaleConfig(sweeps=sweeps, burn_in=burn, thin=thin)
        t0 = time.perf_counter()
        ism = train_interscale(pairs, base.h, cfg, PortableRNG(2022))
        sec = time.perf_counter() - t0
        model = Model(base.c, ism, base.cfg)
        ps, gabs = [], []
        for n in FOLDS["A"]:
            hr = load_test_image(n)
            lr = degrade(hr)
            ps.append(psnr(hr, to_uint8_range(model.interpolate(lr))))
            _, gains, _ = predict_details(lr, base.h, ism)
            gabs.append(np.concatenate([np.abs(g).ravel() for g in gains]))
        gabs = np.concatenate(gabs)
        for o in ("LH", "HL", "HH"):
            traces[f"{o}_{sweeps}_ll"] = np.array(ism.orient[o].loglik_trace)
            traces[f"{o}_{sweeps}_ns"] = np.array(ism.orient[o].n_states_trace)
        rows.append({"sweeps": sweeps, "burn_in": burn, "thin": thin, "psnr_foldA": float(np.mean(ps)),
                     "median_abs_gain": float(np.median(gabs)), "p99_abs_gain": float(np.percentile(gabs, 99)),
                     "seconds": sec})
        print(rows[-1])
    np.savez_compressed(TRACES / "interscale_runs.npz", **traces)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gibbs_interscale_budget.csv", index=False, float_format="%.6f")
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["filter", "truncation", "prior", "hmm", "interscale", "all"])
    a = ap.parse_args()
    todo = ["filter", "truncation", "prior", "hmm", "interscale"] if a.what == "all" else [a.what]
    for w in todo:
        t0 = time.perf_counter()
        {"filter": run_filter, "truncation": run_truncation, "prior": run_prior, "hmm": run_hmm,
         "interscale": run_interscale}[w]()
        print(f"== {w} done in {time.perf_counter() - t0:.0f} s")
