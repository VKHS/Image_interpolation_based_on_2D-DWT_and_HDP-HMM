"""Experiments of the repository: main comparison, ablation study, gallery size, sampling budget,
degradation adaptivity and timing.

Usage (from the repository root):
    python python/scripts/run_experiments.py main
    python python/scripts/run_experiments.py ablation
    python python/scripts/run_experiments.py gallery
    python python/scripts/run_experiments.py sweeps
    python python/scripts/run_experiments.py degradation
    python python/scripts/run_experiments.py extended
    python python/scripts/run_experiments.py stages
    python python/scripts/run_experiments.py models          # the bundled models -> models/*.npz, *.mat
    python python/scripts/run_experiments.py all

Protocol: 4-fold split of the 14 natural test images (gallery images never
include the test image), synthetic charts tested with a gallery from all
natural images.  Gallery = 30 LR-HR pairs of 128x128 HR patches unless stated.
All numbers are written to results/*.csv; trained models are cached in
results/cache/ (not versioned).
"""

from __future__ import annotations

import argparse
import copy
import pickle
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm import BASELINES, Config, degrade, train, wzp  # noqa: E402
from dwt_hdphmm.datasets import EXTENDED, FOLDS, SYNTHETIC, gallery, load_test_image, training_images_for  # noqa: E402
from dwt_hdphmm.evaluation import evaluate, timed  # noqa: E402
from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter  # noqa: E402
from dwt_hdphmm.filters import daub8_start, daubechies_filter, half_to_full  # noqa: E402
from dwt_hdphmm.imageio_utils import save_gray, to_uint8_range  # noqa: E402
from dwt_hdphmm.interscale import InterscaleConfig, train_interscale  # noqa: E402
from dwt_hdphmm.model import Model  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402

RES = ROOT / "results"
CACHE = RES / "cache"
OUTS = CACHE / "outputs"
ALL_FOLDS = ["A", "B", "C", "D", "S"]
J_DEFAULT = 30
CACHE_TAG = "v3"


def test_names(fold: str) -> list[str]:
    return list(SYNTHETIC) if fold == "S" else list(FOLDS[fold])


def fold_pairs(fold: str, J: int = J_DEFAULT, degradation: str = "bicubic", seed: int = 7):
    return gallery(training_images_for(fold), J, seed=seed, degradation=degradation)[0]


def cached(key: str, fn):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / f"{CACHE_TAG}_{key}.pkl"
    if f.exists():
        with open(f, "rb") as fh:
            return pickle.load(fh)
    obj = fn()
    with open(f, "wb") as fh:
        pickle.dump(obj, fh)
    return obj


def main_model(fold: str) -> Model:
    return cached(f"model_{fold}", lambda: train(fold_pairs(fold), Config(), verbose=True))


# ------------------------------------------------------------------------------ main
def run_main() -> pd.DataFrame:
    OUTS.mkdir(parents=True, exist_ok=True)
    rows = []
    for fold in ALL_FOLDS:
        model = main_model(fold)
        print(f"fold {fold}: trained in {model.train_seconds:.1f} s")
        for name in test_names(fold):
            hr = load_test_image(name)
            lr = degrade(hr)
            save_gray(OUTS / f"{name}_lr.png", lr)
            methods = dict(BASELINES)
            methods["proposed"] = model.interpolate
            for meth, fn in methods.items():
                out, sec = timed(fn, lr, repeat=2)
                out = to_uint8_range(out)
                save_gray(OUTS / f"{name}_{meth}.png", out)
                r = evaluate(hr, out)
                r.update(image=name, fold=fold, method=meth, seconds=sec,
                         height=hr.shape[0], width=hr.shape[1])
                rows.append(r)
                print(f"  {name:10s} {meth:11s} PSNR {r['PSNR']:.3f}  SSIM {r['SSIM']:.4f}  "
                      f"FSIM {r['FSIM']:.4f}  t {sec:.3f}s")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "main_results.csv", index=False, float_format="%.6f")
    return df


# -------------------------------------------------------------------------- ablation
def shift_compensated_db8(lr: np.ndarray, hr: np.ndarray) -> np.ndarray:
    """Asymmetric Daub-8 WZP with the best integer (bulk group-delay) shift."""
    y = wzp(lr, daubechies_filter(8), "periodic")
    best, best_e = y, np.inf
    for dr in range(-12, 13):
        for dc in range(-12, 13):
            ys = np.roll(np.roll(y, dr, axis=0), dc, axis=1)
            e = np.mean((ys[16:-16, 16:-16] - hr[16:-16, 16:-16]) ** 2)
            if e < best_e:
                best, best_e = ys, e
    return best


def run_ablation() -> pd.DataFrame:
    rows = []
    for fold in ALL_FOLDS:
        pairs = fold_pairs(fold)
        model = main_model(fold)
        h_hdp = model.h
        # filter variants
        c_ls = cached(f"pooledls_{fold}", lambda: learn_filter(
            pairs, FilterLearningConfig(use_hdp=False), PortableRNG(2022)).c)
        two = FilterLearningConfig()
        two.hdp = copy.deepcopy(two.hdp)
        two.hdp.K = 2
        c_two = cached(f"twostate_{fold}", lambda: learn_filter(pairs, two, PortableRNG(2022)).c)
        # detail variants (inter-scale retrained where the trans-band changes)
        def ism(mode, alignment):
            cfg = InterscaleConfig(transband_mode=mode, alignment=alignment)
            return cached(f"ism_{fold}_{mode}_{alignment}",
                          lambda: train_interscale(pairs, h_hdp, cfg, PortableRNG(2022)))
        variants = {
            "spline_only": ism("spline", "centered"),
            "grid_alignment": ism("paper", "grid"),
        }

        def with_details(ismodel, gain_model):
            m = copy.copy(model)
            m.interscale = copy.copy(ismodel)
            m.interscale.cfg = copy.copy(ismodel.cfg)
            m.interscale.cfg.gain_model = gain_model
            return m

        for name in test_names(fold):
            hr = load_test_image(name)
            lr = degrade(hr)
            outs = {
                "A1 Daub-8, no symmetrisation": wzp(lr, daubechies_filter(8), "periodic"),
                "A1b Daub-8, no symm., best shift": shift_compensated_db8(lr, hr),
                "A2 Daub-8 symmetrised (start)": wzp(lr, half_to_full(daub8_start())),
                "A3 least-squares filter (no HDP)": wzp(lr, half_to_full(c_ls)),
                "A4 HDP-HMM filter, two states (K=2)": wzp(lr, half_to_full(c_two)),
                "A5 HDP-HMM filter (WZP, no details)": wzp(lr, h_hdp),
                "A6 + trans-band, fixed gain √2": with_details(model.interscale, "edge").interpolate(lr),
                "A7 + trans-band, constant LS gain": with_details(model.interscale, "constant").interpolate(lr),
                "A8 full: + inter-scale HDP-HMM gains": model.interpolate(lr),
                "A9 full, spline-only trans-band": with_details(variants["spline_only"], "hdp").interpolate(lr),
                "A10 full, grid alignment (Fig. 8 literal)": with_details(variants["grid_alignment"], "hdp").interpolate(lr),
                "A11 oracle level-0 sub-bands": with_details(model.interscale, "oracle").interpolate(lr, Y_true=hr),
            }
            for variant, out in outs.items():
                r = evaluate(hr, out, with_fsim=False)
                r.update(image=name, fold=fold, variant=variant)
                rows.append(r)
            print(f"  {name:10s} " + "  ".join(f"{rows[-k]['PSNR']:.2f}" for k in range(len(outs), 0, -1)))
    df = pd.DataFrame(rows)
    df.to_csv(RES / "ablation.csv", index=False, float_format="%.6f")
    return df


# ------------------------------------------------------------------- gallery size
def run_gallery(sizes=(1, 2, 5, 10, 20, 30, 40, 50), seeds=(7, 11, 13)) -> pd.DataFrame:
    rows = []
    for fold in ALL_FOLDS:
        tests = [(n, load_test_image(n)) for n in test_names(fold)]
        tests = [(n, hr, degrade(hr)) for n, hr in tests]
        for seed in seeds:
            for J in sizes:
                pairs = fold_pairs(fold, J, seed=seed)
                for kind in ("HDP-HMM", "HDP-HMM, equal pair weights", "least squares"):
                    cfg = FilterLearningConfig(use_hdp=(kind != "least squares"),
                                               precision_weights=(kind == "HDP-HMM"))
                    t0 = time.perf_counter()
                    res = learn_filter(pairs, cfg, PortableRNG(2022))
                    sec = time.perf_counter() - t0
                    h = half_to_full(res.c)
                    for n, hr, lr in tests:
                        out = to_uint8_range(wzp(lr, h))
                        r = evaluate(hr, out, with_fsim=False, with_subbands=False)
                        r.update(image=n, fold=fold, seed=seed, J=J, learner=kind, train_seconds=sec,
                                 n_states=(res.n_states_trace[-1] if res.n_states_trace else 0))
                        rows.append(r)
                nt = len(tests)
                print(f"fold {fold} seed {seed} J {J:2d}: "
                      f"HDP {np.mean([r['PSNR'] for r in rows[-3 * nt:-2 * nt]]):.3f}  "
                      f"HDP-eq {np.mean([r['PSNR'] for r in rows[-2 * nt:-nt]]):.3f}  "
                      f"LS {np.mean([r['PSNR'] for r in rows[-nt:]]):.3f}", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "gallery_size.csv", index=False, float_format="%.6f")
    return df


# -------------------------------------------------------------------- sampling budget
def run_sweeps(budgets=(10, 100, 1000, 10000)) -> pd.DataFrame:
    rows = []
    for fold in ALL_FOLDS:
        pairs = fold_pairs(fold)
        tests = [(n, load_test_image(n)) for n in test_names(fold)]
        for B in budgets:
            cfg = FilterLearningConfig(sweeps_per_pair=max(B // 10, 1), final_sweeps=B)
            t0 = time.perf_counter()
            res = learn_filter(pairs, cfg, PortableRNG(2022))
            sec = time.perf_counter() - t0
            h = half_to_full(res.c)
            for n, hr in tests:
                lr = degrade(hr)
                r = evaluate(hr, wzp(lr, h), with_fsim=False, with_subbands=False)
                r.update(image=n, fold=fold, final_sweeps=B, train_seconds=sec,
                         n_states=res.n_states_trace[-1])
                rows.append(r)
            print(f"fold {fold} sweeps {B:6d}: {sec:7.1f}s  PSNR {np.mean([r['PSNR'] for r in rows[-len(tests):]]):.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "sweeps.csv", index=False, float_format="%.6f")
    return df


# ---------------------------------------------------------------- degradation study
def run_degradation() -> pd.DataFrame:
    rows = []
    for fold in ALL_FOLDS:
        filt = {}
        for deg in ("bicubic", "average"):
            pairs = fold_pairs(fold, degradation=deg)
            filt[deg] = cached(f"filter_{deg}_{fold}", lambda: learn_filter(
                pairs, FilterLearningConfig(), PortableRNG(2022)).c)
        for name in test_names(fold):
            hr = load_test_image(name)
            for test_deg in ("bicubic", "average"):
                lr = degrade(hr, test_deg)
                outs = {"bicubic interpolation": BASELINES["bicubic"](lr),
                        "Daub-8 start": BASELINES["wzp_db8sym"](lr),
                        "learned on bicubic pairs": wzp(lr, half_to_full(filt["bicubic"])),
                        "learned on average pairs": wzp(lr, half_to_full(filt["average"]))}
                for meth, out in outs.items():
                    r = evaluate(hr, out, with_fsim=False, with_subbands=False)
                    r.update(image=name, fold=fold, test_degradation=test_deg, method=meth)
                    rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(RES / "degradation.csv", index=False, float_format="%.6f")
    return df


# ------------------------------------------------------------------- extended test set
def run_extended() -> pd.DataFrame:
    """Ten further images (never used for training) interpolated with the fold-S model; slanted-edge
    MTF and grating modulation of every method."""
    from dwt_hdphmm.examples import effects as E
    from dwt_hdphmm.examples import targets as T
    out_dir = OUTS / "extended"
    out_dir.mkdir(parents=True, exist_ok=True)
    model = main_model("S")
    methods = dict(BASELINES)
    methods["proposed"] = model.interpolate
    rows, outputs = [], {}
    for name in EXTENDED:
        hr = load_test_image(name)
        lr = degrade(hr)
        save_gray(out_dir / f"{name}_lr.png", lr)
        for meth, fn in methods.items():
            out, sec = timed(fn, lr, repeat=2)
            out = to_uint8_range(out)
            save_gray(out_dir / f"{name}_{meth}.png", out)
            outputs[(name, meth)] = out
            r = evaluate(hr, out)
            r.update(image=name, fold="S", method=meth, seconds=sec, height=hr.shape[0], width=hr.shape[1])
            rows.append(r)
            print(f"  {name:13s} {meth:11s} PSNR {r['PSNR']:.3f}  SSIM {r['SSIM']:.4f}  FSIM {r['FSIM']:.4f}")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "extended_results.csv", index=False, float_format="%.6f")
    # slanted-edge MTF (system MTF: bicubic down-sampling followed by the interpolator)
    mtf_rows = []
    hr = load_test_image("slanted_edge")
    for meth in ["HR"] + list(methods):
        img = hr if meth == "HR" else outputs[("slanted_edge", meth)]
        f, m = E.mtf_slanted_edge(img)
        for fi, mi in zip(f, m):
            if fi <= 0.5 + 1e-9:
                mtf_rows.append({"method": meth, "freq": fi, "mtf": mi, "mtf50": E.mtf50(f, m)})
    pd.DataFrame(mtf_rows).to_csv(RES / "extended_mtf.csv", index=False, float_format="%.6f")
    # grating modulation transfer
    g, freqs, groups = T.sine_gratings(256, 512)
    hr = load_test_image("gratings")
    ref = E.grating_modulation(hr, freqs, groups)
    g_rows = []
    for meth in methods:
        mo = E.grating_modulation(outputs[("gratings", meth)], freqs, groups)
        for o, label in enumerate(("vertical bars", "horizontal bars")):
            for f, v, r0 in zip(freqs, mo[o], ref[o]):
                g_rows.append({"method": meth, "orientation": label, "freq": f, "modulation": v / r0})
    pd.DataFrame(g_rows).to_csv(RES / "extended_gratings.csv", index=False, float_format="%.6f")
    return df


def run_extended_stages() -> pd.DataFrame:
    """Where the gain comes from, image by image: the stages of the method on the extended set.

    bicubic -> WZP with the Daub-8 start -> WZP with the learned filter -> + inter-scale details
    (the proposed method) -> + oracle details (the true residual sub-bands: the ceiling of any detail
    predictor with this filter).  The interpolators are also run on LR images that are *not* rounded
    to 8 bits, which isolates the effect of the LR quantisation noise.
    """
    model = main_model("S")
    oracle = copy.copy(model)
    oracle.interscale = copy.copy(model.interscale)
    oracle.interscale.cfg = copy.copy(model.interscale.cfg)
    oracle.interscale.cfg.gain_model = "oracle"
    rows = []
    for name in EXTENDED:
        hr = load_test_image(name)
        for quant in (True, False):
            lr = degrade(hr, quantize=quant)
            stages = {"bicubic": lambda: BASELINES["bicubic"](lr),
                      "learned filter (WZP)": lambda: wzp(lr, model.h),
                      "proposed": lambda: model.interpolate(lr)}
            if quant:
                stages = {"bicubic": stages["bicubic"],
                          "Daub-8 start (WZP)": lambda: BASELINES["wzp_db8sym"](lr),
                          "learned filter (WZP)": stages["learned filter (WZP)"],
                          "proposed": stages["proposed"],
                          "oracle details": lambda: oracle.interpolate(lr, Y_true=hr)}
            for stage, fn in stages.items():
                out = fn()
                r = evaluate(hr, out, with_fsim=False, with_subbands=False)
                err = to_uint8_range(out) - hr
                r.update(image=name, fold="S", stage=stage, lr_quantised=quant, err_std=float(np.std(err)))
                rows.append(r)
                print(f"  {name:13s} {'8-bit' if quant else 'float'} {stage:22s} PSNR {r['PSNR']:.3f}")
    df = pd.DataFrame(rows)
    df.to_csv(RES / "extended_stages.csv", index=False, float_format="%.6f")
    return df


# ---------------------------------------------------------------------------- models
BUNDLED = {"S": "dwt_hdphmm_bicubic_x2", "A": "dwt_hdphmm_bicubic_x2_foldA"}


def run_models() -> None:
    """The bundled models: trained on all fourteen photographs (fold S, the one that ``upscale`` uses) and without ``camera`` (fold A)."""
    for fold, name in BUNDLED.items():
        for suffix in (".npz", ".mat"):
            main_model(fold).save((ROOT / "models" / name).with_suffix(suffix))
    main_model("S").save(ROOT / "python" / "dwt_hdphmm" / "data" / "dwt_hdphmm_bicubic_x2.npz")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["main", "ablation", "gallery", "sweeps", "degradation", "extended",
                                     "stages", "models", "all"])
    a = ap.parse_args()
    RES.mkdir(exist_ok=True)
    todo = (["main", "ablation", "gallery", "sweeps", "degradation", "extended", "stages", "models"] if a.what == "all"
            else [a.what])
    for w in todo:
        t0 = time.perf_counter()
        {"main": run_main, "ablation": run_ablation, "gallery": run_gallery,
         "sweeps": run_sweeps, "degradation": run_degradation, "extended": run_extended,
         "stages": run_extended_stages, "models": run_models}[w]()
        print(f"== {w} done in {time.perf_counter() - t0:.0f} s")
