"""Figures of docs/13_effect_gallery.md: what the method does to ten images it never saw in training.

    python python/scripts/run_experiments.py extended    # results/extended_*.csv
    python python/scripts/run_experiments.py stages      # results/extended_stages.csv
    python python/scripts/figures_effects.py             # docs/figures/effects/*.png

The interpolated images are recomputed here with the fold-S model (trained on the fourteen
photographs of folds A-D only).
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402
from make_figures import (AQUA, AXIS, BLUE, DIVERGING, GRAY_SERIES, GREEN, INK, INK2, MAGENTA,  # noqa: E402
                          ORANGE, RED, VIOLET, YELLOW, gray, load_model, plt)

from dwt_hdphmm import BASELINES, degrade, wzp  # noqa: E402
from dwt_hdphmm.datasets import EXTENDED, EXTENDED_PHOTOS, load_test_image  # noqa: E402
from dwt_hdphmm.examples import effects as E  # noqa: E402
from dwt_hdphmm.imageio_utils import to_uint8_range  # noqa: E402
from dwt_hdphmm.metrics import psnr, ssim  # noqa: E402

OUT = mf.FIG / "effects"
RES = mf.RES

# entity colours, shared with the rest of the documentation
MCOL = {"HR": INK, "nearest": "#c9c9c9", "bilinear": "#b0b0b0", "bicubic": GRAY_SERIES, "lanczos3": GREEN,
        "wzp_db8": VIOLET, "wzp_db8sym": ORANGE, "proposed": BLUE}
MLAB = {"HR": "HR reference", "nearest": "nearest", "bilinear": "bilinear", "bicubic": "bicubic",
        "lanczos3": "Lanczos-3", "wzp_db8": "WZP, Daub-8 (no symm.)", "wzp_db8sym": "Daub-8 start (WZP)",
        "proposed": "proposed (DWT + HDP-HMM)"}

WHAT = {"cell": "quantitative phase image, smooth (CC0)", "clock": "motion-blurred photograph (public domain)",
        "slanted_edge": "5° edge: MTF (ISO 12233)", "gratings": "sine gratings 0.03–0.24 cycles/px",
        "dead_leaves": "occluding discs, scale-invariant", "fractal_noise": "1/f² noise: no edges",
        "checkerboard": "rotated checkerboard: aliasing", "phantom": "Shepp–Logan phantom",
        "blobs": "smooth binary blobs", "document": "rendered text, five sizes"}

CROPS = {"gratings": (8, 384, 112), "checkerboard": (64, 64, 112), "phantom": (124, 72, 112),
         "dead_leaves": (200, 200, 112), "blobs": (40, 40, 112), "document": (110, 8, 96),
         "clock": (80, 140, 112), "slanted_edge": (72, 72, 112), "fractal_noise": (200, 200, 112),
         "cell": (300, 364, 112)}

_CACHE: dict = {}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote effects/" + name)


def outputs(name):
    """HR image and the 8-bit outputs of the compared methods (fold-S model)."""
    if name not in _CACHE:
        model = _CACHE.setdefault("_model", load_model("S"))
        hr = load_test_image(name).astype(np.float64)
        lr = degrade(hr)
        outs = {m: to_uint8_range(BASELINES[m](lr)) for m in ("bicubic", "lanczos3", "wzp_db8sym")}
        outs["proposed"] = to_uint8_range(model.interpolate(lr))
        _CACHE[name] = (hr, lr, outs)
    return _CACHE[name]


# --------------------------------------------------------------------------- e01
def e01_extended_images():
    fig, axes = plt.subplots(2, 5, figsize=(17.5, 8.2))
    for ax, name in zip(axes.ravel(), EXTENDED):
        im = load_test_image(name)
        gray(ax, im)
        kind = "photograph" if name in EXTENDED_PHOTOS else "synthetic"
        ax.set_title(f"{name}  {im.shape[1]}×{im.shape[0]} · {kind}\n{WHAT[name]}", fontsize=9)
    fig.suptitle("Extended test set: ten images that were never part of any training gallery "
                 "(interpolated with the fold-S model)", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "e01_extended_images")


# --------------------------------------------------------------------------- e02 / e03
def _effect_rows(names, fname, title):
    cols = ["HR (crop)", "bicubic", "proposed", "error, bicubic", "error, proposed",
            "proposed − bicubic"]
    fig, axes = plt.subplots(len(names), 6, figsize=(17, 3.05 * len(names) + 0.6))
    for i, name in enumerate(names):
        hr, lr, outs = outputs(name)
        r0, c0, s = CROPS[name]
        sl = np.s_[r0:r0 + s, c0:c0 + s]
        pb, pp = psnr(hr, outs["bicubic"]), psnr(hr, outs["proposed"])
        sb, sp = ssim(hr, outs["bicubic"]), ssim(hr, outs["proposed"])
        gray(axes[i, 0], hr[sl])
        gray(axes[i, 1], outs["bicubic"][sl])
        gray(axes[i, 2], outs["proposed"][sl])
        v = float(max(2, 5 * round(np.percentile(np.abs(outs["bicubic"] - hr), 99.5) / 5)))
        for j, (img, vmax) in enumerate(((outs["bicubic"] - hr, v), (outs["proposed"] - hr, v),
                                         (outs["proposed"] - outs["bicubic"], v)), start=3):
            ax = axes[i, j]
            ax.imshow(img[sl], cmap=DIVERGING, vmin=-vmax, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
        axes[i, 0].set_ylabel(name, fontsize=10.5, color=INK)
        axes[i, 1].set_title(f"bicubic: {pb:.2f} dB, SSIM {sb:.3f}", fontsize=8.8)
        axes[i, 2].set_title(f"proposed: {pp:.2f} dB, SSIM {sp:.3f}", fontsize=8.8)
        axes[i, 0].set_title("HR (crop)", fontsize=8.8)
        axes[i, 3].set_title(f"error, bicubic (±{v:g})", fontsize=8.8)
        axes[i, 4].set_title(f"error, proposed (±{v:g})", fontsize=8.8)
        axes[i, 5].set_title(f"proposed − bicubic (±{v:g}): {pp - pb:+.2f} dB", fontsize=8.8)
    del cols
    fig.suptitle(title, fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, fname)


def e02_effect_synthetic():
    _effect_rows(["gratings", "checkerboard", "phantom", "dead_leaves", "blobs"], "e02_effect_synthetic",
                 "What the method changes on synthetic targets (PSNR / SSIM on the whole image; "
                 "colour maps: blue < 0 < red, range per row in the titles)")


def e03_effect_photos_and_text():
    _effect_rows(["document", "clock", "slanted_edge", "fractal_noise", "cell"], "e03_effect_photos_and_text",
                 "What the method changes on text, photographs, an edge and noise (PSNR / SSIM on the whole "
                 "image; colour maps: blue < 0 < red, range per row in the titles)")


# --------------------------------------------------------------------------- e04
def e04_mtf():
    m = pd.read_csv(RES / "extended_mtf.csv")
    order = ["HR", "nearest", "bilinear", "bicubic", "lanczos3", "wzp_db8", "wzp_db8sym", "proposed"]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.8), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    for meth in ["HR", "bicubic", "lanczos3", "wzp_db8sym", "proposed"]:
        d = m[m.method == meth]
        ax.plot(d.freq, d.mtf, color=MCOL[meth], lw=2.0 if meth in ("HR", "proposed") else 1.5,
                label=f"{MLAB[meth]}: MTF50 = {d.mtf50.iloc[0]:.3f}")
    ax.axvline(0.25, color=INK2, lw=0.8, ls=":")
    ax.text(0.253, 1.02, "LR Nyquist", fontsize=7.5, color=INK2)
    ax.axhline(0.5, color=AXIS, lw=0.8)
    ax.set_xlim(0, 0.5)
    ax.set_ylim(0, 1.08)
    ax.set_xlabel("spatial frequency (cycles per HR pixel)")
    ax.set_ylabel("MTF")
    ax.set_title("(a) system MTF from the slanted edge: bicubic ↓2 followed by ×2")
    ax.legend(fontsize=7.5, loc="lower left")
    ax = axes[1]
    vals = [(meth, m[m.method == meth].mtf50.iloc[0]) for meth in order]
    y = np.arange(len(vals))
    ax.barh(y, [v for _, v in vals], color=[MCOL[k] for k, _ in vals], height=0.62)
    for yi, (_, v) in zip(y, vals):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels([MLAB[k] for k, _ in vals], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, 0.6)
    ax.set_xlabel("MTF50 (cycles per pixel)")
    ax.set_title("(b) frequency at which contrast halves")
    ax = axes[2]
    hr, lr, outs = outputs("slanted_edge")
    row = 128
    xs = np.arange(96, 160)
    ax.plot(xs, hr[row, xs], color=INK, lw=2.0, label="HR")
    for meth in ("bicubic", "wzp_db8sym", "proposed"):
        ax.plot(xs, outs[meth][row, xs], color=MCOL[meth], lw=1.5, label=MLAB[meth],
                marker="o" if meth == "proposed" else None, ms=2.5)
    ax.set_xlabel("column (HR pixels), row 128")
    ax.set_ylabel("grey level")
    ax.set_title("(c) one row across the edge")
    ax.legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "e04_slanted_edge_mtf")
    return {k: round(float(v), 4) for k, v in vals}


# --------------------------------------------------------------------------- e05
def e05_gratings():
    g = pd.read_csv(RES / "extended_gratings.csv")
    meths = ["nearest", "bilinear", "bicubic", "lanczos3", "wzp_db8sym", "proposed"]
    fig = plt.figure(figsize=(17, 8.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1, 0.95], hspace=0.35)
    for j, ori in enumerate(("vertical bars", "horizontal bars")):
        ax = fig.add_subplot(gs[0, 2 * j:2 * j + 2])
        for meth in meths:
            d = g[(g.method == meth) & (g.orientation == ori)]
            ax.plot(d.freq, d.modulation, color=MCOL[meth], marker="o", ms=4,
                    lw=2.0 if meth == "proposed" else 1.4, label=MLAB[meth])
        ax.axhline(1, color=AXIS, lw=0.8)
        ax.set_ylim(0, 1.25)
        ax.set_xlabel("grating frequency (cycles per HR pixel)")
        ax.set_ylabel("output amplitude / HR amplitude")
        ax.set_title(f"({'ab'[j]}) {ori}: modulation transfer of the whole chain (bicubic ↓2, ×2)")
        ax.legend(fontsize=7.5, loc="lower left", ncol=2)
    hr, lr, outs = outputs("gratings")
    sl = np.s_[0:128, 320:512]
    panels = [("HR", hr), ("LR (nearest ×2, for display)", np.kron(lr, np.ones((2, 2)))),
              ("bicubic", outs["bicubic"]), ("proposed", outs["proposed"])]
    for j, (lab, img) in enumerate(panels):
        ax = fig.add_subplot(gs[1, j])
        gray(ax, img[sl], f"{lab}: 0.15–0.24 cycles/px")
    fig.suptitle("Sine gratings: how much of each frequency survives down-sampling and interpolation",
                 fontsize=12, y=0.98)
    save(fig, "e05_grating_modulation")
    out = {}
    for meth in ("bicubic", "proposed"):
        d = g[(g.method == meth) & (g.orientation == "vertical bars")]
        out[meth] = dict(zip(np.round(d.freq, 2), np.round(d.modulation, 3)))
    return out


# --------------------------------------------------------------------------- e06
def e06_radial_spectra():
    names = ["dead_leaves", "fractal_noise", "phantom", "cell"]
    fig, axes = plt.subplots(2, 4, figsize=(17.5, 8.0), sharex=True)
    res = {}
    for j, name in enumerate(names):
        hr, lr, outs = outputs(name)
        f, Ph = E.radial_power_spectrum(hr, 48)
        ax = axes[0, j]
        ax.semilogy(f, Ph, color=INK, lw=2.0, label="HR")
        for meth in ("bicubic", "wzp_db8sym", "proposed"):
            _, P = E.radial_power_spectrum(outs[meth], 48)
            ax.semilogy(f, P, color=MCOL[meth], lw=1.5, label=MLAB[meth])
            axes[1, j].plot(f, np.sqrt(P / Ph), color=MCOL[meth], lw=1.6, label=MLAB[meth])
            if meth in ("bicubic", "proposed"):
                band = (f > 0.1) & (f < 0.22)
                res[(name, meth)] = round(float(np.mean(np.sqrt(P[band] / Ph[band]))), 3)
        ax.set_title(name)
        ax.axvline(0.25, color=INK2, lw=0.8, ls=":")
        if j == 0:
            ax.set_ylabel("radial power spectrum")
            ax.legend(fontsize=7.5, loc="lower left")
        ax = axes[1, j]
        ax.axhline(1, color=AXIS, lw=0.8)
        ax.axvline(0.25, color=INK2, lw=0.8, ls=":")
        ax.set_ylim(0, 1.4 if name != "cell" else 4.0)
        if name == "cell":
            ax.text(0.27, 3.6, "HR has almost no power here:\nthe outputs show interpolated\nLR rounding noise",
                    fontsize=7.5, color=INK2)
        ax.set_xlabel("frequency (cycles per HR pixel)")
        if j == 0:
            ax.set_ylabel("amplitude ratio √(P_out / P_HR)")
    fig.suptitle("Radial spectra: the learned filter restores the band below the LR Nyquist frequency "
                 "(dotted, 0.25 cycles/px); what the down-sampling removed above it is not recreated",
                 fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "e06_radial_spectra")
    return {f"{k[0]}/{k[1]}": v for k, v in res.items()}


# --------------------------------------------------------------------------- e07
def e07_stage_gains():
    st = pd.read_csv(RES / "extended_stages.csv")
    q = st[st.lr_quantised]
    piv = q.pivot_table(index="image", columns="stage", values="PSNR")
    names = list(EXTENDED)
    base = piv.loc[names, "bicubic"]
    stages = [("Daub-8 start (WZP)", ORANGE, "s"), ("learned filter (WZP)", AQUA, "D"),
              ("proposed", BLUE, "o"), ("oracle details", GRAY_SERIES, "^")]
    ex = pd.read_csv(RES / "extended_results.csv")
    sp = ex.pivot_table(index="image", columns="method", values="SSIM")
    fig, axes = plt.subplots(1, 2, figsize=(17, 5.6), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    y = np.arange(len(names))
    for yi, nm in enumerate(names):
        vals = [piv.loc[nm, s] - base[nm] for s, _, _ in stages]
        ax.hlines(yi, min(0, min(vals)), max(vals), color="#ececec", lw=6, zorder=1)
    for s_, col, mk in stages:
        if s_ == "learned filter (WZP)":
            ax.plot(piv.loc[names, s_] - base, y, mk, mfc="none", mec=col, mew=1.8, ms=13, zorder=5,
                    label=s_ + " (hollow: coincides with proposed)")
        else:
            ax.plot(piv.loc[names, s_] - base, y, mk, color=col, ms=8 if s_ == "proposed" else 7, mec="white",
                    mew=0.8, zorder=3 if s_ != "proposed" else 4, label=s_)
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([f"{nm} ({base[nm]:.1f} dB)" for nm in names])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlabel("PSNR gain over bicubic interpolation (dB); bicubic PSNR in brackets")
    ax.set_title("(a) where the gain comes from: start filter → learned filter → + HDP-HMM details "
                 "→ (oracle details)")
    ax.legend(fontsize=8, loc="upper center", ncol=4, bbox_to_anchor=(0.45, -0.12))
    ax = axes[1]
    d_ssim = sp.loc[names, "proposed"] - sp.loc[names, "bicubic"]
    d_lan = sp.loc[names, "lanczos3"] - sp.loc[names, "bicubic"]
    ax.barh(y - 0.18, d_ssim, height=0.34, color=BLUE, label="proposed − bicubic")
    ax.barh(y + 0.18, d_lan, height=0.34, color=GREEN, label="Lanczos-3 − bicubic")
    ax.axvline(0, color=INK2, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_ylim(len(names) - 0.4, -0.6)
    ax.set_xlabel("SSIM change")
    ax.set_title("(b) SSIM change against bicubic")
    ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "e07_stage_gains")
    return {nm: {s: round(float(piv.loc[nm, s] - base[nm]), 3) for s, _, _ in stages} for nm in names}


# --------------------------------------------------------------------------- e08
def e08_cell_analysis():
    model = load_model("S")
    hr = load_test_image("cell").astype(np.float64)
    lr_f = degrade(hr, quantize=False)
    ob, ol = BASELINES["bicubic"](lr_f), wzp(lr_f, model.h)
    msk = hr > 180
    yy, xx = np.mgrid[0:hr.shape[0], 0:hr.shape[1]]
    cy, cx = float(yy[msk].mean()), float(xx[msk].mean())
    row = int(round(cy))
    xs = np.arange(int(cx) - 90, int(cx) + 90)
    fig = plt.figure(figsize=(17.5, 8.6))
    gs = fig.add_gridspec(2, 4, width_ratios=[0.9, 1.6, 1, 1], hspace=0.42, wspace=0.32)
    ax = fig.add_subplot(gs[:, 0])
    gray(ax, hr, "(a) cell (656 × 544): line of the profiles")
    ax.plot([xs[0], xs[-1]], [row, row], color=ORANGE, lw=1.4)
    ax = fig.add_subplot(gs[0, 1])
    ax.plot(xs, hr[row, xs], color=INK, lw=1.8, label="HR")
    ax.set_ylabel("grey level")
    ax.set_title("(b) profile across the cell (LR not rounded)")
    ax.legend(fontsize=8, loc="upper right")
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(xs, ob[row, xs] - hr[row, xs], color=GRAY_SERIES, lw=1.3, label="bicubic − HR")
    ax.plot(xs, ol[row, xs] - hr[row, xs], color=BLUE, lw=1.3, label="learned WZP − HR")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("column (HR pixels)")
    ax.set_ylabel("error (grey levels)")
    ax.set_title("(c) the learned filter's error alternates pixel by pixel on the steep flanks")
    ax.legend(fontsize=8, loc="upper right", ncol=2)
    interps = [("bicubic", BASELINES["bicubic"], GRAY_SERIES), ("Lanczos-3", BASELINES["lanczos3"], GREEN),
               ("Daub-8 start", BASELINES["wzp_db8sym"], ORANGE), ("learned", lambda a: wzp(a, model.h), BLUE)]
    ramp = [E.ramp_reproduction_error(f)[2] for _, f, _ in interps]
    noise = [E.white_noise_gain(f) for _, f, _ in interps]
    for k, (vals, title, xl) in enumerate(((ramp, "(d) ramp error per unit slope", "max |error| (slope 1)"),
                                           (noise, "(e) white-noise variance gain", "output var / LR var"))):
        ax = fig.add_subplot(gs[0, 2 + k])
        yv = np.arange(len(interps))
        ax.barh(yv, vals, color=[c for _, _, c in interps], height=0.6)
        for yi, v in zip(yv, vals):
            ax.text(v + 0.01 * max(vals), yi, f"{v:.3f}", va="center", fontsize=8)
        ax.set_yticks(yv)
        ax.set_yticklabels([lab for lab, _, _ in interps] if k == 0 else [], fontsize=8.5)
        ax.invert_yaxis()
        ax.set_xlim(0, max(vals) * 1.3)
        ax.set_xlabel(xl)
        ax.set_title(title)
    st = pd.read_csv(RES / "extended_stages.csv")
    c = st[(st.image == "cell") & st.stage.isin(["bicubic", "learned filter (WZP)"])]
    rows = []
    for quant in (False, True):
        lr = degrade(hr, quantize=quant)
        for lab, f in (("bicubic", BASELINES["bicubic"]), ("learned filter (WZP)", lambda a: wzp(a, model.h))):
            out = f(lr)
            rows.append((quant, lab, psnr(hr, out), float(c[(c.lr_quantised == quant) & (c.stage == lab)].PSNR.iloc[0])))
    ax = fig.add_subplot(gs[1, 2:])
    labels = ["LR not rounded\n(float)", "LR rounded\nto 8 bits"]
    xb = np.arange(2)
    for i, (lab, col) in enumerate((("bicubic", GRAY_SERIES), ("learned filter (WZP)", BLUE))):
        raw = [r[2] for r in rows if r[1] == lab]
        rnd = [r[3] for r in rows if r[1] == lab]
        ax.bar(xb + (i - 0.5) * 0.36 - 0.09, raw, width=0.17, color=col, alpha=0.45,
               label=f"{lab}: output not rounded")
        ax.bar(xb + (i - 0.5) * 0.36 + 0.09, rnd, width=0.17, color=col, label=f"{lab}: 8-bit output")
        for xi, v1, v2 in zip(xb + (i - 0.5) * 0.36, raw, rnd):
            ax.text(xi - 0.09, v1 + 0.4, f"{v1:.1f}", ha="center", fontsize=7.5)
            ax.text(xi + 0.09, v2 + 0.4, f"{v2:.1f}", ha="center", fontsize=7.5)
    ax.set_xticks(xb)
    ax.set_xticklabels(labels)
    ax.set_ylim(45, 70)
    ax.set_ylabel("PSNR on cell (dB)")
    ax.set_title("(f) the loss on cell: noise gain with 8-bit LR, output rounding with float LR")
    ax.legend(fontsize=7.2, loc="upper right", ncol=2)
    fig.suptitle("Why the learned filter loses on cell: one vanishing moment (no exact ramps) and a white-noise "
                 "gain of 1.6 — on the other images both are outweighed by the restored mid band", fontsize=12,
                 y=0.98)
    save(fig, "e08_cell_failure_analysis")
    return {"ramp": dict(zip([i[0] for i in interps], np.round(ramp, 4))),
            "noise_gain": dict(zip([i[0] for i in interps], np.round(noise, 3))),
            "psnr": [(r[0], r[1], round(r[2], 2), round(r[3], 2)) for r in rows]}


ALL = [e01_extended_images, e02_effect_synthetic, e03_effect_photos_and_text, e04_mtf, e05_gratings,
       e06_radial_spectra, e07_stage_gains, e08_cell_analysis]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(fn.__name__.startswith(w) for w in want):
            out = fn()
            if out is not None:
                print(fn.__name__, out)
