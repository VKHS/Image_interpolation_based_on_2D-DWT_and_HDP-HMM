"""Figures of the documentation (walkthrough on several test images + measured results).

Run from the repository root after run_experiments.py:
    python python/scripts/make_figures.py            # all figures
    python python/scripts/make_figures.py fig05 fig12   # a subset
Writes docs/figures/*.png.  All numbers come from results/*.csv and from the
trained models cached by run_experiments.py.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm import BASELINES, degrade, to_uint8_range, wzp  # noqa: E402
from dwt_hdphmm.datasets import ALL_TEST, FOLDS, fold_of, load_test_image  # noqa: E402
from dwt_hdphmm.dwt import dwt2, subband_mosaic, wavedec2  # noqa: E402
from dwt_hdphmm.filters import (SQRT2, daub8_start, daubechies_filter, daubechies_magnitude,  # noqa: E402
                                frequency_response, half_to_amplitude, half_to_full)
from dwt_hdphmm.hdphmm import HDPHMM, HDPHMMConfig, two_state_assignment  # noqa: E402
from dwt_hdphmm.interscale import chain_observations, residual_details, state_posterior  # noqa: E402
from dwt_hdphmm.metrics import psnr  # noqa: E402
from dwt_hdphmm.transband import ORIENTATIONS, cpcf_expand, eval_positions, spline_matrix, transband  # noqa: E402

FIG = ROOT / "docs" / "figures"
RES = ROOT / "results"
CACHE = RES / "cache"
CACHE_TAG = "v3"

# ---------------------------------------------------------------- style (validated palette)
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
CATEGORICAL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED]
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GRAY_SERIES = "#9a9a9a"
SEQ_BLUE = LinearSegmentedColormap.from_list(
    "seq_blue", ["#ffffff", "#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
DIVERGING = LinearSegmentedColormap.from_list("div", ["#1757ac", "#84b9f3", "#efefef", "#f39a9b", "#c0282a"])

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "axes.titlecolor": INK, "axes.linewidth": 0.8,
    "xtick.color": INK2, "ytick.color": INK2, "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "grid.linestyle": "-",
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "legend.fontsize": 8.5, "figure.dpi": 150, "savefig.dpi": 150, "savefig.bbox": "tight",
    "savefig.facecolor": "white", "lines.linewidth": 2.0, "image.interpolation": "nearest",
})

METHOD_LABEL = {"nearest": "nearest", "bilinear": "bilinear", "bicubic": "bicubic", "lanczos3": "Lanczos-3",
                "wzp_db8": "WZP, Daub-8 (no symm.)", "wzp_db8sym": "Daub-8 start (WZP)",
                "proposed": "proposed (DWT + HDP-HMM)"}


def save(fig, name: str) -> None:
    FIG.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG / f"{name}.png")
    plt.close(fig)
    print("wrote", name)


def load_model(fold: str):
    with open(CACHE / f"{CACHE_TAG}_model_{fold}.pkl", "rb") as fh:
        return pickle.load(fh)


def gray(ax, im, title=None, vmin=0, vmax=255):
    ax.imshow(im, cmap="gray", vmin=vmin, vmax=vmax)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=9.5)


def norm_abs(B, q=99.5):
    s = np.percentile(np.abs(B), q) + 1e-12
    return np.clip(np.abs(B) / s, 0, 1)


# ------------------------------------------------------------------------- fig01
def fig01_test_images():
    names = ALL_TEST
    fig, axes = plt.subplots(4, 4, figsize=(12, 11.5))
    for ax, n in zip(axes.ravel(), names):
        im = load_test_image(n)
        gray(ax, im)
        f = fold_of(n)
        ax.set_title(f"{n}  {im.shape[0]}×{im.shape[1]}  ·  fold {f}", fontsize=9.5)
    fig.suptitle("Bundled test images (public domain / CC0; folds of the cross-validated protocol)",
                 fontsize=12, color=INK, y=0.995)
    fig.tight_layout()
    save(fig, "fig01_test_images")


# ------------------------------------------------------------------------- fig02
def fig02_daub8_start():
    c = daub8_start()
    a = half_to_amplitude(c) / SQRT2
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.6))
    # (a) the paper's 16-point grid
    ax = axes[0, 0]
    w = np.linspace(-np.pi, np.pi, 601)
    ax.plot(w / np.pi * 8 + 9, daubechies_magnitude(w, 8), color=GRAY_SERIES, lw=1.4,
            label="|H_Daub-8(ω)| (continuous)")
    q = np.arange(1, 17)
    amp = np.zeros(16)
    amp[8:] = half_to_amplitude(c)
    amp[1:8] = amp[9:16][::-1]
    blue = amp / SQRT2 >= 0.5
    ax.vlines(q, 0, amp, color=np.where(blue, BLUE, RED), lw=2.0)
    ax.scatter(q[blue], amp[blue], s=40, color=BLUE, zorder=3, edgecolor="white", linewidth=1.0,
               label="blue state: central, large (passband)")
    ax.scatter(q[~blue], amp[~blue], s=40, color=RED, zorder=3, edgecolor="white", linewidth=1.0,
               label="red state: marginal, small (stopband)")
    ax.set_xticks(q)
    ax.set_xlabel("position on the 16-point grid (DC = 9, ω = 2π(q − 9)/16)")
    ax.set_ylabel("|H|")
    ax.set_title("(a) Daub-8 in the frequency domain: the two-state start (Fig. 3 inset)")
    ax.legend(loc="upper left", fontsize=8)
    ax.set_ylim(0, 1.75)
    # (b) value-domain two-state mixture
    ax = axes[0, 1]
    Y = a[None, 1:]
    z = two_state_assignment(Y, 0.5)
    m = HDPHMM(HDPHMMConfig(K=12, m0=0.5, k0=1e-3, a0=2.0, b0=4e-4), None)
    m.init_params_from_assignment(Y, z)
    x = np.linspace(-0.2, 1.3, 600)
    pb = np.mean(z == 0)
    for k, col, nm, p in ((0, BLUE, "blue", pb), (1, RED, "red", 1 - pb)):
        mu, s2 = m.state.mu[k], m.state.sig2[k]
        ax.fill_between(x, p * np.exp(-(x - mu) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), color=col,
                        alpha=0.18, lw=0)
        ax.plot(x, p * np.exp(-(x - mu) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2), color=col,
                label=f"P({nm}) N(w; μ = {mu:.2f}, σ = {np.sqrt(s2):.2f})")
    ax.scatter(a[1:], np.zeros(7) - 0.05, marker="|", s=200, color=np.where(z[0] == 0, BLUE, RED), zorder=3)
    ax.set_xlabel("normalised frequency-domain coefficient a = |H| / √2 (bins 1…7)")
    ax.set_ylabel("density")
    ax.set_title("(b) Eq. (2): f_W(w) = P(red) N(·|red) + P(blue) N(·|blue) of the seed")
    ax.legend(loc="upper center", fontsize=8)
    # (c) taps
    ax = axes[1, 0]
    h_asym = daubechies_filter(8)
    h_sym = half_to_full(c)
    n = np.arange(16)
    ax.vlines(n - 0.12, 0, h_asym, color=GRAY_SERIES, lw=2)
    ax.scatter(n - 0.12, h_asym, s=26, color=GRAY_SERIES, zorder=3, label="Daub-8 (orthonormal, extremal phase)")
    ax.vlines(n + 0.12, 0, h_sym, color=BLUE, lw=2)
    ax.scatter(n + 0.12, h_sym, s=26, color=BLUE, zorder=3, label="symmetrised Daub-8 (linear phase, start)")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(7.5, color=AXIS, lw=0.8)
    ax.set_xticks(n)
    ax.set_xlabel("tap n")
    ax.set_title("(c) same magnitude, symmetric taps: the symmetrising step")
    ax.legend(loc="upper right", fontsize=8)
    # (d) responses and power complementarity
    ax = axes[1, 1]
    wf, H1 = frequency_response(h_asym, 512)
    _, H2 = frequency_response(h_sym, 512)
    ax.plot(wf / np.pi, np.abs(H1), color=GRAY_SERIES, label="Daub-8 |H|")
    ax.plot(wf / np.pi, np.abs(H2), color=BLUE, lw=1.6, label="symmetrised |H|")
    pc = np.abs(H2) ** 2 + np.abs(H2[::-1]) ** 2
    ax.plot(wf / np.pi, pc / 2, color=ORANGE, lw=1.4, label="(|H(ω)|² + |H(ω+π)|²) / 2")
    ax.set_xlabel("ω / π")
    ax.set_ylim(0, 1.6)
    ax.set_title(f"(d) power complementarity of the start: max |deviation| {np.max(np.abs(pc / 2 - 1)):.4f}")
    ax.legend(loc="center left", fontsize=8)
    fig.tight_layout()
    save(fig, "fig02_daub8_two_state_start")


# ------------------------------------------------------------------------- fig03
def fig03_decompositions():
    names = ["camera", "chelsea", "brick", "siemens"]
    fig, axes = plt.subplots(1, 4, figsize=(15, 4.3))
    for ax, n in zip(axes, names):
        model = load_model(fold_of(n))
        lr = degrade(load_test_image(n))
        dec = wavedec2(lr, model.h, 3)
        mos = subband_mosaic(dec)
        ax.imshow(mos, cmap="gray", vmin=0, vmax=1)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        r, cc = lr.shape
        for (y0, x0, h_, w_) in ((0, 0, r // 2, cc // 2), (0, 0, r // 4, cc // 4), (0, 0, r // 8, cc // 8)):
            ax.add_patch(Rectangle((x0 - 0.5, y0 - 0.5), w_, h_, fill=False, edgecolor=ORANGE, lw=0.8))
        ax.set_title(f"{n}: LR {r}×{cc}, 3 levels")
    fig.suptitle("Fig. 1 analogue — three-level 2D-DWT of the LR image with the learned filter bank "
                 "(LL3 top-left; LH top-right, HL bottom-left, HH bottom-right; |coefficients|)",
                 fontsize=11, y=1.02)
    save(fig, "fig03_three_level_decomposition")


# ------------------------------------------------------------------------- fig04
def _fit_two_state(w, iters=200):
    """Zero-mean two-component Gaussian mixture (Crouse two-state model) by EM."""
    v = np.array([np.var(w) * 0.1, np.var(w) * 3.0])
    p = np.array([0.7, 0.3])
    for _ in range(iters):
        ll = -0.5 * w[:, None] ** 2 / v[None, :] - 0.5 * np.log(2 * np.pi * v[None, :]) + np.log(p[None, :])
        ll -= ll.max(axis=1, keepdims=True)
        r = np.exp(ll)
        r /= r.sum(axis=1, keepdims=True)
        p = r.mean(axis=0)
        v = (r * w[:, None] ** 2).sum(axis=0) / r.sum(axis=0)
    return p, v


def fig04_subband_statistics():
    n = "chelsea"
    model = load_model(fold_of(n))
    hr = load_test_image(n)
    _, LH, HL, HH = dwt2(hr, model.h)
    fig = plt.figure(figsize=(13, 7.5))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.05, 1])
    for i, (B, nm, desc) in enumerate(((LH, "LH", "row-wise peaks (horizontal edges)"),
                                       (HL, "HL", "column-wise peaks (vertical edges)"),
                                       (HH, "HH", "diagonal structure"))):
        ax = fig.add_subplot(gs[0, i])
        ax.imshow(norm_abs(B, 99), cmap="gray")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"|{nm}| of the HR image: {desc}", fontsize=9.5)
    lr = degrade(hr)
    dec = wavedec2(lr, model.h, 3)
    for j in range(1, 4):
        ax = fig.add_subplot(gs[1, j - 1])
        w = dec[j][0].ravel()
        p, v = _fit_two_state(w)
        lim = np.percentile(np.abs(w), 99.7)
        bins = np.linspace(-lim, lim, 81)
        ax.hist(w, bins=bins, density=True, color="#d9d9d9", edgecolor="white", linewidth=0.4)
        x = np.linspace(-lim, lim, 500)
        small, large = np.argmin(v), np.argmax(v)
        for k, col, nm2 in ((small, RED, "red (small)"), (large, BLUE, "blue (large)")):
            ax.plot(x, p[k] * np.exp(-x ** 2 / (2 * v[k])) / np.sqrt(2 * np.pi * v[k]), color=col,
                    label=f"{nm2}: P = {p[k]:.2f}, σ = {np.sqrt(v[k]):.1f}")
        mix = sum(p[k] * np.exp(-x ** 2 / (2 * v[k])) / np.sqrt(2 * np.pi * v[k]) for k in range(2))
        ax.plot(x, mix, color=INK, lw=1.2, label="mixture f_W (Eq. 2)")
        ax.set_yscale("log")
        ax.set_ylim(1e-5, None)
        ax.set_xlabel(f"LH coefficient, level {j} of the LR image")
        ax.set_title(f"level {j}: two-state model fitted by EM", fontsize=9.5)
        ax.legend(fontsize=7.5, loc="lower center")
    fig.suptitle(f"Fig. 7 analogue and the two-state model on real coefficients ({n})", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "fig04_subband_patterns_two_state")


# ------------------------------------------------------------------------- fig05
def fig05_filter_learning():
    model = load_model("A")
    fr = model.filter_result
    k = np.arange(8)
    fig = plt.figure(figsize=(13.5, 8.2))
    gs = fig.add_gridspec(2, 3, width_ratios=[1.35, 1, 1])
    ax = fig.add_subplot(gs[0, 0])
    for a in fr.pair_amplitudes:
        ax.plot(k, a, color="#cfcfcf", lw=0.9)
    ax.plot([], [], color="#cfcfcf", lw=0.9, label=f"highest-PSNR fit of each pair (J = {len(fr.pair_amplitudes)})")
    a_start = half_to_amplitude(fr.c_start) / SQRT2
    ax.plot(k, a_start, color=ORANGE, marker="o", ms=5, label="Daub-8 start")
    a_post = half_to_amplitude(model.c) / SQRT2
    ax.fill_between(k, a_post - 2 * fr.posterior_sd, a_post + 2 * fr.posterior_sd, color=BLUE, alpha=0.18, lw=0)
    ax.plot(k, a_post, color=BLUE, marker="o", ms=6, label="HDP-HMM posterior mean ± 2 s.d.")
    ax.set_xticks(k)
    ax.set_xticklabels(["0\n(DC)"] + [f"{i}π/8" for i in range(1, 8)])
    ax.set_xlabel("frequency bin ω = πk/8")
    ax.set_ylabel("a = |H| / √2")
    ax.set_title("(a) frequency-domain wavelet coefficients: start, per-pair fits, posterior")
    ax.legend(loc="lower left", fontsize=8)
    # (b) tying: state path
    ax = fig.add_subplot(gs[0, 1])
    path = fr.state_paths[0]
    uniq = list(dict.fromkeys(path.tolist()))
    st = fr.final_state
    for i, s_ in enumerate(path):
        col = CATEGORICAL[uniq.index(s_) % 8]
        ax.add_patch(Rectangle((i + 0.55, 0.15), 0.9, 0.7, color=col, alpha=0.85))
        ax.text(i + 1, 0.5, f"s{uniq.index(s_) + 1}", ha="center", va="center", color="white", fontsize=9,
                fontweight="bold")
        ax.text(i + 1, -0.12, f"{st.mu[s_]:.3f}", ha="center", va="center", color=INK2, fontsize=8)
    ax.set_xlim(0.4, 7.6)
    ax.set_ylim(-0.35, 1.0)
    ax.set_xticks(range(1, 8))
    ax.set_xticklabels([f"{i}π/8" for i in range(1, 8)])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title(f"(b) tied states of the free bins ({len(uniq)} occupied)\nlast sample; numbers = state means μ")
    # (c) traces
    tr = np.array(fr.n_states_trace)
    ax = fig.add_subplot(gs[0, 2])
    ax.plot(np.arange(tr.size), tr, color=BLUE, lw=1.0)
    ax.set_xlabel("Gibbs sweep (all pairs, sequential)")
    ax.set_ylabel("occupied states")
    ax.set_title("(c) nonparametric number of states")
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(fr.alpha_trace, color=BLUE, lw=0.9, label="α (group concentration)")
    ax.plot(fr.gamma_trace, color=ORANGE, lw=0.9, label="γ (top-level concentration)")
    ax.set_yscale("log")
    ax.set_xlabel("Gibbs sweep")
    ax.set_title("(d) hyper-parameters (α, G) resampled every sweep")
    ax.legend(fontsize=8, loc="lower right")
    ax = fig.add_subplot(gs[1, 1])
    n = np.arange(16)
    ax.vlines(n - 0.12, 0, half_to_full(fr.c_start), color=ORANGE, lw=2)
    ax.scatter(n - 0.12, half_to_full(fr.c_start), color=ORANGE, s=20, zorder=3, label="Daub-8 start")
    ax.vlines(n + 0.12, 0, model.h, color=BLUE, lw=2)
    ax.scatter(n + 0.12, model.h, color=BLUE, s=20, zorder=3, label="learned h")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(n)
    ax.set_xlabel("tap n")
    ax.set_title("(e) learned 16-tap scaling filter")
    ax.legend(fontsize=8)
    ax = fig.add_subplot(gs[1, 2])
    bic = np.array([-0.0234375, -0.0703125, 0.2265625, 0.8671875, 0.8671875, 0.2265625, -0.0703125, -0.0234375])
    bic = bic / bic.sum() * SQRT2
    for hh, col, lbl in ((half_to_full(fr.c_start), ORANGE, "Daub-8 start"), (bic, GRAY_SERIES, "bicubic kernel"),
                         (model.h, BLUE, "learned h")):
        w, H = frequency_response(hh, 512)
        ax.plot(w / np.pi, np.abs(H) / SQRT2, color=col, label=lbl, lw=1.8 if col == BLUE else 1.4)
    ax.set_xlabel("ω / π")
    ax.set_ylabel("|H| / √2")
    ax.set_title("(f) amplitude response")
    ax.legend(fontsize=8)
    fig.suptitle("Filter learning with the HDP-HMM (fold A gallery, 30 LR–HR pairs)", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "fig05_filter_learning")


# ------------------------------------------------------------------------- fig06
def fig06_sequential_posterior():
    fr = load_model("A").filter_result
    J = fr.pair_amplitudes.shape[0]
    j = np.arange(1, J + 1)
    fig, axes = plt.subplots(1, 7, figsize=(15, 3.2), sharex=True)
    for b in range(1, 8):
        ax = axes[b - 1]
        ax.scatter(j, fr.pair_amplitudes[:, b], s=10, color="#bdbdbd", label="pair estimate")
        ax.plot(j, fr.posterior_amplitude[:, b], color=BLUE, lw=1.8, label="posterior after pair j")
        ax.set_title(f"bin {b}π/8", fontsize=9.5)
        ax.set_xlabel("pair j")
        lo, hi = np.percentile(fr.pair_amplitudes[:, b], [2, 98])
        pad = 0.15 * (hi - lo + 1e-3)
        ax.set_ylim(min(lo, fr.posterior_amplitude[:, b].min()) - pad, max(hi, fr.posterior_amplitude[:, b].max()) + pad)
    axes[0].set_ylabel("a = |H| / √2")
    axes[0].legend(fontsize=7.5, loc="best")
    fig.suptitle("Sequential learning: the posterior of each cycle is the starting distribution of the next pair",
                 fontsize=11.5, y=1.04)
    fig.tight_layout()
    save(fig, "fig06_sequential_posterior")


# ------------------------------------------------------------------------- fig07
def fig07_transband_geometry():
    fig = plt.figure(figsize=(14, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.1, 1])
    ax = fig.add_subplot(gs[0, :])
    # 1-D positions in HR pixel units
    levels = {0: (16, 2.0, 0.5), 1: (8, 4.0, 1.5), 2: (4, 8.0, 3.5), 3: (2, 16.0, 7.5)}
    ys = {3: 3.0, 2: 2.0, 1: 1.0, 0: 0.0}
    for lvl, (n, step, off) in levels.items():
        xs = off + step * np.arange(n)
        col = {3: VIOLET, 2: AQUA, 1: ORANGE, 0: BLUE}[lvl]
        ax.scatter(xs, np.full(n, ys[lvl]), s=70 if lvl else 45, color=col, zorder=3, edgecolor="white", lw=1)
        ax.text(-2.2, ys[lvl], f"level {lvl}" + ("  (HR detail band)" if lvl == 0 else
                                               ("  (LR level 1)" if lvl == 1 else "")),
                ha="right", va="center", fontsize=9.5, color=INK)
        if lvl > 0:
            cn, cstep, coff = levels[lvl - 1]
            for i, x in enumerate(xs):
                for c_ in (2 * i, 2 * i + 1):
                    ax.plot([x, coff + cstep * c_], [ys[lvl], ys[lvl - 1]], color=AXIS, lw=0.8, zorder=1)
    for x in 0.5 + 2.0 * np.arange(16):
        ax.axvline(x, ymin=0.02, ymax=0.08, color=GRID, lw=0.6)
    ax.annotate("level-1 coefficient k\nat HR position 4k + 1.5", xy=(5.5, 1.0), xytext=(9.5, 1.55), fontsize=9,
                color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.annotate("its children p = 2k, 2k+1 sit at\nlevel-1 coordinate k − ¼ and k + ¼", xy=(6.5, 0.0),
                xytext=(14.5, 0.45), fontsize=9, color=INK2, arrowprops=dict(arrowstyle="-", color=INK2, lw=0.8))
    ax.set_xlim(-14, 33)
    ax.set_ylim(-0.6, 3.5)
    ax.set_yticks([])
    ax.set_xlabel("position along one image axis (HR pixel units); the 2D case is separable")
    ax.set_title("(a) Fig. 8 analogue — quad-tree geometry of the trans-band computation (half-sample symmetric "
                 "filter bank): every level-0 sample is a new position at a quarter offset")
    ax.grid(False)
    ax.spines["left"].set_visible(False)
    # (b) hill
    for i, (vals, ttl) in enumerate(((np.array([0, 0.4, 1.6, 6.2, 9.0, 6.4, 1.8, 0.5, 0.0]),
                                      "(b) a hill (detail response across an edge)"),
                                     (np.array([0, 0, 0, 0.2, 9.5, 10, 10, 10, 10.0]),
                                      "(c) a step: no overshoot, no ringing"))):
        ax = fig.add_subplot(gs[1, i])
        n = vals.size
        x = np.arange(n)
        u = eval_positions(n)
        cp = cpcf_expand(vals[:, None], 0)[:, 0]
        sp = spline_matrix(n) @ vals
        lin = np.interp(u, x, vals)
        ax.plot(u, sp, color=ORANGE, lw=1.4, marker="s", ms=4, label="cubic spline (along-edge rule)")
        ax.plot(u, lin, color=GRAY_SERIES, lw=1.2, marker="^", ms=4, label="linear")
        ax.plot(u, cp, color=BLUE, lw=1.8, marker="o", ms=5, label="curvature-preserving fit (across-edge rule)")
        ax.scatter(x, vals, s=70, color=INK, zorder=4, label="level-1 samples (parents)")
        ax.set_xlabel("level-1 coordinate")
        ax.set_title(ttl)
        ax.legend(fontsize=8, loc="upper left" if i == 1 else "upper right")
    fig.tight_layout()
    save(fig, "fig07_transband_geometry")


# ------------------------------------------------------------------------- fig08
def fig08_transband_on_image():
    n = "camera"
    model = load_model(fold_of(n))
    hr = load_test_image(n)
    lr = degrade(hr)
    _, parts = model.interpolate(lr, return_parts=True)
    dec = wavedec2(lr, model.h, 3)
    W0 = residual_details(lr, hr, model.h)
    r0, c0, s = 40, 150, 96            # crop in level-0 coordinates
    fig, axes = plt.subplots(3, 5, figsize=(15, 9.4))
    for o, nm in enumerate(ORIENTATIONS):
        B1 = dec[1][o][r0 // 2:(r0 + s) // 2, c0 // 2:(c0 + s) // 2]
        T = parts["shapes"][o][r0:r0 + s, c0:c0 + s]
        G = parts["gains"][o][r0 // 2:(r0 + s) // 2, c0 // 2:(c0 + s) // 2]
        P = parts["bands"][o][r0:r0 + s, c0:c0 + s]
        Wt = W0[o][r0:r0 + s, c0:c0 + s]
        sc = np.percentile(np.abs(Wt), 99.5) + 1e-9
        sp = np.percentile(np.abs(P), 99.5) + 1e-12
        Tf, Wf = parts["shapes"][o].ravel(), W0[o].ravel()
        cm = np.corrcoef(np.abs(Tf), np.abs(Wf))[0, 1]
        cs = np.corrcoef(Tf, Wf)[0, 1]
        gl = max(np.percentile(np.abs(G), 99), 1e-3)
        items = [(norm_abs(B1), f"|{nm}₁| of the LR image", "gray", (0, 1)),
                 (norm_abs(T), "trans-band shape |T| (level-0 grid)", "gray", (0, 1)),
                 (G, f"gain map G (median {np.median(G):+.3f})", DIVERGING, (-gl, gl)),
                 (np.clip(np.abs(P) / sp, 0, 1), f"predicted |{nm}₀| = G·T\n(own scale: {sp / sc:.3f} × true)", "gray", (0, 1)),
                 (np.clip(np.abs(Wt) / sc, 0, 1),
                  f"true |{nm}₀| (HR residual)\ncorr |T|,|W| = {cm:.2f};  corr T,W = {cs:+.3f}", "gray", (0, 1))]
        for j, (im, ttl, cmap, (vmin, vmax)) in enumerate(items):
            ax = axes[o, j]
            hdl = ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(ttl, fontsize=9)
            if j == 2:
                fig.colorbar(hdl, ax=ax, fraction=0.046, pad=0.02)
    fig.suptitle("Trans-band computation and inter-scale gains on 'camera' (crop): the shapes locate the lost "
                 "details, the learned gains are ≈ 0", fontsize=11.5, y=1.0)
    fig.tight_layout()
    save(fig, "fig08_transband_on_image")


# ------------------------------------------------------------------------- fig09
def fig09_interscale_states():
    model = load_model("A")
    om = model.interscale.orient["LH"]
    z = om.final_z
    st = om.samples[-1]
    occ = np.bincount(z[:, 3], minlength=st.mu.size)
    order = np.argsort(-occ)
    top = [k for k in order if occ[k] > 0][:6]
    fig = plt.figure(figsize=(14, 7.8))
    gs = fig.add_gridspec(2, 3)
    # (a) emissions per state
    ax = fig.add_subplot(gs[0, 0])
    x = np.linspace(-3, 3.5, 400)
    occ_all = np.bincount(z[:, :3].ravel(), minlength=st.mu.size)
    top_e = [k for k in np.argsort(-occ_all) if occ_all[k] > 0][:6]
    for i, k in enumerate(top_e):
        ax.plot(x, np.exp(-(x - st.mu[k]) ** 2 / (2 * st.sig2[k])) / np.sqrt(2 * np.pi * st.sig2[k]),
                color=CATEGORICAL[i], lw=1.6, label=f"state {k}: μ = {st.mu[k]:+.2f}")
    ax.set_xlabel("standardised log-magnitude y")
    ax.set_title("(a) state emissions (levels 3, 2, 1 tied)")
    ax.legend(fontsize=7.5)
    # (b) transition matrix
    ax = fig.add_subplot(gs[0, 1])
    used = [k for k in np.argsort(-occ_all) if occ_all[k] > 0]
    P = st.Pi[np.ix_(used, used)]
    hdl = ax.imshow(P, cmap=SEQ_BLUE, vmin=0, vmax=1)
    ax.set_xticks(range(len(used)))
    ax.set_xticklabels(used, fontsize=7.5)
    ax.set_yticks(range(len(used)))
    ax.set_yticklabels(used, fontsize=7.5)
    ax.set_xlabel("state at the finer level")
    ax.set_ylabel("state at the coarser level")
    ax.grid(False)
    ax.set_title("(b) inter-scale transition matrix Π (Fig. 5)")
    fig.colorbar(hdl, ax=ax, fraction=0.046, pad=0.02)
    # (c) gains per level-0 state
    ax = fig.add_subplot(gs[0, 2])
    ks = [k for k in order if occ[k] > 0]
    ax.barh(range(len(ks)), [st.ra[k] for k in ks], color=BLUE, height=0.7)
    ax.set_yticks(range(len(ks)))
    ax.set_yticklabels([f"state {k} ({occ[k] / z.shape[0] * 100:.1f}%)" for k in ks], fontsize=7.5)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("regression gain aₖ (level-0 node)")
    ax.set_title("(c) learned trans-band gains per state")
    # (d) chain scatter
    ax = fig.add_subplot(gs[1, 0])
    hr = load_test_image("camera")
    lr = degrade(hr)
    dec = wavedec2(lr, model.h, 3)
    Ys = (chain_observations(dec, 0) - om.mean) / om.std
    p0 = np.zeros((Ys.shape[0], st.mu.size))
    for s_ in om.samples:
        p0 += state_posterior(s_, Ys)
    p0 /= len(om.samples)
    G = p0 @ np.mean([s_.ra for s_ in om.samples], axis=0)
    sel = np.random.default_rng(0).choice(Ys.shape[0], 4000, replace=False)
    sc = ax.scatter(Ys[sel, 1], Ys[sel, 2], c=G[sel], cmap=SEQ_BLUE, s=6, vmin=0, vmax=max(G.max(), 0.05))
    ax.set_xlabel("y₂ (level 2)")
    ax.set_ylabel("y₁ (level 1)")
    ax.set_title("(d) chains of 'camera' coloured by predicted gain")
    fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.02)
    # (e) gain map and (f) number-of-states traces
    ax = fig.add_subplot(gs[1, 1])
    n1, m1 = dec[1][0].shape
    hdl = ax.imshow(G.reshape(n1, m1), cmap=SEQ_BLUE, vmin=0, vmax=max(G.max(), 0.05))
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    ax.set_title("(e) LH gain map of 'camera'")
    fig.colorbar(hdl, ax=ax, fraction=0.046, pad=0.02)
    ax = fig.add_subplot(gs[1, 2])
    W0 = residual_details(lr, hr, model.h)
    for i, nm in enumerate(ORIENTATIONS):
        T = transband(dec[1][i], nm).ravel()
        Wv = W0[i].ravel()
        edges = np.quantile(np.abs(T), np.linspace(0, 1, 11))
        idx = np.clip(np.searchsorted(edges, np.abs(T), side="right") - 1, 0, 9)
        agree = [np.mean(np.sign(T[idx == d]) == np.sign(Wv[idx == d])) for d in range(10)]
        ax.plot(np.arange(1, 11), agree, color=CATEGORICAL[i], marker="o", ms=4, lw=1.6, label=nm)
    ax.axhline(0.5, color=AXIS, lw=1.0)
    ax.set_ylim(0.3, 0.7)
    ax.set_xticks(range(1, 11))
    ax.set_xlabel("decile of |trans-band shape| (10 = strongest)")
    ax.set_ylabel("P(sign T = sign W₀)")
    ax.set_title("(f) sign agreement stays at a coin flip")
    ax.legend(fontsize=8)
    fig.suptitle("Inter-scale HDP-HMM (LH orientation, fold A model)", fontsize=12, y=1.0)
    fig.tight_layout()
    save(fig, "fig09_interscale_states")


# ------------------------------------------------------------------------- fig10
ZOOMS = {"camera": (110, 190, 112), "coffee": (60, 300, 112), "horse": (40, 230, 96),
         "siemens": (60, 60, 96), "text": (20, 120, 96), "chelsea": (90, 150, 112)}


def _outputs(name):
    out = {}
    for m in ("bicubic", "lanczos3", "wzp_db8sym", "proposed"):
        f = CACHE / "outputs" / f"{name}_{m}.png"
        out[m] = np.asarray(plt.imread(f), dtype=np.float64) * 255.0
    return out


def fig10_zoom_comparisons():
    df = pd.read_csv(RES / "main_results.csv")
    for name, (r, c, s) in ZOOMS.items():
        hr = load_test_image(name)
        outs = _outputs(name)
        lr = degrade(hr)
        fig = plt.figure(figsize=(15, 5.4))
        gs = fig.add_gridspec(2, 5, width_ratios=[1.6, 1, 1, 1, 1])
        ax = fig.add_subplot(gs[:, 0])
        gray(ax, hr, f"{name} (HR reference)")
        ax.add_patch(Rectangle((c - 0.5, r - 0.5), s, s, fill=False, edgecolor=ORANGE, lw=1.6))
        crops = [("HR", hr), ("LR (pixel replication)", np.kron(lr, np.ones((2, 2))))]
        for m in ("bicubic", "lanczos3", "wzp_db8sym", "proposed"):
            p = df[(df.image == name) & (df.method == m)].PSNR.iloc[0]
            crops.append((f"{METHOD_LABEL[m]}\n{p:.2f} dB", outs[m]))
        slots = [(0, 1), (1, 1), (0, 2), (1, 2), (0, 3), (1, 3)]
        for (ttl, im), (i, j) in zip(crops, slots):
            ax = fig.add_subplot(gs[i, j])
            gray(ax, im[r:r + s, c:c + s], ttl)
        ax = fig.add_subplot(gs[:, 4])
        d_b = np.abs(outs["bicubic"] - hr)[r:r + s, c:c + s]
        d_p = np.abs(outs["proposed"] - hr)[r:r + s, c:c + s]
        diff = d_p - d_b                       # negative (blue) where the proposed output is closer
        lim = np.percentile(np.abs(diff), 99) + 1e-9
        hdl = ax.imshow(diff, cmap=DIVERGING, vmin=-lim, vmax=lim)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title("|err proposed| − |err bicubic|\n(blue: proposed closer)", fontsize=9)
        fig.colorbar(hdl, ax=ax, fraction=0.046, pad=0.02)
        fig.suptitle(f"2× interpolation of '{name}' (Fig. 12/13 analogue; PSNR on the whole image)",
                     fontsize=11.5, y=1.02)
        fig.tight_layout()
        save(fig, f"fig10_zoom_{name}")


# ------------------------------------------------------------------------- fig11
def fig11_edge_profile():
    name, row, c0, c1 = "siemens", 150, 20, 120
    hr = load_test_image(name)
    outs = _outputs(name)
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1, 2.6]})
    gray(axes[0], hr, "siemens: profile row")
    axes[0].plot([c0, c1], [row, row], color=ORANGE, lw=1.6)
    ax = axes[1]
    x = np.arange(c0, c1)
    ax.plot(x, hr[row, c0:c1], color=INK, lw=1.4, label="HR reference")
    ax.plot(x, outs["bicubic"][row, c0:c1], color=GRAY_SERIES, lw=1.4, label="bicubic")
    ax.plot(x, outs["wzp_db8sym"][row, c0:c1], color=ORANGE, lw=1.4, label="Daub-8 start")
    ax.plot(x, outs["proposed"][row, c0:c1], color=BLUE, lw=1.8, label="proposed")
    ax.set_xlabel("column")
    ax.set_ylabel("intensity")
    ax.set_title("cross-section through the spokes")
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, -0.38))
    fig.tight_layout()
    save(fig, "fig11_edge_profile")


# ------------------------------------------------------------------------- fig12
def fig12_per_image_gain():
    df = pd.read_csv(RES / "main_results.csv")
    piv = df.pivot_table(index="image", columns="method", values="PSNR")
    gain = piv.sub(piv["bicubic"], axis=0)
    order = gain["proposed"].sort_values().index
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.2), gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    y = np.arange(len(order))
    for m, col, lbl, sz in (("lanczos3", "#b9b9b9", "Lanczos-3", 28), ("wzp_db8sym", ORANGE, "Daub-8 start", 30),
                            ("proposed", BLUE, "proposed", 46)):
        ax.scatter(gain.loc[order, m], y, color=col, s=sz, zorder=3, label=lbl, edgecolor="white", lw=0.8)
    for i, im in enumerate(order):
        ax.plot([0, gain.loc[im, "proposed"]], [i, i], color=GRID, lw=1.0, zorder=1)
        ax.text(gain.loc[im, "proposed"] + 0.04, i, f"+{gain.loc[im, 'proposed']:.2f}", va="center",
                fontsize=8, color=INK2)
    ax.axvline(0, color=AXIS, lw=0.9)
    ax.set_yticks(y)
    ax.set_yticklabels(order)
    ax.set_xlabel("PSNR gain over bicubic (dB)")
    ax.set_title("(a) every test image: gain over bicubic interpolation")
    ax.legend(loc="lower right")
    ax = axes[1]
    mean = df.groupby("method")[["PSNR", "SSIM", "FSIM", "EPSNR"]].mean()
    mlist = ["nearest", "bilinear", "bicubic", "lanczos3", "wzp_db8sym", "proposed"]
    vals = mean.loc[mlist, "PSNR"]
    cols = [BLUE if m == "proposed" else "#c9c9c9" for m in mlist]
    ax.barh(range(len(mlist)), vals - 26, left=26, color=cols, height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.05, i, f"{v:.2f} dB", va="center", fontsize=8.5, color=INK)
    ax.set_yticks(range(len(mlist)))
    ax.set_yticklabels([METHOD_LABEL[m] for m in mlist])
    ax.set_xlim(26, 31.6)
    ax.set_xlabel("mean PSNR over the 16 test images (dB, axis from 26)")
    ax.set_title("(b) mean PSNR")
    fig.tight_layout()
    save(fig, "fig12_psnr_per_image")


# ------------------------------------------------------------------------- fig13
def fig13_ablation():
    ab = pd.read_csv(RES / "ablation.csv")
    m = ab.groupby("variant")[["PSNR", "SSIM"]].mean()
    base = m.loc["A2 Daub-8 symmetrised (start)", "PSNR"]
    order = sorted(m.index, key=lambda s: int(s.split()[0][1:].rstrip("b")) + (0.5 if s.split()[0].endswith("b") else 0))
    shown = [v for v in order if not v.startswith("A1 ")]
    d = m.loc[shown, "PSNR"] - base
    fig, ax = plt.subplots(figsize=(11, 5.6))
    cols = [BLUE if v.startswith(("A5", "A8")) else ("#c9c9c9" if v != "A11 oracle level-0 sub-bands" else AQUA)
            for v in shown]
    ax.barh(range(len(shown)), d.values, color=cols, height=0.62)
    for i, v in enumerate(d.values):
        ax.text(v + (0.05 if v >= 0 else -0.05), i, f"{v:+.2f}", va="center", ha="left" if v >= 0 else "right",
                fontsize=8.5, color=INK)
    ax.set_yticks(range(len(shown)))
    ax.set_yticklabels(shown, fontsize=8.5)
    ax.invert_yaxis()
    ax.axvline(0, color=AXIS, lw=0.9)
    a1 = m.loc[[v for v in order if v.startswith("A1 ")][0], "PSNR"] - base
    ax.set_xlabel("mean PSNR change vs. the symmetrised Daub-8 start (dB, 16 images)")
    ax.set_title(f"Ablation study (A1, non-symmetrised Daub-8: {a1:+.2f} dB, off scale)")
    fig.tight_layout()
    save(fig, "fig13_ablation")


# ------------------------------------------------------------------------- fig14
def fig14_gallery_size():
    g = pd.read_csv(RES / "gallery_size.csv")
    per = g.groupby(["learner", "J", "seed"]).agg(PSNR=("PSNR", "mean"), t=("train_seconds", "mean"),
                                                   K=("n_states", "mean")).reset_index()
    agg = per.groupby(["learner", "J"]).agg(PSNR=("PSNR", "mean"), sd=("PSNR", "std"), t=("t", "mean"),
                                            K=("K", "mean")).reset_index()
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.4))
    sty = {"HDP-HMM": (BLUE, "o"), "HDP-HMM, equal pair weights": (ORANGE, "s"), "least squares": (AQUA, "^")}
    for lrn, (col, mk) in sty.items():
        a = agg[agg.learner == lrn]
        axes[0].plot(a.J, a.PSNR, color=col, marker=mk, ms=5, label=lrn)
        axes[0].fill_between(a.J, a.PSNR - a.sd, a.PSNR + a.sd, color=col, alpha=0.12, lw=0)
        axes[1].plot(a.J, a.t, color=col, marker=mk, ms=5, label=lrn)
        if lrn != "least squares":
            axes[2].plot(a.J, a.K, color=col, marker=mk, ms=5, label=lrn)
    for ax in axes:
        ax.set_xscale("log")
        ax.set_xticks([1, 2, 5, 10, 20, 30, 50])
        ax.set_xticklabels([1, 2, 5, 10, 20, 30, 50])
        ax.set_xlabel("gallery size J (LR–HR pairs)")
    axes[0].set_ylabel("mean PSNR, 16 images (dB)")
    axes[0].set_title("(a) quality vs. gallery size (±1 s.d. over 3 galleries)")
    axes[0].legend(fontsize=8)
    axes[1].set_ylabel("training time of the filter stage (s)")
    axes[1].set_title("(b) learning time (Table 6 analogue)")
    axes[2].set_ylabel("occupied states")
    axes[2].set_title("(c) nonparametric states found")
    fig.tight_layout()
    save(fig, "fig14_gallery_size")


# ------------------------------------------------------------------------- fig15
def fig15_sweeps_and_degradation():
    s = pd.read_csv(RES / "sweeps.csv")
    a = s.groupby("final_sweeps").agg(PSNR=("PSNR", "mean"), t=("train_seconds", "mean")).reset_index()
    d = pd.read_csv(RES / "degradation.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.3))
    ax = axes[0]
    ax.plot(a.final_sweeps, a.PSNR, color=BLUE, marker="o")
    ax.set_xscale("log")
    mid = a.PSNR.mean()
    ax.set_ylim(mid - 0.05, mid + 0.05)
    ax.text(0.03, 0.06, f"range over the budgets: {a.PSNR.max() - a.PSNR.min():.4f} dB",
            transform=ax.transAxes, color=INK2, fontsize=8.5)
    ax.set_xlabel("posterior sweeps in the last cycle (paper: 10,000)")
    ax.set_ylabel("mean PSNR, 16 images (dB; axis ±0.05 dB)")
    ax.set_title("(a) sampling budget: quality")
    ax.ticklabel_format(axis="y", useOffset=False)
    ax = axes[1]
    ax.plot(a.final_sweeps, a.t, color=BLUE, marker="o")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("posterior sweeps in the last cycle")
    ax.set_ylabel("filter-learning time (s)")
    ax.set_title("(b) sampling budget: time")
    ax = axes[2]
    m = d.groupby(["test_degradation", "method"]).PSNR.mean().unstack()
    meths = [("bicubic interpolation", GRAY_SERIES, "o"), ("Daub-8 start", ORANGE, "s"),
             ("learned on bicubic pairs", BLUE, "D"), ("learned on average pairs", AQUA, "^")]
    rows = [("bicubic", "test LR:\nbicubic ↓2"), ("average", "test LR:\n2×2 average")]
    for yi, (deg, _) in enumerate(rows):
        vals = [m.loc[deg, mm] for mm, _, _ in meths]
        ax.hlines(yi, min(vals), max(vals), color=GRID, lw=6, zorder=1)
        for (mm, col, mk), v in zip(meths, vals):
            ax.plot(v, yi, mk, color=col, ms=9, mec="white", mew=0.8, zorder=3,
                    label=mm if yi == 0 else None)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[1] for r in rows])
    ax.set_ylim(-0.6, 1.6)
    ax.invert_yaxis()
    ax.set_xlabel("mean PSNR, 16 images (dB)")
    ax.set_title("(c) the learned filter adapts to the degradation")
    ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2)
    fig.tight_layout()
    save(fig, "fig15_budget_and_degradation")


# ------------------------------------------------------------------------- fig16
def fig16_runtime():
    df = pd.read_csv(RES / "main_results.csv")
    df["pixels"] = df.height * df.width
    fig, ax = plt.subplots(figsize=(9, 4.4))
    for m, col in (("bicubic", GRAY_SERIES), ("wzp_db8sym", ORANGE), ("proposed", BLUE)):
        a = df[df.method == m]
        ax.scatter(a.pixels / 1e6, a.seconds * 1000, color=col, s=30, label=METHOD_LABEL[m], edgecolor="white", lw=0.8)
    ax.set_yscale("log")
    ax.set_xlabel("HR image size (megapixels)")
    ax.set_ylabel("interpolation time (ms, Python, 1 thread)")
    ax.set_title("Runtime per image (Table 4 analogue; training excluded)")
    ax.legend()
    fig.tight_layout()
    save(fig, "fig16_runtime")


# ------------------------------------------------------------------------- fig17
def fig17_sign_vs_magnitude():
    names = ["camera", "astronaut", "brick", "horse", "siemens", "text"]
    rows = []
    for n in names:
        model = load_model(fold_of(n))
        hr = load_test_image(n)
        lr = degrade(hr)
        dec = wavedec2(lr, model.h, 3)
        W0 = residual_details(lr, hr, model.h)
        for o, nm in enumerate(ORIENTATIONS):
            T = transband(dec[1][o], nm).ravel()
            Wv = W0[o].ravel()
            top = (np.abs(T) >= np.quantile(np.abs(T), 0.9)) & (np.abs(T) > 1e-6) & (np.abs(Wv) > 1e-6)      # zeros have no sign
            rows.append((n, nm, np.corrcoef(np.abs(T), np.abs(Wv))[0, 1], np.corrcoef(T, Wv)[0, 1],
                         np.mean(np.sign(T[top]) == np.sign(Wv[top]))))
            if n == "camera" and nm == "LH":
                Tc, Wc = T, Wv
    fig, axes = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw={"width_ratios": [1, 1, 1.5]})
    sel = np.random.default_rng(1).choice(Tc.size, 6000, replace=False)
    ax = axes[0]
    ax.scatter(np.abs(Tc[sel]), np.abs(Wc[sel]), s=4, color=BLUE, alpha=0.35, lw=0)
    ax.set_xlabel("|trans-band shape T|")
    ax.set_ylabel("|true level-0 coefficient W₀|")
    ax.set_title(f"(a) magnitude: corr = {np.corrcoef(np.abs(Tc), np.abs(Wc))[0, 1]:.2f}  (camera, LH)")
    ax = axes[1]
    ax.scatter(Tc[sel], Wc[sel], s=4, color=ORANGE, alpha=0.35, lw=0)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("trans-band shape T (signed)")
    ax.set_ylabel("true level-0 coefficient W₀ (signed)")
    ax.set_title(f"(b) sign: corr = {np.corrcoef(Tc, Wc)[0, 1]:+.3f}")
    ax = axes[2]
    df = pd.DataFrame(rows, columns=["image", "band", "mag", "signed", "agree"])
    x = np.arange(len(df))
    ax.bar(x - 0.2, df.mag, width=0.38, color=BLUE, label="corr(|T|, |W₀|)  magnitude")
    ax.bar(x + 0.2, df.signed, width=0.38, color=ORANGE, label="corr(T, W₀)  signed")
    ax.scatter(x, df.agree, color=INK, s=14, zorder=3, label="sign agreement, strongest 10 %")
    ax.axhline(0.5, color=AXIS, lw=0.9)
    ax.set_xticks(x)
    ax.set_xticklabels(df.band, fontsize=7.5)
    for g, n in enumerate(names):
        ax.text(3 * g + 1, -0.3, n, ha="center", va="top", fontsize=8.5, color=INK)
        if g:
            ax.axvline(3 * g - 0.5, color=GRID, lw=1.0)
    ax.set_ylim(-0.15, 0.8)
    ax.set_title("(c) six images × three orientations")
    ax.legend(fontsize=7.5, loc="upper right", ncol=1)
    fig.suptitle("Why the detail path is PSNR-neutral: trans-band shapes find where the lost details are, "
                 "not their sign", fontsize=11.5, y=1.03)
    fig.tight_layout()
    save(fig, "fig17_sign_vs_magnitude")


# ------------------------------------------------------------------------- fig18
def fig18_parity():
    """Ideal vertical step edges at every sub-pixel position: shape/truth agreement vs. edge phase."""
    from dwt_hdphmm.resize import imresize
    h = load_model("S").h
    R, C, row = 64, 128, 16

    def bands(e):
        frac = np.clip(np.arange(C) + 1.0 - e, 0.0, 1.0)      # area-sampled step at position e
        Y = np.tile(100.0 * frac, (R, 1))
        X = imresize(Y, 0.5, "bicubic")
        T = transband(wavedec2(X, h, 1)[1][1], "HL")          # HL: vertical edges
        W = residual_details(X, Y, h)[1]
        return T[row], W[row]

    es = np.arange(60.0, 68.0, 1.0 / 16.0)
    corr, agree = [], []
    for e in es:
        t, w = bands(e)
        t, w = t[24:40], w[24:40]
        corr.append(np.corrcoef(t, w)[0, 1])
        m = np.abs(w) > 0.2 * np.abs(w).max()
        agree.append(np.mean(np.sign(t[m]) == np.sign(w[m])))
    corr, agree = np.array(corr), np.array(agree)
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 4.4), gridspec_kw={"width_ratios": [1.25, 1, 1]})
    ax = axes[0]
    ax.plot(es, corr, color=BLUE, lw=1.8, label="corr(T, W₀)")
    ax.plot(es, agree, color=ORANGE, lw=1.8, label="sign agreement (|W₀| > 20 % of max)")
    ax.axhline(corr.mean(), color=BLUE, lw=1.0, ls="--")
    ax.axhline(agree.mean(), color=ORANGE, lw=1.0, ls="--")
    ax.text(67.9, corr.mean() + 0.03, f"mean {corr.mean():+.2f}", color=BLUE, ha="right", fontsize=8.5)
    ax.text(67.9, agree.mean() + 0.03, f"mean {agree.mean():.2f}", color=ORANGE, ha="right", fontsize=8.5)
    ax.axhline(0, color=AXIS, lw=0.8)
    for e0, lab in ((64.0, "b"), (66.0, "c")):
        ax.axvline(e0, color=INK2, lw=0.8, ls=":")
        ax.text(e0 + 0.08, -0.95, f"({lab})", color=INK2, fontsize=8.5)
    ax.set_xlim(60, 68)
    ax.set_ylim(-1.0, 1.0)
    ax.set_xlabel("position of the step edge (HR pixels); period = one level-1 sample = 4 HR pixels")
    ax.set_title("(a) agreement of the trans-band shape with the true level-0 band\n"
                 "depends on where the edge falls on the sampling grid")
    ax.legend(fontsize=8, loc="upper left")
    p_l0 = 2 * np.arange(C // 2) + 1.0
    sel = (p_l0 > 52) & (p_l0 < 78)
    for ax, e0, lab in ((axes[1], 64.0, "b"), (axes[2], 66.0, "c")):
        t, w = bands(e0)
        ax.vlines(p_l0[sel], 0, w[sel], color=INK, lw=2.2)
        ax.plot(p_l0[sel], w[sel], "o", color=INK, ms=5, label="true level-0 HL₀ (what must be predicted)")
        ax.plot(p_l0[sel], t[sel], color=BLUE, lw=1.6, marker="s", ms=4, label="trans-band shape T (from HL₁)")
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.axvline(e0, color=ORANGE, lw=1.0, ls="--", label="edge")
        c = np.corrcoef(t[24:40], w[24:40])[0, 1]
        ax.set_title(f"({lab}) edge at {e0:.0f}: corr(T, W₀) = {c:+.2f}")
        ax.set_xlabel("HR position (pixels)")
    fig.tight_layout()
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.69, 0.0), ncol=3, fontsize=8.5)
    save(fig, "fig18_parity")


ALL = {name: fn for name, fn in globals().items() if name.startswith("fig") and callable(fn)}

if __name__ == "__main__":
    wanted = sys.argv[1:]
    for name, fn in ALL.items():
        if not wanted or any(name.startswith(w) for w in wanted):
            fn()
