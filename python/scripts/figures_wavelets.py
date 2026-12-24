"""Figures of docs/12_wavelets_and_filter_design.md (scaling functions and wavelets, the Daubechies
family, multi-level decomposition, frequency tiling, sub-band statistics, sparse approximation,
coefficient design, PSNR landscapes, filter-bank distortion, degradation-specific designs).

    python python/scripts/figures_wavelets.py            # all figures
    python python/scripts/figures_wavelets.py w07 w08    # selected figures

Writes docs/figures/wavelets/*.png.  Needs the trained fold models in results/cache/ (written by
run_experiments.py); everything else is computed here.
"""

from __future__ import annotations

import pickle
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402
from make_figures import (AQUA, AXIS, BLUE, DIVERGING, GRAY_SERIES, GREEN, GRID, INK, INK2,  # noqa: E402
                          MAGENTA, ORANGE, RED, SEQ_BLUE, VIOLET, YELLOW, gray, load_model, plt)

from dwt_hdphmm import BASELINES, degrade, wzp  # noqa: E402
from dwt_hdphmm.datasets import FOLDS, gallery, load_test_image, training_images_for  # noqa: E402
from dwt_hdphmm.dwt import dwt2, wavedec2, waverec2  # noqa: E402
from dwt_hdphmm.examples import effects as E  # noqa: E402
from dwt_hdphmm.examples import wavelets as W  # noqa: E402
from dwt_hdphmm.filters import (SQRT2, amplitude_to_half, daub8_start, daubechies_filter,  # noqa: E402
                                frequency_response, half_to_amplitude, half_to_full, haar)
from dwt_hdphmm.imageio_utils import to_uint8_range  # noqa: E402
from dwt_hdphmm.metrics import psnr  # noqa: E402

OUT = mf.FIG / "wavelets"
FOLDS_ALL = ["A", "B", "C", "D", "S"]

# one colour per filter, the same in every figure of the chapter
COL = {"haar": AQUA, "db2": YELLOW, "db4": MAGENTA, "db8": VIOLET, "start": ORANGE, "learned": BLUE,
       "bicubic": GRAY_SERIES, "lanczos": GREEN}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote wavelets/" + name)


def amp_curve(c, w):
    """Real amplitude A(w) / sqrt(2) of the symmetric filter with half filter c (sign kept)."""
    c = np.asarray(c, dtype=np.float64)
    m = np.arange(c.size)
    return 2.0 * np.cos(np.outer(w, m + 0.5)) @ c / SQRT2


def filters():
    """(key, label, h, extension mode, vanishing moments) of the filters compared in the chapter."""
    mA = load_model("A")
    return [("haar", "Haar", haar(), "symmetric", 1),
            ("db2", "Daub-2 (extremal phase)", daubechies_filter(2), "periodic", 2),
            ("db4", "Daub-4 (extremal phase)", daubechies_filter(4), "periodic", 4),
            ("db8", "Daub-8 (extremal phase)", daubechies_filter(8), "periodic", 8),
            ("start", "Daub-8 symmetrised start", half_to_full(daub8_start()), "symmetric", 1),
            ("learned", "learned (fold A)", mA.h, "symmetric", 1)]


def degradation_response(w, kind="bicubic"):
    """Frequency response D(w) of the 2x down-sampling pre-filter at the HR rate (D(0) = 1)."""
    if kind == "average":
        return np.cos(np.asarray(w) / 2.0)
    d = np.array([0.5, 1.5, 2.5, 3.5])               # HR offsets of the 8 taps (pixel-centre grid)
    wt = 0.5 * W.keys_kernel(d / 2.0)                 # MATLAB imresize(., 0.5, 'bicubic'), antialiased
    return 2.0 * np.cos(np.outer(np.asarray(w), d)) @ wt


def bicubic_passband(w):
    """Pass-band response of Keys bicubic 2x up-sampling at the HR rate (average of the two phases)."""
    d = np.array([0.25, 0.75, 1.25, 1.75])
    return 2.0 * np.cos(np.outer(np.asarray(w), 2.0 * d)) @ W.keys_kernel(d) / 2.0


def fold_gallery(fold):
    return gallery(training_images_for(fold), 30, seed=7)[0]


# --------------------------------------------------------------------------- w01
def w01_cascade():
    fs = filters()
    fig, axes = plt.subplots(2, 6, figsize=(17.5, 5.6), sharey="row")
    for j, (key, lab, h, _, N) in enumerate(fs):
        t, phi, psi = W.cascade(h, 8)
        for i, (f, name) in enumerate(((phi, "φ"), (psi, "ψ"))):
            ax = axes[i, j]
            ax.plot(t, f, color=COL[key], lw=1.6)
            ax.axhline(0, color=AXIS, lw=0.8)
            ax.set_xlim(-0.3, max(h.size - 1, 1) + 0.3)
            if i == 0:
                ax.set_title(f"{lab}\n{h.size} taps · {N} vanishing moment{'s' if N > 1 else ''}", fontsize=9.5)
            if j == 0:
                ax.set_ylabel(f"{name}(t): {'scaling function' if i == 0 else 'wavelet'}")
            if i == 1:
                ax.set_xlabel("t (LR samples)")
        if key in ("start", "learned"):
            axes[0, j].axvline((h.size - 1) / 2, color=INK2, lw=0.8, ls=":")
            axes[0, j].text((h.size - 1) / 2 + 0.3, 1.18, "axis of symmetry", fontsize=7.5, color=INK2)
    fig.suptitle("Cascade algorithm, 8 iterations: x₀ = δ, xᵢ₊₁ = (xᵢ ↑ 2) ∗ h, φ(k/2ⁱ) ≈ 2^(i/2) xᵢ[k] — "
                 "for the symmetric filters φ is the limit of repeated 1-D WZP steps applied to one LR impulse",
                 fontsize=11, y=1.02)
    fig.tight_layout()
    save(fig, "w01_cascade_scaling_and_wavelet")


# --------------------------------------------------------------------------- w02
def w02_family():
    fs = filters()
    mS = load_model("S")
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.4))
    w = np.linspace(0, np.pi, 801)
    ax = axes[0]
    for key, lab, h, _, _ in fs:
        _, H = frequency_response(h, 801)
        ax.plot(w / np.pi, np.abs(H) / SQRT2, color=COL[key], lw=1.6, label=lab)
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.text(0.51, 1.27, "LR Nyquist", fontsize=7.5, color=INK2)
    ax.set_xlabel("ω / π (HR rate)")
    ax.set_ylabel("|H(ω)| / √2")
    ax.set_title("(a) magnitude responses")
    ax.legend(fontsize=7.2, loc="lower left")
    ax = axes[1]
    eps = np.geomspace(1e-3, 1.0, 90)
    for key, lab, h, _, N in fs:
        k = np.arange(h.size)
        Hm = np.abs(np.exp(-1j * np.outer(np.pi - eps, k)) @ h) / SQRT2
        Hm = np.where(Hm > 1e-13, Hm, np.nan)          # below double-precision round-off
        ok = np.isfinite(Hm)
        fit = np.flatnonzero(ok)[:12]                   # asymptotic slope from the smallest usable eps
        sl = np.polyfit(np.log(eps[fit]), np.log(Hm[fit]), 1)[0]
        ax.loglog(eps, Hm, color=COL[key], lw=1.6, label=f"{lab.split(' (')[0]}: slope {sl:.1f}")
    ax.set_xlabel("distance from π, ε")
    ax.set_ylabel("|H(π − ε)| / √2")
    ax.set_title("(b) order of the zero at π = number of\nvanishing moments (log–log slope)")
    ax.legend(fontsize=7.2, loc="lower right")
    ax = axes[2]
    wg = np.linspace(0.0, 0.8 * np.pi, 500)
    for key, lab, h, _, _ in fs:
        n = np.arange(h.size)
        Ew = np.exp(-1j * np.outer(wg, n))
        H = Ew @ h
        tau = np.real((Ew @ (n * h)) / H)               # tau = Re{DTFT(n h[n]) / H}
        tau = np.where(np.abs(H) > 1e-3 * np.abs(H).max(), tau, np.nan)   # undefined at zeros of H
        ax.plot(wg / np.pi, tau, color=COL[key], lw=1.6, label=lab.split(" (")[0])
    ax.set_ylim(-0.5, 16)
    ax.text(0.4, 8.1, "start and learned overlap: (L − 1)/2 = 7.5 at every ω", fontsize=7.5, color=INK2,
            ha="center")
    ax.set_xlabel("ω / π")
    ax.set_ylabel("group delay τ(ω) (HR samples)")
    ax.set_title("(c) phase: extremal-phase filters delay\nfrequencies differently, symmetric ones do not")
    ax.legend(fontsize=7.2, loc="upper left")
    ax = axes[3]
    interps = [("Haar WZP\n(pixel replication)", lambda a: wzp(a, haar()), COL["haar"]),
               ("Daub-8 start\n(WZP)", BASELINES["wzp_db8sym"], COL["start"]),
               ("learned\n(WZP, fold S)", lambda a: wzp(a, mS.h), COL["learned"]),
               ("Lanczos-3", BASELINES["lanczos3"], COL["lanczos"]),
               ("bicubic\n(Keys)", BASELINES["bicubic"], COL["bicubic"])]
    vals = [E.ramp_reproduction_error(f)[2] for _, f, _ in interps]
    y = np.arange(len(interps))
    ax.barh(y, vals, color=[c for _, _, c in interps], height=0.6)
    for yi, v in zip(y, vals):
        ax.text(v + 0.004, yi, f"{v:.3f}", va="center", fontsize=8, color=INK)
    ax.set_yticks(y)
    ax.set_yticklabels([lab for lab, _, _ in interps], fontsize=8)
    ax.invert_yaxis()
    ax.set_xlim(0, max(vals) * 1.25)
    ax.set_xlabel("max |error| on a ramp of slope 1 grey level / pixel")
    ax.set_title("(d) ramp reproduction (bicubic ↓2, ×2 up):\nthe error alternates between the two HR phases")
    fig.tight_layout()
    save(fig, "w02_daubechies_family_and_symmetry")


# --------------------------------------------------------------------------- w03
def w03_multilevel_1d():
    x = W.test_signal(1024)
    n = x.size
    fs = [("haar", "Haar", haar(), "symmetric"), ("db4", "Daub-4 (orthogonal, periodic)", daubechies_filter(4), "periodic"),
          ("start", "Daub-8 symmetrised start", half_to_full(daub8_start()), "symmetric")]
    J = 4
    fig, axes = plt.subplots(J + 2, 3, figsize=(17, 10.5), sharex=True)
    t = (np.arange(n) + 0.5) / n
    for j, (key, lab, h, mode) in enumerate(fs):
        a, ds = W.wavedec1(x, h, J, mode)
        ax = axes[0, j]
        ax.plot(t, x, color=INK, lw=1.0)
        ax.set_title(lab)
        for xs, txt in ((0.15, "sine"), (0.375, "step"), (0.625, "chirp"), (0.9, "bump")):
            ax.text(xs, 1.75, txt, ha="center", fontsize=8, color=INK2)
        ax.set_ylim(-1.3, 2.1)
        dmax = max(np.abs(d).max() for d in ds)
        for lev, d in enumerate(ds, start=1):
            pos = (2 ** lev * np.arange(d.size) + (2 ** lev - 1) / 2.0 + 0.5) / n
            ax = axes[lev, j]
            ax.vlines(pos, 0, d, color=COL[key], lw=0.9 if lev > 1 else 0.6)
            ax.axhline(0, color=AXIS, lw=0.6)
            ax.set_ylim(-1.05 * dmax, 1.05 * dmax)
            big = int(np.sum(np.abs(d) > 0.01))
            ax.text(0.995, 0.92, f"|d| > 0.01: {big} of {d.size}", transform=ax.transAxes, ha="right",
                    va="top", fontsize=7.5, color=INK2)
        pos = (2 ** J * np.arange(a.size) + (2 ** J - 1) / 2.0 + 0.5) / n
        ax = axes[J + 1, j]
        ax.plot(t, x, color=GRID, lw=1.0)
        ax.step(pos, a / 2 ** (J / 2), where="mid", color=COL[key], lw=1.3)
        ax.set_ylim(-1.3, 2.1)
        ax.set_xlabel("t")
    labels = ["signal x"] + [f"d{lev}  ({'finest' if lev == 1 else f'scale 2^{lev}'})" for lev in range(1, J + 1)] \
        + [f"a{J} / 2^{J // 2}"]
    for i, lab in enumerate(labels):
        axes[i, 0].set_ylabel(lab, fontsize=8.5)
    fig.suptitle("Four-level 1-D decomposition of a piecewise signal: smooth parts give (almost) no details, a "
                 "step gives details at every level at the same place, the chirp moves to finer levels as it "
                 "speeds up", fontsize=11, y=1.0)
    fig.tight_layout()
    save(fig, "w03_multilevel_1d_decomposition")


# --------------------------------------------------------------------------- w04
def w04_zone_plate():
    zp = load_test_image("zoneplate").astype(np.float64)
    zp = zp - zp.mean()
    n = zp.shape[0]
    c0 = n / 2.0
    w0 = (n / 2.0) * 0.25 / 0.45                     # local frequency 0.25 cycles/pixel (LR Nyquist)
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    lowx, lowy = np.abs(xx - c0) < w0, np.abs(yy - c0) < w0
    ideal = {"LL": lowx & lowy, "LH": lowx & ~lowy, "HL": ~lowx & lowy, "HH": ~lowx & ~lowy}
    mA = load_model("A")
    fs = [("haar", "Haar", haar()), ("start", "Daub-8 symmetrised start", half_to_full(daub8_start())),
          ("learned", "learned (fold A)", mA.h)]
    fig = plt.figure(figsize=(17, 11.5))
    gs = fig.add_gridspec(3, 5, width_ratios=[1.3, 1, 1, 1, 1], hspace=0.28, wspace=0.12)
    ax = fig.add_subplot(gs[0, 0])
    gray(ax, zp + 127.5, "(a) zone plate: its local frequency grows\nlinearly with the distance from the centre")
    for v in (c0 - w0, c0 + w0):
        ax.axhline(v - 0.5, color=YELLOW, lw=1.2, ls="--")
        ax.axvline(v - 0.5, color=YELLOW, lw=1.2, ls="--")
    for lab, (px, py) in {"LL": (c0, c0), "LH": (c0, 20), "HL": (20, c0), "HH": (20, 20)}.items():
        ax.text(px, py, lab, ha="center", va="center", fontsize=10, color=YELLOW, fontweight="bold")
    ax = fig.add_subplot(gs[1, 0])
    ax.set_aspect("equal")
    for (x0, y0, wd, ht, lab, col) in ((-0.5, -0.5, 1, 1, "LL", "#cce3fd"), (-0.5, 0.5, 1, 0.5, "LH", "#fde0cf"),
                                        (-0.5, -1, 1, 0.5, "LH", "#fde0cf"), (0.5, -0.5, 0.5, 1, "HL", "#ccefe6"),
                                        (-1, -0.5, 0.5, 1, "HL", "#ccefe6"), (0.5, 0.5, 0.5, 0.5, "HH", "#fbe4ee"),
                                        (-1, 0.5, 0.5, 0.5, "HH", "#fbe4ee"), (0.5, -1, 0.5, 0.5, "HH", "#fbe4ee"),
                                        (-1, -1, 0.5, 0.5, "HH", "#fbe4ee")):
        ax.add_patch(plt.Rectangle((x0, y0), wd, ht, facecolor=col, edgecolor="white", lw=1.5))
        ax.text(x0 + wd / 2, y0 + ht / 2, lab, ha="center", va="center", fontsize=9, color=INK)
    ax.set_xlim(-1, 1)
    ax.set_ylim(-1, 1)
    ax.set_xticks([-1, -0.5, 0, 0.5, 1])
    ax.set_yticks([-1, -0.5, 0, 0.5, 1])
    ax.set_xlabel("horizontal frequency ωx / π")
    ax.set_ylabel("vertical frequency ωy / π")
    ax.set_title("(b) ideal tiling of one DWT level:\nLH = low horizontal, high vertical frequency")
    ax.grid(False)
    sel = {}
    for r, (key, lab, h) in enumerate(fs):
        bands = dict(zip(("LL", "LH", "HL", "HH"), dwt2(zp, h)))
        maps = {b: np.kron(v ** 2, np.ones((2, 2))) for b, v in bands.items()}
        vmax = max(m.max() for m in maps.values())
        sel[key] = {b: float(maps[b][ideal[b]].sum() / maps[b].sum()) for b in maps}
        for cidx, b in enumerate(("LL", "LH", "HL", "HH")):
            ax = fig.add_subplot(gs[r, cidx + 1])
            ax.imshow(np.log10(maps[b] / vmax + 10 ** -3.5), cmap=SEQ_BLUE, vmin=-3.5, vmax=0)
            for v in (c0 - w0, c0 + w0):
                ax.axhline(v - 0.5, color=ORANGE, lw=0.9, ls="--")
                ax.axvline(v - 0.5, color=ORANGE, lw=0.9, ls="--")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            ax.set_title(f"{b}: {100 * sel[key][b]:.1f} % in its ideal region", fontsize=9)
            if cidx == 0:
                ax.set_ylabel(lab, fontsize=10, color=INK)
    ax = fig.add_subplot(gs[2, 0])
    xb = np.arange(4)
    for i, (key, lab, _) in enumerate(fs):
        ax.bar(xb + (i - 1) * 0.26, [100 * sel[key][b] for b in ("LL", "LH", "HL", "HH")], width=0.24,
               color=COL[key], label=lab)
    ax.set_xticks(xb)
    ax.set_xticklabels(["LL", "LH", "HL", "HH"])
    ax.set_ylim(0, 128)
    ax.set_yticks([0, 20, 40, 60, 80, 100])
    ax.set_ylabel("% of the band's energy in its ideal region")
    ax.set_title("(c) frequency selectivity of one level")
    ax.legend(fontsize=7.5, loc="upper center", ncol=1)
    fig.suptitle("One DWT level of a zone plate: every pixel of the image is one frequency, so the energy maps "
                 "(squared coefficients, log scale over 3.5 decades; dashed: ideal boundaries) show which "
                 "frequencies each sub-band takes", fontsize=11, y=0.94)
    save(fig, "w04_zone_plate_frequency_tiling")
    return {k: {b: round(v, 3) for b, v in d.items()} for k, d in sel.items()}


# --------------------------------------------------------------------------- w05
SB_IMAGES = ["camera", "grass", "text", "cell", "clock", "dead_leaves", "fractal_noise", "document", "phantom",
             "gratings"]


def w05_subband_statistics():
    h = load_model("S").h
    stats = {}
    for name in SB_IMAGES:
        stats[name] = W.subband_statistics(load_test_image(name), h, 3)
    fig, axes = plt.subplots(1, 4, figsize=(18, 4.9), gridspec_kw={"width_ratios": [1.15, 1, 1, 1.1]})
    y = np.arange(len(SB_IMAGES))
    ax = axes[0]
    left = np.zeros(len(SB_IMAGES))
    for lev, col in zip((1, 2, 3), ("#84b9f3", "#2370cd", "#0e3d7e")):
        share = []
        for name in SB_IMAGES:
            rows = stats[name]
            tot = sum(r["energy_share"] for r in rows)
            share.append(sum(r["energy_share"] for r in rows if r["level"] == lev) / tot)
        share = np.array(share)
        ax.barh(y, 100 * share, left=100 * left, color=col, height=0.62, label=f"level {lev}",
                edgecolor="white", lw=1.0)
        left += share
    ax.set_yticks(y)
    ax.set_yticklabels(SB_IMAGES)
    ax.set_ylim(len(SB_IMAGES) - 0.5, -0.5)
    ax.set_xlim(0, 100)
    ax.set_xlabel("% of the detail energy")
    ax.set_title("(a) where the detail energy sits\n(level 1 = finest)")
    ax.legend(fontsize=7.5, loc="lower right", ncol=3, bbox_to_anchor=(1.0, -0.26))
    ax = axes[1]
    for lev, mk, col in ((1, "o", "#84b9f3"), (2, "s", "#2370cd"), (3, "D", "#0e3d7e")):
        k = [np.mean([r["kurtosis"] for r in stats[nm] if r["level"] == lev]) for nm in SB_IMAGES]
        ax.plot(k, y, mk, color=col, ms=6, label=f"level {lev}", mec="white", mew=0.6)
    ax.axvline(3, color=INK2, lw=0.9, ls="--", label="Gaussian (3)")
    ax.set_xscale("log")
    ax.set_xticks([3, 5, 10, 20, 50, 100])
    ax.set_xticklabels(["3", "5", "10", "20", "50", "100"])
    ax.xaxis.set_minor_formatter(plt.NullFormatter())
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("kurtosis (mean over LH, HL, HH)")
    ax.set_title("(b) heavy tails: few large coefficients,\nmany near zero")
    ax.set_ylim(len(SB_IMAGES) - 0.5, -0.5)
    ax.legend(fontsize=7.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, -0.2))
    ax = axes[2]
    for lev, mk, col in ((1, "o", ORANGE), (2, "s", RED)):
        pc = [np.mean([r["parent_child_corr"] for r in stats[nm] if r["level"] == lev]) for nm in SB_IMAGES]
        ax.plot(pc, y, mk, color=col, ms=6, mec="white", mew=0.6,
                label=f"level {lev} child ↔ level {lev + 1} parent")
    ax.axvline(0, color=AXIS, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(-0.1, 1.0)
    ax.set_ylim(len(SB_IMAGES) - 0.5, -0.5)
    ax.set_xlabel("correlation of log(1 + |coefficient|)")
    ax.set_title("(c) persistence across scales: the\ninter-scale HMM's chains link parent and child")
    ax.legend(fontsize=7.5, loc="upper center", ncol=1, bbox_to_anchor=(0.5, -0.2))
    ax = axes[3]
    bins = np.linspace(-12, 12, 97)
    xs = 0.5 * (bins[1:] + bins[:-1])
    for name, col in (("camera", BLUE), ("dead_leaves", ORANGE), ("fractal_noise", AQUA)):
        hl = wavedec2(load_test_image(name), h, 1)[1][1]
        z = (hl - hl.mean()) / hl.std()
        dens, _ = np.histogram(z, bins=bins, density=True)
        ax.semilogy(xs, np.where(dens > 0, dens, np.nan), color=col, lw=1.5, label=name)
    ax.semilogy(xs, np.exp(-0.5 * xs ** 2) / np.sqrt(2 * np.pi), color=INK2, lw=1.0, ls="--",
                label="standard normal")
    ax.set_ylim(1e-5, 2)
    ax.set_xlabel("HL₁ coefficient / its standard deviation")
    ax.set_ylabel("density")
    ax.set_title("(d) level-1 HL histogram (log scale)")
    ax.legend(fontsize=7.5, loc="upper right")
    fig.suptitle("Statistics of the sub-bands the inter-scale HDP-HMM sees (3 levels, learned fold-S filter)",
                 fontsize=11.5, y=1.02)
    fig.tight_layout()
    save(fig, "w05_subband_statistics")
    return {nm: {"kurt_l1": round(float(np.mean([r["kurtosis"] for r in stats[nm] if r["level"] == 1])), 1),
                 "pc_l1": round(float(np.mean([r["parent_child_corr"] for r in stats[nm] if r["level"] == 1])), 2)}
            for nm in SB_IMAGES}


# --------------------------------------------------------------------------- w06
def _n_term(img, h, mode, frac, J=4):
    dec = wavedec2(img, h, J, mode)
    allc = np.concatenate([b.ravel() for j in range(1, J + 1) for b in dec[j]])
    thr = np.quantile(np.abs(allc), 1.0 - frac)
    kept = {"LL": dec["LL"]}
    for j in range(1, J + 1):
        kept[j] = tuple(np.where(np.abs(b) >= thr, b, 0.0) for b in dec[j])
    return waverec2(kept, h, mode)


def w06_sparse_approximation():
    imgs = ["camera", "dead_leaves", "document"]
    fs = [("haar", "Haar", haar(), "symmetric"), ("db2", "Daub-2", daubechies_filter(2), "periodic"),
          ("db4", "Daub-4", daubechies_filter(4), "periodic"), ("db8", "Daub-8", daubechies_filter(8), "periodic")]
    fracs = np.geomspace(0.002, 0.3, 12)
    res = {}
    pr = {}
    for name in imgs:
        img = load_test_image(name).astype(np.float64)
        for key, lab, h, mode in fs:
            pr[(name, key)] = W.reconstruction_psnr(img, h, mode)
            res[(name, key)] = [psnr(img, _n_term(img, h, mode, f)) for f in fracs]
    dd = wavedec2(load_test_image("document").astype(np.float64), haar(), 4)
    nz_doc = float(np.mean(np.abs(np.concatenate([b.ravel() for j in range(1, 5) for b in dd[j]])) > 1e-9))
    fig = plt.figure(figsize=(17, 8.6))
    gs = fig.add_gridspec(2, 6, height_ratios=[1, 0.95], hspace=0.22, wspace=0.28)
    for i, name in enumerate(imgs):
        ax = fig.add_subplot(gs[0, 2 * i:2 * i + 2])
        for key, lab, h, mode in fs:
            ax.semilogx(100 * fracs, res[(name, key)], color=COL[key], marker="o", ms=3.5, lw=1.6, label=lab)
        ax.set_xlabel("detail coefficients kept (%)")
        if i == 0:
            ax.set_ylabel("PSNR of the reconstruction (dB)")
        ax.set_title(f"({'abc'[i]}) {name}: best N-term approximation, 4 levels")
        ax.legend(fontsize=7.5, loc="upper left")
        if name == "document":
            ax.set_ylim(14, 62)
            ax.annotate("Haar: exact (> 290 dB) at 30 % —\nonly " + f"{100 * nz_doc:.0f}" + " % of its coefficients\nare non-zero",
                        xy=(100 * fracs[-2], 58), xytext=(1.2, 47), fontsize=7.5, color=INK2,
                        arrowprops=dict(arrowstyle="->", color=INK2, lw=0.8))
    crops = [("camera", (110, 190, 112), 0.02), ("document", (40, 140, 96), 0.05)]
    k = 0
    for name, (r0, c0, s), f in crops:
        img = load_test_image(name).astype(np.float64)
        ax = fig.add_subplot(gs[1, k])
        gray(ax, img[r0:r0 + s, c0:c0 + s], f"{name} (original)")
        k += 1
        for key, lab, h, mode in (fs[0], fs[3]):
            rec = to_uint8_range(_n_term(img, h, mode, f))
            ax = fig.add_subplot(gs[1, k])
            gray(ax, rec[r0:r0 + s, c0:c0 + s], f"{lab}, {100 * f:g} % kept: {psnr(img, rec):.2f} dB")
            k += 1
    fig.suptitle("Sparsity in practice: keep only the largest detail coefficients (orthonormal transforms, "
                 "perfect reconstruction when all are kept)", fontsize=11.5, y=0.95)
    save(fig, "w06_sparse_approximation")
    return {f"{n}/{k}": round(res[(n, k)][list(fracs).index(fracs[np.argmin(np.abs(fracs - 0.02))])], 2)
            for n in imgs for k, *_ in fs} | {"PR(min dB)": round(min(pr.values()), 1)}


# --------------------------------------------------------------------------- w07
def w07_design_examples():
    mA = load_model("A")
    a_start = half_to_amplitude(daub8_start()) / SQRT2
    a_learn = half_to_amplitude(mA.c) / SQRT2
    designs = [("smooth roll-off", np.array([1, 0.97, 0.85, 0.62, 0.38, 0.18, 0.06, 0.01]), GRAY_SERIES),
               ("Daub-8 symmetrised start", a_start, COL["start"]),
               ("brick wall at π/2", np.array([1, 1, 1, 1, 0.5, 0, 0, 0], dtype=float), VIOLET),
               ("learned (fold A)", a_learn, COL["learned"]),
               ("over-boosted", np.array([1, 1.03, 1.15, 1.6, 1.05, 0.15, 0, 0]), RED)]
    ev = W.WZPEvaluator(fold_gallery("A"))
    test = [(n, load_test_image(n).astype(np.float64)) for n in FOLDS["A"]]
    lrs = [(hr, degrade(hr)) for _, hr in test]
    cam_hr = test[0][1]
    cam_lr = lrs[0][1]
    r0, c0, s = 110, 190, 112
    w = np.linspace(0, np.pi, 600)
    xk = np.linspace(-4, 4, 800)
    fig, axes = plt.subplots(4, 5, figsize=(17.5, 13.4), gridspec_kw={"height_ratios": [1, 1, 1.25, 1.25]})
    out_rows = {}
    for j, (lab, a, col) in enumerate(designs):
        c = amplitude_to_half(SQRT2 * a)
        h = half_to_full(c)
        g_psnr = ev.mean_psnr(c)
        t_psnr = float(np.mean([psnr(hr, to_uint8_range(wzp(lr, h))) for hr, lr in lrs]))
        out_rows[lab] = (round(g_psnr, 3), round(t_psnr, 3))
        ax = axes[0, j]
        wd = w[w <= np.pi / 2 + 1e-9]
        ax.plot(wd / np.pi, 1.0 / degradation_response(wd), color=INK2, lw=1.0, ls=":",
                label="1 / D(ω): undoes the bicubic ↓2")
        ax.plot(w / np.pi, amp_curve(c, w), color=col, lw=1.8)
        ax.plot(np.arange(8) / 8, a, "o", color=col, ms=5, mec="white", mew=0.7, label="the 8 design values a_k")
        ax.axhline(0, color=AXIS, lw=0.7)
        ax.set_ylim(-0.25, 2.0)
        ax.set_xlabel("ω / π")
        ax.set_title(f"{lab}\ngallery {g_psnr:.2f} dB · fold-A test {t_psnr:.2f} dB", fontsize=9.5)
        if j == 0:
            ax.set_ylabel("A(ω) / √2")
            ax.legend(fontsize=7, loc="center right")
        ax = axes[1, j]
        d, kern = W.wzp_kernel(h)
        ax.plot(xk, W.keys_kernel(xk), color=GRAY_SERIES, lw=1.0, label="Keys (bicubic)")
        ax.plot(xk, W.lanczos_kernel(xk), color=GREEN, lw=1.0, ls="--", label="Lanczos-3")
        ax.vlines(d, 0, kern, color=col, lw=1.6)
        ax.plot(d, kern, "o", color=col, ms=4)
        ax.axhline(0, color=AXIS, lw=0.7)
        ax.set_ylim(-0.3, 1.25)
        ax.set_xlabel("distance from the LR sample (LR pixels)")
        if j == 0:
            ax.set_ylabel("interpolation weight √2 h[t]")
            ax.legend(fontsize=7, loc="upper right")
        out = to_uint8_range(wzp(cam_lr, h))
        gray(axes[2, j], out[r0:r0 + s, c0:c0 + s],
             f"camera crop, WZP: {psnr(cam_hr, out):.2f} dB (whole image)")
        err = out - cam_hr
        ax = axes[3, j]
        ax.imshow(err[r0:r0 + s, c0:c0 + s], cmap=DIVERGING, vmin=-40, vmax=40)
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title("error (blue < 0 < red), ±40 grey levels", fontsize=9)
    fig.suptitle("Coefficient design: eight amplitude values a_k = A(πk/8)/√2 fix the 16-tap filter, its "
                 "interpolation kernel and the image (WZP only, no detail sub-bands)", fontsize=11.5, y=1.0)
    fig.tight_layout()
    save(fig, "w07_coefficient_design_examples")
    return out_rows


# --------------------------------------------------------------------------- w08
def w08_landscape():
    mA = load_model("A")
    a_L = half_to_amplitude(mA.c) / SQRT2
    a_S = half_to_amplitude(daub8_start()) / SQRT2
    with open(mf.CACHE / f"{mf.CACHE_TAG}_pooledls_A.pkl", "rb") as fh:
        a_LS = half_to_amplitude(pickle.load(fh)) / SQRT2
    ev = W.WZPEvaluator(fold_gallery("A"))
    deltas = np.linspace(-0.3, 0.3, 13)
    oat = W.one_at_a_time(ev, a_L, deltas)
    sens = -0.5 * (oat[:, 0] + oat[:, -1])
    # the landscape is drawn over the transition band, where the learned design departs from the start
    # (a_1 and a_7, the stiffest values, stay pinned near 1 and 0 in every design)
    k1, k2 = 3, 4
    g1 = a_L[k1] + np.linspace(-0.5, 0.5, 31)
    g2 = a_L[k2] + np.linspace(-0.5, 0.5, 31)
    land = W.amplitude_landscape(ev, a_L, (k1, k2), g1, g2)
    imax = np.unravel_index(np.argmax(land), land.shape)
    ts = np.linspace(-0.5, 2.0, 26)
    p_gal = np.array([ev.mean_psnr_amplitudes(a_S + t * (a_L - a_S)) for t in ts])
    test = [(hr, degrade(hr)) for hr in (load_test_image(n).astype(np.float64) for n in FOLDS["A"])]
    p_test = np.array([np.mean([psnr(hr, to_uint8_range(wzp(lr, half_to_full(amplitude_to_half(
        SQRT2 * (a_S + t * (a_L - a_S))))))) for hr, lr in test]) for t in ts])
    fig, axes = plt.subplots(1, 3, figsize=(17.5, 5.0), gridspec_kw={"width_ratios": [1, 1.1, 1]})
    ax = axes[0]
    cols = [AQUA, YELLOW, BLUE, ORANGE, MAGENTA, GREEN, VIOLET]
    for k in range(1, 8):
        ax.plot(deltas, oat[k - 1], color=cols[k - 1], marker="o", ms=3, lw=1.5, label=f"a_{k}  (ω = {k}π/8)")
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("change δ of one design value")
    ax.set_ylabel("Δ gallery PSNR (dB)")
    ax.set_title("(a) one value at a time, around the learned design")
    ax.legend(fontsize=7.2, loc="lower center", ncol=2)
    ax = axes[1]
    im = ax.imshow(land, origin="lower", extent=[g1[0], g1[-1], g2[0], g2[-1]], aspect="auto", cmap=SEQ_BLUE,
                   vmin=land.max() - 3, vmax=land.max())
    cs = ax.contour(g1, g2, land, levels=land.max() - np.array([2.0, 1.0, 0.5, 0.2, 0.05])[::-1][::-1],
                    colors=INK2, linewidths=0.7)
    ax.clabel(cs, fmt=lambda v: f"{v - land.max():+.2f}", fontsize=7)
    ax.plot(a_L[k1], a_L[k2], "o", color=BLUE, mec="white", mew=1.2, ms=9, label="HDP-HMM learned")
    ax.plot(a_LS[k1], a_LS[k2], "s", color=YELLOW, mec=INK, mew=0.6, ms=7, label="pooled least squares")
    ax.plot(a_S[k1], a_S[k2], "D", color=ORANGE, mec="white", mew=1.0, ms=8, label="Daub-8 start")
    ax.plot(g1[imax[1]], g2[imax[0]], "*", color="white", mec=INK, mew=0.8, ms=13, label="grid maximum")
    ax.set_xlabel(f"a_{k1}  (ω = {k1}π/8)")
    ax.set_ylabel(f"a_{k2}  (ω = {k2}π/8)")
    ax.set_title(f"(b) gallery PSNR over the transition band (a_{k1}, a_{k2});\nothers at the learned design, "
                 f"colour: max − 3 dB … max {land.max():.2f} dB")
    ax.legend(fontsize=7.2, loc="lower left")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.04, label="gallery PSNR (dB)")
    ax = axes[2]
    ax.plot(ts, p_gal - p_gal[np.argmin(np.abs(ts - 1))], color=BLUE, marker="o", ms=3.5, lw=1.6,
            label="training gallery of fold A (30 pairs)")
    ax.plot(ts, p_test - p_test[np.argmin(np.abs(ts - 1))], color=ORANGE, marker="s", ms=3.5, lw=1.6,
            label="fold-A test images (never in the gallery)")
    ax.axvline(0, color=INK2, lw=0.8, ls=":")
    ax.axvline(1, color=INK2, lw=0.8, ls=":")
    ax.text(0.02, 0.2, "start", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.text(1.02, 0.2, "learned", fontsize=8, color=INK2, transform=ax.get_xaxis_transform())
    ax.set_xlabel("t in a(t) = a_start + t (a_learned − a_start)")
    ax.set_ylabel("PSNR change relative to t = 1 (dB)")
    ax.set_title("(c) along the line from the start to the learned\ndesign: the gallery optimum carries over")
    ax.legend(fontsize=7.5, loc="lower center")
    fig.tight_layout()
    save(fig, "w08_amplitude_landscape")
    return {"landscape_bins": (k1, k2), "grid_max": round(float(land.max()), 3),
            "grid_argmax": (round(float(g1[imax[1]]), 3), round(float(g2[imax[0]]), 3)),
            "learned_bins": (round(float(a_L[k1]), 3), round(float(a_L[k2]), 3)),
            "learned": round(ev.mean_psnr_amplitudes(a_L), 3), "ls": round(ev.mean_psnr_amplitudes(a_LS), 3),
            "start": round(ev.mean_psnr_amplitudes(a_S), 3),
            "t_best_gallery": float(ts[np.argmax(p_gal)]), "t_best_test": float(ts[np.argmax(p_test)]),
            "sens": np.round(sens, 3).tolist()}


# --------------------------------------------------------------------------- w09
def w09_filter_bank():
    fs = [f for f in filters() if f[0] in ("haar", "db8", "start", "learned")]
    fig, axes = plt.subplots(1, 3, figsize=(17, 4.6))
    alias_max = 0.0
    for key, lab, h, mode, _ in fs:
        w, T, A = W.filter_bank_transfer(h)
        alias_max = max(alias_max, float(A.max()))
        axes[0].plot(w / np.pi, T, color=COL[key], lw=1.7, label=lab)
    axes[0].set_xlabel("ω / π")
    axes[0].set_ylabel("T(ω) = (|H|² + |G|²) / 2")
    axes[0].set_title("(a) distortion: 1 everywhere = no amplitude distortion")
    axes[0].legend(fontsize=7.5, loc="upper right")
    axes[0].text(0.0, -0.2, f"Alias term |H(ω)H*(ω+π) + G(ω)G*(ω+π)| / 2 ≤ {alias_max:.0e} for all four filters:\n"
                 "the mirror construction g[n] = (−1)ⁿ h[L−1−n] cancels aliasing for any h.",
                 transform=axes[0].transAxes, fontsize=8, color=INK2, va="top")
    ax = axes[1]
    for key, lab, h, mode, _ in fs:
        if key not in ("start", "learned"):
            continue
        w, H = frequency_response(h, 801)
        ls = "--" if key == "start" else "-"
        ax.plot(w / np.pi, np.abs(H) ** 2 / 2, color=COL[key], lw=1.7, ls=ls, label=f"|H|²/2, {lab}")
        ax.plot(w / np.pi, np.abs(H[::-1]) ** 2 / 2, color=COL[key], lw=1.0, ls=ls, alpha=0.7,
                label=f"|G|²/2 = |H(π − ω)|²/2, {lab}")
    ax.axhline(1, color=AXIS, lw=0.8)
    ax.set_xlabel("ω / π")
    ax.set_ylabel("branch power")
    ax.set_title("(b) the two branches: the learned boost at 3π/8 is\nnot balanced by the mirror branch, so T(ω) > 1")
    ax.legend(fontsize=7, loc="upper right")
    ax = axes[2]
    imgs = ["camera", "dead_leaves", "document"]
    vals = {}
    for key, lab, h, mode, _ in fs:
        vals[key] = [W.reconstruction_psnr(load_test_image(n).astype(np.float64), h, mode) for n in imgs]
    x = np.arange(len(imgs))
    cap = 80.0
    for i, (key, lab, *_ ) in enumerate(fs):
        v = np.array(vals[key])
        shown = np.where(np.isfinite(v) & (v < 200), v, cap)
        ax.bar(x + (i - 1.5) * 0.2, shown, width=0.18, color=COL[key], label=lab)
        for xi, vi, si in zip(x + (i - 1.5) * 0.2, v, shown):
            ax.text(xi, si + 1.0, "PR" if not (np.isfinite(vi) and vi < 200) else f"{vi:.1f}", ha="center",
                    fontsize=7, color=INK, rotation=90)
    ax.set_xticks(x)
    ax.set_xticklabels(imgs)
    ax.set_ylim(0, cap + 14)
    ax.set_ylabel("PSNR of synthesis(analysis(X)) (dB)")
    ax.set_title("(c) analysis → synthesis: orthogonal banks give\nperfect reconstruction (PR), the symmetric ones do not")
    ax.legend(fontsize=7.2, loc="upper center", ncol=2, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout()
    save(fig, "w09_filter_bank_distortion_alias")
    return {k: [round(v, 2) for v in vv] for k, vv in vals.items()}


# --------------------------------------------------------------------------- w10
def w10_degradation_designs():
    w = np.linspace(0, np.pi, 600)
    load = lambda key: pickle.load(open(mf.CACHE / f"{mf.CACHE_TAG}_{key}.pkl", "rb"))
    cb = {f: load(f"filter_bicubic_{f}") for f in FOLDS_ALL}
    ca = {f: load(f"filter_average_{f}") for f in FOLDS_ALL}
    a_start = amp_curve(daub8_start(), w)
    Db, Da = degradation_response(w, "bicubic"), degradation_response(w, "average")
    fig, axes = plt.subplots(1, 4, figsize=(18.5, 4.6))
    ax = axes[0]
    for i, f in enumerate(FOLDS_ALL):
        ax.plot(w / np.pi, amp_curve(cb[f], w), color=BLUE, lw=1.1, alpha=0.9,
                label="learned on bicubic pairs (5 folds)" if i == 0 else None)
        ax.plot(w / np.pi, amp_curve(ca[f], w), color=AQUA, lw=1.1, alpha=0.9,
                label="learned on 2×2-average pairs (5 folds)" if i == 0 else None)
    ax.plot(w / np.pi, a_start, color=ORANGE, lw=1.4, ls="--", label="Daub-8 start")
    ax.set_xlabel("ω / π")
    ax.set_ylabel("A(ω) / √2")
    ax.set_title("(a) the design follows the degradation")
    ax.legend(fontsize=7.2, loc="lower left")
    ax = axes[1]
    ax.plot(w / np.pi, Db, color=GRAY_SERIES, lw=1.7, label="bicubic ↓2 (antialiased Keys)")
    ax.plot(w / np.pi, Da, color=INK2, lw=1.7, ls="--", label="2×2 average: cos(ω/2)")
    ax.axvline(0.5, color=INK2, lw=0.8, ls=":")
    ax.set_xlabel("ω / π (HR rate)")
    ax.set_ylabel("D(ω)")
    ax.set_title("(b) pre-filter of the down-sampling")
    ax.legend(fontsize=7.5, loc="lower left")
    wp = w[w <= 0.5 * np.pi + 1e-9]
    ax = axes[2]
    mb = np.mean([amp_curve(cb[f], wp) for f in FOLDS_ALL], axis=0)
    ma = np.mean([amp_curve(ca[f], wp) for f in FOLDS_ALL], axis=0)
    Dbp, Dap = degradation_response(wp, "bicubic"), degradation_response(wp, "average")
    ax.plot(wp / np.pi, Dbp * bicubic_passband(wp), color=GRAY_SERIES, lw=1.6, label="bicubic ↓2 → bicubic ×2")
    ax.plot(wp / np.pi, Dbp * amp_curve(daub8_start(), wp), color=ORANGE, lw=1.6, ls="--",
            label="bicubic ↓2 → WZP, Daub-8 start")
    ax.plot(wp / np.pi, Dbp * mb, color=BLUE, lw=2.0, label="bicubic ↓2 → WZP, learned on bicubic")
    ax.plot(wp / np.pi, Dap * ma, color=AQUA, lw=2.0, label="average ↓2 → WZP, learned on average")
    ax.axhline(1, color=AXIS, lw=0.8)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("ω / π (up to the LR Nyquist frequency)")
    ax.set_ylabel("D(ω) · A(ω)/√2")
    ax.set_title("(c) end-to-end pass band, matched:\nthe learned designs undo D(ω) up to ≈ 3π/8")
    ax.legend(fontsize=7, loc="lower left")
    ax = axes[3]
    ax.plot(wp / np.pi, Dbp * ma, color=AQUA, lw=2.0, label="bicubic ↓2 → WZP, learned on average")
    ax.plot(wp / np.pi, Dap * mb, color=BLUE, lw=2.0, label="average ↓2 → WZP, learned on bicubic")
    ax.plot(wp / np.pi, Dbp * mb, color=BLUE, lw=1.0, ls=":", label="matched (from c)")
    ax.axhline(1, color=AXIS, lw=0.8)
    ax.set_ylim(0, 1.25)
    ax.set_xlabel("ω / π")
    ax.set_title("(d) mismatched: over- or under-compensation")
    ax.legend(fontsize=7, loc="lower left")
    fig.tight_layout()
    save(fig, "w10_degradation_specific_designs")
    k = np.array([1, 2, 3]) * np.pi / 8
    return {"D_bic(πk/8)": np.round(degradation_response(k), 4).tolist(),
            "D*a_bic(πk/8)": np.round(degradation_response(k) * np.mean([amp_curve(cb[f], k) for f in FOLDS_ALL], 0), 4).tolist(),
            "D*B(πk/8)": np.round(degradation_response(k) * bicubic_passband(k), 4).tolist()}


ALL = [w01_cascade, w02_family, w03_multilevel_1d, w04_zone_plate, w05_subband_statistics,
       w06_sparse_approximation, w07_design_examples, w08_landscape, w09_filter_bank, w10_degradation_designs]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(fn.__name__.startswith(w) for w in want):
            out = fn()
            if out is not None:
                print(fn.__name__, out)
