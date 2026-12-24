"""Figures of docs/14_inference_engines.md and docs/15_inference_comparison.md.

    python python/scripts/figures_inference.py            # all figures (needs results/inference/*)
    python python/scripts/figures_inference.py i02 i10    # a subset

Writes docs/figures/inference/*.png.  Every number comes from results/inference/*.csv / *.npz
written by run_inference.py.
"""

from __future__ import annotations

import sys
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402  (style, palette, paths)
from make_figures import (AQUA, AXIS, BLUE, DIVERGING, GRAY_SERIES, INK, INK2, ORANGE,  # noqa: E402
                          SEQ_BLUE, VIOLET, YELLOW, plt)
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402

from dwt_hdphmm.filters import SQRT2, daub8_start, frequency_response, half_to_amplitude  # noqa: E402
from dwt_hdphmm.inference.core import canonical, partition_label  # noqa: E402
from dwt_hdphmm.inference import synthetic_images as SI  # noqa: E402
from dwt_hdphmm.inference.pilot import amplitude_to_filter  # noqa: E402

OUT = mf.FIG / "inference"
RES = mf.RES / "inference"
FOLDS = ["A", "B", "C", "D", "S"]

ENGINES = ["exact", "exact-hdp", "exact-hdp-fixed", "gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam",
           "split-merge", "em", "em-k12", "hard-em", "sva", "sva-exact", "vb", "svi", "memo-vb"]
APPROX = ENGINES[3:]
SAMPLERS = ["gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam", "split-merge"]
LABEL = {"exact": "exact · weak limit", "exact-hdp": "exact · HDP", "exact-hdp-fixed": "exact · HDP, α=γ=1",
         "gibbs-repo": "Gibbs (repository)", "gibbs-ffbs": "blocked Gibbs, FFBS", "pgibbs": "particle Gibbs",
         "gibbs-da": "direct assignment", "beam": "beam sampler", "split-merge": "split–merge",
         "em": "EM + BIC", "em-k12": "EM, K = 12", "hard-em": "hard EM + ICL", "sva": "SVA (greedy)",
         "sva-exact": "SVA (global min.)", "vb": "VB, K = 12", "svi": "stochastic VI", "memo-vb": "memoized VB + moves"}
FAMILY = {"exact": "exact", "exact-hdp": "exact", "exact-hdp-fixed": "exact", "gibbs-repo": "MCMC",
          "gibbs-ffbs": "MCMC", "pgibbs": "MCMC", "gibbs-da": "MCMC", "beam": "MCMC", "split-merge": "MCMC",
          "em": "point", "em-k12": "point", "hard-em": "point", "sva": "point", "sva-exact": "point",
          "vb": "variational", "svi": "variational", "memo-vb": "variational"}
FAMCOL = {"exact": INK, "MCMC": BLUE, "point": ORANGE, "variational": VIOLET}
FAMNAME = {"exact": "exact enumeration", "MCMC": "Markov chain Monte Carlo", "point": "point estimates",
           "variational": "variational Bayes"}
_MK = {"exact": ["o", "s", "^"], "MCMC": ["o", "s", "^", "D", "v", "P"], "point": ["o", "s", "^", "D", "v"],
       "variational": ["o", "s", "^"]}
MARKER = {}
for fam in _MK:
    for e, m in zip([x for x in ENGINES if FAMILY[x] == fam], _MK[fam]):
        MARKER[e] = m
TARGET_OF = {"gibbs-repo": "exact", "gibbs-ffbs": "exact", "pgibbs": "exact", "gibbs-da": "exact-hdp",
             "beam": "exact-hdp", "split-merge": "exact-hdp", "vb": "exact-hdp-fixed", "svi": "exact-hdp-fixed",
             "memo-vb": "exact-hdp-fixed"}


def color(e):
    return FAMCOL[FAMILY[e]]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote inference/" + name)


def family_legend(ax, loc="upper left", fams=("exact", "MCMC", "point", "variational"), **kw):
    h = [Line2D([], [], color=FAMCOL[f], marker="o", lw=0, ms=6, label=FAMNAME[f]) for f in fams]
    ax.legend(handles=h, loc=loc, **kw)


def engine_handles(engines):
    return [Line2D([], [], color=color(e), marker=MARKER[e], lw=0, ms=6, label=LABEL[e]) for e in engines]


def pilot():
    return np.load(RES / "pilot_posteriors.npz")


def heat(ax, M, cmap, vmin, vmax, fmt="{:.2f}", fs=7, txt=True, thresh=None):
    im = ax.imshow(M, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    ax.grid(False)
    if txt:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                v = M[i, j]
                if np.isfinite(v):
                    dark = (abs(v - (vmin + vmax) / 2) > 0.3 * (vmax - vmin)) if thresh is None else (v > thresh)
                    ax.text(j, i, fmt.format(v), ha="center", va="center", fontsize=fs,
                            color="white" if dark else INK)
    return im


def bins_axis(ax, T=7):
    ax.set_xticks(range(T))
    ax.set_xticklabels([f"{t + 1}" for t in range(T)])


# =========================================================================== i01
def i01_engine_map():
    cols = ["path\nz", "transitions\nπ", "global\nweights β", "emissions\n(μ, σ²)", "α", "γ", "number\nof states"]
    S, I, G, Q, D, F, N = "sampled", "integrated out", "enumerated / grid", "variational factor", "point estimate", \
        "fixed", "not in the model"
    tab = {
        "exact": [("Σ 877", G), ("∫", I), ("∫", I), ("∫", I), ("grid", G), ("grid", G), ("K = 12", F)],
        "exact-hdp": [("Σ 877", G), ("∫", I), ("∫", I), ("∫", I), ("grid", G), ("grid", G), ("∞", F)],
        "exact-hdp-fixed": [("Σ 877", G), ("∫", I), ("∫", I), ("∫", I), ("1", F), ("1", F), ("∞", F)],
        "gibbs-repo": [("site", S), ("S", S), ("S", S), ("S · ∫ in z", S), ("aux.", S), ("aux.", S), ("K = 12", F)],
        "gibbs-ffbs": [("FFBS", S), ("S", S), ("S", S), ("S", S), ("aux.", S), ("slice", S), ("K = 12", F)],
        "pgibbs": [("CSMC-AS", S), ("S", S), ("S", S), ("S", S), ("aux.", S), ("slice", S), ("K = 12", F)],
        "gibbs-da": [("site", S), ("∫", I), ("S", S), ("∫", I), ("aux.", S), ("aux.", S), ("∞", F)],
        "beam": [("slice + FFBS", S), ("S", S), ("S", S), ("S", S), ("aux.", S), ("aux.", S), ("∞ · slice", S)],
        "split-merge": [("site + SM", S), ("∫", I), ("∫", I), ("∫", I), ("slice", S), ("slice", S), ("∞", F)],
        "em": [("fwd-bwd", D), ("ML", D), ("—", N), ("MAP", D), ("—", N), ("—", N), ("BIC", D)],
        "em-k12": [("fwd-bwd", D), ("ML", D), ("—", N), ("MAP", D), ("—", N), ("—", N), ("K = 12", F)],
        "hard-em": [("Viterbi", D), ("ML", D), ("—", N), ("MAP", D), ("—", N), ("—", N), ("ICL", D)],
        "sva": [("DP + moves", D), ("freq.", D), ("—", N), ("means", D), ("λ₁", F), ("λ₂", F), ("greedy", D)],
        "sva-exact": [("min Σ 877", G), ("freq.", D), ("—", N), ("means", D), ("λ₁", F), ("λ₂", F), ("global", D)],
        "vb": [("q chain", Q), ("q Dir", Q), ("δ", D), ("q NIG", Q), ("1", F), ("1", F), ("K = 12", F)],
        "svi": [("q chain", Q), ("q Dir · SG", Q), ("δ", D), ("q NIG · SG", Q), ("1", F), ("1", F), ("K = 12", F)],
        "memo-vb": [("q chain", Q), ("q Dir", Q), ("q Beta", Q), ("q NIG", Q), ("1", F), ("1", F), ("moves", Q)],
    }
    target = {"exact": "weak limit (K = 12), α, γ ~ Gamma(1, 1)", "exact-hdp": "exact HDP, α, γ ~ Gamma(1, 1)",
              "exact-hdp-fixed": "exact HDP, α = γ = 1", "gibbs-repo": "weak limit", "gibbs-ffbs": "weak limit",
              "pgibbs": "weak limit", "gibbs-da": "exact HDP", "beam": "exact HDP", "split-merge": "exact HDP",
              "em": "plug-in, ML / MAP", "em-k12": "plug-in, ML / MAP", "hard-em": "single path",
              "sva": "asymp-iHMM objective", "sva-exact": "asymp-iHMM objective",
              "vb": "exact HDP, α = γ = 1 (pseudo-bound)", "svi": "exact HDP, α = γ = 1 (pseudo-bound)",
              "memo-vb": "exact HDP, α = γ = 1 (lower bound)"}
    bg = {S: "#cfe3fb", I: "#c9efe6", G: "#e4e4e4", Q: "#ded7fa", D: "#fde0cf", F: "#f6f6f6", N: "#ffffff"}
    fig, ax = plt.subplots(figsize=(15.5, 8.6))
    n = len(ENGINES)
    for i, e in enumerate(ENGINES):
        y = n - 1 - i
        ax.add_patch(Rectangle((-3.0, y - 0.5), 0.10, 1.0, color=color(e), lw=0))
        ax.text(-2.8, y, LABEL[e], ha="left", va="center", fontsize=9.5, color=INK)
        for j, (txt, kind) in enumerate(tab[e]):
            ax.add_patch(Rectangle((j - 0.47, y - 0.42), 0.94, 0.84, facecolor=bg[kind], edgecolor="white", lw=1.0))
            ax.text(j, y, txt, ha="center", va="center", fontsize=8.6, color=INK)
        ax.text(len(cols) - 0.3, y, target[e], ha="left", va="center", fontsize=8.6, color=INK2)
    for j, c in enumerate(cols):
        ax.text(j, n - 0.3, c, ha="center", va="bottom", fontsize=9.0, color=INK, linespacing=1.1)
    ax.text(len(cols) - 0.3, n - 0.3, "posterior it targets", ha="left", va="bottom", fontsize=9.0, color=INK)
    for y in (n - 3.5, n - 9.5, n - 14.5):
        ax.axhline(y, color=AXIS, lw=0.8, xmin=0.0, xmax=1.0)
    ax.set_xlim(-3.1, len(cols) + 3.4)
    ax.set_ylim(-1.9, n + 0.6)
    ax.axis("off")
    hand = [Patch(facecolor=bg[k], edgecolor=AXIS, label=k) for k in (S, I, G, Q, D, F, N)]
    ax.legend(handles=hand, loc="lower center", ncol=7, bbox_to_anchor=(0.5, -0.02), fontsize=8.6)
    ax.set_title("What each engine does with every variable of the filter learner\n"
                 "Σ 877 = all Bell(7) partitions of the bins · aux. = Teh's auxiliary variables · "
                 "SG = stochastic natural gradient · SM = Jain–Neal split–merge · δ = point estimate",
                 fontsize=10, loc="left", linespacing=1.5)
    save(fig, "i01_engine_map")


# =========================================================================== i02
def i02_exact_posterior():
    z = pilot()
    Y, W = z["A|Y"], z["A|W"]
    fig = plt.figure(figsize=(15.5, 9.6))
    gs = fig.add_gridspec(2, 3, hspace=0.42, wspace=0.32)
    # (a) data and posterior
    ax = fig.add_subplot(gs[0, 0])
    J, T = Y.shape
    for t in range(T):
        ax.scatter(np.full(J, t) + np.linspace(-0.25, 0.25, J), Y[:, t], s=6 + 10 * W[:, t] / W.max(),
                   color=GRAY_SERIES, alpha=0.55, lw=0, zorder=2)
    m, sd = z["A|exact|amp_mean"], z["A|exact|amp_sd"]
    ax.errorbar(range(T), m, yerr=2 * sd, fmt="o", color=BLUE, ms=6, capsize=4, lw=1.6, zorder=4,
                label="exact posterior mean ± 2 s.d.")
    a0 = half_to_amplitude(daub8_start())[1:] / SQRT2
    ax.plot(range(T), a0, "--", color=ORANGE, lw=1.4, label="Daub-8 start", zorder=3)
    ax.scatter([], [], s=12, color=GRAY_SERIES, label="per-pair LM amplitudes (size ∝ weight)")
    bins_axis(ax)
    ax.set_xlabel("frequency bin t (ω = πt/8)")
    ax.set_ylabel("normalised amplitude")
    ax.set_title("(a) fold A: 30 LR–HR pairs and the exact posterior", loc="left")
    ax.legend(loc="lower left", fontsize=7.8)
    ins = ax.inset_axes([0.62, 0.52, 0.35, 0.40])
    for t in (5, 6):
        ins.scatter(np.full(J, t) + np.linspace(-0.25, 0.25, J), Y[:, t], s=6 + 10 * W[:, t] / W.max(),
                    color=GRAY_SERIES, alpha=0.6, lw=0)
    ins.errorbar([5, 6], m[5:], yerr=2 * sd[5:], fmt="o", color=BLUE, ms=5, capsize=3)
    ins.set_xticks([5, 6])
    ins.set_xticklabels(["6", "7"])
    ins.set_ylim(-0.012, 0.02)
    ins.tick_params(labelsize=7)
    ins.set_title("bins 6–7", fontsize=8)
    # (b) top partitions of the three exact targets
    ax = fig.add_subplot(gs[0, 1])
    keys = {}
    for e in ("exact", "exact-hdp", "exact-hdp-fixed"):
        for p, w in zip(z[f"A|{e}|parts"], z[f"A|{e}|weights"]):
            keys.setdefault(tuple(canonical(p)), {})[e] = w
    top = sorted(keys, key=lambda k: -keys[k].get("exact", 0))[:5]
    ycoord = np.arange(len(top))
    for i, (e, c) in enumerate((("exact", INK), ("exact-hdp", BLUE), ("exact-hdp-fixed", AQUA))):
        vals = [max(keys[k].get(e, 0.0), 1e-18) for k in top]
        ax.barh(ycoord + (i - 1) * 0.26, vals, height=0.25, color=c, label=LABEL[e])
    ax.set_xscale("log")
    ax.set_xlim(1e-17, 2)
    ax.set_yticks(ycoord)
    ax.set_yticklabels([partition_label(k) for k in top], fontsize=8.5, family="monospace")
    ax.invert_yaxis()
    ax.set_xlabel("posterior probability (log scale)")
    ax.set_title("(b) the five most probable partitions of the bins", loc="left")
    ax.legend(loc="lower left", fontsize=7.8)
    # (c) alpha-gamma joint posterior
    ax = fig.add_subplot(gs[0, 2])
    a, g, P = z["A|exact|alpha_grid"], z["A|exact|gamma_grid"], z["A|exact|post_alpha_gamma"]
    dens = P / np.outer(np.gradient(np.log(a)), np.gradient(np.log(g)))
    im = ax.pcolormesh(np.log10(g), np.log10(a), dens / dens.max(), cmap=SEQ_BLUE, shading="auto")
    ax.contour(np.log10(g), np.log10(a), dens / dens.max(), levels=[0.05, 0.25, 0.5, 0.75], colors=INK2,
               linewidths=0.7)
    ax.set_xlabel("log₁₀ γ")
    ax.set_ylabel("log₁₀ α")
    ax.set_xlim(-2, 1.4)
    ax.set_ylim(-3, 1.4)
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.045, label="density in (log α, log γ), max = 1")
    am, gm = float(a @ P.sum(axis=1)), float(g @ P.sum(axis=0))
    ax.plot(np.log10(gm), np.log10(am), "x", color=ORANGE, ms=8, mew=2, label=f"posterior mean α = {am:.2f}, γ = {gm:.2f}")
    ax.legend(loc="lower right", fontsize=7.8)
    ax.set_title("(c) joint posterior of the concentrations (weak limit)", loc="left")
    # (d) marginals vs prior
    ax = fig.add_subplot(gs[1, 0])
    for arr, Pm, c, nm in ((a, P.sum(axis=1), BLUE, "α"), (g, P.sum(axis=0), ORANGE, "γ")):
        d = Pm / np.gradient(arr)
        ax.plot(arr, d, color=c, label=f"posterior of {nm}")
    xx = np.linspace(1e-3, 12, 400)
    ax.plot(xx, np.exp(-xx), "--", color=INK2, lw=1.2, label="prior Gamma(1, 1)")
    ax.set_xlim(0, 10)
    ax.set_xlabel("concentration")
    ax.set_ylabel("density")
    ax.set_title("(d) α is not identified by one chain; γ is pulled up", loc="left")
    ax.legend(fontsize=7.8)
    # (e) co-assignment matrix
    ax = fig.add_subplot(gs[1, 1])
    C = z["A|exact|coassign"]
    heat(ax, C, SEQ_BLUE, 0, 1, "{:.2f}", fs=7.5, thresh=0.55)
    bins_axis(ax)
    ax.set_yticks(range(7))
    ax.set_yticklabels([str(t + 1) for t in range(7)])
    ax.set_xlabel("bin")
    ax.set_ylabel("bin")
    ax.set_title("(e) co-assignment P(z_s = z_t | Y), fold A", loc="left")
    # (f) tie probability per fold
    ax = fig.add_subplot(gs[1, 2])
    x = np.arange(len(FOLDS))
    for i, (e, c) in enumerate((("exact", INK), ("exact-hdp", BLUE), ("exact-hdp-fixed", AQUA))):
        vals = [z[f"{f}|{e}|coassign"][5, 6] for f in FOLDS]
        ax.bar(x + (i - 1) * 0.26, vals, width=0.25, color=c, label=LABEL[e])
    ax.set_xticks(x)
    ax.set_xticklabels([f"fold {f}" for f in FOLDS])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel("P(bins 6 and 7 share a state)")
    ax.set_title("(f) the one undecided tie, per fold and target", loc="left")
    ax.legend(fontsize=7.8, loc="center", bbox_to_anchor=(0.62, 0.62))
    save(fig, "i02_exact_posterior")


# =========================================================================== i09
def i09_pilot_filters():
    z = pilot()
    df = pd.read_csv(RES / "pilot_runs.csv")
    fig = plt.figure(figsize=(15.5, 10.4))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.0, 1.15], hspace=0.30)
    top = outer[0].subgridspec(1, 2, width_ratios=[2.0, 1.0], wspace=0.30)
    gs = outer[1].subgridspec(1, 6, wspace=0.10)
    ax = fig.add_subplot(top[0])
    piv = df.pivot_table(index="engine", columns="fold", values="p_tie67").reindex(ENGINES)[FOLDS]
    heat(ax, piv.values, SEQ_BLUE, 0, 1, "{:.2f}", fs=8, thresh=0.55)
    ax.set_yticks(range(len(ENGINES)))
    ax.set_yticklabels([LABEL[e] for e in ENGINES], fontsize=8.5)
    for tl, e in zip(ax.get_yticklabels(), ENGINES):
        tl.set_color(color(e))
    ax.set_xticks(range(len(FOLDS)))
    ax.set_xticklabels([f"fold {f}" for f in FOLDS])
    ax.set_title("(a) P(bins 6 and 7 share a state): only exact enumeration and the collapsed samplers keep the "
                 "uncertainty", loc="left")
    ax = fig.add_subplot(top[1])
    w0, H0 = frequency_response(amplitude_to_filter(half_to_amplitude(daub8_start())[1:] / SQRT2))
    ax.plot(w0 / np.pi, np.abs(H0) / SQRT2, "--", color=ORANGE, lw=1.5, label="Daub-8 start")
    for f, c in zip(FOLDS, [BLUE, AQUA, YELLOW, VIOLET, GRAY_SERIES]):
        w, H = frequency_response(amplitude_to_filter(z[f"{f}|exact|amp_mean"]))
        ax.plot(w / np.pi, np.abs(H) / SQRT2, color=c, lw=1.4, label=f"exact posterior, fold {f}")
    ax.set_xlabel("ω / π")
    ax.set_ylabel("|H(ω)| / √2")
    ax.set_title("(b) learned low-pass responses (posterior-mean filters)", loc="left")
    ax.legend(fontsize=7.6, loc="lower left")
    for k, f in enumerate(FOLDS):
        ax = fig.add_subplot(gs[k])
        m0, s0 = z[f"{f}|exact|amp_mean"], z[f"{f}|exact|amp_sd"]
        M = np.array([(z[f"{f}|{e}|amp_mean"] - m0) / s0 for e in APPROX])
        M = np.where(np.abs(M) < 0.05, 0.0, np.clip(M, -3, 3))
        heat(ax, M, DIVERGING, -3, 3, "{:.1f}", fs=6.3, thresh=None)
        bins_axis(ax)
        ax.set_xlabel("bin")
        ax.set_title(f"fold {f}", fontsize=9.5)
        if k == 0:
            ax.set_yticks(range(len(APPROX)))
            ax.set_yticklabels([LABEL[e] for e in APPROX], fontsize=8)
            for tl, e in zip(ax.get_yticklabels(), APPROX):
                tl.set_color(color(e))
        else:
            ax.set_yticks([])
    ax = fig.add_subplot(gs[5])
    ax.axis("off")
    ax.text(0.0, 0.98, "(c) posterior-mean amplitude\nof each engine minus the\nexact one, in units of the\n"
            "exact posterior s.d.\n(clipped at ±3; blue = below,\nred = above; |value| < 0.05\nshown as 0)",
            va="top", fontsize=8.6, color=INK2, transform=ax.transAxes)
    save(fig, "i09_pilot_filters")


# =========================================================================== i10
def i10_per_image():
    im = pd.read_csv(RES / "pilot_images.csv")
    pred = pd.read_csv(RES / "pilot_predictive.csv")
    z = pilot()
    order = [n for f in FOLDS for n in pred[pred.fold == f].image]
    piv = im.pivot_table(index="engine", columns="image", values="PSNR")
    d = piv.sub(piv.loc["exact"], axis=1)
    rows = ENGINES[1:] + ["daub8-start"]
    D = d.reindex(rows)[order].values
    fig = plt.figure(figsize=(15.5, 11.0))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1.0], hspace=0.30)
    ax = fig.add_subplot(gs[0])
    lim = 0.03
    imh = ax.imshow(np.clip(D, -lim, lim), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            v = D[i, j]
            ax.text(j, i, f"{v:+.3f}" if abs(v) >= 0.0005 else "0", ha="center", va="center", fontsize=6.6,
                    color="white" if abs(v) > 0.7 * lim else INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL.get(e, "Daub-8 start (no learning)") for e in rows], fontsize=8.5)
    for tl, e in zip(ax.get_yticklabels(), rows):
        tl.set_color(color(e) if e in FAMILY else INK2)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{n}\n({im[im.image == n].fold.iloc[0]})" for n in order], fontsize=7.8)
    fig.colorbar(imh, ax=ax, fraction=0.025, pad=0.01, label="ΔPSNR vs exact (dB), clipped at ±0.03")
    ax.set_title("(a) per-image PSNR of wavelet zero padding with each engine's filter, minus the exact posterior's "
                 "(fold of the image in brackets; its gallery comes from the other folds)", loc="left")
    ax = fig.add_subplot(gs[1])
    for j, n in enumerate(order):
        f = pred[pred.image == n].fold.iloc[0]
        vals = z[f"pred|{f}|{n}"]
        base = float(pred[pred.image == n].psnr_posterior_mean_filter.iloc[0])
        v = ax.violinplot(vals - base, positions=[j], widths=0.8, showextrema=False)
        for b in v["bodies"]:
            b.set_facecolor("#cfe3fb")
            b.set_edgecolor(BLUE)
            b.set_alpha(1.0)
        q = np.percentile(vals - base, [5, 95])
        ax.plot([j, j], q, color=BLUE, lw=1.4)
        for e, dx in (("gibbs-repo", -0.18), ("vb", -0.06), ("em", 0.06), ("memo-vb", 0.18)):
            ax.plot(j + dx, d.loc[e, n], MARKER[e], color=color(e), ms=4.5, zorder=5)
        ax.plot(j + 0.3, d.loc["beam", n], MARKER["beam"], color=color("beam"), ms=4.5, zorder=5)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels(order, fontsize=8)
    ax.set_ylim(-0.12, 0.05)
    ax.set_ylabel("PSNR − PSNR(posterior-mean filter) (dB)")
    hand = [Patch(facecolor="#cfe3fb", edgecolor=BLUE, label="200 filters drawn from the exact posterior (5–95 % bar)")]
    hand += engine_handles(["gibbs-repo", "vb", "em", "memo-vb", "beam"])
    ax.legend(handles=hand, loc="lower left", ncol=3, fontsize=7.8)
    n_off = int(np.sum(d.loc["beam", order].values < -0.12))
    ax.set_title("(b) the posterior's own spread of PSNR against the engines' differences (the beam sampler is below "
                 f"−0.12 dB, off the scale, on {n_off} images)", loc="left")
    save(fig, "i10_per_image")


# =========================================================================== i15
def i15_pairs():
    pr = pd.read_csv(RES / "pairs.csv")
    fig = plt.figure(figsize=(15.5, 9.4))
    gs = fig.add_gridspec(2, 4, hspace=0.55, wspace=0.34, width_ratios=[1, 1, 1.25, 1.25])
    A = pr[pr.fold == "A"]
    for k, (col, title, cmap, vlim, fmt) in enumerate(
            ((["res%d" % t for t in range(1, 8)], "(a) standardised residuals, fold A", DIVERGING, 3, "{:.1f}"),
             (["w%d" % t for t in range(1, 8)], "(b) precision weights w_jt, fold A (log₁₀)", SEQ_BLUE, None, "{:.1f}"))):
        ax = fig.add_subplot(gs[:, k])
        M = A[col].values
        if vlim is None:
            M = np.log10(M)
            heat(ax, M, cmap, -1.5, 1.5, fmt, fs=6, thresh=0.6)
        else:
            heat(ax, np.clip(M, -vlim, vlim), cmap, -vlim, vlim, fmt, fs=6)
        bins_axis(ax)
        ax.set_yticks(range(len(A)))
        ax.set_yticklabels([f"pair {j + 1}" for j in A.pair], fontsize=6.8)
        ax.set_xlabel("bin")
        ax.set_title(title, loc="left", fontsize=9.5)
    ax = fig.add_subplot(gs[0, 2:])
    x = np.arange(len(A))
    sdA = np.load(RES / "pilot_posteriors.npz")["A|exact|amp_sd"]
    infl = np.max(np.abs(A[[f"loo_da{t}" for t in range(1, 8)]].values) / sdA, axis=1)
    ax.bar(x, infl, color=BLUE, width=0.7, label="max over bins of |Δ posterior mean| / posterior s.d.")
    ax2 = ax.twinx()
    ax2.plot(x, A.loo_dtie67.values, "o", color=ORANGE, ms=5, label="Δ P(bins 6, 7 tied)")
    ax2.axhline(0, color=AXIS, lw=0.8)
    ax2.set_ylabel("Δ P(tie 6–7)", color=ORANGE)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    ax.set_xticks(x[::2])
    ax.set_xticklabels([str(j + 1) for j in A.pair.values[::2]])
    ax.set_xlabel("left-out pair (fold A)")
    ax.set_ylabel("influence on the amplitudes")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, fontsize=7.8)
    ax.set_title("(c) leave-one-pair-out influence on the exact posterior", loc="left")
    ax = fig.add_subplot(gs[1, 2:])
    for k, f in enumerate(FOLDS):
        v = pr[pr.fold == f].loo_dpsnr.values
        ax.scatter(np.full(v.size, k) + np.linspace(-0.3, 0.3, v.size), v, s=14, color=BLUE, alpha=0.8, lw=0)
        ch = pr[(pr.fold == f) & pr.loo_map_changed]
        ax.scatter(np.full(len(ch), k) + np.linspace(-0.3, 0.3, v.size)[ch.pair.values], ch.loo_dpsnr.values, s=40,
                   facecolor="none", edgecolor=ORANGE, lw=1.4)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.scatter([], [], s=14, color=BLUE, label="one left-out pair")
    ax.scatter([], [], s=40, facecolor="none", edgecolor=ORANGE, lw=1.4, label="MAP partition changes without it")
    ax.set_xticks(range(len(FOLDS)))
    ax.set_xticklabels([f"fold {f}" for f in FOLDS])
    ax.set_ylabel("Δ mean PSNR of the fold's test images (dB)")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.set_title("(d) what leaving one pair out does to the interpolation", loc="left")
    save(fig, "i15_pairs")


# =========================================================================== i03
SCEN = {"S1": "S1 · filter-like", "S2": "S2 · two-level", "S3": "S3 · ambiguous", "S4": "S4 · prior draw"}


def i03_synthetic_scenarios():
    z = np.load(RES / "synthetic_examples.npz")
    fig = plt.figure(figsize=(15.5, 8.4))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.25, 1.0], hspace=0.38, wspace=0.28)
    pal = [BLUE, ORANGE, AQUA, YELLOW, VIOLET, mf.MAGENTA, mf.GREEN]
    for k, sc in enumerate(("S1", "S2", "S3", "S4")):
        key = f"{sc}|J10|"
        Y, W, amp, lab = z[key + "Y"], z[key + "W"], z[key + "amplitude"], z[key + "partition"]
        J, T = Y.shape
        ax = fig.add_subplot(gs[0, k])
        for t in range(T):
            ax.scatter(np.full(J, t) + np.linspace(-0.25, 0.25, J), Y[:, t], s=8 + 14 * W[:, t] / W.max(),
                       color=pal[lab[t] % len(pal)], alpha=0.55, lw=0)
            ax.plot([t - 0.38, t + 0.38], [amp[t]] * 2, color=INK, lw=1.6)
        m, sd = z[key + "exact:mean"], z[key + "exact:sd"]
        ax.errorbar(range(T), m, yerr=2 * sd, fmt="none", ecolor=INK2, elinewidth=1.0, capsize=3)
        bins_axis(ax)
        ax.set_xlabel("bin")
        if k == 0:
            ax.set_ylabel("simulated amplitude y_jt")
        ax.set_title(f"{SCEN[sc]}  (J = 10)\ntrue partition {partition_label(lab)}", loc="left", fontsize=9.5)
        ax = fig.add_subplot(gs[1, k])
        C = z[key + "exact:coassign"]
        heat(ax, C, SEQ_BLUE, 0, 1, "{:.2f}", fs=6.5, thresh=0.55)
        for s in range(T):
            for t in range(T):
                if lab[s] == lab[t] and s != t:
                    ax.add_patch(Rectangle((t - 0.5, s - 0.5), 1, 1, fill=False, edgecolor=ORANGE, lw=1.3))
        bins_axis(ax)
        ax.set_yticks(range(T))
        ax.set_yticklabels([str(t + 1) for t in range(T)])
        ax.set_title("exact co-assignment P(z_s = z_t | Y)", loc="left", fontsize=9)
    fig.suptitle("Synthetic scenarios: one simulated data set each (dot size ∝ precision weight, colour = true block, "
                 "black = true amplitude, grey bars = exact posterior ± 2 s.d.; orange squares = truly tied bins)",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, "i03_synthetic_scenarios")


# =========================================================================== i04
def i04_accuracy_cost():
    pr = pd.read_csv(RES / "pilot_runs.csv")
    sy = pd.read_csv(RES / "synthetic_runs.csv")
    fig = plt.figure(figsize=(15.5, 6.8))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1, 0.42], wspace=0.28)
    axes = [fig.add_subplot(gs[0]), fig.add_subplot(gs[1])]
    for ax, df, title in ((axes[0], pr, "(a) pilot data: five folds, J = 30\n(median; bars = min–max over the folds)"),
                          (axes[1], sy[sy.scenario != "S4"], "(b) synthetic S1–S3, J = 2, 10, 30\n(median; bars = "
                                                             "quartiles over 54 problems)")):
        for e in APPROX:
            d = df[df.engine == e]
            x = d.seconds.median()
            y = max(d.tv_partition.median(), 1e-3)
            if ax is axes[0]:
                lo, hi = d.tv_partition.min(), d.tv_partition.max()
            else:
                lo, hi = d.tv_partition.quantile(0.25), d.tv_partition.quantile(0.75)
            lo, hi = max(lo, 1e-3), max(hi, 1e-3)
            ax.errorbar(x, y, yerr=[[y - lo], [hi - y]], fmt=MARKER[e], color=color(e), ms=8.5, capsize=3, lw=1.1,
                        mec="white", mew=0.8)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(8e-4, 1.6)
        ax.set_xlim(5e-4, 40)
        ax.axhline(1.0, color=AXIS, lw=0.8)
        ax.set_xlabel("wall time per run (s), one core")
        ax.set_ylabel("TV distance to the engine's exact target (floor 10⁻³)")
        ax.set_title(title, loc="left")
    lax = fig.add_subplot(gs[2])
    lax.axis("off")
    lax.legend(handles=engine_handles(APPROX), loc="center left", fontsize=8.6, title="engine", title_fontsize=9)
    save(fig, "i04_accuracy_cost")


# =========================================================================== i05
def i05_coassignment_grid():
    z = np.load(RES / "synthetic_examples.npz")
    key = "S3|J10|"
    lab = z[key + "partition"]
    C0 = z[key + "exact:coassign"]
    sy = pd.read_csv(RES / "synthetic_runs.csv")
    row = sy[(sy.scenario == "S3") & (sy.J == 10) & (sy.rep == 0)].set_index("engine")
    show = ["exact"] + APPROX
    fig, axes = plt.subplots(3, 6, figsize=(15.5, 8.6))
    for ax, e in zip(axes.ravel(), show):
        C = z[key + f"{e}:coassign"]
        ax.imshow(C, cmap=SEQ_BLUE, vmin=0, vmax=1)
        ax.grid(False)
        for s in range(7):
            for t in range(7):
                if lab[s] == lab[t] and s != t:
                    ax.add_patch(Rectangle((t - 0.5, s - 0.5), 1, 1, fill=False, edgecolor=ORANGE, lw=0.9))
        ax.set_xticks([])
        ax.set_yticks([])
        tv = row.loc[e, "tv_main"]
        dC = np.max(np.abs(C - C0))
        ax.set_title(f"{LABEL[e]}\nTV {tv:.2f} · max|ΔC| {dC:.2f}", fontsize=8.3, color=color(e))
    for ax in axes.ravel()[len(show):]:
        ax.axis("off")
    cax = axes.ravel()[len(show)].inset_axes([0.1, 0.45, 0.8, 0.08])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=SEQ_BLUE, norm=plt.Normalize(0, 1)), cax=cax,
                      orientation="horizontal")
    cb.set_label("P(z_s = z_t | Y)\nbins 1..7 on both axes", fontsize=8.5)
    iu = np.triu_indices(7, 1)
    undecided = {}
    for e in show:
        c = z[key + f"{e}:coassign"][iu]
        undecided.setdefault(int(np.sum((c > 0.02) & (c < 0.98))), []).append(e)
    lines = ["Undecided bin pairs of 21", "(0.02 < P < 0.98):"]
    for n in sorted(undecided, reverse=True):
        names = undecided[n]
        text = [LABEL[e].replace(" ", "\u00a0") for e in names]           # labels are not broken by the wrap
        if set(SAMPLERS) <= set(names):
            text = [LABEL[e].replace(" ", "\u00a0") for e in names if e not in SAMPLERS] + ["all six samplers"]
        lines.append((f"{n} ({100 * n / 21:.0f} %): " if n else "none: ") + "; ".join(text))
    axes.ravel()[len(show) + 1].text(0.0, 0.6, "\n".join(textwrap.fill(s, 40, subsequent_indent="   ") for s in lines),
                                     fontsize=8.6, color=INK2, va="center", transform=axes.ravel()[len(show) + 1].transAxes)
    fig.suptitle("Co-assignment matrices P(z_s = z_t) of every engine on the ambiguous scenario S3 (J = 10, first "
                 "replicate); TV and ΔC against the weak-limit exact posterior; orange = truly tied", x=0.01,
                 ha="left", fontsize=10.5)
    save(fig, "i05_coassignment_grid")


# =========================================================================== i06
def i06_convergence():
    mx = np.load(RES / "mixing.npz")
    z = pilot()
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    for ax, lab in ((axes[0, 0], "fold A"), (axes[0, 1], "S3, J = 10")):
        checks = mx[f"{lab}|checks"]
        for e in ("gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam", "split-merge"):
            ax.plot(checks, np.maximum(mx[f"{lab}|{e}|tv_running"], 1e-3), marker=MARKER[e], color=color(e),
                    ms=5, lw=1.4, label=LABEL[e])
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(8e-4, 1.3)
        ax.set_xlabel("sweeps per chain (four chains from four starts, first 10 % discarded)")
        ax.set_ylabel("TV to the exact target")
        ax.set_title(f"(a) samplers, {lab}" if lab == "fold A" else f"(b) samplers, {lab}", loc="left")
    axes[0, 1].legend(handles=engine_handles(["gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam",
                                              "split-merge"]), fontsize=7.8, loc="lower left", ncol=2)
    ax = axes[1, 0]
    ref = 0.0
    pr = pd.read_csv(RES / "pilot_runs.csv")
    logZ = float(pr[(pr.fold == "A") & (pr.engine == "exact-hdp-fixed")].log_evidence.iloc[0])
    for e in ("vb", "svi", "memo-vb"):
        tr = z[f"A|{e}|trace_elbo"]
        it = np.arange(1, tr.size + 1)
        ok = np.isfinite(tr)
        ax.plot(it[ok], tr[ok] - logZ, marker=MARKER[e], color=color(e), ms=3.5, lw=1.4, label=LABEL[e],
                markevery=max(1, ok.sum() // 25))
    ax.axhline(0.0 + ref, color=INK, lw=1.0, ls="--", label="exact log evidence (HDP, α = γ = 1)")
    ax.set_xscale("log")
    ax.set_ylim(-60, 5)
    ax.set_xlabel("iteration (VB, SVI step, memoized lap)")
    ax.set_ylabel("objective − exact log p(Y)")
    ax.set_title("(c) variational objectives on fold A", loc="left")
    ax.legend(fontsize=7.8, loc="lower right")
    ax = axes[1, 1]
    for e in ("em", "hard-em"):
        cc = z[f"A|{e}|criterion_curve"]
        ax.plot(cc[:, 0], cc[:, 1], marker=MARKER[e], color=color(e), lw=1.4, label=f"{LABEL[e]}: criterion")
    ax.set_xlabel("number of states K")
    ax.set_ylabel("BIC / ICL-BIC (lower is better)")
    ax.set_title("(d) model choice of the point estimates, fold A", loc="left")
    ax.legend(fontsize=7.8)
    save(fig, "i06_convergence")


# =========================================================================== i07
def i07_calibration():
    sy = pd.read_csv(RES / "synthetic_runs.csv")
    d = sy[sy.scenario == "S4"]
    eng = [e for e in ENGINES if e in set(d.engine)]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.6), gridspec_kw={"width_ratios": [1.15, 1, 1]})
    ax = axes[0]
    y = np.arange(len(eng))
    for lvl, col, mk, dy in ((0.5, "cover50", "o", -0.15), (0.9, "cover90", "s", 0.15)):
        for i, e in enumerate(eng):
            v = d[d.engine == e][col]
            p = v.mean()
            n = 7 * v.size
            se = np.sqrt(max(p * (1 - p), 1e-9) / n)
            ax.errorbar(p, i + dy, xerr=1.96 * se, fmt=mk, color=color(e), ms=5.5, capsize=2, lw=1.0,
                        mfc=color(e) if lvl == 0.9 else "white")
        ax.axvline(lvl, color=INK2, lw=1.0, ls="--")
    ax.set_yticks(y)
    ax.set_yticklabels([LABEL[e] for e in eng], fontsize=8.3)
    for tl, e in zip(ax.get_yticklabels(), eng):
        tl.set_color(color(e))
    ax.invert_yaxis()
    ax.set_xlim(-0.03, 1.03)
    ax.set_xlabel("coverage of the true amplitudes (dashed = nominal)")
    ax.legend(handles=[Line2D([], [], marker="o", mfc="white", color=INK2, lw=0, label="50 % interval"),
                       Line2D([], [], marker="s", color=INK2, lw=0, label="90 % interval")], fontsize=7.8,
              loc="upper left", bbox_to_anchor=(0.06, 1.0))
    ax.set_title(f"(a) calibration on {d.rep.nunique()} prior draws (S4, J = 10)", loc="left")
    for ax, col, title, logy in ((axes[1], "p_true", "(b) posterior probability of the true partition", False),
                                 (axes[2], "amp_rmse_truth", "(c) amplitude RMSE against the truth", True)):
        data = [d[d.engine == e][col].values for e in eng]
        bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=False)
        for b, e in zip(bp["boxes"], eng):
            b.set_facecolor("white")
            b.set_edgecolor(color(e))
        for k in ("whiskers", "caps", "medians"):
            for ln in bp[k]:
                ln.set_color(INK2)
        for i, v in enumerate(data):
            ax.scatter(v, np.full(v.size, i + 1) + np.linspace(-0.2, 0.2, v.size), s=7, color=color(eng[i]),
                       alpha=0.6, lw=0)
        ax.set_yticks(range(1, len(eng) + 1))
        ax.set_yticklabels([])
        ax.invert_yaxis()
        if logy:
            ax.set_xscale("log")
        ax.set_title(title, loc="left")
    axes[1].set_xlabel("P(true partition | Y)")
    axes[2].set_xlabel("RMSE of the posterior-mean amplitude")
    save(fig, "i07_calibration")


# =========================================================================== i08
def i08_recovery():
    sy = pd.read_csv(RES / "synthetic_runs.csv")
    d = sy[sy.scenario != "S4"]
    cols = [(sc, J) for sc in ("S1", "S2", "S3") for J in (2, 10, 30)]
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 8.2), sharey=True)
    specs = ((axes[0], "ari_map", "(a) adjusted Rand index of the MAP partition", SEQ_BLUE, 0, 1, "{:.2f}"),
             (axes[1], "p_true", "(b) posterior probability of the true partition", SEQ_BLUE, 0, 1, "{:.2f}"),
             (axes[2], "amp_rmse_truth", "(c) amplitude RMSE (log₁₀; darker = smaller)", SEQ_BLUE.reversed(), -3.5,
              -0.5, "{:.1f}"))
    for ax, col, title, cmap, lo, hi, fmt in specs:
        M = np.array([[d[(d.engine == e) & (d.scenario == sc) & (d.J == J)][col].mean() for sc, J in cols]
                      for e in ENGINES])
        if col == "amp_rmse_truth":
            M = np.log10(np.maximum(M, 1e-6))
            heat(ax, M, cmap, lo, hi, fmt, fs=6.8, thresh=None)
        else:
            heat(ax, M, cmap, lo, hi, fmt, fs=6.8, thresh=0.55)
        ax.set_xticks(range(len(cols)))
        ax.set_xticklabels([f"{sc}\nJ={J}" for sc, J in cols], fontsize=7.6)
        for x in (2.5, 5.5):
            ax.axvline(x, color="white", lw=2.0)
        ax.set_title(title, loc="left")
    axes[0].set_yticks(range(len(ENGINES)))
    axes[0].set_yticklabels([LABEL[e] for e in ENGINES], fontsize=8.3)
    for tl, e in zip(axes[0].get_yticklabels(), ENGINES):
        tl.set_color(color(e))
    fig.suptitle(f"Recovery of the true partition and amplitudes (mean of {d.rep.nunique()} replicates per cell)",
                 x=0.01, ha="left", fontsize=10.5)
    save(fig, "i08_recovery")


# =========================================================================== i11
def i11_bank_size():
    br = pd.read_csv(RES / "bank_runs.csv")
    bi = pd.read_csv(RES / "bank_images.csv")
    Js = sorted(br.J.unique())
    fig, axes = plt.subplots(2, 2, figsize=(15.5, 10.0))
    show = ["gibbs-repo", "split-merge", "beam", "em", "em-k12", "sva-exact", "vb", "memo-vb"]

    def line(ax, d, y, e, **kw):
        ax.plot(d.J, y, marker=MARKER[e], color=color(e), lw=1.4, ms=5.5, label=LABEL[e], **kw)
    ex = br[br.engine == "exact"].set_index("J")
    for e in show:
        d = br[br.engine == e].sort_values("J")
        line(axes[0, 0], d, np.maximum(d.tv_partition.values, 1e-3), e)
        line(axes[0, 1], d, d.n_states_mean.values, e)
        if e not in ("em", "em-k12", "sva-exact"):
            line(axes[1, 0], d, d.sd3.values / ex.loc[d.J, "sd3"].values, e)
    axes[0, 1].plot(ex.index, ex.n_states_mean, "--", color=INK, lw=2.0, label="exact (weak limit)")
    axes[1, 0].axhline(1.0, color=INK, lw=1.4, ls="--")
    mean = bi.groupby(["engine", "J"]).PSNR.mean().reset_index()
    for e in show + ["exact"]:
        d = mean[mean.engine == e].sort_values("J")
        if e == "exact":
            axes[1, 1].plot(d.J, d.PSNR, "--", color=INK, lw=2.0, label="exact (weak limit)")
        else:
            line(axes[1, 1], d, d.PSNR.values, e)
    titles = ["(a) TV distance to the engine's exact target", "(b) posterior mean number of states",
              "(c) posterior s.d. of the bin-3 amplitude / exact s.d.", "(d) mean PSNR of the fold-A test images"]
    ylabels = ["TV (floor 10⁻³)", "E[number of states | Y]", "s.d. ratio (samplers and variational engines)",
               "PSNR (dB), WZP with the engine's filter"]
    for ax, t, yl in zip(axes.ravel(), titles, ylabels):
        ax.set_xscale("log")
        ax.set_xticks(Js)
        ax.set_xticklabels([str(j) for j in Js])
        ax.set_xlabel("number of LR–HR pairs J (nested fold-A galleries)")
        ax.set_ylabel(yl)
        ax.set_title(t, loc="left")
    axes[0, 0].set_yscale("log")
    axes[1, 0].set_yscale("log")
    axes[1, 0].set_yticks([0.2, 0.5, 1, 2, 5])
    axes[1, 0].set_yticklabels(["0.2", "0.5", "1", "2", "5"])
    axes[1, 0].minorticks_off()
    h = engine_handles(show) + [Line2D([], [], color=INK, ls="--", lw=2.0, label="exact (weak limit)")]
    fig.subplots_adjust(top=0.93)
    fig.legend(handles=h, loc="upper center", ncol=9, fontsize=8.2, bbox_to_anchor=(0.5, 0.995))
    save(fig, "i11_bank_size")


# =========================================================================== i12
def i12_mixing():
    mc = pd.read_csv(RES / "mixing.csv")
    mx = np.load(RES / "mixing.npz")
    samp = ["gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam", "split-merge"]
    fig = plt.figure(figsize=(15.5, 10.6))
    gs = fig.add_gridspec(3, 6, height_ratios=[1.1, 0.9, 0.9], hspace=0.55, wspace=0.45)
    qs = ["n_states", "alpha", "gamma", "logp"]
    qlab = {"n_states": "number of states", "alpha": "α", "gamma": "γ", "logp": "log density"}
    for k, prob in enumerate(("fold A", "S3, J = 10")):
        ax = fig.add_subplot(gs[0, 3 * k:3 * k + 3])
        for j, q in enumerate(qs):
            for i, e in enumerate(samp):
                r = mc[(mc.problem == prob) & (mc.engine == e) & (mc.quantity == q)]
                if r.empty or not np.isfinite(r.ess_per_s.iloc[0]):
                    continue
                ax.plot(r.ess_per_s.iloc[0], i + (j - 1.5) * 0.17, ["o", "s", "^", "D"][j], color=color(e), ms=5.5,
                        mfc="white" if j % 2 else color(e))
        ax.set_yticks(range(len(samp)))
        ax.set_yticklabels([LABEL[e] for e in samp] if k == 0 else [], fontsize=8.3)
        ax.invert_yaxis()
        ax.set_xscale("log")
        ax.set_xlabel("effective samples per second (four chains, second half)")
        ax.set_title(f"({'ab'[k]}) sampling efficiency, {prob}", loc="left")
    fig.legend(handles=[Line2D([], [], marker=m, color=INK2, lw=0, mfc="white" if j % 2 else INK2,
                               label=qlab[q]) for j, (m, q) in enumerate(zip("os^D", qs))],
               fontsize=8.2, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 0.955))
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    for i, e in enumerate(samp):
        ax = fig.add_subplot(gs[1 + i // 3, 2 * (i % 3):2 * (i % 3) + 2])
        for c in range(4):
            ns = mx[f"fold A|{e}|{c}|n_states"]
            ax.step(np.arange(ns.size), ns + (c - 1.5) * 0.06, where="post", color=cols[c], lw=0.9)
        ax.set_ylim(0.5, 8.5)
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, ns.size)
        ax.set_title(f"{LABEL[e]}: occupied states, fold A", fontsize=9, color=color(e), loc="left")
        ax.set_xlabel("sweep")
    fig.text(0.01, 0.005, "Traces: four chains from the two-state seed (blue), one state (orange), seven states (aqua) "
             "and a random partition (yellow).", fontsize=8.5, color=INK2)
    save(fig, "i12_mixing")


# =========================================================================== i13
def i13_variational_gap():
    sy = pd.read_csv(RES / "synthetic_runs.csv")
    pr = pd.read_csv(RES / "pilot_runs.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 6.4), gridspec_kw={"wspace": 0.42})
    ax = axes[0]
    rows = []
    for (sc, J, rep), g in sy.groupby(["scenario", "J", "rep"]):
        g = g.set_index("engine")
        ref = g.loc["exact-hdp-fixed", "log_evidence"]
        for e in ("vb", "svi", "memo-vb"):
            rows.append({"engine": e, "gap": g.loc[e, "log_evidence"] - ref, "scenario": sc})
    gp = pd.DataFrame(rows)
    for i, e in enumerate(("vb", "svi", "memo-vb")):
        v = gp[gp.engine == e].gap.values
        ax.scatter(v, np.full(v.size, i) + np.linspace(-0.3, 0.3, v.size), s=10, color=color(e), alpha=0.6, lw=0)
        ax.plot([np.median(v)] * 2, [i - 0.38, i + 0.38], color=INK, lw=2)
    ax.axvline(0, color=INK, lw=1.0, ls="--")
    ax.set_yticks(range(3))
    ax.set_yticklabels([LABEL[e] for e in ("vb", "svi", "memo-vb")])
    ax.invert_yaxis()
    ax.set_xscale("symlog", linthresh=1)
    ax.set_xlabel("objective − exact log p(Y | α = γ = 1)")
    ax.set_title("(a) objective − exact log evidence\n(every synthetic problem; black = median)", loc="left")
    ax = axes[1]
    eng = ["gibbs-repo", "gibbs-ffbs", "pgibbs", "gibbs-da", "beam", "split-merge", "em", "vb", "svi", "memo-vb"]
    data = [np.log10(np.maximum(sy[(sy.engine == e) & (sy.scenario != "S4")].sd_ratio_median.values, 1e-3))
            for e in eng]
    bp = ax.boxplot(data, orientation="horizontal", widths=0.6, patch_artist=True, showfliers=False)
    for b, e in zip(bp["boxes"], eng):
        b.set_facecolor("white")
        b.set_edgecolor(color(e))
    for k in ("whiskers", "caps", "medians"):
        for ln in bp[k]:
            ln.set_color(INK2)
    ax.axvline(0, color=INK, lw=1.0, ls="--")
    ax.set_yticks(range(1, len(eng) + 1))
    ax.set_yticklabels([LABEL[e] for e in eng], fontsize=8.3)
    for tl, e in zip(ax.get_yticklabels(), eng):
        tl.set_color(color(e))
    ax.invert_yaxis()
    ax.set_xlabel("log₁₀ (posterior s.d. / exact s.d.), median over bins")
    ax.set_title("(b) posterior s.d. against the exact s.d.\n(synthetic S1–S3; EM floored at 10⁻³)", loc="left")
    ax = axes[2]
    cr = pd.read_csv(RES / "em_criterion.csv")
    for f, c in zip(FOLDS, [BLUE, AQUA, YELLOW, VIOLET, GRAY_SERIES]):
        d = cr[(cr.fold == f) & (cr.engine == "em")]
        best = d.criterion.min()
        ax.plot(d.K, d.criterion - best, marker="o", color=c, lw=1.4, label=f"fold {f}")
    ax.set_yscale("symlog", linthresh=10)
    ax.set_xlabel("number of states K")
    ax.set_ylabel("BIC − min BIC")
    ex = pr[pr.engine == "exact"]
    em = cr[cr.engine == "em"]
    chosen = {f: int(d.K.values[np.argmin(d.criterion.values)]) for f, d in em.groupby("fold")}
    pick = (f"K = {chosen[FOLDS[0]]} on every fold" if len(set(chosen.values())) == 1
            else ", ".join(f"{f}: K = {k}" for f, k in chosen.items()))
    ax.set_title(f"(c) EM + BIC picks {pick}\n(exact E[#states]: "
                 + ", ".join(f"{f} {v:.2f}" for f, v in zip(ex.fold, ex.n_states_mean)) + ")", loc="left")
    ax.legend(fontsize=7.8)
    save(fig, "i13_variational_gap")


# =========================================================================== i14
def i14_sva_path():
    sp = pd.read_csv(RES / "sva_path.csv")
    fig, axes = plt.subplots(1, 3, figsize=(15.5, 5.6))
    cases = list(dict.fromkeys(sp.case))
    cols = dict(zip(cases, [BLUE, AQUA, ORANGE]))
    for c in cases:
        d = sp[sp.case == c]
        nb_exact = d.exact_argmin.map(lambda s: s.count("|") + 1)
        axes[0].plot(d.lambda2_factor, d.n_blocks, "-o", color=cols[c], ms=3.5, lw=1.4, label=f"{c}: greedy (paper)")
        axes[0].plot(d.lambda2_factor, nb_exact, "--", color=cols[c], lw=1.2, label=f"{c}: global minimum")
        axes[1].plot(d.lambda2_factor, np.maximum(d.p_exact, 1e-12), "-o", color=cols[c], ms=3.5, lw=1.4, label=c)
        axes[2].plot(d.lambda2_factor, d.rms_amp_vs_exact, "-o", color=cols[c], ms=3.5, lw=1.4, label=c)
    for ax in axes:
        ax.set_xscale("log")
        ax.axvline(1.0, color=INK2, lw=1.0, ls=":")
        ax.set_xlabel("λ₂ / default (default = s² log JT)")
    axes[0].set_ylabel("number of blocks")
    axes[0].set_title("(a) states of the asymp-iHMM solution", loc="left")
    axes[0].legend(fontsize=7.2)
    axes[1].set_yscale("log")
    axes[1].set_ylabel("exact posterior probability of the SVA partition")
    axes[1].set_title("(b) how plausible the hard answer is", loc="left")
    axes[2].set_yscale("log")
    axes[2].set_ylabel("RMS amplitude difference to the exact posterior mean")
    axes[2].set_title("(c) amplitudes against the exact posterior", loc="left")
    axes[1].legend(fontsize=7.8)
    save(fig, "i14_sva_path")


# =========================================================================== i16
SFOLDS = SI.SYNTH_FOLDS
SFOLD_COL = dict(zip(SFOLDS, [BLUE, AQUA, YELLOW, ORANGE, VIOLET]))


def i16_synthetic_data():
    fig = plt.figure(figsize=(15.5, 12.6))
    outer = fig.add_gridspec(2, 1, height_ratios=[1.55, 1.0], hspace=0.16)
    grid = outer[0].subgridspec(5, 11, wspace=0.06, hspace=0.30, width_ratios=[1] * 8 + [0.25, 1, 1])
    for r, f in enumerate(SFOLDS):
        tr, te = SI.train_names(f), SI.test_names(f)
        if f == "MX":
            slots = [(c, n, "test") for c, n in enumerate(te[:8])]
        else:
            slots = [(c, n, "gallery") for c, n in enumerate(tr[:8])] + [(9 + c, n, "test") for c, n in enumerate(te)]
        for c, n, role in slots:
            ax = fig.add_subplot(grid[r, c])
            im = SI.load_image(n)
            ax.imshow(im, cmap="gray", vmin=0, vmax=255)
            ax.set_xticks([])
            ax.set_yticks([])
            ax.grid(False)
            for sp in ax.spines.values():
                sp.set_visible(True)
                sp.set_color(SFOLD_COL[f] if role == "test" else AXIS)
                sp.set_linewidth(2.0 if role == "test" else 0.8)
            ax.set_title(n.replace("_", " "), fontsize=7.2, color=INK2, pad=2)
            if r == 0 and c in (0, 9):
                ax.text(0.0, 1.32, "gallery images (the 128 × 128 HR patches of the LR–HR pairs are drawn from these)"
                        if c == 0 else "test images (never in a gallery)", transform=ax.transAxes, fontsize=9.5,
                        color=INK, ha="left", va="bottom")
            if c == 0:
                lab = (f"{f} · {SI.FOLD_LABEL[f]}\n" + (f"gallery: {len(tr)} images" if f != "MX" else
                                                         "test images (gallery:\nall 26 images above)"))
                ax.set_ylabel(lab, fontsize=8.6, color=INK, rotation=0, ha="right", va="center", labelpad=8)
    bot = outer[1].subgridspec(1, 2, wspace=0.22)
    probs = np.load(RES / "synthfold_problems.npz")
    pil = np.load(RES / "pilot_problems.npz")
    ax = fig.add_subplot(bot[0])
    x = np.arange(1, 8)
    for f in ("A", "B", "C", "D", "S"):
        Y = pil[f"Y_{f}_J30"]
        ax.plot(x, Y.mean(0), color=GRAY_SERIES, lw=1.0, alpha=0.8)
    for k, f in enumerate(SFOLDS):
        Y = probs[f"Y_{f}"]
        ax.errorbar(x + (k - 2) * 0.07, Y.mean(0), yerr=Y.std(0), color=SFOLD_COL[f], marker="o", ms=4.5, lw=1.4,
                    capsize=2.5, label=f"{f} · {SI.FOLD_LABEL[f]}")
    ax.plot([], [], color=GRAY_SERIES, lw=1.0, label="pilot folds A–D, S (natural galleries)")
    ax.set_xticks(x)
    ax.set_xlabel("bin t (frequency tπ/8)")
    ax.set_ylabel("observed amplitude y_jt (mean ± s.d. over 30 pairs)")
    ax.legend(fontsize=7.8, loc="lower left")
    ax.set_title("(b) what the filter learner sees: the LM fits of 30 pairs per fold", loc="left")
    ax = fig.add_subplot(bot[1])
    for k, f in enumerate(SFOLDS):
        W = probs[f"W_{f}"]
        med = np.median(np.log10(W), axis=0)
        lo, hi = np.percentile(np.log10(W), [10, 90], axis=0)
        ax.fill_between(x, lo, hi, color=SFOLD_COL[f], alpha=0.12, lw=0)
        ax.plot(x, med, color=SFOLD_COL[f], marker="o", ms=4.5, lw=1.4, label=f"{f}")
    Wn = pil["W_A_J30"]
    ax.plot(x, np.median(np.log10(Wn), axis=0), color=GRAY_SERIES, lw=1.2, ls="--", label="pilot fold A")
    ax.set_xticks(x)
    ax.set_xlabel("bin t")
    ax.set_ylabel("log₁₀ precision weight w_jt (median, 10–90 % band)")
    ax.legend(fontsize=7.8, ncol=3, loc="upper left")
    ax.set_title("(c) how precise each fit is: Laplace precisions (relative to the fold median)", loc="left")
    save(fig, "i16_synthetic_data")


# =========================================================================== i17
def _short(n):
    """Display name of a test image that fits a narrow column."""
    return {"slanted_edge": "slanted\nedge", "dead_leaves": "dead\nleaves", "fractal_noise": "fractal\nnoise",
            "checkerboard": "checker-\nboard"}.get(n, n)


def i17_synthetic_folds():
    sr = pd.read_csv(RES / "synthfold_runs.csv")
    si = pd.read_csv(RES / "synthfold_images.csv")
    z = np.load(RES / "synthfold_posteriors.npz")
    zp = pilot()
    fig = plt.figure(figsize=(15.5, 15.0))
    outer = fig.add_gridspec(3, 1, height_ratios=[1.0, 0.9, 1.25], hspace=0.36)
    top = outer[0].subgridspec(1, 2, width_ratios=[1.25, 1.0], wspace=0.30)
    ax = fig.add_subplot(top[0])
    piv = sr.pivot_table(index="engine", columns="fold", values="tv_partition").reindex(APPROX)[SFOLDS]
    tie = sr[sr.engine == "exact"].set_index("fold").reindex(SFOLDS)
    heat(ax, np.clip(piv.values, 0, 1), SEQ_BLUE, 0, 1, "{:.3f}", fs=7.4, thresh=0.5)
    ax.set_yticks(range(len(APPROX)))
    ax.set_yticklabels([LABEL[e] for e in APPROX], fontsize=8.4)
    for tl, e in zip(ax.get_yticklabels(), APPROX):
        tl.set_color(color(e))
    ax.set_xticks(range(len(SFOLDS)))
    ax.set_xticklabels([f"{f} · {SI.FOLD_LABEL[f]}\nexact MAP\n{tie.loc[f, 'map_partition']}\n"
                        f"P(MAP) {tie.loc[f, 'p_map']:.2f}\nE[#states] {tie.loc[f, 'n_states_mean']:.2f}"
                        for f in SFOLDS], fontsize=7.4)
    ax.set_title("(a) TV distance to each engine's exact target on the synthetic galleries (J = 30)", loc="left")
    ax = fig.add_subplot(top[1])
    w0, H0 = frequency_response(amplitude_to_filter(half_to_amplitude(daub8_start())[1:] / SQRT2))
    ax.plot(w0 / np.pi, np.abs(H0) / SQRT2, "--", color=INK2, lw=1.3, label="Daub-8 start")
    w, H = frequency_response(amplitude_to_filter(zp["S|exact|amp_mean"]))
    ax.plot(w / np.pi, np.abs(H) / SQRT2, color=GRAY_SERIES, lw=2.6, alpha=0.8, label="natural gallery (pilot fold S)")
    for f in SFOLDS:
        w, H = frequency_response(amplitude_to_filter(z[f"{f}|exact|amp_mean"]))
        ax.plot(w / np.pi, np.abs(H) / SQRT2, color=SFOLD_COL[f], lw=1.4, label=f"{f} · {SI.FOLD_LABEL[f]}")
    ax.set_xlabel("ω / π")
    ax.set_ylabel("|H(ω)| / √2")
    ax.legend(fontsize=7.6, loc="lower left")
    ax.set_title("(b) the filters learned from each gallery (exact posterior mean)", loc="left")
    # (c) natural vs synthetic gallery, per test image
    ax = fig.add_subplot(outer[1])
    order = [n for f in SFOLDS for n in SI.test_names(f)]
    P = si.pivot_table(index="engine", columns="image", values="PSNR")[order]
    fold_of = si.drop_duplicates("image").set_index("image").fold
    gain_syn = P.loc["exact"] - P.loc["natural-S"]
    gain_d8 = P.loc["daub8-start"] - P.loc["natural-S"]
    xx = np.arange(len(order))
    ax.bar(xx - 0.2, gain_syn.values, width=0.38, color=[SFOLD_COL[fold_of[n]] for n in order],
           label="filter learned on the image's own synthetic gallery (exact posterior)")
    ax.bar(xx + 0.2, gain_d8.values, width=0.38, color="white", edgecolor=INK2, hatch="///", lw=0.8,
           label="Daub-8 start (no learning)")
    for j, n in enumerate(order):
        v = gain_syn[n]
        ax.text(j - 0.2, max(v, 0) + 0.03, f"{v:+.3f}", ha="center", va="bottom", fontsize=6.8, rotation=90,
                color=SFOLD_COL[fold_of[n]])
    ax.axhline(0, color=INK, lw=0.9)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"{_short(n)}\n({fold_of[n]})\n{P.loc['natural-S', n]:.2f} dB" for n in order], fontsize=7.4)
    ax.set_ylabel("PSNR − PSNR of the natural-gallery filter (dB)")
    lo = min(gain_syn.min(), gain_d8.min())
    hi = max(gain_syn.max(), gain_d8.max())
    ax.set_ylim(lo - 0.15, hi + 0.75)
    ax.legend(fontsize=7.8, loc="lower left")
    ax.set_title("(c) does a gallery of the same kind of image help? PSNR against the filter learned on natural images "
                 "(its PSNR below each image name)", loc="left")
    # (d) engine differences per image
    ax = fig.add_subplot(outer[2])
    rows = ENGINES[1:]
    D = (P.reindex(rows) - P.loc["exact"]).values
    lim = 0.05
    imh = ax.imshow(np.clip(D, -lim, lim), cmap=DIVERGING, vmin=-lim, vmax=lim, aspect="auto")
    ax.grid(False)
    for i in range(D.shape[0]):
        for j in range(D.shape[1]):
            v = D[i, j]
            ax.text(j, i, f"{v:+.3f}" if abs(v) >= 0.0005 else "0", ha="center", va="center", fontsize=6.4,
                    color="white" if abs(v) > 0.7 * lim else INK)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([LABEL[e] for e in rows], fontsize=8.4)
    for tl, e in zip(ax.get_yticklabels(), rows):
        tl.set_color(color(e))
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([f"{_short(n)}\n({fold_of[n]})" for n in order], fontsize=7.4)
    fig.colorbar(imh, ax=ax, fraction=0.025, pad=0.01, label="ΔPSNR vs exact (dB), clipped at ±0.05")
    ax.set_title("(d) per-image PSNR with each engine's filter minus the exact posterior's (synthetic test images)",
                 loc="left")
    save(fig, "i17_synthetic_folds")


# =========================================================================== i18
def i18_image_error_simulated():
    im = pd.read_csv(RES / "synthetic_images.csv")
    sy = pd.read_csv(RES / "synthetic_runs.csv")
    cap = 80.0
    im["pto"] = np.minimum(im.psnr_to_true_output.replace(np.inf, cap), cap)
    per = im.groupby(["scenario", "J", "rep", "engine"]).agg(pto=("pto", "median"), dpsnr=("dpsnr", "mean"),
                                                              dmin=("dpsnr", "min")).reset_index()
    per = per.merge(sy[["scenario", "J", "rep", "engine", "tv_main", "amp_rmse_truth"]],
                    on=["scenario", "J", "rep", "engine"])
    cols = [(sc, J) for sc in ("S1", "S2", "S3") for J in (2, 10, 30)] + [("S4", 10)]
    fig = plt.figure(figsize=(15.5, 12.0))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.25, 1.0], hspace=0.34, wspace=0.22)
    ax = fig.add_subplot(gs[0, :])
    M = np.array([[per[(per.engine == e) & (per.scenario == sc) & (per.J == J)].pto.median() for sc, J in cols]
                  for e in ENGINES])
    heat(ax, M, SEQ_BLUE, 20, 60, "{:.1f}", fs=7.2, thresh=45)
    ax.set_xticks(range(len(cols)))
    ax.set_xticklabels([f"{sc}\nJ={J}" for sc, J in cols], fontsize=8)
    for x in (2.5, 5.5, 8.5):
        ax.axvline(x, color="white", lw=2.0)
    ax.set_yticks(range(len(ENGINES)))
    ax.set_yticklabels([LABEL[e] for e in ENGINES], fontsize=8.4)
    for tl, e in zip(ax.get_yticklabels(), ENGINES):
        tl.set_color(color(e))
    ax.set_title(f"(a) how close each engine's images are to the images of the true filter: PSNR between the two outputs "
                 f"(median over the 16 synthetic test images and over the problems; capped at {cap:.0f} dB)", loc="left")
    for k, (xcol, xlab, title) in enumerate((("tv_main", "TV distance of the partition law to the exact posterior",
                                              "(b) the partition hardly matters for the image ..."),
                                             ("amp_rmse_truth", "RMSE of the posterior-mean amplitudes against the truth",
                                              "(c) ... the amplitudes do"))):
        ax = fig.add_subplot(gs[1, k])
        d = per[(per.scenario != "S4") & per.engine.isin(APPROX)].reset_index(drop=True)
        for e in APPROX:
            de = d[d.engine == e]
            ax.scatter(np.maximum(de[xcol], 1e-4), de.pto, s=12, color=color(e), marker=MARKER[e], alpha=0.55, lw=0)
        ax.set_xscale("log")
        ax.set_xlabel(xlab)
        ax.set_ylabel("PSNR between engine and true-filter output (dB)" if k == 0 else "")
        ax.set_title(title, loc="left")
        rho = pd.Series(np.log10(np.maximum(d[xcol], 1e-4))).corr(d.pto, method="spearman")
        ax.text(0.98, 0.96, f"Spearman ρ = {rho:.2f}\n(S1–S3, every approximate engine and problem)", ha="right", va="top",
                transform=ax.transAxes, fontsize=8.4, color=INK2,
                bbox=dict(facecolor="white", edgecolor="none", alpha=0.85, pad=2.0))
    family_legend(fig.axes[-1], loc="lower left", fams=("MCMC", "point", "variational"), fontsize=7.8)
    save(fig, "i18_image_error_simulated")


FIGS = {"i01": i01_engine_map, "i02": i02_exact_posterior, "i03": i03_synthetic_scenarios,
        "i04": i04_accuracy_cost, "i05": i05_coassignment_grid, "i06": i06_convergence, "i07": i07_calibration,
        "i08": i08_recovery, "i09": i09_pilot_filters, "i10": i10_per_image, "i11": i11_bank_size,
        "i12": i12_mixing, "i13": i13_variational_gap, "i14": i14_sva_path, "i15": i15_pairs,
        "i16": i16_synthetic_data, "i17": i17_synthetic_folds, "i18": i18_image_error_simulated}

if __name__ == "__main__":
    todo = sys.argv[1:] or list(FIGS)
    for k in todo:
        FIGS[k]()
