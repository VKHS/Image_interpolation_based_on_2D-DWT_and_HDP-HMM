"""Figures of docs/10_gibbs_sampling.md (side examples and sampler test runs).

    python python/scripts/figures_gibbs.py          # needs results/gibbs/*.npz from run_gibbs_runs.py

Writes docs/figures/gibbs/*.png.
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
import make_figures as mf  # noqa: E402  (style, palette, paths)
from make_figures import (AQUA, AXIS, BLUE, GRAY_SERIES, GRID, INK, INK2, ORANGE, SEQ_BLUE,  # noqa: E402
                          YELLOW, plt)

from dwt_hdphmm.diagnostics import autocorr, ess, split_rhat  # noqa: E402
from dwt_hdphmm.examples import gibbs as G  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402

OUT = mf.FIG / "gibbs"
RES = mf.RES
CHAIN_COLORS = [BLUE, ORANGE, AQUA, YELLOW]


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote gibbs/" + name)


# --------------------------------------------------------------------------- g01
def g01_bivariate():
    fig, axes = plt.subplots(2, 3, figsize=(15, 9.2))
    t = np.linspace(0, 2 * np.pi, 200)
    for ax, rho, lab in ((axes[0, 0], 0.5, "a"), (axes[0, 1], 0.99, "b")):
        C = np.array([[1, rho], [rho, 1]])
        w, V = np.linalg.eigh(C)
        for r in (1, 2, 3):
            e = V @ (np.sqrt(w)[:, None] * r * np.vstack([np.cos(t), np.sin(t)]))
            ax.plot(e[0], e[1], color=GRID if r > 1 else AXIS, lw=1.0)
        _, path = G.gibbs_bivariate_normal(rho, 40, PortableRNG(1))
        ax.plot(path[:, 0], path[:, 1], color=BLUE, lw=1.0)
        ax.plot(path[::2, 0], path[::2, 1], "o", color=BLUE, ms=3.5)
        ax.plot(*path[0], "s", color=ORANGE, ms=7, label="start (−2.5, 2.5)")
        ax.set_xlim(-4.2, 4.2)
        ax.set_ylim(-4.2, 4.2)
        ax.set_aspect("equal")
        ax.set_xlabel("x")
        ax.set_ylabel("y")
        ax.set_title(f"({lab}) ρ = {rho}: 40 sweeps of axis-parallel moves")
        ax.legend(loc="lower right", fontsize=8)
    ax = axes[0, 2]
    for rho, col in ((0.5, BLUE), (0.99, ORANGE)):
        d, _ = G.gibbs_bivariate_normal(rho, 600, PortableRNG(2))
        ax.plot(d[:, 0], color=col, lw=1.0, label=f"ρ = {rho}")
    ax.set_xlabel("sweep")
    ax.set_ylabel("x")
    ax.set_title("(c) traces of x: high correlation → slow exploration")
    ax.legend(loc="lower right")
    ax = axes[1, 0]
    lags = np.arange(0, 60)
    for rho, col in ((0.5, BLUE), (0.9, ORANGE), (0.99, AQUA)):
        d, _ = G.gibbs_bivariate_normal(rho, 40000, PortableRNG(3))
        ac = autocorr(d[1000:, 0], 59)
        ax.plot(lags, ac, "o", color=col, ms=3.5, label=f"ρ = {rho}: empirical")
        ax.plot(lags, rho ** (2 * lags), color=col, lw=1.2, label=f"ρ = {rho}: ρ²ᵏ")
    ax.set_xlabel("lag k (sweeps)")
    ax.set_ylabel("autocorrelation of x")
    ax.set_title("(d) the x-chain is AR(1) with coefficient ρ²")
    ax.legend(fontsize=7.5, ncol=2)
    ax = axes[1, 1]
    rhos = np.array([0.0, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.98, 0.99])
    e_gibbs, e_block = [], []
    for i, rho in enumerate(rhos):
        d, _ = G.gibbs_bivariate_normal(rho, 20000, PortableRNG(10 + i))
        e_gibbs.append(ess(d[1:, 0]) / 20000 * 1000)
        b = G.blocked_bivariate_normal(rho, 20000, PortableRNG(30 + i))
        e_block.append(ess(b[:, 0]) / 20000 * 1000)
    rr = np.linspace(0, 0.99, 100)
    ax.plot(rr, 1000 * (1 - rr ** 2) / (1 + rr ** 2), color=INK2, lw=1.0, ls="--", label="theory (1 − ρ²)/(1 + ρ²)")
    ax.plot(rhos, e_gibbs, "o-", color=BLUE, label="single-site Gibbs")
    ax.plot(rhos, e_block, "s-", color=ORANGE, label="blocked (joint) draws")
    ax.set_xlabel("correlation ρ")
    ax.set_ylabel("ESS per 1,000 sweeps")
    ax.set_title("(e) blocking removes the dependence")
    ax.legend(fontsize=8)
    ax = axes[1, 2]
    xs = np.linspace(-4, 4, 200)
    for n, col in ((300, ORANGE), (20000, BLUE)):
        d, _ = G.gibbs_bivariate_normal(0.99, n, PortableRNG(4))
        ax.hist(d[1:, 0], bins=40, range=(-4, 4), density=True, histtype="step", lw=1.6, color=col,
                label=f"{n:,} sweeps")
    ax.plot(xs, np.exp(-xs ** 2 / 2) / np.sqrt(2 * np.pi), color=INK, lw=1.0, ls="--", label="target N(0, 1)")
    ax.set_xlabel("x")
    ax.set_ylabel("density")
    ax.set_title("(f) ρ = 0.99: the marginal needs many sweeps")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "g01_bivariate_normal")


# --------------------------------------------------------------------------- g02
def g02_mixture():
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.2))
    # separated components: chains lock into one labelling each
    y, _ = G.simulate_mixture(400, [0.4, 0.6], [-2.0, 2.0], [0.8, 0.8], PortableRNG(5))
    trA = G.gmm_gibbs(y, 2, 800, PortableRNG(6), init_means=[-2.0, 2.0])
    trB = G.gmm_gibbs(y, 2, 800, PortableRNG(7), init_means=[2.0, -2.0])
    ax = axes[0]
    xs = np.linspace(-5, 5, 300)
    ax.hist(y, bins=40, density=True, color=GRID, edgecolor="white")
    mu, sd, pi = trA["mu"][200:], trA["sd"][200:], trA["pi"][200:]
    dens = np.mean([np.sum(p[None, :] * np.exp(-(xs[:, None] - m[None, :]) ** 2 / (2 * s[None, :] ** 2))
                           / (s[None, :] * np.sqrt(2 * np.pi)), axis=1) for m, s, p in zip(mu, sd, pi)], axis=0)
    ax.plot(xs, dens, color=BLUE, label="posterior predictive")
    true = 0.4 * np.exp(-(xs + 2) ** 2 / 1.28) / (0.8 * np.sqrt(2 * np.pi)) + \
        0.6 * np.exp(-(xs - 2) ** 2 / 1.28) / (0.8 * np.sqrt(2 * np.pi))
    ax.plot(xs, true, color=INK, lw=1.0, ls="--", label="true density")
    ax.set_title("(a) 400 draws of a two-component mixture")
    ax.set_xlabel("y")
    ax.legend(fontsize=8)
    ax = axes[1]
    for tr, col, lab in ((trA, BLUE, "chain 1"), (trB, ORANGE, "chain 2")):
        ax.plot(tr["mu"][:, 0], color=col, lw=1.0, label=f"{lab}: μ₁")
        ax.plot(tr["mu"][:, 1], color=col, lw=1.0, ls=":", label=f"{lab}: μ₂")
    rh_raw = split_rhat(np.array([trA["mu"][200:, 0], trB["mu"][200:, 0]]))
    rh_sorted = split_rhat(np.array([np.sort(trA["mu"][200:], axis=1)[:, 0], np.sort(trB["mu"][200:], axis=1)[:, 0]]))
    ax.set_title(f"(b) separated components: no label switch\nR̂(μ₁) = {rh_raw:.1f};  R̂(min μ) = {rh_sorted:.3f}")
    ax.set_xlabel("sweep")
    ax.legend(fontsize=7.5, ncol=2, loc="center right")
    # overlapping components: label switching inside one chain
    y2, _ = G.simulate_mixture(200, [0.5, 0.5], [-0.7, 0.7], [0.6, 0.6], PortableRNG(12))
    tr2 = G.gmm_gibbs(y2, 2, 3000, PortableRNG(9), s0=2.0)
    n_switch = int(np.sum(np.diff(np.sign(tr2["mu"][:, 0] - tr2["mu"][:, 1])) != 0))
    ax = axes[2]
    ax.plot(tr2["mu"][:, 0], color=BLUE, lw=0.7, label="μ₁")
    ax.plot(tr2["mu"][:, 1], color=ORANGE, lw=0.7, label="μ₂")
    ax.set_title(f"(c) overlapping components (means ±0.7, s.d. 0.6):\nthe labels switch {n_switch} times in 3,000 sweeps")
    ax.set_xlabel("sweep")
    ax.legend(fontsize=8)
    ax = axes[3]
    rng_h = (-2.0, 2.0)
    ax.hist(tr2["mu"][500:, 0], bins=60, range=rng_h, density=True, histtype="step", color=INK, lw=1.4,
            label="μ₁ (raw label)")
    srt = np.sort(tr2["mu"][500:], axis=1)
    ax.hist(srt[:, 0], bins=60, range=rng_h, density=True, color=BLUE, alpha=0.35, label="min(μ₁, μ₂)")
    ax.hist(srt[:, 1], bins=60, range=rng_h, density=True, color=ORANGE, alpha=0.35, label="max(μ₁, μ₂)")
    ax.set_title("(d) bimodal raw marginal; sorted means\nare label-invariant summaries")
    ax.set_xlabel("component mean")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "g02_mixture_label_switching")
    return rh_raw, rh_sorted


# --------------------------------------------------------------------------- g03
def g03_hmm():
    d = np.load(RES / "gibbs" / "hmm_runs.npz")
    Y, zt = d["Y"], d["z_true"]
    fig, axes = plt.subplots(2, 2, figsize=(15, 8.4))
    ax = axes[0, 0]
    cols = [BLUE, ORANGE, AQUA, YELLOW]
    t = np.arange(Y.shape[1])
    for k in range(4):
        m = zt[0] == k
        ax.plot(t[m], Y[0, m], "o", ms=2.8, color=cols[k], label=f"true state {k + 1}")

    def runs(z):
        out, start = [], 0
        for i in range(1, len(z) + 1):
            if i == len(z) or z[i] != z[start]:
                out.append((start, i - start, z[start]))
                start = i
        return out

    zf_all = d["ffbs_z_0"]
    mapping = {k: int(np.bincount(zt[zf_all == k]).argmax()) for k in np.unique(zf_all)}
    zf = np.array([mapping[k] for k in zf_all[0]])
    for row, (z, lab) in enumerate(((zt[0], "true"), (zf, "FFBS, chain 1"))):
        y0 = -9.3 - 1.1 * row
        for st, ln, k in runs(z):
            ax.broken_barh([(st - 0.5, ln)], (y0, 0.8), color=cols[k], lw=0)
        ax.text(-4, y0 + 0.4, lab, ha="right", va="center", fontsize=8, color=INK2)
    ax.set_ylim(-10.8, 7.5)
    ax.set_xlim(-55, 302)
    ax.set_xlabel("t")
    ax.set_ylabel("y")
    ax.set_title("(a) one of 10 sequences (4 persistent states) and the FFBS segmentation\n"
                 "(sampled states mapped to their majority true state)")
    ax.legend(fontsize=7.5, ncol=4, loc="upper left")
    ax = axes[0, 1]
    for c in range(4):
        ax.plot(d[f"ffbs_pur_{c}"], color=BLUE, lw=1.1, label="FFBS (blocked)" if c == 0 else None)
        ax.plot(d[f"single_pur_{c}"], color=ORANGE, lw=1.1, label="single-site" if c == 0 else None)
    ax.axhline(0.05, color=INK2, lw=0.8, ls="--")
    ax.set_yscale("log")
    ax.set_xlabel("sweep")
    ax.set_ylabel("segmentation error (many-to-one)")
    ax.set_title("(b) four chains per sampler, all started in one state")
    ax.legend()
    ax = axes[1, 0]
    for c in range(4):
        ax.plot(d[f"ffbs_ll_{c}"], color=BLUE, lw=1.0)
        ax.plot(d[f"single_ll_{c}"], color=ORANGE, lw=1.0)
    ax.set_xlabel("sweep")
    ax.set_ylabel("complete-data log-likelihood")
    ax.set_ylim(np.percentile(np.concatenate([d[f"single_ll_{c}"] for c in range(4)]), 1) - 200, None)
    ax.set_title("(c) log-likelihood traces (blue FFBS, orange single-site)")
    ax = axes[1, 1]
    for c in range(4):
        ax.plot(d[f"ffbs_ns_{c}"], color=BLUE, lw=1.0, alpha=0.9)
        ax.plot(d[f"single_ns_{c}"], color=ORANGE, lw=1.0, alpha=0.9)
    ax.axhline(4, color=INK2, lw=0.8, ls="--")
    ax.text(5, 4.15, "true number of states", color=INK2, fontsize=8)
    ax.set_xlabel("sweep")
    ax.set_ylabel("occupied states")
    ax.set_title("(d) FFBS spreads the nodes over all 12 states at once and merges them;\n"
                 "single-site moves stay near the one-state start")
    fig.tight_layout()
    save(fig, "g03_hmm_ffbs_vs_single_site")


# --------------------------------------------------------------------------- g04
def _filter_chains():
    d = np.load(RES / "gibbs" / "filter_chains.npz")
    inits = list(d["inits"])
    chains = [{k: d[f"{k}_{i}"] for k in ("paths", "amps", "amps0", "path0", "n_states", "loglik", "alpha", "gamma")}
              for i in range(len(inits))]
    return d, inits, chains


def g04_filter_traces():
    d, inits, chains = _filter_chains()
    fig, axes = plt.subplots(2, 3, figsize=(16, 8))
    panels = [("amps", 2, "(a) amplitude of bin 3π/8"), ("amps", 3, "(b) amplitude of bin 4π/8"),
              ("amps", 4, "(c) amplitude of bin 5π/8"), ("n_states", None, "(d) occupied states"),
              ("alpha", None, "(e) α (group concentration)"), ("gamma", None, "(f) γ (top-level concentration)")]
    for ax, (key, k, title) in zip(axes.ravel(), panels):
        for i, (ch, lab) in enumerate(zip(chains, inits)):
            if key == "amps":
                v = np.concatenate([[ch["amps0"][k]], ch["amps"][:, k]])
            elif key == "n_states":
                v = np.concatenate([[np.unique(ch["path0"]).size], ch["n_states"]])
            else:
                v = np.concatenate([[np.nan], ch[key]])
            ax.plot(np.arange(v.size), v, color=CHAIN_COLORS[i], lw=1.0, label=f"start: {lab}")
        ax.set_xscale("symlog", linthresh=10)
        ax.set_xlim(0, 3000)
        ax.set_xticks([0, 1, 2, 5, 10, 100, 1000, 3000])
        ax.set_xticklabels(["0", "1", "2", "5", "10", "100", "1k", "3k"])
        ax.axvspan(0, 1, color=GRID, alpha=0.7, lw=0)
        ax.set_xlabel("sweep (0 = initial state; linear to 10, then logarithmic)")
        ax.set_title(title)
        if key == "amps":
            ax.set_ylabel("μ(zₜ)")
    axes[0, 0].legend(fontsize=7.5, loc="lower right")
    fig.tight_layout()
    save(fig, "g04_filter_sampler_traces")


def g05_filter_diagnostics():
    d, inits, chains = _filter_chains()
    diag = pd.read_csv(RES / "gibbs_filter_diagnostics.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6))
    ax = axes[0]
    y = np.arange(len(diag))
    ax.barh(y, diag.rhat - 1.0, left=1.0, color=BLUE, height=0.6)
    ax.axvline(1.01, color=ORANGE, lw=1.2, ls="--")
    ax.text(1.0102, len(diag) - 0.6, "1.01", color=ORANGE, fontsize=8)
    ax.set_yticks(y)
    ax.set_yticklabels(diag.quantity)
    ax.invert_yaxis()
    ax.set_xlim(0.995, 1.015)
    ax.set_xlabel("split R̂ (rank-normalised), 4 chains")
    ax.set_title("(a) all quantities R̂ ≤ 1.003")
    ax = axes[1]
    ax.barh(y, diag.ess, color=AQUA, height=0.6)
    ax.axvline(diag.draws.iloc[0], color=INK2, lw=1.0, ls="--")
    ax.text(diag.draws.iloc[0] * 0.98, len(diag) - 0.6, "draws", color=INK2, fontsize=8, ha="right")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.invert_yaxis()
    ax.set_xlabel("effective sample size (8,000 post-burn-in draws)")
    ax.set_title("(b) effective sample size")
    ax = axes[2]
    lags = np.arange(0, 41)
    for (key, k, lab), col in zip([("amps", 2, "a₃"), ("amps", 3, "a₄"), ("amps", 5, "a₆"),
                                   ("n_states", None, "occupied states"), ("alpha", None, "α")],
                                  [BLUE, ORANGE, AQUA, YELLOW, GRAY_SERIES]):
        v = chains[0][key][1000:, k] if k is not None else chains[0][key][1000:].astype(float)
        ax.plot(lags, autocorr(v, 40), "o-", ms=3, lw=1.2, color=col, label=lab)
    ax.axhline(0, color=AXIS, lw=0.8)
    ax.set_xlabel("lag (sweeps)")
    ax.set_ylabel("autocorrelation (chain 1)")
    ax.set_title("(c) autocorrelation decays within a few sweeps")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "g05_filter_sampler_diagnostics")


def g06_coassignment():
    d, inits, chains = _filter_chains()
    C = np.loadtxt(RES / "gibbs_filter_coassignment.csv", delimiter=",")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.8), gridspec_kw={"width_ratios": [1, 1.5, 1.2]})
    ax = axes[0]
    im = ax.imshow(C, cmap=SEQ_BLUE, vmin=0, vmax=1)
    labels = [f"{k}π/8" for k in range(1, 8)]
    ax.set_xticks(range(7))
    ax.set_yticks(range(7))
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_yticklabels(labels, fontsize=8)
    ax.grid(False)
    for i in range(7):
        for j in range(7):
            if C[i, j] > 0.005 and i != j:
                ax.text(j, i, f"{C[i, j]:.2f}", ha="center", va="center", fontsize=8,
                        color="white" if C[i, j] > 0.6 else INK)
    fig.colorbar(im, ax=ax, fraction=0.046, label="P(bins share a state)")
    ax.set_title("(a) co-assignment: only bins 6π/8 and 7π/8 are tied")
    ax = axes[1]
    pos = np.arange(1, 8)
    for i, ch in enumerate(chains):
        A = ch["amps"][1000:]
        ax.errorbar(pos + (i - 1.5) * 0.12, A.mean(axis=0), yerr=[A.mean(axis=0) - np.percentile(A, 5, axis=0),
                    np.percentile(A, 95, axis=0) - A.mean(axis=0)], fmt="o", ms=4, color=CHAIN_COLORS[i],
                    capsize=2, label=f"start: {inits[i]}")
    pairs = d["Y"]
    for j in range(pairs.shape[0]):
        ax.plot(pos, pairs[j], color=GRID, lw=0.8, zorder=0)
    ax.set_xticks(pos)
    ax.set_xticklabels(labels)
    ax.set_ylabel("normalised amplitude")
    ax.set_title("(b) posterior mean and 90 % interval per chain\n(grey: the 30 pair estimates)")
    ax.legend(fontsize=7.5)
    ax = axes[2]
    P = chains[0]["paths"][1000:1100]
    # relabel states by first appearance so that colours are comparable
    show = np.empty_like(P)
    for r, row in enumerate(P):
        lab = {}
        for t, s in enumerate(row):
            lab.setdefault(s, len(lab))
            show[r, t] = lab[s]
    ax.imshow(show.T, aspect="auto", cmap=plt.matplotlib.colors.ListedColormap(
        [BLUE, ORANGE, AQUA, YELLOW, mf.MAGENTA, mf.GREEN, mf.VIOLET, mf.RED]), vmin=-0.5, vmax=7.5)
    ax.set_yticks(range(7))
    ax.set_yticklabels(labels, fontsize=8)
    ax.set_xlabel("draw (chain 1, sweeps 1,001–1,100)")
    ax.set_title("(c) sampled state paths (relabelled by\nfirst appearance along the frequency axis)")
    ax.grid(False)
    fig.tight_layout()
    save(fig, "g06_filter_coassignment")


def g07_truncation_and_prior():
    tr = pd.read_csv(RES / "gibbs_truncation.csv")
    pr = pd.read_csv(RES / "gibbs_prior_sensitivity.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
    ax = axes[0]
    ax.plot(tr.K, tr.occupied_states, "o-", color=BLUE, label="occupied states")
    ax.plot([2, 30], [2, 30], color=INK2, lw=0.8, ls="--", label="K (all states used)")
    ax.set_xscale("log")
    ax.set_xticks(tr.K)
    ax.set_xticklabels(tr.K)
    ax.set_ylim(0, 12)
    ax.set_xlabel("weak-limit truncation K")
    ax.set_ylabel("mean occupied states")
    ax.set_title("(a) the posterior uses 6 states once K ≥ 6")
    ax.legend(fontsize=8)
    ax = axes[1]
    ax.plot(tr.K, tr.psnr_foldA, "o-", color=BLUE)
    ax.set_xscale("log")
    ax.set_xticks(tr.K)
    ax.set_xticklabels(tr.K)
    ax.set_xlabel("weak-limit truncation K")
    ax.set_ylabel("PSNR of WZP, fold-A test images (dB)")
    ax.set_title("(b) truncation below 6 states costs PSNR")
    ax = axes[2]
    pos = np.arange(1, 8)
    for K, col in zip((2, 3, 4, 12), (ORANGE, YELLOW, AQUA, BLUE)):
        r = tr[tr.K == K].iloc[0]
        ax.plot(pos, [r[f"a{k}"] for k in pos], "o-", color=col, label=f"K = {K}")
    r = pr.iloc[0]
    ax.set_xticks(pos)
    ax.set_xticklabels([f"{k}π/8" for k in pos])
    ax.set_ylabel("posterior mean amplitude")
    ax.set_title("(c) posterior filter for small truncations")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "g07_truncation")


def g08_interscale_traces():
    d = np.load(RES / "gibbs" / "interscale_runs.npz")
    b = pd.read_csv(RES / "gibbs_interscale_budget.csv")
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    for ax, o in zip(axes, ("LH", "HL", "HH")):
        for sweeps, col in ((150, BLUE), (600, ORANGE)):
            ll = d[f"{o}_{sweeps}_ll"]
            ax.plot(np.arange(ll.size), ll, color=col, lw=1.6, label=f"{sweeps} sweeps")
            ns = d[f"{o}_{sweeps}_ns"]
        r150, r600 = b[b.sweeps == 150].iloc[0], b[b.sweeps == 600].iloc[0]
        ax.axvspan(0, 75, color=GRID, alpha=0.7, lw=0)
        ax.axvspan(75, 150, color=BLUE, alpha=0.06, lw=0)
        ax.set_xlabel("sweep (grey: burn-in of the default run; blue band: its kept samples)")
        ax.set_ylabel("complete-data log-likelihood")
        ax.set_title(f"({'abc'[('LH', 'HL', 'HH').index(o)]}) {o}: 15,360 chains, all {int(ns.max())} states occupied")
        ax.legend(loc="lower right")
    fig.suptitle(f"Inter-scale HDP-HMM of fold A: the log-likelihood keeps rising slowly, yet 600 sweeps give the same "
                 f"result (PSNR {r150.psnr_foldA:.3f} dB → {r600.psnr_foldA:.3f} dB, median |G| "
                 f"{r150.median_abs_gain:.4f} → {r600.median_abs_gain:.4f})", fontsize=10.5, color=INK, y=1.02)
    fig.tight_layout()
    save(fig, "g08_interscale_sampler_traces")


ALL = [g01_bivariate, g02_mixture, g03_hmm, g04_filter_traces, g05_filter_diagnostics,
       g06_coassignment, g07_truncation_and_prior, g08_interscale_traces]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(fn.__name__.startswith(w) for w in want):
            out = fn()
            if out is not None:
                print(fn.__name__, out)
