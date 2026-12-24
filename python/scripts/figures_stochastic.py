"""Figures of docs/16 (Gibbs sampling as a stochastic process), docs/17 (Gibbs against EM) and docs/18 (wavelet trees).

    python python/scripts/figures_stochastic.py            # all figures (needs results/stochastic/*)
    python python/scripts/figures_stochastic.py s03 s11    # a subset

Writes docs/figures/stochastic/*.png.  Every number comes from results/stochastic/*.csv / *.npz written by
run_stochastic.py; the few chains that are drawn as trajectories are simulated here from a fixed seed.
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
from make_figures import (AQUA, AXIS, BLUE, DIVERGING, GRAY_SERIES, GREEN, INK, INK2, MAGENTA, ORANGE,  # noqa: E402
                          RED, SEQ_BLUE, VIOLET, YELLOW, plt)
from matplotlib.colors import LogNorm, TwoSlopeNorm  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullFormatter, NullLocator  # noqa: E402

OUT = mf.FIG / "stochastic"
RES = mf.RES / "stochastic"

# one colour, one marker and one line style per learner, the same in every figure
GIBBS_COL = {"Gibbs, HDP blocked": BLUE, "Gibbs, true K": VIOLET, "Gibbs, sticky HDP": AQUA, "Gibbs, HDP single-site": "#7fb2ee",
             "Gibbs, direct assignment": "#0e3d7e", "Gibbs, beam": "#5f8f86", "Gibbs, 20 states": GRAY_SERIES}
EM_COL = {"EM + BIC": ORANGE, "EM, true K": YELLOW, "EM, 20 states": RED, "stochastic EM, true K": MAGENTA, "hard EM + ICL": "#8a5a00"}
EM_COL |= {"EM, true K, counts + 1": "#b87c00", "EM + BIC, counts + 1": "#b5460f"}
COL = {**GIBBS_COL, **EM_COL}
MARK = {"Gibbs, HDP blocked": "o", "Gibbs, true K": "s", "Gibbs, sticky HDP": "^", "Gibbs, HDP single-site": "v", "Gibbs, direct assignment": "D",
        "Gibbs, beam": "P", "Gibbs, 20 states": "X", "EM + BIC": "o", "EM, true K": "s", "EM, 20 states": "X", "stochastic EM, true K": "^",
        "hard EM + ICL": "D", "EM, true K, counts + 1": "D", "EM + BIC, counts + 1": "D"}
SAMPLER_COL = {"blocked": BLUE, "sticky": AQUA, "single-site": "#7fb2ee", "direct": "#0e3d7e", "beam": "#5f8f86", "annealed": ORANGE,
               "tempering, 4 replicas": MAGENTA, "tempering, 7 replicas": RED}
SAMPLER_MARK = {"blocked": "o", "sticky": "^", "single-site": "v", "direct": "D", "beam": "P", "annealed": "s", "tempering, 4 replicas": "<",
                "tempering, 7 replicas": ">"}
SAMPLER_NAME = {"blocked": "blocked", "sticky": "sticky", "single-site": "single-site", "direct": "direct assignment", "beam": "beam"}


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote stochastic/" + name)


def csv(name):
    return pd.read_csv(RES / f"{name}.csv")


def npz(name):
    return np.load(RES / f"{name}.npz", allow_pickle=False)


def ci95(x):
    """Half-width of the 95 % t interval of the mean."""
    from scipy.stats import t
    x = np.asarray(x, float)
    x = x[np.isfinite(x)]
    return float(t.ppf(0.975, x.size - 1) * x.std(ddof=1) / np.sqrt(x.size)) if x.size > 1 else np.nan


def wilson(k, n, z=1.96):
    """95 % Wilson interval of a proportion."""
    p, d = k / n, 1 + z * z / n
    m, h = (p + z * z / (2 * n)) / d, z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return m - h, m + h


def logticks(ax, which="x", values=(1, 10, 100, 1000), fmt="{:g}"):
    a = getattr(ax, which + "axis")
    a.set_major_locator(FixedLocator(values))
    a.set_major_formatter(FuncFormatter(lambda v, _: fmt.format(v)))
    a.set_minor_formatter(NullFormatter())


def survival(ax, t, solved, cap=None, **kw):
    """Share of runs that have not arrived yet (Kaplan-Meier without censoring before the cap)."""
    t, solved = np.asarray(t, float), np.asarray(solved, bool)
    x = np.sort(t[solved])
    y = 1.0 - np.arange(1, x.size + 1) / t.size
    end = cap if cap is not None else t.max()
    ax.step(np.r_[1, x, end], np.r_[1.0, y, y[-1] if y.size else 1.0], where="post", **kw)


def heat(ax, M, norm, cmap, fmt="{:.0f}", fs=8, dark=None, xt=None, yt=None):
    norm.autoscale_None(M)
    im = ax.imshow(np.clip(M, norm.vmin, norm.vmax), norm=norm, cmap=cmap, aspect="auto")
    ax.grid(False)
    if fmt:
        for i in range(M.shape[0]):
            for j in range(M.shape[1]):
                if np.isfinite(M[i, j]):
                    c = im.cmap(im.norm(np.clip(M[i, j], norm.vmin, norm.vmax)))
                    lum = 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                    ax.text(j, i, fmt.format(M[i, j]) if isinstance(fmt, str) else fmt(M[i, j]), ha="center", va="center",
                            fontsize=fs, color="white" if lum < 0.55 else INK)
    if xt is not None:
        ax.set_xticks(range(len(xt)), xt)
    if yt is not None:
        ax.set_yticks(range(len(yt)), yt)
    ax.tick_params(length=0)
    return im


# ============================================================================ s01 validation of the samplers
def s01_validation():
    d, s = csv("validation_exact"), csv("validation_sbc")
    order = ["blocked", "single-site", "sticky", "direct", "beam"]
    forests = list(dict.fromkeys(d.forest))
    close, far, s = s[s.sweeps_apart == 20], s[s.sweeps_apart == 1000], s[s.sweeps_apart == 100]
    fig = plt.figure(figsize=(12.6, 11.2))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.72, 1.65], width_ratios=[1.0, 1.0], hspace=0.38, wspace=0.25)
    axa, axb = fig.add_subplot(gs[0, 0]), fig.add_subplot(gs[0, 1])
    axb.axvspan(-1.96, 1.96, color="#eef4fc", zorder=0)
    axb.axvline(0, color=INK2, lw=0.8)
    y, ticks, la, lb = 0, [], [], []
    for f in forests:
        ticks.append(y)
        la.append(f)
        lb.append("")
        y += 1
        for smp in order:
            r = d[(d.forest == f) & (d.sampler == smp)]
            if not len(r):
                continue
            r = r.iloc[0]
            axa.plot([r.tv_of_iid_draws] * 2, [y - 0.38, y + 0.38], color=INK, lw=1.6)
            axa.plot(r.tv_to_exact, y, SAMPLER_MARK[smp], color=SAMPLER_COL[smp], ms=7, mec="white", mew=0.6)
            axb.plot([0, r.z_score], [y, y], color=AXIS, lw=1.2)
            axb.plot(r.z_score, y, SAMPLER_MARK[smp], color=SAMPLER_COL[smp], ms=7, mec="white", mew=0.6)
            ticks.append(y)
            la.append(SAMPLER_NAME[smp])
            lb.append(f"{r.states_mean:.3f} | {r.states_exact:.3f}")
            y += 1
    for ax, lab in ((axa, la), (axb, lb)):
        ax.set_yticks(ticks, lab)
        ax.set_ylim(y - 0.4, -0.7)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", visible=False)
    for t in axa.get_yticklabels():
        if t.get_text() in forests:
            t.set_color(INK)
            t.set_fontweight("bold")
    axa.set_xlim(0, 1.12 * d.tv_to_exact.max())
    axa.set_xlabel("total-variation distance to the exact law")
    axa.set_title(f"(a) Law of the partitions, {int(d.draws.iloc[0]):,} draws per sampler")
    axa.legend(handles=[Line2D([], [], marker="o", lw=0, color=BLUE, label="sampler"), Line2D([], [], color=INK, lw=0, marker="|", ms=11, mew=1.6, label="the same number of independent draws")],
               loc="upper center", bbox_to_anchor=(0.5, -0.20), ncols=2, fontsize=8.5)
    axb.set_xlim(-4, 4)
    axb.set_xlabel("(sampled − exact) / Monte Carlo standard error")
    axb.set_title("(b) Mean number of occupied states: sampled | exact")
    # rank histograms; the beam sampler, whose memory is the longest, also with draws ten times as far apart
    ax = fig.add_subplot(gs[1, 0])
    enough = pd.concat([s[s.sampler != "beam"], far])
    s = pd.concat([s, far])
    s["k"] = s.sampler.map({k: i for i, k in enumerate(order)})
    s["q"] = s.quantity.map({"S": 0, "gamma": 1, "rho": 2, "states": 3, "tied": 4})
    s = s.sort_values(["sweeps_apart", "k", "forest", "q"])
    B = s[[f"bin{b:02d}" for b in range(20)]].to_numpy(float)
    E = B.sum(axis=1, keepdims=True) / 20
    im = ax.imshow((B - E) / np.sqrt(E * 0.95), cmap=DIVERGING, vmin=-4, vmax=4, aspect="auto")
    ax.grid(False)
    qn = {"S": "concentration S", "gamma": "concentration γ", "rho": "bias ρ", "states": "states in use", "tied": "tied neighbours"}
    ax.set_yticks(range(len(s)), [f"{SAMPLER_NAME[a]}{', 1,000 apart' if w == 1000 else ''}, {'trees' if 'tree' in f else 'sequences'}: {qn[q]}"
                                  for a, f, q, w in zip(s.sampler, s.forest, s.quantity, s.sweeps_apart)], fontsize=7.2)
    ax.axhline(len(s) - len(far) - 0.5, color=INK2, lw=0.9)
    ax.set_xticks([0, 5, 10, 15, 19])
    ax.set_xlabel("rank of the true value among 19 posterior draws")
    ax.set_title("(c) Calibration: ranks among draws 100 sweeps apart")
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.02)
    cb.set_label("(count − expected) / s.d.", fontsize=8.5)
    ax = fig.add_subplot(gs[1, 1])
    p = np.sort(enough.p_value.to_numpy())
    n = p.size
    u = (np.arange(1, n + 1) - 0.5) / n
    from scipy.stats import beta
    lo, hi = beta.ppf(0.025, np.arange(1, n + 1), n - np.arange(1, n + 1) + 1), beta.ppf(0.975, np.arange(1, n + 1), n - np.arange(1, n + 1) + 1)
    ax.fill_between(u, lo, hi, color="#eef4fc", lw=0, label="95 % band of uniform p-values")
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.9)
    ax.plot(u, np.sort(close.p_value.to_numpy()), "o", color="white", ms=4.6, mec=ORANGE, mew=1.2, label="99 draws, 20 sweeps apart")
    ax.plot(u, p, "o", color=BLUE, ms=5.5, mec="white", mew=0.5, label="19 draws, 100 sweeps apart (beam: 1,000)")
    ax.set_xlabel("expected quantile")
    ax.set_ylabel("p-value, sorted")
    ax.set_title(f"(d) χ² tests of the {n} histograms, sorted")
    ax.legend(loc="upper left")
    save(fig, "s01_validation")


# ============================================================================ s02 the transition matrix
def _named_problems():
    """The three problems that figures s02-s06 use, from the stored data."""
    sys.path.insert(0, str(HERE))
    import run_stochastic as R
    probs = R.chain_problems()
    pick = lambda g, J: next(p for p in probs if p[0] == g and p[2] == J and p[3] == 0)[4]
    return {"fold A, J = 30": pick("pilot", 30), "fold A, J = 4": pick("nested fold A", 4), "S3, J = 2": pick("synthetic S3", 2)}, R


def s02_partition_chain():
    from dwt_hdphmm.stochastic import chain as C
    from dwt_hdphmm.inference.core import partition_label
    P, R = _named_problems()
    fig = plt.figure(figsize=(12.6, 9.4))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.12, 1.0], hspace=0.40, wspace=0.42)
    # (a) transition matrix among the most probable partitions
    ch = C.PartitionChain(C.log_target(P["fold A, J = 4"]))
    K = ch.kernel()
    nb = ch.parts.max(axis=1) + 1
    top = np.argsort(-ch.pi)[:36]
    top = top[np.lexsort((-ch.pi[top], nb[top]))]
    ax = fig.add_subplot(gs[0, :2])
    M = K[np.ix_(top, top)]
    im = ax.imshow(np.maximum(M, 1e-6), norm=LogNorm(1e-5, 1), cmap=SEQ_BLUE, aspect="auto")
    ax.grid(False)
    cuts = np.flatnonzero(np.diff(nb[top])) + 0.5
    for c in cuts:
        ax.axhline(c, color=ORANGE, lw=1)
        ax.axvline(c, color=ORANGE, lw=1)
    ax.set_yticks(range(len(top)), [partition_label(ch.parts[i]) for i in top], fontsize=6.4)
    edges = np.r_[-0.5, cuts, len(top) - 0.5]
    ax.set_xticks((edges[1:] + edges[:-1]) / 2, [f"{nb[top][int((a + b) / 2 + 0.5)]}" for a, b in zip(edges[:-1], edges[1:])])
    ax.tick_params(length=0)
    ax.set_xlabel("partition after one sweep, grouped by its number of blocks")
    ax.set_ylabel("partition before the sweep")
    ax.set_title(f"(a) Transition matrix, fold A with 4 pairs: the 36 most probable of 877 partitions\n(they hold {100 * ch.pi[top].sum():.1f} % of the posterior)")
    cb = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cb.set_label("transition probability", fontsize=8.5)
    # (b) spectrum
    ax = fig.add_subplot(gs[0, 2])
    ev = {}
    for (n, pb), c, m in zip(P.items(), (BLUE, AQUA, ORANGE), ("o", "^", "s")):
        e = C.PartitionChain(C.log_target(pb)).random_scan_eigenvalues() ** 7
        ev[n] = e
        ax.plot(np.arange(1, 41), np.maximum(e[:40], 1e-6), m + "-", color=c, ms=4, lw=1, label=n)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.6)
    ax.set_xlabel("eigenvalue number")
    ax.set_ylabel("eigenvalue (seven random updates)")
    ax.set_title("(b) Spectrum of the reversible sweep")
    ax.legend(loc="upper right")
    # (c) convergence of the exact chain and of the repository's sampler
    t = csv("chain_tv")
    ax = fig.add_subplot(gs[1, :2])
    cases = list(dict.fromkeys(t.problem))
    for n, c, m in zip(cases, (BLUE, AQUA, ORANGE), ("o", "^", "s")):
        g = t[(t.problem == n) & (t.start == "two-state seed")]
        ax.plot(g.sweep, np.maximum(g.tv_collapsed, 1e-4), color=c, lw=1.8)
        ax.plot(g.sweep, np.maximum(g.tv_with_split_merge, 1e-4), color=c, lw=1.1, ls=(0, (2, 2)))
        ax.plot(g.sweep[1:], g.tv_repository[1:], m, color=c, ms=5, mec="white", mew=0.5)
        ax.axhline(g.tv_of_iid_draws.iloc[0], color=c, lw=0.8, ls=":", alpha=0.9)
    ax.set_yscale("log")
    ax.set_ylim(1e-3, 1.3)
    ax.set_xlabel("sweeps from the two-state seed (Daub-8)")
    ax.set_ylabel("total-variation distance to the posterior")
    ax.set_title("(c) How fast the sampler forgets where it started")
    h = [Line2D([], [], color=c, marker=m, ms=5, lw=1.8, label=n) for n, c, m in zip(cases, (BLUE, AQUA, ORANGE), ("o", "^", "s"))]
    h += [Line2D([], [], color=INK2, lw=1.8, label="exact: collapsed sweep"), Line2D([], [], color=INK2, lw=1.1, ls=(0, (2, 2)), label="exact: with split–merge"),
          Line2D([], [], color=INK2, marker="o", lw=0, ms=5, label=f"repository's sampler, {int(t.runs.iloc[0]):,} runs"),
          Line2D([], [], color=INK2, lw=0.8, ls=":", label="noise floor of that many draws")]
    ax.legend(handles=h, ncols=4, loc="upper center", bbox_to_anchor=(0.5, -0.15), fontsize=8)
    # (d) relaxation time against the amount of data
    d = csv("chain_spectrum")
    ax = fig.add_subplot(gs[1, 2])
    for g, c, m, n in (("nested fold A", BLUE, "o", "fold A, nested"), ("synthetic S1", AQUA, "^", "S1, six levels"),
                       ("synthetic S2", VIOLET, "D", "S2, two levels"), ("synthetic S3", ORANGE, "s", "S3, two close levels")):
        q = d[d.group == g].groupby("J").t_relax_systematic
        ax.plot(q.mean().index, q.mean(), m + "-", color=c, ms=5, lw=1.3, label=n)
        if "synthetic" in g:
            ax.vlines(q.mean().index, q.min(), q.max(), color=c, lw=1)
    ax.set_xscale("log")
    ax.set_yscale("log")
    logticks(ax, "x", (1, 2, 4, 8, 16, 30))
    logticks(ax, "y", (1, 2, 5, 10, 20))
    ax.set_xlabel("LR–HR pairs J")
    ax.set_ylabel("relaxation time (sweeps)")
    ax.set_title("(d) Relaxation time of the exact chain")
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "s02_partition_chain")


# ============================================================================ s03 coexistence
def s03_coexistence():
    from dwt_hdphmm.stochastic import chain as C
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    _, R = _named_problems()
    d, r = csv("chain_coexistence"), csv("chain_ridge")
    Js, dl = np.sort(d.J.unique()), np.sort(d.delta_in_sd.unique())
    fig = plt.figure(figsize=(12.6, 9.2))
    gs = fig.add_gridspec(2, 4, height_ratios=[1.0, 1.0], width_ratios=[1, 1, 0.10, 1.0], hspace=0.36, wspace=0.26)
    norm = LogNorm(1, 5000)
    maps = []
    for k, (col, name) in enumerate((("t_relax_systematic", "(a) Relaxation time, single-site sweeps"), ("t_relax_split_merge", "(b) … with three split–merge moves"))):
        ax = fig.add_subplot(gs[0, k])
        Z = d.pivot(index="J", columns="delta_in_sd", values=col).loc[Js, dl].to_numpy()
        yy = np.log10(Js.astype(float))
        ye = np.r_[yy[0] - (yy[1] - yy[0]) / 2, (yy[1:] + yy[:-1]) / 2, yy[-1] + (yy[-1] - yy[-2]) / 2]
        xe = np.r_[dl[0] - (dl[1] - dl[0]) / 2, (dl[1:] + dl[:-1]) / 2, dl[-1] + (dl[-1] - dl[-2]) / 2]
        im = ax.pcolormesh(xe, 10 ** ye, Z, norm=norm, cmap=SEQ_BLUE, rasterized=True)
        ax.set_yscale("log")
        ax.plot(r.delta_in_sd, r.J, color=ORANGE, lw=1.4)
        ax.set_xlim(xe[0], xe[-1])
        ax.set_ylim(10 ** ye[0], 10 ** ye[-1])
        logticks(ax, "y", (2, 5, 10, 30, 100, 300))
        ax.grid(False)
        ax.set_xlabel("distance of the two levels (residual s.d.)")
        ax.set_ylabel("pairs J")
        ax.set_title(name)
        if k == 0:
            ax.text(0.45, 3.2, "one level\ncertain", fontsize=8.5, color=INK2, ha="center")
            ax.text(3.1, 60, "two levels certain", fontsize=8.5, color=INK2, ha="center")
        maps.append(ax)
    cax = maps[1].inset_axes([1.03, 0.0, 0.045, 1.0])
    fig.colorbar(im, cax=cax)
    cax.set_yticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"], fontsize=8)
    cax.set_title("sweeps", fontsize=8, color=INK2, loc="left")
    maps[1].set_ylabel("")
    ax = fig.add_subplot(gs[0, 3])
    ax.plot(r.J, r.t_relax_systematic, "o-", color=BLUE, ms=5, lw=1.4, label="single-site sweeps")
    ax.plot(r.J, r.t_relax_split_merge, "s-", color=ORANGE, ms=5, lw=1.4, label="with split–merge moves")
    big = r[r.J >= 30]
    b, a = np.polyfit(np.log(big.J), np.log(big.t_relax_systematic), 1)
    x = np.array([30, 500.0])
    ax.plot(x, 1.7 * np.exp(a) * x ** b, color=INK2, lw=1, ls="--")
    ax.text(70, 2.6 * np.exp(a) * 70 ** b, f"slope {b:.2f}", color=INK2, fontsize=8.5, ha="right")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_ylim(3, 2e4)
    logticks(ax, "x", (3, 10, 30, 100, 300))
    logticks(ax, "y", (10, 100, 1000, 10000), "{:,.0f}")
    ax.set_xlabel("pairs J")
    ax.set_ylabel("relaxation time (sweeps)")
    ax.set_title("(c) On the line of equal probability")
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.36))
    # (d, e) trajectories at coexistence, J = 30
    row = r[r.J == 30].iloc[0]
    ch = C.PartitionChain(C.log_target(R.two_level(30, row.delta)))
    K = ch.kernel()
    Q, _ = C.split_merge(ch)
    Ks = np.asarray(Q.T @ (Q.T @ (Q.T @ K.T))).T
    n = 12000
    nb = ch.parts.max(axis=1) + 1
    sub = gs[1, :2].subgridspec(2, 1, hspace=0.55)
    for i, (A, c, name) in enumerate(((K, BLUE, "(d) Number of levels along 12,000 single-site sweeps, J = 30, on the line"), (Ks, ORANGE, "(e) The same with three split–merge moves per sweep"))):
        z = R.simulate_partition_chain(A / A.sum(axis=1, keepdims=True), ch.pi, n, 1, KernelRNG(40, 2))[0]
        ax = fig.add_subplot(sub[i])
        ax.plot(np.arange(n), nb[z], color=c, lw=0.6)
        ax.set_yticks([1, 2, 3, 4])
        ax.set_ylim(0.6, 4.4)
        ax.set_xlim(0, n)
        ax.set_ylabel("levels")
        ax.set_title(name)
        sw = int(np.sum(np.diff((nb[z] >= 2).astype(int)) != 0))
        ax.text(0.995, 0.93, f"{sw} changes between one and more levels", transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:,.0f}"))
    ax.set_xlabel("sweep")
    # (f) the barrier
    ax = fig.add_subplot(gs[1, 3])
    path = [[0, 0, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1]]
    lab = ["one level", "bin 7\nleaves", "bin 6\nleaves", "two levels"]
    for J, c, m in ((4, AQUA, "^"), (30, BLUE, "o"), (500, VIOLET, "D")):
        rr = r[r.J == J].iloc[0]
        cc = C.PartitionChain(C.log_target(R.two_level(J, rr.delta)))
        ax.plot(range(4), [cc.pi[cc.index(p)] for p in path], m + "-", color=c, ms=6, lw=1.4, label=f"J = {J}")
    ax.set_yscale("log")
    ax.set_xticks(range(4), lab)
    ax.set_xlim(-0.35, 3.35)
    ax.set_ylabel("posterior probability")
    ax.set_title("(f) The barrier between the modes")
    ax.legend(loc="upper center")
    save(fig, "s03_coexistence")


# ============================================================================ s04 error bars, s05 temperature
def s04_error_bars():
    c = csv("chain_clt")
    lab = ["number of states", "bins 3 and 4 share a state"]
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 3.9), gridspec_kw={"wspace": 0.30})
    x = np.linspace(-5, 5, 400)
    ax = axes[0]
    for j, (col, ls) in enumerate(((BLUE, "-"), (ORANGE, "-"))):
        t = npz(f"chain_clt_{j}")["t"]
        step = np.diff(np.unique(np.round(t, 9))).min()                     # the mean of a run is a multiple of 1 / sweeps
        width = step * max(1, round(0.33 / step))                           # so that every bin holds the same number of values
        edges = t.min() - step / 2 + width * np.arange(int(np.ceil((t.max() - t.min() + step) / width)) + 1)
        ax.hist(t, bins=edges, density=True, histtype="step", color=col, lw=1.6, label=f"{lab[j]} (s.d. {t.std():.2f})")
    ax.plot(x, np.exp(-x * x / 2) / np.sqrt(2 * np.pi), color=INK, lw=1, ls="--", label="normal law")
    ax.set_xlabel("(mean of a run − exact mean) / exact standard error")
    ax.set_ylabel("density")
    ax.set_xlim(-5, 5)
    ax.set_ylim(0, 0.62)
    ax.set_title(f"(a) Means of {int(c.chains[0]):,} runs of {int(c.sweeps[0]):,} sweeps")
    ax.legend(loc="upper left", fontsize=8)
    ax = axes[1]
    for j, (col, m) in enumerate(((BLUE, "o"), (ORANGE, "s"))):
        a = npz(f"chain_clt_{j}")["acf_exact"]
        ax.plot(np.arange(a.size), a, m + "-", color=col, ms=4, lw=1.2, label=f"{lab[j]}: time {c.iat_exact[j]:.2f}")
    ax.set_xlabel("lag (sweeps)")
    ax.set_ylabel("autocorrelation")
    ax.set_xlim(-0.5, 25)
    ax.set_title("(b) Exact autocorrelation and its integral")
    ax.legend(loc="upper right", fontsize=8, handlelength=1.4)
    ax = axes[2]
    for j, col in enumerate((BLUE, ORANGE)):
        t = npz(f"chain_clt_{j}")["tau"]
        ax.hist(t, bins=np.linspace(0, 12, 73), density=True, histtype="step", color=col, lw=1.6)
        ax.axvline(c.iat_exact[j], color=col, lw=1.2, ls="--")
    ax.set_xlabel("autocorrelation time estimated from one run")
    ax.set_ylabel("density")
    ax.set_title("(c) What one run tells about its own error")
    ax.text(0.98, 0.95, "dashed: exact value\n\n95 % intervals cover\n" + f"blue: {100 * c.coverage_95[0]:.1f} %\norange: {100 * c.coverage_95[1]:.1f} %",
            transform=ax.transAxes, ha="right", va="top", fontsize=8.5, color=INK2)
    save(fig, "s04_error_bars")


def s05_temperature():
    d, q = csv("chain_temperature"), csv("chain_annealing")
    fig, axes = plt.subplots(2, 2, figsize=(12.6, 7.8), gridspec_kw={"wspace": 0.24, "hspace": 0.38})
    for (n, g), c in zip(d.groupby("problem", sort=False), (ORANGE, BLUE)):
        axes[0, 0].plot(g.power, g.effective_partitions, color=c, lw=1.8, label=n)
        ok = (g.t_relax > 0) & (g.t_relax < 1e8)
        axes[0, 1].plot(g.power[ok], g.t_relax[ok], color=c, lw=1.8, label=n)
    for ax in axes[0]:
        ax.set_xscale("log", base=2)
        ax.set_xticks([2.0 ** k for k in (-6, -4, -2, 0, 2, 4, 6)], ["1/64", "1/16", "1/4", "1", "4", "16", "64"])
        ax.axvline(1, color=INK2, lw=0.9, ls="--")
        ax.set_xlabel("power b of the likelihood (inverse temperature)")
        ax.set_yscale("log")
    logticks(axes[0, 0], "y", (1, 3, 10, 30, 100))
    axes[0, 0].set_ylim(0.85, 130)
    axes[0, 0].text(1.12, 78, "posterior", fontsize=8.5, color=INK2)
    axes[0, 0].set_ylabel("effective number of partitions")
    axes[0, 0].set_title("(a) From the prior to a single configuration")
    axes[0, 0].legend(loc="lower left")
    axes[0, 1].set_ylim(0.8, 1e6)
    logticks(axes[0, 1], "y", (1, 10, 100, 1000, 10000, 100000, 1000000), "{:,.0f}")
    axes[0, 1].set_ylabel("relaxation time (sweeps)")
    axes[0, 1].set_title("(b) Cooling freezes the chain where there are several maxima")
    for ax, (n, g), t in zip(axes[1], [(n, g) for n, g in q.groupby("problem", sort=False)][:2],
                             ("(c) S3, J = 2: four local maxima, low barriers", "(d) Two levels 0.9 s.d. apart, J = 30: one deep trap")):
        for col, c, m, lab in (("restarts", ORANGE, "s", "coordinate ascent, random restarts"), ("sampler", BLUE, "o", "Gibbs sampler, best state visited"),
                               ("annealing", MAGENTA, "^", "annealing, last state")):
            f = 1 - g[col]
            k = f > 2e-5
            ax.plot(g.sweeps[k], f[k], m + "-", color=c, ms=5, lw=1.5, mec="white", mew=0.5, label=lab)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_ylim(2e-5, 1.4)
        logticks(ax, "x", (1, 3, 10, 30, 100, 300, 1000), "{:,.0f}")
        ax.set_xlabel("sweeps in total")
        ax.set_ylabel("probability of missing the best partition")
        ax.set_title(t)
    axes[1, 1].legend(loc="lower right")
    save(fig, "s05_temperature")


# ============================================================================ s06 escape from one state
def _pattern_text(p: str) -> str:
    """'0012' -> '12|3|4': which of the four true states share a sampled state."""
    groups: dict = {}
    for i, c in enumerate(p):
        groups.setdefault(c, []).append(str(i + 1))
    return "|".join("".join(g) for g in groups.values())


def s06_escape():
    d, j = csv("escape"), pd.read_csv(RES / "escape_jumps.csv", dtype={"pattern": str})
    order = ["sticky", "blocked", "annealed", "direct", "single-site", "beam", "tempering, 7 replicas", "tempering, 4 replicas"]
    names = {**SAMPLER_NAME, "annealed": "blocked, annealed", "tempering, 4 replicas": "blocked, 4 tempered replicas",
             "tempering, 7 replicas": "blocked, 7 tempered replicas"}
    fig = plt.figure(figsize=(12.6, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[0.86, 1.0], hspace=0.38, wspace=0.42, width_ratios=[1.12, 1.0])
    ax = fig.add_subplot(gs[0, 0])
    caps = d.groupby("sampler").sweeps.max()
    for a in order[:6]:
        g = d[d.sampler == a]
        survival(ax, g.sweeps, g.solved, cap=caps[a], color=SAMPLER_COL[a], lw=1.8, label=names[a], ls="--" if a == "annealed" else "-")
    ax.set_xscale("log")
    logticks(ax, "x", (1, 10, 100, 1000, 10000), "{:,.0f}")
    ax.set_xlim(3, 12000)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("sweeps from the one-state start")
    ax.set_ylabel("share of chains still in a wrong mode")
    ax.set_title("(a) Escape times: four states merged into one at the start")
    ax.legend(loc="lower left", fontsize=8)
    ax = fig.add_subplot(gs[0, 1])
    for i, a in enumerate(order):
        g = d[d.sampler == a]
        t = np.where(g.solved, g.seconds, np.inf)
        q = np.quantile(t, [0.25, 0.5, 0.75], method="nearest")
        q = np.minimum(q, 1e3)
        ax.plot(q[[0, 2]], [i, i], color=SAMPLER_COL[a], lw=2.4, solid_capstyle="round")
        ax.plot(q[1], i, SAMPLER_MARK[a], color=SAMPLER_COL[a], ms=8, mec="white", mew=0.8)
        ax.text(1.02, i, f"{100 * g.solved.mean():.0f} %", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.text(1.02, -0.95, "solved", transform=ax.get_yaxis_transform(), fontsize=8.5, color=INK2, va="center")
    ax.set_yticks(range(len(order)), [names[a] for a in order])
    ax.set_ylim(len(order) - 0.4, -0.6)
    ax.set_xscale("log")
    logticks(ax, "x", (0.01, 0.03, 0.1, 0.3, 1, 3, 10))
    ax.set_xlim(0.008, 12)
    ax.set_xlabel("seconds until the four states are found (median, quartiles)")
    ax.set_title("(b) The same in computing time")
    # (c) one chain as a picture: position in the first sequence x sweep, colour = mean of the sampled state
    import run_stochastic as R
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    from dwt_hdphmm.stochastic.samplers import gibbs
    obs, zt, prior, _, _ = R.ladder_problems()["four states"]
    b = d[(d.sampler == "blocked") & d.solved]
    c = int(b.chain.iloc[(b.sweeps - b.sweeps.median()).abs().argsort().iloc[0]])                 # the chain of median length
    T, n = int(1.35 * b.sweeps.median()), 300
    run = gibbs(obs, "blocked", 12, prior, T, 0, 1, KernelRNG(6, R.stream(0, c // 1000, c % 1000)), init="one", z_true=zt)
    Z = np.take_along_axis(run.theta.mu, run.z[:, :n], axis=1).T
    lower = gs[1, :].subgridspec(1, 3, width_ratios=[0.05, 1.42, 1.0], wspace=0.0)
    ax = fig.add_subplot(lower[1])
    im = ax.imshow(Z, aspect="auto", cmap=DIVERGING, vmin=-5, vmax=5, interpolation="nearest", extent=(0.5, T + 0.5, n, 0))
    ax.grid(False)
    m = run.merges
    cut = np.r_[0, np.flatnonzero(m[1:] != m[:-1]) + 1, T]
    for a, e in zip(cut[:-1], cut[1:]):
        if a:
            ax.axvline(a + 0.5, color=INK, lw=1.1)
        if e - a > 6:
            ax.text((a + e) / 2 + 0.5, -5, _pattern_text(f"{int(m[a]):04d}"), ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
    ax.text(1.0, -5, "1234", ha="center", va="bottom", fontsize=9, color=INK, fontweight="bold")
    ax.set_xlabel(f"sweep of chain {c}")
    ax.set_yticks([])
    ax.set_title("(c) The states of 300 observations, sweep by sweep", pad=18)
    tr = fig.add_subplot(lower[0])
    tr.imshow(np.array([obs.y[zt == q].mean() for q in range(4)])[zt[:n]][:, None], aspect="auto", cmap=DIVERGING, vmin=-5, vmax=5, extent=(0, 1, n, 0))
    tr.set_xticks([0.5], ["truth"])
    tr.set_ylabel("position in the sequence")
    tr.grid(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.035, pad=0.015)
    cb.set_label("mean of the state", fontsize=8.5)
    # (d) how long the arrangements last
    ax = fig.add_subplot(lower[2])
    box = ax.get_position()
    ax.set_position([box.x0 + 0.10, box.y0, box.width - 0.10, box.height])
    for (samp, col), (pat, ls) in ((a, b) for a in (("blocked", BLUE), ("sticky", AQUA)) for b in (("0010", ":"), ("0012", "-"))):
        g = j[(j.sampler == samp) & (j.pattern == pat)].groupby("chain").sweeps.sum()
        x = np.sort(g.to_numpy())
        ax.step(np.r_[0, x], 1 - np.arange(x.size + 1) / x.size, where="post", color=col, ls=ls, lw=1.8, label=f"{SAMPLER_NAME[samp]}, {_pattern_text(pat)}: mean {x.mean():.0f}")
        if (samp, pat) == ("blocked", "0012"):
            t = np.linspace(0, 700, 50)
            ax.plot(t, np.exp(-t / x.mean()), color=INK2, lw=1, ls="--", label=f"exponential law, mean {x.mean():.0f}")
    ax.set_yscale("log")
    logticks(ax, "y", (0.01, 0.03, 0.1, 0.3, 1), "{:g}")
    ax.set_ylim(0.004, 1.15)
    ax.set_xlim(0, 620)
    ax.set_xlabel("sweeps spent in the arrangement")
    ax.set_ylabel("share of the chains longer in it")
    ax.set_title("(d) How long the arrangements last", pad=18)
    ax.legend(loc="upper right", fontsize=8)
    save(fig, "s06_escape")


# ============================================================================ s07 EM rate and Gibbs autocorrelation
STAY_COL = {0.5: ORANGE, 0.9: AQUA, 0.98: BLUE}
STAY_MARK = {0.5: "s", 0.9: "^", 0.98: "o"}


def s07_rates():
    d = csv("em_gibbs_rates")
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.2), gridspec_kw={"wspace": 0.30})
    ax = axes[0]
    ax.plot([0, 1], [0, 1], color=INK2, lw=0.9)
    for st, g in d.groupby("stay"):
        for k in range(1, 6):
            ax.plot(g[f"em_{k}"], g[f"gibbs_{k}"], STAY_MARK[st], color=STAY_COL[st], ms=6.5 if k == 1 else 4, mec="white", mew=0.5,
                    alpha=1.0 if k == 1 else 0.65, label=f"self-transition {st:g}" if k == 1 else None)
    ax.set_xlim(-0.03, 1.03)
    ax.set_ylim(-0.03, 1.03)
    ax.set_xlabel("eigenvalue of the EM rate matrix")
    ax.set_ylabel("eigenvalue of the lag-one matrix of Gibbs")
    ax.set_title("(a) Five eigenvalues of 24 problems\n(large marks: the leading one)")
    ax.legend(loc="lower right")
    ax = axes[1]
    for st, g in d.groupby("stay"):
        g = g.sort_values("separation")
        ax.plot(g.separation, g.em_1, color=STAY_COL[st], lw=1.6)
        ax.errorbar(g.separation, g.gibbs_1, 1.96 * g.gibbs_1_se, fmt=STAY_MARK[st], color=STAY_COL[st], ms=6, mec="white", mew=0.5, elinewidth=1.2)
    ax.set_xlabel("distance of the two states (s.d.)")
    ax.set_ylabel("fraction of missing information")
    ax.set_ylim(0, 1.03)
    ax.set_title("(b) One number for both algorithms")
    ax.legend(handles=[Line2D([], [], color=INK2, lw=1.6, label="EM: contraction per iteration"),
                       Line2D([], [], color=INK2, marker="o", lw=0, label="Gibbs: slowest lag-one autocorrelation, 95 % interval")],
              loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=8.5)
    ax = axes[2]
    top = 3000.0
    for st, g in d.groupby("stay"):
        g = g.sort_values("separation")
        ax.plot(g.separation, np.minimum(g.em_iterations_per_digit, top), color=STAY_COL[st], lw=1.6, ls="--")
        far = g[g.em_iterations_per_digit > top]
        if len(far):
            ax.plot(far.separation, np.full(len(far), top), "^", color=STAY_COL[st], ms=7, clip_on=False, zorder=5)
        ax.plot(g.separation, (1 + g.gibbs_1) / (1 - g.gibbs_1), STAY_MARK[st] + "-", color=STAY_COL[st], ms=5.5, lw=1.4, mec="white", mew=0.5,
                label=f"self-transition {st:g}")
    ax.set_yscale("log")
    logticks(ax, "y", (1, 3, 10, 30, 100, 300, 1000), "{:,.0f}")
    ax.set_ylim(0.8, top)
    ax.set_xlabel("distance of the two states (s.d.)")
    ax.set_ylabel("passes over the data")
    ax.set_title("(c) The price of overlapping states")
    ax.legend(handles=[Line2D([], [], color=INK2, lw=1.6, ls="--", label="EM: passes per decimal digit"),
                       Line2D([], [], color=INK2, marker="o", lw=1.4, label="Gibbs: sweeps per independent draw"),
                       Line2D([], [], color=INK2, marker="^", lw=0, ms=7, label="EM: above 3,000 or no convergence")],
              loc="upper center", bbox_to_anchor=(0.45, -0.13), fontsize=8.5)
    save(fig, "s07_rates")


# ============================================================================ s08 the ladder EM - stochastic EM - Gibbs
LADDER = [("hard EM", "#8a5a00", "D"), ("EM", ORANGE, "o"), ("stochastic EM", MAGENTA, "^"), ("Gibbs, same K", VIOLET, "s"), ("Gibbs, HDP", BLUE, "P")]


def s08_ladder():
    d, z = csv("ladder"), npz("ladder_traces")
    fig = plt.figure(figsize=(12.6, 7.8))
    left, right = fig.add_gridspec(2, 2, wspace=0.62, hspace=0.42, width_ratios=[1.3, 0.72], right=0.485), fig.add_gridspec(2, 2, wspace=0.34, hspace=0.42, left=0.56)
    for i, prob in enumerate(("four states", "eight states")):
        g = d[d.problem == prob]
        n = g.start.nunique()
        ax = fig.add_subplot(left[i, 0])
        for a, c, m in LADDER:
            q = g[g.algorithm == a]
            t = np.sort(q.first_solved[q.first_solved > 0])
            ax.step(np.r_[1, t, 2000], np.r_[0, np.arange(1, t.size + 1), t.size] / n, where="post", color=c, lw=1.8, label=a)
        ax.set_xscale("log")
        logticks(ax, "x", (1, 10, 100, 1000), "{:,.0f}")
        ax.set_xlim(1, 2000)
        ax.set_ylim(0, 1.03)
        ax.set_xlabel("passes over the data")
        ax.set_ylabel("share of starts solved")
        ax.set_title(f"({'ae'[i]}) {prob[0].upper() + prob[1:]}: {n} random starts")
        if i == 0:
            ax.legend(loc="lower right", fontsize=8)
        ax = fig.add_subplot(left[i, 1])
        for r, (a, c, m) in enumerate(LADDER):
            q = g[g.algorithm == a]
            k = int(q.solved_at_end.sum())
            lo, hi = wilson(k, n)
            ax.text(4, r, f"{100 * k / n:.1f}", va="center", fontsize=8.5, color=INK2)
            ax.plot([100 * lo, 100 * hi], [r, r], color=c, lw=2.2, solid_capstyle="round")
            ax.plot(100 * k / n, r, m, color=c, ms=7.5, mec="white", mew=0.7)
        ax.set_yticks(range(5), [a for a, _, _ in LADDER])
        ax.set_ylim(4.5, -0.5)
        ax.set_xlim(0, 104)
        ax.set_xlabel("solved at the end (%)")
        ax.set_title(f"({'bf'[i]}) With 95 % interval")
        for k, (a, lett) in enumerate((("EM", "cg"[i]), ("Gibbs, HDP", "dh"[i]))):
            ax = fig.add_subplot(right[i, k])
            E = 100 * z[f"{prob}|{a}|errors"]
            c = dict((x, y) for x, y, _ in LADDER)[a]
            for e in E:
                ax.plot(np.arange(1, e.size + 1), np.maximum(e, 0.1), color=c, lw=0.8, alpha=0.45)
            ax.set_xscale("log")
            ax.set_yscale("log")
            logticks(ax, "x", (1, 10, 100), "{:,.0f}")
            logticks(ax, "y", (0.3, 1, 3, 10, 30))
            ax.set_ylim(0.25, 80)
            ax.set_xlim(1, 400)
            ax.set_xlabel("pass")
            ax.set_ylabel("segmentation error (%)")
            ax.set_title(f"({lett}) {a}: 40 paths")
    save(fig, "s08_ladder")


# ============================================================================ s09 the twelve processes
STATE_COLS = [BLUE, ORANGE, AQUA, VIOLET, YELLOW, MAGENTA, GREEN, RED, "#5f8f86", "#8a5a00", INK2, "#0e3d7e"]


def s09_processes():
    from dwt_hdphmm.stochastic import processes as P
    z, t = npz("process_traces"), csv("process_truth")
    keys = [k for k in P.PROCESSES if f"{k}|Y" in z.files]
    fig = plt.figure(figsize=(12.6, 1.95 * ((len(keys) + 1) // 2) + 0.4))
    gs = fig.add_gridspec((len(keys) + 1) // 2, 2, hspace=0.62, wspace=0.14)
    for i, k in enumerate(keys):
        sub = gs[i // 2, i % 2].subgridspec(1, 2, width_ratios=[4.2, 1], wspace=0.20)
        ax = fig.add_subplot(sub[0])
        Y, Z = z[f"{k}|Y"], z[f"{k}|Z"]
        if Y.shape[1] < 300:                                           # short sequences one after another
            y, s = Y[:3].ravel(), Z[:3].ravel()
            for c in (Y.shape[1], 2 * Y.shape[1]):
                ax.axvline(c, color=INK2, lw=0.8, ls=":")
        else:
            y, s = Y[0, :300], Z[0, :300]
            if k == "drift":
                y, s = Y[0], Z[0]
        used = np.unique(Z)
        rank = {v: r for r, v in enumerate(used[np.argsort([Y[Z == v].mean() for v in used])])}
        ax.plot(np.arange(y.size), y, color=AXIS, lw=0.5, zorder=1)
        ax.scatter(np.arange(y.size), y, s=6 if y.size <= 300 else 4, color=[STATE_COLS[rank[v] % 12] for v in s], zorder=2, lw=0)
        p = P.make(k, P.KernelRNG(0)) if k in P.RANDOM else P.make(k)
        be = t[t.process == k].bayes_error.mean()
        ax.set_title(f"({chr(97 + i)}) {p.label}: best possible error {100 * be:.1f} %", fontsize=9.5)
        ax.set_xlim(-2, y.size + 1)
        ax.tick_params(labelsize=7.5)
        if i >= len(keys) - 2:
            ax.set_xlabel("time")
        ax = fig.add_subplot(sub[1])
        a = P.sample_acf(Y, 40)
        ax.vlines(range(41), 0, a, color="#84b9f3", lw=1.1)
        if f"{k}|acf" in z.files:
            ax.plot(range(41), z[f"{k}|acf"], color=INK, lw=1.2)
        ax.axhline(0, color=AXIS, lw=0.8)
        ax.set_ylim(-0.75, 1.05)
        ax.set_yticks([-0.5, 0, 0.5, 1])
        ax.set_xticks([0, 20, 40])
        ax.tick_params(labelsize=7.5)
        if i < 2:
            ax.set_title("autocorrelation", fontsize=8.5, color=INK2)
        if i >= len(keys) - 2:
            ax.set_xlabel("lag")
    save(fig, "s09_processes")


# ============================================================================ s10 losses, s11 anatomy
LEARNER_ORDER = ["Gibbs, true K", "Gibbs, HDP blocked", "Gibbs, sticky HDP", "Gibbs, HDP single-site", "Gibbs, direct assignment", "Gibbs, beam",
                 "Gibbs, 20 states", "EM, true K", "stochastic EM, true K", "EM + BIC", "hard EM + ICL", "EM, 20 states"]
SHORT = {"Gibbs, true K": "true K", "Gibbs, HDP blocked": "HDP\nblocked", "Gibbs, sticky HDP": "sticky\nHDP", "Gibbs, HDP single-site": "HDP\nsingle-site",
         "Gibbs, direct assignment": "direct\nassignm.", "Gibbs, beam": "beam", "Gibbs, 20 states": "20 states\nDirichlet", "EM, true K": "true K",
         "stochastic EM, true K": "stochastic\ntrue K", "EM + BIC": "BIC", "hard EM + ICL": "hard EM\nICL", "EM, 20 states": "20 states"}


def _process_order(d):
    from dwt_hdphmm.stochastic import processes as P
    return [k for k in P.PROCESSES if k in set(d.process)]


PROC_NAME = {"persistent": "persistent", "switching": "fast switching", "cyclic": "cyclic, two alike", "rare": "rare state", "overlap": "overlapping states",
             "many": "eight states", "transient": "left to right", "drift": "drifting transitions", "semimarkov": "semi-Markov dwell times",
             "heavytail": "heavy-tailed noise", "arnoise": "autocorrelated noise", "hdp": "drawn from the HDP"}


def s10_losses():
    c = csv("processes_smoothing")
    d = pd.concat([csv("processes"), c[c.learner.isin(["EM, true K, counts + 1", "EM + BIC, counts + 1"])]])
    keys = _process_order(csv("processes"))
    cols = ["Gibbs, true K", "Gibbs, HDP blocked", "Gibbs, sticky HDP", "Gibbs, HDP single-site", "Gibbs, direct assignment", "Gibbs, beam", "Gibbs, 20 states",
            "EM, true K", "EM, true K, counts + 1", "stochastic EM, true K", "EM + BIC", "EM + BIC, counts + 1", "hard EM + ICL", "EM, 20 states"]
    M = d.pivot_table(index="process", columns="learner", values="excess_loss").loc[keys, cols].to_numpy()
    fig = plt.figure(figsize=(12.6, 6.6))
    gs = fig.add_gridspec(1, 2, width_ratios=[2.75, 1], wspace=0.05)
    ax = fig.add_subplot(gs[0])
    heat(ax, M, LogNorm(2, 250), SEQ_BLUE, fmt=lambda v: f"{v:.1f}" if v < 9.95 else f"{v:.0f}", fs=8.5, yt=[PROC_NAME[k] for k in keys])
    for i in range(M.shape[0]):
        j = int(np.argmin(M[i]))
        ax.add_patch(Rectangle((j - 0.47, i - 0.46), 0.94, 0.92, fill=False, ec=ORANGE, lw=2))
    ax.axvline(6.5, color="white", lw=6)
    ax.set_xticks(range(len(cols)), [{**SHORT, "EM, true K, counts + 1": "true K\n+ 1", "EM + BIC, counts + 1": "BIC\n+ 1", "Gibbs, HDP single-site": "single-\nsite", "Gibbs, direct assignment": "direct",
                                            "Gibbs, 20 states": "20\nstates", "EM, 20 states": "20\nstates"}[a] for a in cols], fontsize=7.8)
    ax.xaxis.tick_top()
    ax.text(3, 1.085, "Gibbs sampling, 100 draws averaged", ha="center", fontsize=9.5, color=INK, transform=ax.get_xaxis_transform())
    ax.text(10, 1.085, "EM family, best of 10 starts", ha="center", fontsize=9.5, color=INK, transform=ax.get_xaxis_transform())
    ax.text(-0.5, -0.025, "Excess predictive loss (mnat per observation, 0 = the true process); orange: smallest of the row; + 1: one pseudo-count", fontsize=8.2,
            color=INK2, va="top", transform=ax.get_xaxis_transform())
    ax2 = fig.add_subplot(gs[1])
    w = d.pivot_table(index=["process", "rep"], columns="learner", values="excess_loss")
    pairs = (("EM + BIC", "Gibbs, HDP blocked", BLUE, "o", -0.18), ("EM, true K", "Gibbs, true K", VIOLET, "s", 0.18))
    for i, k in enumerate(keys):
        q = w.loc[k]
        for a, b, c, m, off in pairs:
            x = (q[a] - q[b]).to_numpy()
            ax2.plot(x.mean(), i + off, m, mfc="white", mec=c, ms=5.5, mew=1.2, zorder=2)
            x = (q[a + ", counts + 1"] - q[b]).to_numpy()
            h = ci95(x)
            ax2.plot([x.mean() - h, x.mean() + h], [i + off] * 2, color=c, lw=2, solid_capstyle="round", zorder=3)
            ax2.plot(x.mean(), i + off, m, color=c, ms=6, mec="white", mew=0.6, zorder=4)
    ax2.axvline(0, color=INK2, lw=1)
    ax2.set_ylim(M.shape[0] - 0.5, -0.5)
    ax2.set_yticks(range(M.shape[0]), [""] * M.shape[0])
    ax2.tick_params(axis="y", length=0)
    ax2.set_xscale("symlog", linthresh=10)
    ax2.set_xticks([-30, -10, 0, 10, 30, 100], ["−30", "−10", "0", "10", "30", "100"])
    ax2.xaxis.set_minor_locator(NullLocator())
    ax2.set_xlabel("loss of EM − loss of Gibbs (mnat, 95 % interval)")
    ax2.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="EM + BIC, counts + 1 − HDP blocked"),
                        Line2D([], [], color=VIOLET, marker="s", label="true K for both, EM with counts + 1"),
                        Line2D([], [], color=INK2, marker="o", mfc="white", lw=0, label="open: EM as maximum likelihood")],
               loc="lower center", bbox_to_anchor=(0.5, 1.0), fontsize=8.2)
    save(fig, "s10_losses")


def s11_anatomy():
    d, tr = csv("processes"), csv("process_truth")
    keys = _process_order(d)
    fig = plt.figure(figsize=(12.6, 11.2))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.52)
    below = dict(loc="upper center", bbox_to_anchor=(0.42, -0.105), fontsize=8.5, columnspacing=1.2, handletextpad=0.4)
    # (a) one draw, the mode, the average
    ax = fig.add_subplot(gs[0, 0])
    w = d.pivot_table(index="process", columns="learner", values=["excess_loss", "excess_loss_one_set"])
    plus = csv("processes_smoothing").pivot_table(index="process", columns="learner", values="excess_loss")["EM, true K, counts + 1"]
    for i, k in enumerate(keys):
        one, avg, em = w["excess_loss_one_set"]["Gibbs, true K"][k], w["excess_loss"]["Gibbs, true K"][k], w["excess_loss"]["EM, true K"][k]
        ax.annotate("", xy=(avg, i), xytext=(one, i), arrowprops=dict(arrowstyle="-|>", color=VIOLET, lw=1.6, shrinkA=4, shrinkB=4))
        ax.plot(one, i, "s", mfc="white", mec=VIOLET, ms=7, mew=1.5)
        ax.plot(avg, i, "s", color=VIOLET, ms=7)
        ax.plot(em, i - 0.2, "o", color=YELLOW, ms=7, mec=INK, mew=0.6)
        ax.plot(plus[k], i + 0.2, "D", color=ORANGE, ms=6, mec=INK, mew=0.6)
    ax.set_xscale("log")
    logticks(ax, "x", (3, 10, 30, 100))
    ax.set_yticks(range(len(keys)), [PROC_NAME[k] for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlabel("excess loss (mnat per observation)")
    ax.set_title("(a) One draw, the average and two modes (true K for all)")
    ax.legend(handles=[Line2D([], [], marker="s", mfc="white", mec=VIOLET, lw=0, ms=7, mew=1.5, label="one Gibbs draw"),
                       Line2D([], [], marker="s", color=VIOLET, lw=0, ms=7, label="average of 100 draws"),
                       Line2D([], [], marker="o", color=YELLOW, mec=INK, mew=0.6, lw=0, ms=7, label="EM, maximum likelihood"),
                       Line2D([], [], marker="D", color=ORANGE, mec=INK, mew=0.6, lw=0, ms=6, label="EM, counts + 1")], ncols=2, **below)
    # (b) number of states
    ax = fig.add_subplot(gs[0, 1])
    s = d.pivot_table(index="process", columns="learner", values="states")
    true = tr.groupby("process").states_in_data.mean()
    for i, k in enumerate(keys):
        ax.plot([true[k]] * 2, [i - 0.36, i + 0.36], color=INK, lw=2)
        for a, off in (("Gibbs, HDP blocked", -0.2), ("Gibbs, sticky HDP", -0.07), ("EM + BIC", 0.07), ("hard EM + ICL", 0.2)):
            ax.plot(s[a][k], i + off, MARK[a], color=COL[a], ms=6.5, mec="white", mew=0.6)
    ax.set_yticks(range(len(keys)), [PROC_NAME[k] for k in keys])
    ax.set_ylim(len(keys) - 0.5, -0.5)
    ax.set_xlabel("states that hold at least 1 % of the data (mean of 20 data sets)")
    ax.set_title("(b) Number of states")
    ax.legend(handles=[Line2D([], [], color=INK, lw=2, label="states in the data")] +
              [Line2D([], [], marker=MARK[a], color=COL[a], lw=0, ms=6.5, label=a) for a in ("Gibbs, HDP blocked", "Gibbs, sticky HDP", "EM + BIC", "hard EM + ICL")],
              ncols=3, **below)
    # (c) autocorrelation of the learned process
    ax = fig.add_subplot(gs[1, 0])
    a = d.pivot_table(index="process", columns="learner", values="acf_rmse")
    kk = [k for k in keys if k in a.index and np.isfinite(a.loc[k]).any()]
    for i, k in enumerate(kk):
        for q, off in (("Gibbs, HDP blocked", -0.2), ("Gibbs, sticky HDP", -0.07), ("EM + BIC", 0.07), ("EM, 20 states", 0.2)):
            ax.plot(a[q][k], i + off, MARK[q], color=COL[q], ms=6.5, mec="white", mew=0.6)
    ax.set_yticks(range(len(kk)), [PROC_NAME[k] for k in kk])
    ax.set_ylim(len(kk) - 0.5, -0.5)
    ax.set_xscale("log")
    logticks(ax, "x", (0.003, 0.01, 0.03, 0.1, 0.3))
    ax.set_xlabel("r.m.s. error of the implied autocorrelation, lags 1–40")
    ax.set_title("(c) Memory of the learned process")
    ax.legend(handles=[Line2D([], [], marker=MARK[q], color=COL[q], lw=0, ms=6.5, label=q) for q in ("Gibbs, HDP blocked", "Gibbs, sticky HDP", "EM + BIC", "EM, 20 states")],
              ncols=4, **below)
    # (d) seconds per independent draw
    ax = fig.add_subplot(gs[1, 1])
    g = d[(d.family == "Gibbs") & (d.learner != "Gibbs, 20 states")].copy()
    g["cost"] = 1000 * g.iat_cloglik * g.seconds / g.passes
    names = ["Gibbs, true K", "Gibbs, HDP blocked", "Gibbs, sticky HDP", "Gibbs, HDP single-site", "Gibbs, direct assignment", "Gibbs, beam"]
    for i, q in enumerate(names):
        x = g[g.learner == q].groupby("process").cost.median()
        ax.plot(x, np.full(x.size, i) + np.linspace(-0.22, 0.22, x.size), MARK[q], color=COL[q], ms=5, mec="white", mew=0.5, alpha=0.9)
        ax.plot([x.median()] * 2, [i - 0.36, i + 0.36], color=INK, lw=2)
    ax.set_yticks(range(len(names)), [n.replace("Gibbs, ", "") for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xscale("log")
    logticks(ax, "x", (0.3, 1, 3, 10, 30, 100, 300))
    ax.set_xlabel("milliseconds per independent draw (one mark per process, line: median)")
    ax.set_title("(d) Efficiency of the samplers")
    save(fig, "s11_anatomy")


# ============================================================================ s12 length, s13 phase, s14 coverage
def s12_length():
    d = csv("length")
    keys = [("persistent", 27 - 4, "(a) Persistent, 4 states"), ("rare", 14, "(b) A rare state"), ("heavytail", None, "(c) Heavy-tailed noise")]
    L = ["Gibbs, true K", "Gibbs, HDP blocked", "Gibbs, 20 states", "EM, true K, counts + 1", "EM + BIC, counts + 1", "EM + BIC", "EM, 20 states"]
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.6), gridspec_kw={"wspace": 0.26, "hspace": 0.34})
    for i, (k, npar, title) in enumerate(keys):
        g = d[d.process == k]
        for r, (col, yl) in enumerate((("excess_loss", "excess loss (mnat per observation)"), ("states", "states in use"))):
            ax = axes[r, i]
            for a in L:
                q = g[g.learner == a].groupby("n")[col]
                m = q.mean()
                if not len(m) or (r == 1 and ("true K" in a or a == "EM + BIC, counts + 1")):
                    continue
                ax.errorbar(m.index, m, q.apply(ci95) if len(g.rep.unique()) > 1 else None, fmt=MARK[a], ls="--" if a == "EM + BIC" and r == 0 else "-", color=COL[a], ms=5, lw=1.4, elinewidth=1,
                            mec="white", mew=0.5, label=a)
            ax.set_xscale("log")
            logticks(ax, "x", (100, 200, 500, 1000, 2000, 5000, 10000), "{:,.0f}")
            ax.tick_params(axis="x", labelsize=7.8)
            if r == 0:
                ax.set_yscale("log")
                logticks(ax, "y", (0.3, 1, 3, 10, 30, 100, 300, 1000), "{:,g}")
                ax.set_title(title)
                if npar:
                    x = np.array([100, 10000.0])
                    ax.plot(x, 1000 * npar / (2 * x), color=INK2, lw=1, ls="--")
                    ax.text(6500, 1000 * npar / (2 * 6500) * 0.52, "p / 2n", fontsize=8.5, color=INK2, ha="right")
            else:
                ax.set_xlabel("observations n")
                kt = {"persistent": 4, "rare": 3, "heavytail": 3}[k]
                ax.axhline(kt, color=INK, lw=1.2)
                ax.set_ylim(0, 21)
                ax.set_yticks(range(0, 21, 5))
            if i == 0:
                ax.set_ylabel(yl)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center", ncols=7, bbox_to_anchor=(0.5, -0.02), fontsize=8.5)
    save(fig, "s12_length")


def s13_phase():
    d = csv("phase")
    st, sp = np.sort(d.stay.unique()), np.sort(d.separation.unique())
    piv = lambda q, col: q.pivot_table(index="stay", columns="separation", values=col).loc[st[::-1], sp].to_numpy()
    g = {a: d[d.learner == a] for a in d.learner.unique()}
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 8.0), gridspec_kw={"wspace": 0.22, "hspace": 0.36})
    xt, yt = [f"{v:g}" for v in sp], ["1/3" if abs(v - 1 / 3) < 1e-3 else f"{v:g}" for v in st[::-1]]
    kw = dict(xt=xt, yt=yt, fs=8.5)
    heat(axes[0, 0], 100 * piv(g["EM, true K"], "bayes_error"), LogNorm(0.1, 70), SEQ_BLUE, fmt=lambda v: f"{v:.1f}" if v < 9.95 else f"{v:.0f}", **kw)
    axes[0, 0].set_title("(a) Smallest possible error of the states (%)")
    div = TwoSlopeNorm(3, 1, 6)
    heat(axes[0, 1], piv(g["Gibbs, HDP blocked"], "states"), div, DIVERGING, fmt="{:.1f}", **kw)
    axes[0, 1].set_title("(b) States found by the HDP sampler (truth: 3)")
    heat(axes[0, 2], piv(g["EM + BIC, counts + 1"], "states"), div, DIVERGING, fmt="{:.1f}", **kw)
    axes[0, 2].set_title("(c) States found by EM + BIC (truth: 3)")
    n2 = LogNorm(1, 40)
    heat(axes[1, 0], piv(g["Gibbs, HDP blocked"], "excess_loss"), n2, SEQ_BLUE, fmt="{:.1f}", **kw)
    axes[1, 0].set_title("(d) Excess loss of the HDP sampler (mnat)")
    heat(axes[1, 1], piv(g["EM + BIC, counts + 1"], "excess_loss"), n2, SEQ_BLUE, fmt="{:.1f}", **kw)
    axes[1, 1].set_title("(e) Excess loss of EM + BIC, counts + 1 (mnat)")
    w = d.pivot_table(index=["stay", "separation", "rep"], columns="learner", values="excess_loss")
    diff = (w["EM + BIC, counts + 1"] - w["Gibbs, HDP blocked"]).reset_index(name="diff")
    m = piv(diff, "diff")
    h = diff.groupby(["stay", "separation"])["diff"].apply(ci95).unstack().loc[st[::-1], sp].to_numpy()
    heat(axes[1, 2], m, TwoSlopeNorm(0, -10, 10), DIVERGING, fmt=lambda v: f"{v:+.1f}".replace("-", "−"), **kw)
    for i in range(m.shape[0]):
        for j in range(m.shape[1]):
            if np.isfinite(h[i, j]) and abs(m[i, j]) > h[i, j]:
                axes[1, 2].add_patch(Rectangle((j - 0.46, i - 0.45), 0.92, 0.90, fill=False, ec=INK, lw=1.1))
    axes[1, 2].set_title("(f) EM + BIC, counts + 1 − HDP (mnat);\nframed: 95 % interval excludes 0")
    for ax in axes[1]:
        ax.set_xlabel("distance of neighbouring states (s.d.)")
    for ax in axes[:, 0]:
        ax.set_ylabel("self-transition probability")
    save(fig, "s13_phase")


def s14_coverage():
    d = csv("coverage")
    procs, groups = list(dict.fromkeys(d.process)), ["mean", "log sd", "logit stay"]
    title = {"mean": "state means", "log sd": "state spreads", "logit stay": "self-transitions"}
    fig, axes = plt.subplots(2, 3, figsize=(12.6, 7.8), gridspec_kw={"wspace": 0.24, "hspace": 0.56})
    for i, p in enumerate(procs):
        ax = axes[0, i]
        for m, c, mk, off in (("Gibbs, credible interval", BLUE, "o", 0.94), ("EM, Wald interval", ORANGE, "s", 1.06)):
            for g, ls in zip(groups, ("-", "--", ":")):
                q = d[(d.process == p) & (d.method == m) & (d.group == g)].groupby("n").covered
                n, r = q.size(), q.mean()
                lo, hi = wilson(r * n, n)
                ax.errorbar(r.index * off, 100 * r, [100 * (r - lo), 100 * (hi - r)], fmt=mk, ls=ls, color=c, ms=5, lw=1.4, elinewidth=1, mec="white", mew=0.5)
        q = 100 * d[d.process == p].groupby(["n", "rep"]).em_inside.first().groupby("n").mean()
        ax.plot(q.index, q, "x-", color=GRAY_SERIES, ms=5.5, lw=1.1, zorder=1)
        ax.axhline(90, color=INK, lw=1)
        ax.set_xscale("log")
        logticks(ax, "x", (200, 500, 2000), "{:,.0f}")
        ax.set_ylim(-3, 103)
        ax.set_title(f"({'abc'[i]}) {PROC_NAME[p][0].upper() + PROC_NAME[p][1:]}")
        ax.set_xlabel("observations n")
        if i == 0:
            ax.set_ylabel("true value inside the 90 % interval (%)")
    fig.legend(handles=[Line2D([], [], color=BLUE, marker="o", label="Gibbs: credible interval"), Line2D([], [], color=ORANGE, marker="s", label="EM: Wald interval"),
                        Line2D([], [], color=INK2, ls="-", label="means"), Line2D([], [], color=INK2, ls="--", label="spreads"),
                        Line2D([], [], color=INK2, ls=":", label="self-transitions"),
                        Line2D([], [], color=GRAY_SERIES, marker="x", label="EM: fits without a transition at zero")], loc="center", bbox_to_anchor=(0.5, 0.497), fontsize=8.5, ncols=6)
    for i, g in enumerate(groups):                                     # widths
        ax = axes[1, i]
        for p, c in zip(procs, (AQUA, RED, VIOLET)):
            for m, mk, ls, off in (("Gibbs, credible interval", "o", "-", 0.96), ("EM, Wald interval", "s", "--", 1.04)):
                q = d[(d.process == p) & (d.method == m) & (d.group == g)].groupby("n").width.median()
                ax.plot(q.index * off, q, mk, ls=ls, color=c, ms=5, lw=1.4, mec="white", mew=0.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        logticks(ax, "x", (200, 500, 2000), "{:,.0f}")
        logticks(ax, "y", (0.1, 0.2, 0.5, 1, 2, 5, 10))
        ax.set_title(f"({'def'[i]}) Median width: {title[g]}")
        ax.set_xlabel("observations n")
    fig.legend(handles=[Line2D([], [], color=c, lw=2, label=PROC_NAME[p]) for p, c in zip(procs, (AQUA, RED, VIOLET))] +
               [Line2D([], [], color=INK2, marker="o", label="Gibbs"), Line2D([], [], color=INK2, marker="s", ls="--", label="EM")],
               loc="lower center", bbox_to_anchor=(0.5, -0.005), fontsize=9, ncols=5)
    save(fig, "s14_coverage")


# ============================================================================ chapter 18
TREE_LEARN = [("chains, Gibbs", "#7fb2ee", "v", "--"), ("tree, Gibbs", BLUE, "o", "-"), ("chains, EM + BIC", "#f7b08b", "^", "--"), ("tree, EM + BIC", ORANGE, "s", "-"),
              ("chains, EM two states", "#d9c27a", "<", "--"), ("tree, EM two states", YELLOW, "D", "-")]
STATE_MAP = ["#cfe2f9", "#f2a600", "#c0282a"]


def bare(ax, title=None, fs=9.5):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for q in ax.spines.values():
        q.set_visible(False)
    if title:
        ax.set_title(title, fontsize=fs)


def s15_tree_example():
    from matplotlib.colors import ListedColormap
    z = npz("tree_example")
    X, Y = z["X"], z["Y"]
    fig = plt.figure(figsize=(12.6, 8.8))
    gs = fig.add_gridspec(2, 1, height_ratios=[1, 2.12], hspace=0.17)
    gs = [gs[0].subgridspec(1, 5, wspace=0.08), gs[1].subgridspec(2, 5, wspace=0.08, hspace=0.12)]
    cm = ListedColormap(STATE_MAP)
    row = [("(a) LR image (from the tree)", X, dict(cmap="gray", vmin=0, vmax=255))]
    row += [(f"({'bcd'[i]}) states at level {l}", z[f"state{l}"], dict(cmap=cm, vmin=-0.5, vmax=2.5)) for i, l in enumerate((3, 2, 1))]
    row += [("(e) level-1 coefficients", z["y1"], dict(cmap=SEQ_BLUE, vmin=0, vmax=np.percentile(z["y1"], 99.5)))]
    for i, (t, a, kw) in enumerate(row):
        ax = fig.add_subplot(gs[0][0, i])
        ax.imshow(a, **kw)
        bare(ax, t)
        if i == 2:
            ax.legend(handles=[Rectangle((0, 0), 1, 1, color=c, label=t) for c, t in zip(STATE_MAP, ("small, gain 0", "medium, gain 0.6", "large, gain 1.2"))],
                      loc="upper center", bbox_to_anchor=(0.5, -0.02), ncols=3, fontsize=8.5)
    kw = dict(cmap=SEQ_BLUE, vmin=0, vmax=1.25)
    g = [("(f) true gains", "true states"), ("(g) Bayes estimate, tree", "true parameters, tree"), ("(h) tree, Gibbs", "tree, Gibbs"),
         ("(i) chains, Gibbs", "chains, Gibbs"), ("(j) tree, EM two states", "tree, EM two states")]
    for i, (t, k) in enumerate(g):
        ax = fig.add_subplot(gs[1][0, i])
        im = ax.imshow(z[f"gain|{k}"], **kw)
        bare(ax, t)
        if i:
            r = np.sqrt(np.mean((z[f"gain|{k}"] - z["gain|true states"]) ** 2))
            ax.text(0.03, 0.03, f"r.m.s. error {r:.3f}", transform=ax.transAxes, fontsize=8.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))
    b = ax.get_position()
    fig.colorbar(im, cax=fig.add_axes([0.912, b.y0 + 0.02 * b.height, 0.010, 0.96 * b.height])).set_label("gain", fontsize=8.5)
    psn = lambda a: 10 * np.log10(255 ** 2 / np.mean((a - Y) ** 2))
    c = slice(60, 156)
    e = [("(k) HR image, detail", Y, None)] + [(f"({'lmno'[i]}) error: {n}", z[f"out|{k}"] - Y, psn(z[f"out|{k}"])) for i, (n, k) in enumerate(
        (("no details", "no details"), ("constant gain", "constant gain"), ("tree, Gibbs", "tree, Gibbs"), ("true states", "true states")))]
    for i, (t, a, q) in enumerate(e):
        ax = fig.add_subplot(gs[1][1, i])
        ax.imshow(a[c, c], **(dict(cmap="gray", vmin=0, vmax=255) if i == 0 else dict(cmap=DIVERGING, vmin=-40, vmax=40)))
        bare(ax, t)
        if q:
            ax.text(0.03, 0.03, f"{q:.2f} dB", transform=ax.transAxes, fontsize=8.5, color=INK, bbox=dict(facecolor="white", edgecolor="none", pad=1.5, alpha=0.9))
    save(fig, "s15_tree_example")


def s16_tree_learning():
    d = csv("tree_runs")
    Js = np.sort(d.J.unique())
    w = d.pivot_table(index=["J", "rep", "image"], columns="learner", values=["psnr", "gain_rmse", "detail_loss"])
    fig, axes = plt.subplots(1, 3, figsize=(12.6, 4.7), gridspec_kw={"wspace": 0.30})
    pan = [("psnr", "PSNR below the Bayes estimate (dB)", "(a) Interpolation"), ("detail_loss", "excess loss of the level-0 coefficients (mnat)", "(b) Predicted distribution"),
           ("gain_rmse", "r.m.s. error of the gains", "(c) Gains")]
    for ax, (col, yl, t) in zip(axes, pan):
        ref = w[col]["true parameters, tree"]
        for n, c, m, ls in TREE_LEARN:
            x = {"psnr": ref - w[col][n], "detail_loss": 1000 * (w[col][n] - ref), "gain_rmse": w[col][n]}[col]
            x = x.groupby(["J", "rep"]).mean().unstack("J")            # the two test images of a replicate are not independent
            ax.errorbar(Js, x.mean(), [ci95(x[j]) for j in Js] if len(x) > 1 else None, fmt=m, ls=ls, color=c, ms=5.5, lw=1.5, elinewidth=1, mec="white", mew=0.5, label=n)
        ch = {"psnr": ref - w[col]["true parameters, chains"], "detail_loss": 1000 * (w[col]["true parameters, chains"] - ref), "gain_rmse": w[col]["true parameters, chains"]}[col]
        ax.axhline(ch.mean(), color=INK, lw=1, ls=":")
        if col == "gain_rmse":
            ax.axhline(ref.mean(), color=INK, lw=1)
        else:
            k = "constant gain"
            if col == "psnr":
                ax.axhline((ref - w[col][k]).mean(), color=GRAY_SERIES, lw=1.6)
        ax.set_xscale("log")
        logticks(ax, "x", (1, 2, 4, 8, 16))
        ax.set_xlabel("training pairs J")
        ax.set_ylabel(yl)
        ax.set_title(t)
        if col != "gain_rmse":
            ax.set_yscale("log")
    logticks(axes[0], "y", (0.003, 0.01, 0.03, 0.1, 0.3))
    logticks(axes[1], "y", (1, 3, 10, 30, 100))
    h, l = axes[0].get_legend_handles_labels()
    h += [Line2D([], [], color=INK, lw=1, ls=":"), Line2D([], [], color=INK, lw=1), Line2D([], [], color=GRAY_SERIES, lw=1.6)]
    l += ["true parameters, chains", "true parameters, tree", "constant gain"]
    fig.legend(h, l, loc="lower center", ncols=5, bbox_to_anchor=(0.5, -0.12), fontsize=8.5)
    save(fig, "s16_tree_learning")


def s17_photographs():
    d, r, z = csv("image_trees"), csv("image_reliability"), npz("image_maps")
    im = "camera"
    fig = plt.figure(figsize=(12.6, 8.0))
    gs = fig.add_gridspec(1, 4, top=0.95, bottom=0.63, wspace=0.10)
    lower = fig.add_gridspec(1, 2, top=0.55, bottom=0.07, wspace=0.50)
    from dwt_hdphmm.datasets import load_test_image
    W = np.abs(z[f"{im}|W"].astype(float))
    pan = [("(a) Test image", load_test_image(im), dict(cmap="gray", vmin=0, vmax=255)),
           ("(b) Missing details |W₀|, orientation LH", W, None), ("(c) Predicted r.m.s., tree, Gibbs", z[f"{im}|spread|tree, Gibbs"].astype(float), None),
           ("(d) Predicted r.m.s., chains, Gibbs", z[f"{im}|spread|chains, Gibbs"].astype(float), None)]
    for i, (t, a, kw) in enumerate(pan):
        ax = fig.add_subplot(gs[0, i])
        h = ax.imshow(np.maximum(a, 0.3) if kw is None else a, **(kw or dict(cmap=SEQ_BLUE, norm=LogNorm(0.5, 60))))
        bare(ax, t)
    b = ax.get_position()
    cax = fig.add_axes([0.910, b.y0 + 0.02 * b.height, 0.010, 0.96 * b.height])
    cb = fig.colorbar(h, cax=cax)
    cax.set_yticks([1, 3, 10, 30], ["1", "3", "10", "30"])
    cb.set_label("grey levels", fontsize=8.5)
    ax = fig.add_subplot(lower[0])
    keep = [("tree, Gibbs", BLUE, "o", "-"), ("chains, Gibbs", "#7fb2ee", "v", "--"), ("tree, EM + BIC", ORANGE, "s", "-"), ("tree, EM two states", YELLOW, "D", "-"),
            ("one state", GRAY_SERIES, "X", "none")]
    photo = r[r.fold.isin(list("ABCD"))]
    for n, c, m, ls in keep:                                           # medians over images and orientations
        q = photo[photo.learner == n].groupby("class")[["predicted", "observed"]].median()
        ax.plot(q.predicted, q.observed, m, ls=ls, color=c, ms=6, lw=1.5, mec="white", mew=0.5, label=n)
    lim = [0.7, 30]
    ax.plot(lim, lim, color=INK2, lw=0.9)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(*lim)
    ax.set_ylim(*lim)
    logticks(ax, "x", (1, 2, 5, 10, 20))
    logticks(ax, "y", (1, 2, 5, 10, 20))
    ax.set_xlabel("predicted r.m.s. of the coefficients (grey levels, ten classes)")
    ax.set_ylabel("observed r.m.s.")
    ax.set_title(f"(e) Predicted and observed size, {photo.groupby(['fold', 'image']).ngroups} photographs")
    ax.legend(loc="upper left")
    ax = fig.add_subplot(lower[1])
    base = d[d.learner == "one state"].set_index(["fold", "image", "orientation"]).detail_loss
    names = [("chains, EM two states", "#d9c27a", "<"), ("tree, EM two states", YELLOW, "D"), ("chains, EM + BIC", "#f7b08b", "^"), ("tree, EM + BIC", ORANGE, "s"),
             ("chains, Gibbs", "#7fb2ee", "v"), ("tree, Gibbs", BLUE, "o"), ("tree, Gibbs, 24 states", "#0e3d7e", "P")]
    for i, (n, c, m) in enumerate(names):
        q = (base - d[d.learner == n].set_index(["fold", "image", "orientation"]).detail_loss).groupby(["fold", "image"]).mean()
        ax.plot(q, np.full(q.size, i) + np.linspace(-0.24, 0.24, q.size), m, color=c, ms=3.8, alpha=0.75, mec="none")
        ax.plot([q.median()] * 2, [i - 0.38, i + 0.38], color=INK, lw=2)
        ax.text(1.01, i, f"{q.median():.2f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.set_yticks(range(len(names)), [n for n, _, _ in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xscale("symlog", linthresh=1.0, linscale=1.0)
    ax.set_xticks([0, 0.5, 1, 2, 5, 10, 20, 50], ["0", "0.5", "1", "2", "5", "10", "20", "50"])
    ax.set_xlim(-0.45, 75)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xlabel("gain over one Gaussian (nats per coefficient; line and number: median)")
    ax.set_title(f"(f) What the states know about the missing details, {q.size} images")
    save(fig, "s17_photographs")


ENG = [("exact", INK, "o", "exact posterior"), ("gibbs-repo", BLUE, "o", "Gibbs (repository)"), ("em-k12", YELLOW, "s", "EM, 12 states"), ("em", ORANGE, "o", "EM + BIC"),
       ("hard-em", "#8a5a00", "D", "hard EM + ICL")]


def s18_galleries():
    d = csv("galleries")
    d["loss"] = d.psnr_reference - d.psnr
    g = d.groupby(["fold", "gallery", "J", "engine"]).agg(loss=("loss", "mean"), rmse=("amplitude_rmse", "first"), states=("states", "first")).reset_index()
    Js = np.sort(d.J.unique())
    fig = plt.figure(figsize=(12.6, 8.4))
    gs = fig.add_gridspec(2, 3, hspace=0.36, wspace=0.28)
    for i, (m, t) in enumerate(((g.fold.isin(list("ABCDS")), "(a) Photographs, folds A–D and S"), (~g.fold.isin(list("ABCDS")), "(b) Synthetic folds"))):
        ax = fig.add_subplot(gs[0, i])
        for e, c, mk, lab in ENG:
            q = g[m & (g.engine == e)].pivot_table(index=["fold", "gallery"], columns="J", values="loss")
            ax.errorbar(Js, q.mean(), [ci95(q[j]) for j in Js], fmt=mk + ("-" if e != "exact" else ":"), color=c, ms=5.5 if e != "exact" else 3.5, lw=1.6, elinewidth=1,
                        mec="white", mew=0.5, label=lab, zorder=3 if e == "exact" else 2)
        ax.axhline(0, color=INK2, lw=0.8)
        ax.set_xscale("log")
        logticks(ax, "x", tuple(Js))
        ax.set_xlabel("training pairs J")
        ax.set_ylabel("PSNR lost against the reference filter (dB)")
        ax.set_ylim(-0.06, 1.55)
        ax.set_title(t)
        if i == 0:
            ax.legend(loc="upper right", fontsize=8.5)
    ax = fig.add_subplot(gs[0, 2])
    for e, c, mk, lab in ENG:
        q = g[(g.engine == e)].groupby("J").states.mean()
        ax.plot(q.index, q, mk + ("-" if e != "exact" else ":"), color=c, ms=5.5 if e != "exact" else 3.5, lw=1.6, mec="white", mew=0.5)
    ax.set_xscale("log")
    logticks(ax, "x", tuple(Js))
    ax.set_ylim(0.8, 7.3)
    ax.set_xlabel("training pairs J")
    ax.set_ylabel("distinct levels among the 7 bins")
    ax.set_title("(c) Number of states")
    J0 = 4
    ax = fig.add_subplot(gs[1, :2])
    folds = list(dict.fromkeys(g.fold))
    for i, f in enumerate(folds):
        for (e, c, mk, lab), off in zip(ENG[1:4], (-0.24, 0.0, 0.24)):
            q = g[(g.fold == f) & (g.engine == e) & (g.J == J0)].loss
            ax.plot(np.full(q.size, i + off) + np.linspace(-0.07, 0.07, q.size), np.maximum(q, -0.05), mk, color=c, ms=4, alpha=0.75, mec="none")
            ax.plot([i + off - 0.1, i + off + 0.1], [q.mean()] * 2, color=INK, lw=1.8)
    ax.axhline(0, color=INK2, lw=0.8)
    lab = {"DL": "dead\nleaves", "FN": "fractal\nnoise", "BL": "blobs", "CH": "charts", "MX": "mixed"}
    ax.set_xticks(range(len(folds)), [lab.get(f, f"fold {f}") for f in folds])
    ax.set_ylabel("PSNR lost (dB)")
    ax.set_ylim(-0.1, 1.85)
    ax.set_title(f"(d) Ten galleries of {J0} pairs in every fold (line: mean)")
    ax.legend(handles=[Line2D([], [], marker=mk, color=c, lw=0, label=l) for e, c, mk, l in ENG[1:4]], loc="upper right", fontsize=8.5, ncols=3)
    ax = fig.add_subplot(gs[1, 2])
    for e, c, mk, lab in ENG:
        q = g[g.engine == e].groupby("J").rmse.mean()
        ax.plot(q.index, q, mk + ("-" if e != "exact" else ":"), color=c, ms=5.5 if e != "exact" else 3.5, lw=1.6, mec="white", mew=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")
    logticks(ax, "x", tuple(Js))
    logticks(ax, "y", (0.01, 0.02, 0.05, 0.1))
    ax.set_xlabel("training pairs J")
    ax.set_ylabel("r.m.s. error of the amplitudes")
    ax.set_title("(e) Distance to the reference filter")
    save(fig, "s18_galleries")


def s19_complete():
    d = csv("image_methods")
    w = d.pivot_table(index=["fold", "image"], columns="method", values="psnr_unrounded")
    ref = w["filter by Gibbs, no details"]
    names = [("filter by Gibbs, constant gain", GRAY_SERIES, "X", "one constant gain"), ("filter by Gibbs, chains, Gibbs", "#7fb2ee", "v", "chains, Gibbs (the method)"),
             ("filter by Gibbs, tree, Gibbs", BLUE, "o", "tree, Gibbs"), ("filter by Gibbs, chains, EM + BIC", "#f7b08b", "^", "chains, EM + BIC"),
             ("filter by Gibbs, tree, EM + BIC", ORANGE, "s", "tree, EM + BIC"), ("filter by Gibbs, tree, EM two states", YELLOW, "D", "tree, EM two states")]
    fig = plt.figure(figsize=(12.6, 7.0))
    gs = fig.add_gridspec(1, 2, width_ratios=[1, 1.15], wspace=0.46)
    ax = fig.add_subplot(gs[0])
    for i, (m, c, mk, lab) in enumerate(names):
        q = 1000 * (w[m] - ref)
        ax.plot(q, np.full(q.size, i) + np.linspace(-0.25, 0.25, q.size), mk, color=c, ms=4, alpha=0.8, mec="none")
        ax.plot([q.mean()] * 2, [i - 0.38, i + 0.38], color=INK, lw=2)
        ax.text(1.01, i, f"{q.mean():+.1f}", transform=ax.get_yaxis_transform(), va="center", fontsize=8.5, color=INK2)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(range(len(names)), [n[3] for n in names])
    ax.set_ylim(len(names) - 0.5, -0.5)
    ax.set_xscale("symlog", linthresh=10)
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_xticks([-100, -30, -10, 0, 10, 30, 100], ["−100", "−30", "−10", "0", "10", "30", "100"])
    ax.set_xlabel("change of PSNR by the predicted details (thousandths of a dB)")
    ax.set_title(f"(a) Details added to the learned filter, {len(w)} images")
    ax = fig.add_subplot(gs[1])
    f = (w["filter by Gibbs, no details"] - w["bicubic"]).sort_values()
    e = (w["filter by EM, no details"] - w["bicubic"]).loc[f.index]
    y = np.arange(f.size)
    ax.plot(f, y, "o", color=BLUE, ms=5, mec="white", mew=0.5, label="filter learned by Gibbs")
    ax.plot(e, y, "s", color=ORANGE, ms=4.2, mec="white", mew=0.5, label="filter learned by EM + BIC")
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_yticks(y, [f"{i} ({k})" for k, i in f.index], fontsize=6.8)
    ax.set_ylim(-0.8, f.size - 0.2)
    ax.set_xlabel("gain over bicubic interpolation (dB)")
    ax.set_title("(b) Filters from galleries of 30 pairs")
    ax.legend(loc="lower right")
    save(fig, "s19_complete")


FIGURES = [s01_validation, s02_partition_chain, s03_coexistence, s04_error_bars, s05_temperature, s06_escape, s07_rates, s08_ladder,
           s09_processes, s10_losses, s11_anatomy, s12_length, s13_phase, s14_coverage, s15_tree_example, s16_tree_learning,
           s17_photographs, s18_galleries, s19_complete]


def main():
    want = sys.argv[1:]
    for f in FIGURES:
        if not want or any(f.__name__.startswith(w) for w in want):
            f()


if __name__ == "__main__":
    main()
