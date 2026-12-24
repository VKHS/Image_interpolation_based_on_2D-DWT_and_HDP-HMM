"""Figures of docs/11_dirichlet_processes.md (Dirichlet distribution, DP, CRP, DP mixture, HDP, CRF,
CRT, weak limit, HDP-HMM prior).

    python python/scripts/figures_dp.py

Writes docs/figures/dp/*.png.  Every example uses the portable random number generator.
"""

from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402
from make_figures import (AQUA, AXIS, BLUE, CATEGORICAL, GRAY_SERIES, GRID, INK, INK2, ORANGE,  # noqa: E402
                          SEQ_BLUE, YELLOW, plt)

from dwt_hdphmm.diagnostics import coassignment  # noqa: E402
from dwt_hdphmm.examples import dp as D  # noqa: E402
from dwt_hdphmm.examples.gibbs import simulate_mixture  # noqa: E402
from dwt_hdphmm.rng import PortableRNG  # noqa: E402

OUT = mf.FIG / "dp"


def save(fig, name):
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / f"{name}.png")
    plt.close(fig)
    print("wrote dp/" + name)


def _simplex_xy(P):
    """Barycentric -> 2-D coordinates of the probability simplex (corners e1, e2, e3)."""
    corners = np.array([[0.0, 0.0], [1.0, 0.0], [0.5, math.sqrt(3) / 2]])
    return P @ corners


# --------------------------------------------------------------------------- d01
def d01_dirichlet():
    fig, axes = plt.subplots(1, 4, figsize=(16, 4.2))
    settings = [((0.1, 0.1, 0.1), "(a) α = (0.1, 0.1, 0.1): sparse"), ((1, 1, 1), "(b) α = (1, 1, 1): uniform"),
                ((10, 10, 10), "(c) α = (10, 10, 10): concentrated"), ((2, 5, 15), "(d) α = (2, 5, 15): mean (0.09, 0.23, 0.68)")]
    tri = _simplex_xy(np.vstack([np.eye(3), np.eye(3)[:1]]))
    for ax, (a, title) in zip(axes, settings):
        rng = PortableRNG(21)
        P = np.array([rng.dirichlet(a) for _ in range(1500)])
        xy = _simplex_xy(P)
        ax.plot(tri[:, 0], tri[:, 1], color=AXIS, lw=1.0)
        ax.scatter(xy[:, 0], xy[:, 1], s=3, color=BLUE, alpha=0.5, lw=0)
        m = _simplex_xy(np.array(a, dtype=float)[None, :] / np.sum(a))[0]
        ax.plot(*m, "o", color=ORANGE, ms=7, label="mean")
        for k, (x, y) in enumerate(tri[:3]):
            if k < 2:
                ax.text(x + (-0.04 if k == 0 else 0.04), y - 0.07, f"π{'₁₂₃'[k]} = 1", ha="center",
                        fontsize=8, color=INK2)
            else:
                ax.text(x + 0.05, y - 0.03, "π₃ = 1", ha="left", fontsize=8, color=INK2)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title(title)
    axes[0].legend(loc="upper left", fontsize=8)
    fig.suptitle("Dirichlet distribution on the probability simplex: 1,500 draws of (π₁, π₂, π₃)", y=1.03)
    fig.tight_layout()
    save(fig, "d01_dirichlet_simplex")


# --------------------------------------------------------------------------- d02
def d02_stick_breaking():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3), gridspec_kw={"width_ratios": [1.3, 1, 1]})
    ax = axes[0]
    rng = PortableRNG(3)
    for row, alpha in enumerate((1.0, 5.0, 20.0)):
        w = D.stick_breaking(alpha, 60, rng)
        left = 0.0
        for k, wk in enumerate(w):
            ax.barh(row, wk, left=left, color=CATEGORICAL[k % len(CATEGORICAL)], edgecolor="white", lw=0.6,
                    height=0.6)
            left += wk
        ax.text(-0.01, row, f"α = {alpha:g}", ha="right", va="center", fontsize=9, color=INK)
    ax.set_xlim(0, 1)
    ax.set_yticks([])
    ax.invert_yaxis()
    ax.set_xlabel("unit stick: piece k has length w_k = v_k ∏(1 − v_l),  v_k ~ Beta(1, α)")
    ax.set_title("(a) one stick-breaking draw per α (colours: pieces 1, 2, 3, …)")
    ax.grid(False)
    ax = axes[1]
    k = np.arange(1, 41)
    for alpha, col in ((1.0, BLUE), (5.0, ORANGE), (20.0, AQUA)):
        rng = PortableRNG(4)
        W = np.array([D.stick_breaking(alpha, 40, rng) for _ in range(300)])
        ax.plot(k, W.mean(axis=0), "o", ms=3.5, color=col, label=f"α = {alpha:g}: simulated mean")
        ax.plot(k, D.expected_stick_weights(alpha, 40), color=col, lw=1.2)
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel("piece k")
    ax.set_ylabel("E[w_k]")
    ax.set_title("(b) expected weights: (1/(1+α)) (α/(1+α))^(k−1)")
    ax.legend(fontsize=7.5)
    ax = axes[2]
    alphas = np.array([0.5, 1, 2, 5, 10, 20, 50])
    need = []
    for a in alphas:
        rng = PortableRNG(5)
        n99 = []
        for _ in range(200):
            w = D.stick_breaking(a, 2000, rng)
            n99.append(int(np.searchsorted(np.cumsum(w), 0.99) + 1))
        need.append(np.mean(n99))
    aa = np.linspace(0.4, 55, 200)
    ax.plot(aa, np.log(0.01) / np.log(aa / (1 + aa)), color=INK2, lw=1.0, ls="--",
            label="E[remaining mass] = 0.01")
    ax.plot(alphas, need, "o-", color=BLUE, label="simulated mean")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("concentration α")
    ax.set_ylabel("pieces needed for 99 % of the stick")
    ax.set_title("(c) larger α → mass spread over more atoms")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "d02_stick_breaking")


# --------------------------------------------------------------------------- d03
def d03_dp_draws():
    fig, axes = plt.subplots(2, 3, figsize=(16, 7.2), sharex=True)
    xs = np.linspace(-3.5, 3.5, 400)
    from scipy.stats import norm
    for j, alpha in enumerate((1.0, 10.0, 100.0)):
        rng = PortableRNG(7 + j)
        theta, w = D.dp_draw(alpha, 1500, rng)
        ax = axes[0, j]
        ax.vlines(theta, 0, w, color=BLUE, lw=1.2)
        ax.plot(xs, norm.pdf(xs) * (w.max() / norm.pdf(0)) * 0.9, color=INK2, lw=1.0, ls="--",
                label="base N(0, 1) (scaled)")
        ax.set_ylabel("weight w_k")
        ax.set_title(f"({'abc'[j]}) G ~ DP(α = {alpha:g}, N(0, 1)): atoms θ_k, weights w_k")
        ax.legend(fontsize=8)
        ax = axes[1, j]
        order = np.argsort(theta)
        cdf = np.cumsum(w[order])
        ax.step(theta[order], cdf, where="post", color=BLUE, lw=1.4, label="CDF of G")
        ax.plot(xs, norm.cdf(xs), color=INK2, lw=1.0, ls="--", label="CDF of the base N(0, 1)")
        ax.set_xlabel("θ")
        ax.set_ylabel("cumulative probability")
        ax.set_title(f"({'def'[j]}) α = {alpha:g}: G is discrete; it approaches the base as α grows")
        ax.legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    save(fig, "d03_dp_draws")


# --------------------------------------------------------------------------- d04
def d04_crp():
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.3))
    ax = axes[0]
    z, _ = D.crp(500, 5.0, PortableRNG(11))
    sizes = np.sort(np.bincount(z))[::-1]
    ax.bar(np.arange(1, sizes.size + 1), sizes, color=BLUE, width=0.8)
    ax.set_xlabel("table (sorted by size)")
    ax.set_ylabel("customers")
    ax.set_title(f"(a) 500 customers, α = 5: {sizes.size} tables;\nlarge tables attract more customers")
    ax = axes[1]
    n = 1000
    for alpha, col in ((0.5, BLUE), (2.0, ORANGE), (10.0, AQUA)):
        rng = PortableRNG(100)          # one stream for all runs: consecutive seeds of an LCG
        for r in range(15):             # give nearly equal first draws
            _, nt = D.crp(n, alpha, rng)
            ax.plot(np.arange(1, n + 1), nt, color=col, lw=0.6, alpha=0.35)
        ax.plot(np.arange(1, n + 1), D.expected_tables(n, alpha), color=col, lw=2.0, label=f"α = {alpha:g}: E[K_n]")
    ax.set_xscale("log")
    ax.set_xlabel("customers n")
    ax.set_ylabel("occupied tables K_n")
    ax.set_title("(b) K_n grows like α log(1 + n/α) (thin: 15 runs)")
    ax.legend(fontsize=8)
    ax = axes[2]
    n, alpha = 200, 2.0
    rng = PortableRNG(300)
    sims = [D.crp(n, alpha, rng)[1][-1] for r in range(600)]
    print("d04: simulated mean K_200 = %.2f" % np.mean(sims))
    ks = np.arange(0, 25)
    ax.hist(sims, bins=np.arange(0.5, 25.5), density=True, color=GRID, edgecolor="white", label="600 simulated CRPs")
    ax.plot(ks, D.crt_pmf(n, alpha)[:25], "o-", color=BLUE, ms=4, label="exact |s(n, k)| αᵏ Γ(α)/Γ(α + n)")
    ax.set_xlabel("number of tables K_n")
    ax.set_ylabel("probability")
    ax.set_title("(c) n = 200, α = 2: distribution of K_n")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "d04_chinese_restaurant_process")


# --------------------------------------------------------------------------- d05
def d05_dp_mixture():
    y, z_true = simulate_mixture(300, [0.3, 0.2, 0.3, 0.2], [-4.0, -1.0, 1.5, 5.0], [0.6, 0.5, 0.7, 0.8],
                                 PortableRNG(41))
    prior = dict(a0=2.0, b0=1.0, k0=0.05)
    runs = [D.dp_mixture_gibbs(y, 1.0, 600, PortableRNG(50 + c), **prior) for c in range(3)]
    fixed = D.dp_mixture_gibbs(y, 0.5, 600, PortableRNG(60), resample_alpha=False, **prior)
    burn = 200
    fig, axes = plt.subplots(1, 4, figsize=(17, 4.3), gridspec_kw={"width_ratios": [1.2, 1, 0.8, 1]})
    ax = axes[0]
    grid = np.linspace(-7, 8, 400)
    ax.hist(y, bins=50, density=True, color=GRID, edgecolor="white")
    tr = runs[0]
    dens = np.mean([D.dp_mixture_predictive(y, tr["z"][i], tr["alpha"][i], grid, **prior)
                    for i in range(burn, tr["z"].shape[0], 10)], axis=0)
    ax.plot(grid, dens, color=BLUE, label="posterior predictive")
    from scipy.stats import norm
    true = sum(w * norm.pdf(grid, m, s) for w, m, s in zip([0.3, 0.2, 0.3, 0.2], [-4, -1, 1.5, 5], [0.6, 0.5, 0.7, 0.8]))
    ax.plot(grid, true, color=INK, lw=1.0, ls="--", label="true density (4 components)")
    ax.set_xlabel("y")
    ax.set_title("(a) 300 draws; DP mixture with an unknown\nnumber of components (collapsed Gibbs)")
    ax.legend(fontsize=8)
    ax = axes[1]
    for c, (tr, col) in enumerate(zip(runs, (BLUE, ORANGE, AQUA))):
        ax.plot(np.arange(1, tr["K"].size + 1), tr["K"], color=col, lw=1.0, label=f"chain {c + 1}")
    ax.axhline(4, color=INK2, lw=0.8, ls="--")
    ax.set_xlabel("sweep")
    ax.set_ylabel("occupied clusters K")
    ax.set_title("(b) occupied clusters (α ~ Ga(1, 1) resampled);\nall chains start with one cluster")
    ax.legend(fontsize=8)
    ax = axes[2]
    Ks = np.concatenate([tr["K"][burn:] for tr in runs])
    Zs = np.vstack([tr["z"][burn:] for tr in runs])
    Kbig = np.array([np.sum(np.bincount(zz) >= 0.03 * y.size) for zz in Zs])
    vals, cnt = np.unique(Ks, return_counts=True)
    vb, cb = np.unique(Kbig, return_counts=True)
    Kf = np.array([np.sum(np.bincount(zz) >= 0.03 * y.size) for zz in fixed["z"][burn:]])
    vf, cf = np.unique(Kf, return_counts=True)
    ax.bar(vals - 0.25, cnt / cnt.sum(), color=BLUE, width=0.25, label="all clusters, α resampled")
    ax.bar(vb, cb / cb.sum(), color=ORANGE, width=0.25, label="clusters ≥ 3 % of data, α resampled")
    ax.bar(vf + 0.25, cf / cf.sum(), color=AQUA, width=0.25, label="clusters ≥ 3 % of data, α = 0.5 fixed")
    ax.axvline(4, color=INK2, lw=0.8, ls="--")
    ax.set_xlim(1.5, 20.5)
    ax.set_xlabel("number of clusters")
    ax.set_ylabel("posterior probability")
    ax.set_title("(c) posterior number of clusters")
    ax.legend(fontsize=7)
    ax = axes[3]
    order = np.argsort(y)
    S = coassignment(np.vstack([tr["z"][burn:] for tr in runs])[:, order])
    im = ax.imshow(S, cmap=SEQ_BLUE, vmin=0, vmax=1)
    ax.set_xlabel("observation (sorted by y)")
    ax.set_ylabel("observation (sorted by y)")
    ax.set_title("(d) posterior similarity P(zᵢ = zⱼ)")
    ax.grid(False)
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    save(fig, "d05_dp_mixture_collapsed_gibbs")
    return {"K_mean": float(Ks.mean()), "Kbig_mean": float(Kbig.mean()), "P(Kbig=4)": float(np.mean(Kbig == 4)),
            "alpha_mean": float(np.mean(np.concatenate([tr["alpha"][burn:] for tr in runs]))),
            "fixed_K_mean": float(fixed["K"][burn:].mean()), "fixed_Kbig_mean": float(Kf.mean()),
            "fixed_P(Kbig=4)": float(np.mean(Kf == 4))}


# --------------------------------------------------------------------------- d06
def d06_hdp_shared_atoms():
    fig, axes = plt.subplots(2, 1, figsize=(15, 7.0), sharex=True)
    rng = PortableRNG(61)
    theta, beta, pis = D.hdp_draws(5.0, 8.0, 3, 80, rng)
    ax = axes[0]
    ax.vlines(theta, 0, beta, color=INK, lw=3.0, alpha=0.25, label="G₀ (global, γ = 5)")
    for j, col in enumerate((BLUE, ORANGE, AQUA)):
        ax.vlines(theta + (j - 1) * 0.012, 0, pis[j], color=col, lw=1.4, label=f"G{'₁₂₃'[j]} ~ DP(α = 8, G₀)")
    ax.set_ylabel("weight")
    ax.set_title("(a) hierarchical DP: every group puts its mass on the atoms of G₀ — the groups share atoms")
    ax.legend(fontsize=8, ncol=4)
    ax = axes[1]
    rng = PortableRNG(62)
    for j, (th, w) in enumerate(D.independent_dp_draws(8.0, 3, 80, rng)):
        ax.vlines(th + 0.0, 0, w, color=(BLUE, ORANGE, AQUA)[j], lw=1.4, label=f"G{'₁₂₃'[j]} ~ DP(α = 8, N(0, 1)), independent")
    ax.set_ylabel("weight")
    ax.set_xlabel("atom θ")
    ax.set_title("(b) independent DPs with a continuous base measure: no atom is shared (probability 1)")
    ax.legend(fontsize=8, ncol=3)
    ax.set_xlim(-3.2, 3.2)
    fig.tight_layout()
    save(fig, "d06_hdp_shared_atoms")


# --------------------------------------------------------------------------- d07
def d07_crf():
    rest, m_dish = D.chinese_restaurant_franchise([40, 30, 50], 2.0, 3.0, PortableRNG(71))
    fig, ax = plt.subplots(figsize=(15, 5.6))
    cols = CATEGORICAL
    y0 = 0.0
    for j, tables in enumerate(rest):
        y = -j * 1.6
        ax.text(-0.6, y, f"restaurant {j + 1}\n({sum(c for _, c in tables)} customers)", ha="right", va="center",
                fontsize=9, color=INK)
        x = 0.0
        for (d, c) in tables:
            r = 0.18 + 0.055 * math.sqrt(c)
            circ = plt.Circle((x + r, y), r, color=cols[d % len(cols)], alpha=0.85)
            ax.add_patch(circ)
            ax.text(x + r, y, f"{c}", ha="center", va="center", fontsize=8, color="white")
            ax.text(x + r, y - r - 0.16, f"dish {d + 1}", ha="center", va="top", fontsize=7, color=INK2)
            x += 2 * r + 0.25
    ax.text(-0.6, -3 * 1.6 - 0.2, "franchise menu\n(tables per dish)", ha="right", va="center", fontsize=9, color=INK)
    x = 0.0
    for d, m in enumerate(m_dish):
        ax.add_patch(plt.Rectangle((x, -3 * 1.6 - 0.45), 0.9, 0.5, color=cols[d % len(cols)], alpha=0.85))
        ax.text(x + 0.45, -3 * 1.6 - 0.2, f"{d + 1}: m = {int(m)}", ha="center", va="center", fontsize=8, color="white")
        x += 1.05
    ax.set_xlim(-3.2, 16)
    ax.set_ylim(-5.4, 1.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.set_title("Chinese restaurant franchise (α = 2, γ = 3): customers join tables within a restaurant (∝ table size, "
                 "new ∝ α);\na new table orders a dish from the shared menu (∝ number of tables serving it, new ∝ γ) — "
                 "circle area ∝ customers, colour = dish")
    fig.tight_layout()
    save(fig, "d07_chinese_restaurant_franchise")


# --------------------------------------------------------------------------- d08
def d08_weak_limit():
    gamma = 3.0
    fig, axes = plt.subplots(1, 2, figsize=(14, 4.3))
    ax = axes[0]
    k = np.arange(1, 51)
    rng = PortableRNG(81)
    G = np.array([np.sort(D.stick_breaking(gamma, 400, rng))[::-1][:50] for _ in range(400)])
    ax.plot(k, G.mean(axis=0), color=INK, lw=2.0, label="GEM(γ) (stick breaking), sorted")
    for K, col in ((5, ORANGE), (12, BLUE), (50, AQUA)):
        rng = PortableRNG(82)
        W = np.array([np.sort(D.weak_limit_weights(gamma, K, rng))[::-1] for _ in range(400)])
        ax.plot(np.arange(1, K + 1), W.mean(axis=0), "o", ms=3.5, color=col, label=f"Dir(γ/K, …, γ/K), K = {K}, sorted")
    ax.set_yscale("log")
    ax.set_ylim(1e-6, 1)
    ax.set_xlabel("rank of the weight")
    ax.set_ylabel("mean sorted weight")
    ax.set_title("(a) γ = 3: the weak-limit prior converges to GEM(γ) as K grows")
    ax.legend(fontsize=8)
    ax = axes[1]
    Ks = [2, 3, 5, 8, 12, 20, 30, 50]
    used = []
    for K in Ks:
        rng = PortableRNG(83)
        used.append(np.mean([np.sum(D.weak_limit_weights(gamma, K, rng) > 0.01) for _ in range(400)]))
    rng = PortableRNG(84)
    gem_used = np.mean([np.sum(D.stick_breaking(gamma, 400, rng) > 0.01) for _ in range(400)])
    ax.plot(Ks, used, "o-", color=BLUE, label="Dir(γ/K) weak limit")
    ax.axhline(gem_used, color=INK, lw=1.0, ls="--", label=f"GEM(γ): {gem_used:.1f}")
    ax.set_xlabel("truncation K")
    ax.set_ylabel("weights above 1 %")
    ax.set_title("(b) components with non-negligible prior weight")
    ax.legend(fontsize=8)
    fig.tight_layout()
    save(fig, "d08_weak_limit")


# --------------------------------------------------------------------------- d09
def d09_crt():
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.9))
    for ax, (n, a), lab in zip(axes, ((10, 1.0), (50, 1.0), (50, 10.0)), "abc"):
        rng = PortableRNG(91)
        sims = [D.crt_sample(n, a, rng) for _ in range(3000)]
        m = np.arange(n + 1)
        pmf = D.crt_pmf(n, a)
        hi = int(np.max(m[pmf > 1e-4])) + 1
        ax.hist(sims, bins=np.arange(-0.5, hi + 1.5), density=True, color=GRID, edgecolor="white", label="3,000 draws Σ Bernoulli")
        ax.plot(m[:hi + 1], pmf[:hi + 1], "o-", ms=3.5, color=BLUE, label="exact pmf")
        ax.set_xlabel("tables m")
        ax.set_title(f"({lab}) n = {n} customers, concentration αβₖ = {a:g}")
        ax.legend(fontsize=8)
    axes[0].set_ylabel("probability")
    fig.suptitle("Chinese restaurant table distribution: the number of tables mⱼₖ that the sampler draws in step ③",
                 y=1.03)
    fig.tight_layout()
    save(fig, "d09_crt_distribution")


# --------------------------------------------------------------------------- d10
def d10_hdp_hmm_prior():
    K = 12
    fig, axes = plt.subplots(2, 4, figsize=(16, 7.2), gridspec_kw={"height_ratios": [1, 3]})
    for j, (alpha, gamma) in enumerate(((1.0, 1.0), (20.0, 1.0), (1.0, 20.0), (20.0, 20.0))):
        beta, Pi = D.hdp_hmm_prior_transitions(alpha, gamma, K, PortableRNG(101))
        ax = axes[0, j]
        ax.bar(np.arange(K), beta, color=BLUE, width=0.8)
        ax.set_ylim(0, 1)
        ax.set_xticks([])
        ax.set_title(f"α = {alpha:g}, γ = {gamma:g}\nβ ~ Dir(γ/K)")
        ax = axes[1, j]
        im = ax.imshow(Pi, cmap=SEQ_BLUE, vmin=0, vmax=1)
        ax.set_xlabel("next state k")
        ax.set_ylabel("current state j")
        ax.set_title("rows πⱼ ~ Dir(αβ)")
        ax.grid(False)
    fig.colorbar(im, ax=axes[1, :].tolist(), fraction=0.015, label="transition probability")
    fig.suptitle("HDP-HMM prior (weak limit, K = 12): γ sets how many states are popular, α how closely each "
                 "row follows β", y=1.0)
    save(fig, "d10_hdp_hmm_prior")


ALL = [d01_dirichlet, d02_stick_breaking, d03_dp_draws, d04_crp, d05_dp_mixture, d06_hdp_shared_atoms,
       d07_crf, d08_weak_limit, d09_crt, d10_hdp_hmm_prior]

if __name__ == "__main__":
    want = sys.argv[1:]
    for fn in ALL:
        if not want or any(fn.__name__.startswith(w) for w in want):
            out = fn()
            if out is not None:
                print(fn.__name__, out)
