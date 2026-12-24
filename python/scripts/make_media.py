"""Animations and pictures of the front page, and the picture that GitHub shows when the repository is linked.

    python python/scripts/make_media.py                      # all four (about three minutes)
    python python/scripts/make_media.py learning | before | escape | preview

learning   docs/media/filter_learning.gif    the filter bank learned pair by pair, and what it does to an unseen image
before     docs/media/before_after.png       three images that the filter has not seen: bicubic, learned filter bank, original
escape     docs/media/gibbs_against_em.gif   EM and the Gibbs sampler from the same bad start
preview    docs/media/social_preview.png     1280 x 640, for Settings > General > Social preview

Everything is computed here with the seeds of the experiments; the runs of ``escape`` are start 214 of results/stochastic/ladder.csv.
"""

from __future__ import annotations

import io
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402
from make_figures import AQUA, BLUE, DIVERGING, INK, INK2, ORANGE, RED, VIOLET, YELLOW, plt  # noqa: E402
from PIL import Image  # noqa: E402

OUT = mf.ROOT / "docs" / "media"
GROUP = [BLUE, AQUA, YELLOW, VIOLET]                                   # the four true groups


def frame(fig, dpi: int) -> Image.Image:
    buf = io.BytesIO()
    with plt.rc_context({"savefig.bbox": "standard"}):                 # every frame has the same size
        fig.savefig(buf, format="png", dpi=dpi, facecolor="white")
    plt.close(fig)
    return Image.open(buf).convert("RGB")


def palette(frames, colors: int, accents=(), greys: int = 0) -> np.ndarray:
    """One table of colours for all frames, so that nothing flickers: white, the accents and their mixtures with white, pure
    greys for photographs, the rest by content.  The last index stays free."""
    w, h = frames[0].size
    pick = [frames[i] for i in np.unique(np.linspace(0, len(frames) - 1, 12).astype(int))]
    sheet = Image.new("RGB", (w, h * len(pick)))
    for i, f in enumerate(pick):
        sheet.paste(f, (0, i * h))
    fixed = [(255, 255, 255)]
    for a in (INK, *accents):
        c = np.array([int(a[i:i + 2], 16) for i in (1, 3, 5)], dtype=float)
        fixed += [tuple(np.rint(255 + t * (c - 255)).astype(int)) for t in (1.0, 0.6, 0.25)]
    fixed += [(int(g),) * 3 for g in np.linspace(0, 248, greys)]
    n = colors - 1 - len(fixed)
    q = sheet.quantize(colors=n, method=Image.Quantize.MEDIANCUT, dither=Image.Dither.NONE)
    c = np.array(q.getpalette()[: 3 * n]).reshape(-1, 3)
    c[c.min(axis=1) >= 247] = 255                                      # the page around the picture is white
    return np.vstack([np.array(fixed), c, np.zeros((colors - len(fixed) - len(c), 3), dtype=int)]).astype(np.uint8)


def write_gif(frames, ms, path: Path, colors: int = 64, accents=(BLUE, ORANGE, INK2), greys: int = 0) -> None:
    """Pixels that stay as they are become transparent: they cost almost nothing."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = palette(frames, colors, accents, greys)
    free = colors - 1
    pal = Image.new("P", (1, 1))
    pal.putpalette(np.vstack([table[:free], np.repeat(table[:1], 257 - colors, axis=0)]).ravel().tolist())
    A = [np.minimum(np.asarray(f.quantize(palette=pal, dither=Image.Dither.NONE)), free - 1) for f in frames]
    out = []
    for i, a in enumerate(A):
        im = Image.fromarray(a if i == 0 else np.where(a == A[i - 1], free, a).astype(np.uint8), "P")
        im.putpalette(table.ravel().tolist())
        out.append(im)
    out[0].save(path, save_all=True, append_images=out[1:], duration=ms, loop=0, optimize=False, disposal=1, transparency=free)
    print(f"wrote {path.parent.name}/{path.name}: {len(out)} frames, {np.sum(ms) / 1000:.0f} s, {path.stat().st_size / 1e6:.2f} MB", flush=True)


def bare(ax, title=None, color=INK):
    ax.set_xticks([])
    ax.set_yticks([])
    ax.grid(False)
    for s in ax.spines.values():
        s.set_visible(False)
    if title:
        ax.set_title(title, fontsize=11, color=color)


# ==================================================================================== learning the filter
def learned_filters():
    """(LR, HR) of the test image and the amplitudes of the filter after 0 ... 30 pairs (fold B: 'text' is unseen)."""
    from dwt_hdphmm import PortableRNG
    from dwt_hdphmm.datasets import gallery, load_test_image, training_images_for
    from dwt_hdphmm.filter_learning import FilterLearningConfig, learn_filter
    from dwt_hdphmm.filters import SQRT2, daub8_start, half_to_amplitude
    from dwt_hdphmm.imageio_utils import degrade
    res = learn_filter(gallery(training_images_for("B"), 30)[0], FilterLearningConfig(), PortableRNG(2022))
    start = half_to_amplitude(daub8_start(8)) / SQRT2
    hr = load_test_image("text")
    return degrade(hr), hr, np.vstack([start, res.posterior_amplitude]), res.pair_amplitudes


def learning():
    from dwt_hdphmm import BASELINES, wzp
    from dwt_hdphmm.inference.pilot import amplitude_to_filter
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.metrics import psnr
    lr, hr, A, pairs = learned_filters()
    crop = (slice(16, 156), slice(60, 192))
    bic = to_uint8_range(BASELINES["bicubic"](lr))
    x = np.arange(8)
    frames, ms = [], []
    for j, a in enumerate(A):
        out = to_uint8_range(wzp(lr, amplitude_to_filter(a[1:])))
        fig = plt.figure(figsize=(10.4, 4.4))
        ax = fig.add_axes([0.065, 0.135, 0.31, 0.70])
        for p in pairs[:j]:
            ax.plot(x, p, color="#d2d2d2", lw=0.8)
        ax.plot(x, A[0], color=ORANGE, lw=1.6, ls="--", label="Daubechies-8 (start)")
        ax.plot(x, a, "o-", color=BLUE, ms=6, lw=2.2, label="learned filter")
        ax.set_ylim(-0.08, 1.55)
        ax.set_xticks(x, ["0", "", "2π/8", "", "4π/8", "", "6π/8", ""])
        ax.set_xlabel("frequency")
        ax.set_ylabel("amplitude of the low-pass filter")
        ax.legend(loc="lower left", fontsize=9)
        ax.set_title("Start: a classic wavelet" if j == 0 else f"After {j} image pair{'s' if j > 1 else ''} of 30", fontsize=11)
        for i, (im, t, c) in enumerate(((bic, f"bicubic: {psnr(hr, bic):.2f} dB", INK), (out, f"this filter: {psnr(hr, out):.2f} dB", BLUE))):
            q = fig.add_axes([0.413 + 0.293 * i, 0.135, 0.283, 0.70])
            q.imshow(im[crop], cmap="gray", vmin=0, vmax=255, interpolation="nearest")
            bare(q, t, c)
        fig.text(0.5, 0.955, "Learning a wavelet filter bank from image pairs, tested on an unseen image (2×)", ha="center", fontsize=12.5, color=INK, fontweight="bold")
        frames.append(frame(fig, 100))
        ms.append(1500 if j == 0 else 500 if j <= 6 else 170)
    ms[-1] = 3500
    write_gif(frames, ms, OUT / "filter_learning.gif", greys=30)


# =========================================================================================== before / after
def before():
    """Crops of three test images; every model is trained without the image it interpolates."""
    from dwt_hdphmm import BASELINES, Config, Model, degrade, train
    from dwt_hdphmm.model import interpolate_image
    from dwt_hdphmm.datasets import IMAGE_DIR, gallery, training_images_for
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.metrics import psnr
    per = lambda f, x: f(x) if x.ndim == 2 else np.stack([f(x[..., k]) for k in range(3)], axis=-1)
    rows = (("color/chelsea.png", "C", (78, 128), 92, 116), ("color/ihc.png", "D", (180, 190), 92, 116), ("siemens.png", "S", (70, 62), 92, 116))
    fig = plt.figure(figsize=(12.0, 7.55))
    w, h, gap = 0.243, 0.303, 0.0075
    for r, (name, fold, (top, left), hh, ww) in enumerate(rows):
        hr = np.asarray(Image.open(IMAGE_DIR / name), dtype=np.float64)
        hr = hr[: hr.shape[0] // 16 * 16, : hr.shape[1] // 16 * 16]
        lr = per(degrade, hr)
        model = Model.pretrained() if fold == "S" else train(gallery(training_images_for(fold), 30)[0], Config())
        bic, out = to_uint8_range(per(BASELINES["bicubic"], lr)), interpolate_image(model, lr)
        near = np.repeat(np.repeat(lr, 2, axis=0), 2, axis=1)
        a, b = psnr(hr, bic), psnr(hr, out)
        for c, (im, t) in enumerate(((near, "input, half the size"), (bic, f"bicubic: {a:.2f} dB"), (out, f"learned filter bank: {b:.2f} dB"), (hr, "original"))):
            ax = fig.add_axes([0.0035 + c * (w + gap), 1 - (r + 1) * (h + 0.0295), w, h])
            ax.imshow(np.clip(np.rint(im[top:top + hh, left:left + ww]), 0, 255).astype(np.uint8), cmap="gray", vmin=0, vmax=255,
                      interpolation="nearest", aspect="auto")
            bare(ax)
            ax.set_title(t, fontsize=12.5, color=BLUE if c == 2 else INK, pad=4, fontweight="bold" if c == 2 else "normal")
        print(f"   {name}: bicubic {a:.2f} dB, learned {b:.2f} dB")
    OUT.mkdir(parents=True, exist_ok=True)
    frame(fig, 130).save(OUT / "before_after.png")
    print("wrote media/before_after.png", Image.open(OUT / "before_after.png").size, f"{(OUT / 'before_after.png').stat().st_size / 1e6:.2f} MB")


# =================================================================================== EM against the sampler
def escape_runs(rep: int = 214, passes: int = 60):
    """States, means and segmentation error of EM and of the HDP sampler after every pass, from the same start."""
    import run_stochastic as R
    from dwt_hdphmm.stochastic import metrics as M
    from dwt_hdphmm.stochastic.em import em_run, random_start
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    from dwt_hdphmm.stochastic.samplers import gibbs, initial_state
    obs, zt, prior, K, _ = R.ladder_problems()["four states"]
    th = random_start(obs, K, prior, KernelRNG(5, R.stream(0, 0, rep)))
    z0 = M.map_states(obs, th)
    em = []
    for _ in range(passes):
        f = em_run(obs, th, prior, "em", 1, 0.0)
        em.append((M.map_states(obs, th), th.mu[0].copy(), np.sqrt(th.sig2[0])))
        th = f.theta
    run = gibbs(obs, "blocked", K + 4, prior, passes, 0, 1, KernelRNG(5, R.stream(0, 3, rep)), state=initial_state(obs, K + 4, prior, z0), z_true=zt)
    gb = [(run.z[s].astype(int), run.theta.mu[s], np.sqrt(run.theta.sig2[s])) for s in range(passes)]
    return obs.y, zt, em, gb


def majority(zt, z):
    """For every sampled state the true group that it mostly holds."""
    C = np.zeros((int(z.max()) + 1, 4), dtype=int)
    np.add.at(C, (z, zt), 1)
    return C.argmax(axis=1)


def escape():
    y, zt, em, gb = escape_runs()
    n, t = 300, np.arange(300)
    show = [*range(0, 20), 22, 25, 30, 35, 40, 50, 59]
    err = {k: np.array([np.mean(majority(zt, z)[z] != zt) for z, _, _ in runs]) for k, runs in (("EM", em), ("Gibbs", gb))}
    frames, ms = [], []
    for s in show:
        fig = plt.figure(figsize=(10.4, 5.0))
        for i, (runs, name, col) in enumerate(((em, "EM", ORANGE), (gb, "Gibbs", BLUE))):
            z, mu, sd = runs[s]
            m = majority(zt, z)
            ok = m[z[:n]] == zt[:n]
            ax = fig.add_axes([0.045, 0.535 - 0.445 * i, 0.60, 0.325])
            for k in np.unique(z[:n]):
                ax.axhspan(mu[k] - sd[k], mu[k] + sd[k], color="#efefef", zorder=0)
                ax.axhline(mu[k], color="#a0a0a0", lw=1, zorder=1)
            ax.scatter(t[ok], y[:n][ok], s=11, c=[GROUP[g] for g in zt[:n][ok]], zorder=3, linewidths=0)
            ax.scatter(t[~ok], y[:n][~ok], s=17, c=RED, marker="x", zorder=4, linewidths=1.1)
            ax.set_ylim(-8, 8)
            ax.set_xlim(-3, n + 2)
            ax.grid(False)
            ax.set_yticks([])
            ax.set_xticks([])
            ax.set_title(f"{'EM: averages over the hidden states' if i == 0 else 'Gibbs sampling: draws the hidden states'}", fontsize=11, color=col, loc="left")
            ax.text(1.0, 1.03, f"{100 * err[name][s]:.1f} % wrong", transform=ax.transAxes, ha="right", fontsize=11, color=RED if err[name][s] > 0.05 else INK, fontweight="bold")
        ax.set_xlabel("one of ten sequences; bands: mean ± s.d. of every state;  red: wrong state", fontsize=9)
        q = fig.add_axes([0.725, 0.15, 0.255, 0.68])
        for name, col in (("EM", ORANGE), ("Gibbs", BLUE)):
            q.plot(np.arange(1, s + 2), 100 * err[name][: s + 1], color=col, lw=2.2, label=name)
            q.plot(s + 1, 100 * err[name][s], "o", color=col, ms=7)
        q.set_xscale("log")
        q.set_xlim(0.9, 65)
        q.set_ylim(-1, 1.08 * 100 * max(e.max() for e in err.values()))
        q.set_xticks([1, 2, 5, 10, 20, 50], ["1", "2", "5", "10", "20", "50"])
        q.minorticks_off()
        q.set_xlabel("passes over the data")
        q.set_title("wrong states (%)", fontsize=11)
        q.legend(loc="center right", fontsize=9.5)
        fig.text(0.5, 0.95, f"Same data, same start, pass {s + 1}", ha="center", fontsize=12.5, color=INK, fontweight="bold")
        frames.append(frame(fig, 100))
        ms.append(1400 if s == 0 else 450 if s < 12 else 300)
    ms[-1] = 3500
    write_gif(frames, ms, OUT / "gibbs_against_em.gif", accents=(*GROUP, ORANGE, RED, INK2))


# ============================================================================================ social preview
def preview():
    import run_stochastic as R
    from dwt_hdphmm import BASELINES, wzp
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.inference.pilot import amplitude_to_filter
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    from dwt_hdphmm.stochastic.samplers import gibbs
    lr, hr, A, _ = learned_filters()
    crop = (slice(24, 104), slice(40, 160))
    fig = plt.figure(figsize=(12.8, 6.4))
    fig.text(0.045, 0.855, "Image interpolation based on\n2D-DWT and HDP-HMM", fontsize=27, color=INK, fontweight="bold", va="top", linespacing=1.25)
    fig.text(0.045, 0.615, "Learn a wavelet filter bank from 30 image pairs.\nSix HDP-HMM samplers, EM and exact posteriors.\n"
                           "Python and MATLAB, every figure reproducible.", fontsize=15, color=INK2, va="top", linespacing=1.6)
    for i, (im, t, c) in enumerate(((BASELINES["bicubic"](lr), "bicubic", INK2), (wzp(lr, amplitude_to_filter(A[-1][1:])), "learned filter", BLUE))):
        ax = fig.add_axes([0.045 + 0.235 * i, 0.06, 0.225, 0.285])
        ax.imshow(to_uint8_range(im)[crop], cmap="gray", vmin=0, vmax=255, aspect="auto")
        bare(ax)
        ax.set_title(t, fontsize=13, color=c)
    obs, zt, prior, _, _ = R.ladder_problems()["four states"]
    T, n = 144, 300
    run = gibbs(obs, "blocked", 12, prior, T, 0, 1, KernelRNG(6, R.stream(0, 0, 868)), init="one", z_true=zt)
    Z = np.take_along_axis(run.theta.mu, run.z[:, :n], axis=1).T
    ax = fig.add_axes([0.56, 0.10, 0.40, 0.76])
    ax.imshow(Z, aspect="auto", cmap=DIVERGING, vmin=-5, vmax=5, interpolation="nearest")
    bare(ax)
    ax.set_title("a Gibbs sampler discovers four hidden states", fontsize=15, color=INK, pad=10)
    ax.set_xlabel("sweep", fontsize=13)
    ax.set_ylabel("position in the sequence", fontsize=13)
    OUT.mkdir(parents=True, exist_ok=True)
    frame(fig, 100).quantize(200).save(OUT / "social_preview.png")
    print("wrote media/social_preview.png", Image.open(OUT / "social_preview.png").size)


if __name__ == "__main__":
    todo = {"learning": learning, "before": before, "escape": escape, "preview": preview}
    for k in sys.argv[1:] or todo:
        todo[k]()
