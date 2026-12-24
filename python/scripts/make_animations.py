"""Moving figures: one for every section of the design, from the wavelet transform to the check of the results.

    python python/scripts/make_animations.py                       # all of them: docs/motion/*.gif, about three minutes
    python python/scripts/make_animations.py restaurant gratings   # some of them
    python python/scripts/make_animations.py --sheet restaurant    # also nine of its frames on one page (results/cache/motion/)

Nothing is drawn by hand: every curve, map and count is computed here with the functions and the seeds of the experiments, or read
from results/.  docs/20_motion_figures.md shows them all and says what to look at.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import _environment  # noqa: E402,F401  (before NumPy: runs repeat bit for bit)

import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_figures as mf  # noqa: E402
from make_figures import AQUA, AXIS, BLUE, GREEN, INK, INK2, MAGENTA, ORANGE, RED, SEQ_BLUE, VIOLET, YELLOW, plt  # noqa: E402
from make_media import bare, frame, write_gif  # noqa: E402
from matplotlib.colors import LinearSegmentedColormap, ListedColormap  # noqa: E402
from matplotlib.patches import Circle, Rectangle, Wedge  # noqa: E402
from PIL import Image  # noqa: E402

ROOT = mf.ROOT
OUT = ROOT / "docs" / "motion"
RES = ROOT / "results"
SHEETS = RES / "cache" / "motion"                                      # contact sheets, not versioned
PENCIL = LinearSegmentedColormap.from_list("pencil", ["#ffffff", "#c9d6e6", "#5b7fae", "#10274a"])     # size of a detail: white = none
TWO = ListedColormap([VIOLET, AQUA, "#ffffff"])                                                          # one group, two groups, not yet
STATES = [BLUE, ORANGE, AQUA, VIOLET, YELLOW, MAGENTA, GREEN, RED, "#5f8f86", "#8a5a00", INK2, "#0e3d7e"]
STYLE = {"font.size": 12, "axes.titlesize": 12.5, "axes.labelsize": 12, "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11}
SHEET, PICK = False, []


def ease(n: int) -> np.ndarray:
    """n values from 0 (left out) to 1 that start and end slowly."""
    t = np.arange(1, n + 1) / n
    return t * t * (3.0 - 2.0 * t)


class Reel:
    """Frames of one size with a title and a caption that says what happens."""

    def __init__(self, name: str, title: str, size=(8.4, 5.0), colors: int = 64, accents=(BLUE, ORANGE, INK2), greys: int = 0):
        self.name, self.title, self.size, self.colors, self.accents, self.greys = name, title, size, colors, accents, greys
        self.frames, self.ms, self.said = [], [], set()

    def figure(self, caption: str = "", color=INK2):
        fig = plt.figure(figsize=self.size)
        fig.text(0.5, 0.945, self.title, ha="center", va="center", fontsize=14, fontweight="bold", color=INK)
        t = fig.text(0.5, 0.042, caption, ha="center", va="center", fontsize=12.5, color=color)
        if caption not in self.said:
            self.said.add(caption)
            w = t.get_window_extent(fig.canvas.get_renderer()).width / fig.bbox.width
            if w > 0.985:
                raise ValueError(f"{self.name}: caption too long ({100 * w:.0f} % of the width): {caption}")
        return fig

    def add(self, fig, ms: int = 80):
        self.frames.append(frame(fig, 100))
        self.ms.append(ms)

    def hold(self, ms: int):
        self.ms[-1] = ms

    def write(self):
        path = OUT / f"{self.name}.gif"
        write_gif(self.frames, self.ms, path, self.colors, self.accents, self.greys)
        if SHEET:
            self.sheet(path)

    def sheet(self, path):
        """Nine frames of the written file on one page, for a look at the result."""
        g, frames = Image.open(path), []
        for i in range(g.n_frames):
            g.seek(i)
            frames.append(g.convert("RGB"))
        k = np.unique(np.linspace(0, len(frames) - 1, 9).astype(int)) if not PICK else [min(i, len(frames) - 1) for i in PICK]
        w, h = frames[0].size
        s = Image.new("RGB", (3 * w, -(-len(k) // 3) * h), "white")
        for i, j in enumerate(k):
            s.paste(frames[j], ((i % 3) * w, (i // 3) * h))
        SHEETS.mkdir(parents=True, exist_ok=True)
        s.resize((int(s.width * 0.62), int(s.height * 0.62)), Image.LANCZOS).save(SHEETS / f"{self.name}.png")


def picture(fig, box, im, title=None, color=INK, cmap="gray", vmin=0, vmax=255):
    ax = fig.add_axes(box)
    ax.imshow(im, cmap=cmap, vmin=vmin, vmax=vmax, interpolation="nearest", aspect="auto")
    bare(ax)
    if title:
        ax.set_title(title, fontsize=12, color=color, pad=5)
    return ax


def fold_a_model():
    """The bundled model of fold A: trained without the image 'camera'."""
    from dwt_hdphmm import Model
    return Model.load(ROOT / "models" / "dwt_hdphmm_bicubic_x2_foldA.npz")


def size_of(B, scale=None):
    """|B| on 0 ... 1; white = 0 in the colour map PENCIL."""
    s = np.percentile(np.abs(B), 99.3) if scale is None else scale
    return np.clip(np.abs(B) / s, 0, 1) ** 0.8


# ================================================================================== 0. the whole method (chapters 1, 3)
def pipeline():
    from dwt_hdphmm import BASELINES, degrade
    from dwt_hdphmm.datasets import gallery, training_images_for
    from dwt_hdphmm.dwt import wavedec2
    from dwt_hdphmm.filters import SQRT2, daub8_start, half_to_amplitude
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.interscale import predict_details
    from dwt_hdphmm.dwt import idwt2
    from dwt_hdphmm.metrics import psnr
    M = fold_a_model()
    hr = mf.load_test_image("camera")
    lr = degrade(hr)
    n = lr.shape[0]
    dec = wavedec2(lr, M.h, 3)
    W, G, T = predict_details(lr, M.h, M.interscale)
    out = to_uint8_range(idwt2(2.0 * lr, *W, M.h))
    bic = to_uint8_range(BASELINES["bicubic"](lr))
    pairs = gallery(training_images_for("A"), 30)[0]
    ink = lambda B, s: 255.0 * (1.0 - 0.94 * size_of(B, s))
    top = np.percentile(np.abs(np.concatenate([b.ravel() for b in dec[1]])), 99.3)

    def quad(a, d):
        """Four images as one: ``a`` top left, the details LH below, HL right, HH diagonal."""
        return np.vstack([np.hstack([a, d[1]]), np.hstack([d[0], d[2]])])
    pyramid = np.clip(dec["LL"] / 8.0, 0, 255)
    for k in (3, 2, 1):
        pyramid = quad(pyramid, [ink(b, top * (1.0, 1.5, 2.2)[k - 1]) for b in dec[k]])
    empty = [np.full((n, n), 255.0)] * 3
    shapes, weighed = [ink(b, top) for b in T], [ink(b, top) for b in W]
    sheet = np.full((5 * 66 - 2, 6 * 66 - 2), 255.0)
    for i, (_, Y) in enumerate(pairs):
        r, c = divmod(i, 6)
        sheet[66 * r:66 * r + 64, 66 * c:66 * c + 64] = Y[:128:2, :128:2]
    start, a1 = half_to_amplitude(daub8_start()) / SQRT2, half_to_amplitude(M.c) / SQRT2
    R = Reel("whole_method", "From a small image to a large one", greys=36, accents=(BLUE, ORANGE, INK2))
    steps = ("learn", "split", "spread", "weigh", "join")
    A, B = [0.045, 0.12, 0.44, 0.595], [0.515, 0.12, 0.44, 0.595]

    def show(k, left, lt, right, rt, caption, ms, cross=False, rc=INK, curve=None):
        fig = R.figure(caption)
        ax = page(fig)
        for i, t in enumerate(steps):
            x = 1.02 + 1.29 * i
            ax.add_patch(Rectangle((x, 4.13), 1.17, 0.30, fc=BLUE if i == k else "#efefef", ec="none"))
            ax.text(x + 0.585, 4.275, f"{i + 1}  {t}", ha="center", va="center", fontsize=12, color="white" if i == k else INK2, fontweight="bold" if i == k else "normal")
        for box, im, t, c in ((A, left, lt, INK), (B, right, rt, rc)):
            if im is None:
                continue
            if t == "small image":                                     # drawn half as large as the large one
                box = [box[0] + box[2] / 4, box[1] + box[3] / 4, box[2] / 2, box[3] / 2]
            q = picture(fig, box, im, None)
            q.set_title(t, fontsize=12, color=c, pad=5)
            q.add_patch(Rectangle((0, 0), 1, 1, transform=q.transAxes, fill=False, ec=AXIS, lw=1))
            if cross and box is B:
                m = im.shape[0] / 2 - 0.5
                q.plot([m, m], [-0.5, 2 * m + 0.5], color=ORANGE, lw=1.5)
                q.plot([-0.5, 2 * m + 0.5], [m, m], color=ORANGE, lw=1.5)
        if curve is not None:
            q = fig.add_axes([0.565, 0.20, 0.39, 0.515])
            q.plot(range(8), start, "--", color=INK2, lw=1.6, label="classic wavelet")
            q.plot(range(8), start + curve * (a1 - start), "o-", color=BLUE, lw=2.6, ms=7, label="learned filter")
            q.set_ylim(-0.12, 1.6)
            q.set_yticks([0, 0.5, 1, 1.5])
            q.set_xticks([1, 4, 7], ["coarse", "medium", "fine"])
            q.legend(loc="lower left")
            q.set_title("strength of each frequency", fontsize=12, pad=5)
        R.add(fig, ms)
    show(-1, lr, "small image", np.full((n, n), 255.0), "large image?", "Given: a small image. Wanted: the image of twice its size.", 2600)
    say = "Learn once, from thirty pairs of small and large images: a filter of seven numbers."
    show(0, sheet, "thirty large training images", None, "", say, 1500, curve=0.0)
    for t in ease(6):
        show(0, sheet, "thirty large training images", None, "", say, 130, curve=t)
    R.hold(2400)
    show(1, lr, "small image", pyramid, "its own details at three scales", "Split the small image with this filter. Its details show where edges are.", 3600)
    show(2, lr, "small image", quad(lr, empty), "wavelet transform of the large image", "The small image is one quarter of what we need. Three quarters are missing.", 3200, True)
    for j in range(1, 4):
        show(2, pyramid, "details of the small image", quad(lr, shapes[:j] + empty[j:]), "wavelet transform of the large image", "Spread the finest details to twice their size: this is where the missing ones must be.", 650, True)
    R.hold(2600)
    show(3, quad(lr, shapes), "before", quad(lr, weighed), "after", "Weigh them: a hidden Markov model over the scales sets how much of them to add.", 3800, True)
    a, b = psnr(hr, bic), psnr(hr, out)
    show(4, quad(lr, weighed), "four quarters", out, f"large image: {b:.2f} dB", "Join the quarters with the same filter, backwards. Done.", 3400, rc=BLUE)
    c = (slice(100, 190), slice(236, 332))
    show(4, bic[c], f"bicubic interpolation: {a:.2f} dB", out[c], f"this method: {b:.2f} dB", "A closer look beside bicubic interpolation.", 4600, rc=BLUE)
    R.write()


# ================================================================= 1. what a small image loses (chapters 1, 2.3)
def split():
    from dwt_hdphmm import degrade, wzp
    from dwt_hdphmm.dwt import analysis_matrix
    from dwt_hdphmm.filters import daub8_start, half_to_full, qmf
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.metrics import psnr
    full = mf.load_test_image("camera")
    X = full[56:248, 128:320]                                          # 192 x 192
    n = X.shape[0]
    h = half_to_full(daub8_start())
    Al, Ah = analysis_matrix(h, n), analysis_matrix(qmf(h), n)
    L, H = X @ Al.T, X @ Ah.T
    LL, LH, HL, HH = Al @ L, Ah @ L, Al @ H, Ah @ H
    grey = lambda B, g: 255.0 * np.clip(B / g, 0, 1)
    ink = lambda B, s: 255.0 * (1.0 - 0.94 * size_of(B, s))            # details as pencil lines
    s1, s2 = np.percentile(np.abs(H), 99.3), np.percentile(np.abs(np.r_[LH, HL]), 99.3)
    rows = np.hstack([grey(L, 255 * np.sqrt(2)), ink(H, s1)])
    quad = np.vstack([np.hstack([grey(LL, 510), ink(HL, s2)]), np.hstack([ink(LH, s2), ink(HH, s2)])])
    R = Reel("wavelet_split", "What a small image loses", greys=36)
    A, B = [0.06, 0.135, 0.405, 0.68], [0.535, 0.135, 0.405, 0.68]
    m = n // 2

    def two(caption, left, right, lt, rt, band=None, ms=70, marks=()):
        fig = R.figure(caption)
        a = picture(fig, A, left, lt)
        if band is not None:
            (x, y, w, q) = band
            a.add_patch(Rectangle((x, y), w, q, fc=ORANGE, alpha=0.35, ec=ORANGE, lw=1.6))
        b = picture(fig, B, right, rt)
        b.add_patch(Rectangle((-0.5, -0.5), n, n, fill=False, ec=AXIS, lw=1))
        for x, y, t, c in marks:
            b.text(x, y, t, ha="center", va="center", fontsize=11.5, color=c, fontweight="bold",
                   bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="none", alpha=0.85))
        R.add(fig, ms)
        return b
    blank = np.full((n, n), 255.0)
    two("An image. A filter with 16 numbers will slide over it.", X, blank, "image, 192 × 192", "", ms=2000)
    for k in range(1, 17):                                             # every row: low-pass left, high-pass right
        out, c = blank.copy(), 6 * k
        out[:, :c], out[:, m:m + c] = rows[:, :c], rows[:, m:m + c]
        two("Along the rows: the low-pass filter averages, the high-pass filter takes differences.", X, out, "image, 192 × 192", "averages   |   differences",
            (12 * k - 14, -0.5, 16, n), 100)
    R.hold(1500)
    for k in range(1, 17):                                             # every column of the result
        out, c = blank.copy(), 6 * k
        out[:c], out[m:m + c] = quad[:c], quad[m:m + c]
        two("Then the same along the columns.", rows, out, "averages   |   differences", "four small images", (-0.5, 12 * k - 14, n, 16), 100)
    names = ((m / 2, 9, "LL: small copy", BLUE), (1.5 * m, 9, "HL: vertical edges", ORANGE), (m / 2, m + 9, "LH: horizontal edges", ORANGE), (1.5 * m, m + 9, "HH: diagonals", ORANGE))
    two("One small copy and three kinds of details. Together they hold everything.", X, quad, "image, 192 × 192", "four small images", ms=3200, marks=names)
    for t in ease(8):
        q = quad.copy()
        for a, b in ((0, 1), (1, 0), (1, 1)):
            q[a * m:(a + 1) * m, b * m:(b + 1) * m] += t * (255.0 - q[a * m:(a + 1) * m, b * m:(b + 1) * m])
        two("But whoever has only the small image has only LL. The details are lost.", X, q, "image, 192 × 192", "four small images", ms=130, marks=names[:1])
    R.hold(2600)
    lr = degrade(full)
    c = (slice(56, 248), slice(128, 320))
    old, new = to_uint8_range(wzp(lr, h)), to_uint8_range(wzp(lr, fold_a_model().h))
    a, b = psnr(full, old), psnr(full, new)
    two("Back to full size without the details: a blurred image …", X, old[c], "original", f"classic wavelet filter: {a:.2f} dB", ms=3000)
    ax = two("… and less blurred with the filter that this method learns from image pairs.", X, new[c], "original", f"learned filter: {b:.2f} dB", ms=4200)
    ax.set_title("")
    R.write()


# ================================================================ 2. seven sliders (chapters 2.1, 12.7)
def equalizer():
    from dwt_hdphmm import degrade, wzp
    from dwt_hdphmm.examples.wavelets import design_from_amplitudes
    from dwt_hdphmm.filters import SQRT2, daub8_start, frequency_response, half_to_amplitude
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.metrics import psnr
    hr = mf.load_test_image("camera")
    lr = degrade(hr)
    crop = (slice(100, 190), slice(236, 326))
    a0 = half_to_amplitude(daub8_start()) / SQRT2
    a1 = half_to_amplitude(fold_a_model().c) / SQRT2
    R = Reel("equalizer", "The filter is an equalizer with seven sliders", greys=36)

    def show(a, move, caption, ms):
        h = design_from_amplitudes(a)
        out = to_uint8_range(wzp(lr, h))
        fig = R.figure(caption)
        ax = fig.add_axes([0.065, 0.20, 0.47, 0.60])
        for k in range(1, 8):
            c = ORANGE if k == move else BLUE
            ax.plot([k, k], [-0.2, 1.55], color="#dcdcdc", lw=5, solid_capstyle="round", zorder=1)
            ax.plot([k, k], [-0.2, a[k]], color=c, lw=5, solid_capstyle="round", zorder=2, alpha=0.55)
            ax.add_patch(Rectangle((k - 0.27, a[k] - 0.055), 0.54, 0.11, fc=c, ec="white", lw=1.2, zorder=4))
        w, H = frequency_response(h, 200)
        phase = np.exp(1j * w * 7.5)
        ax.plot(8 * w / np.pi, np.real(H * phase) / SQRT2, color=INK, lw=1.6, zorder=3)
        ax.set_xlim(0, 7.7)
        ax.set_ylim(-0.32, 1.62)
        ax.set_xticks(range(1, 8), ["coarse", "", "", "medium", "", "", "fine"])
        ax.set_yticks([0, 0.5, 1, 1.5])
        ax.grid(False)
        ax.set_title("strength of each frequency", fontsize=12)
        picture(fig, [0.60, 0.165, 0.355, 0.635], out[crop], f"interpolated image: {psnr(hr, out):.2f} dB", BLUE if move is None else INK)
        R.add(fig, ms)
    show(a0, None, "Seven numbers fix the filter. Here they stand as in a classic wavelet.", 2800)
    say = {1: "Slider 1: large shapes get halos.", 2: "Slider 2: broad edges swell or fade.", 3: "Slider 3: contrast of the edges.", 4: "Slider 4: sharpness.",
           5: "Slider 5: the finest lines the small image holds, and false ones.", 6: "Slider 6: a grid of pixels appears.", 7: "Slider 7: a finer grid."}
    for k in range(1, 8):
        for d, ms in ((0.22, 130), (0.42, 850), (0.05, 130), (-0.38, 850), (-0.16, 130)):
            a = a0.copy()
            a[k] += d
            show(a, k, say[k], ms)
    for t in np.r_[0.0, ease(6)]:
        show(a0 + t * (a1 - a0), None, "Thirty image pairs teach where to put them: up in the middle, down above.", 170)
    R.hold(4200)
    R.write()


# ================================================================== 3. the cascade algorithm (chapter 12.1)
def cascade():
    from dwt_hdphmm.examples.wavelets import cascade as run
    from dwt_hdphmm.filters import daubechies_filter
    R = Reel("cascade", "Sixteen numbers grow into a wavelet", colors=40)
    h = daubechies_filter(8)

    def show(h, i, caption, ms, label):
        t, phi, psi = run(h, i)
        fig = R.figure(caption)
        ax = fig.add_axes([0.07, 0.20, 0.24, 0.58])
        ax.vlines(range(h.size), 0, h, color=VIOLET, lw=2)
        ax.plot(range(h.size), h, "o", color=VIOLET, ms=5)
        ax.axhline(0, color=AXIS, lw=1)
        ax.set_xlim(-1, 16)
        ax.set_ylim(-0.55, 0.95)
        ax.set_xticks([0, 5, 10, 15])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(label)
        for j, (f, c, name) in enumerate(((phi, BLUE, "scaling function: averages"), (psi, ORANGE, "wavelet: differences"))):
            ax = fig.add_axes([0.375, 0.52 - 0.355 * j, 0.60, 0.265])
            if t.size < 70:
                ax.vlines(t, 0, f, color=c, lw=1.6)
                ax.plot(t, f, "o", color=c, ms=3.4)
            else:
                ax.fill_between(t, 0, f, color=c, alpha=0.18, lw=0)
                ax.plot(t, f, color=c, lw=2)
            ax.axhline(0, color=AXIS, lw=1)
            ax.set_xlim(-0.4, 15.4)
            ax.set_ylim(-1.45, 1.75)
            ax.set_yticks([])
            ax.set_xticks([0, 5, 10, 15] if j else [], None)
            ax.grid(False)
            ax.text(0.995, 0.96, name, transform=ax.transAxes, ha="right", va="top", color=c, fontsize=12)
        R.add(fig, ms)
    for i in range(1, 9):
        n = 15 * (2 ** i - 1) + 1
        show(h, i, "The filter itself: 16 numbers." if i == 1 else f"Round {i}: put zeros between the values, filter again: {n:,} values.", 2400 if i == 1 else 1300, "filter, 16 taps")
    R.hold(3200)
    blind = ("a constant", "a straight line", "a parabola", "a cubic curve")
    for N in range(1, 9):
        what = blind[N - 1] if N <= 4 else f"polynomials of degree {N - 1}"
        show(daubechies_filter(N), 8, f"{2 * N} taps: the wavelet does not see {what}." + (" Each pair of taps buys one degree." if N == 8 else ""),
             1500 if N <= 4 else 900, f"filter, {2 * N} taps")
    R.hold(3600)
    R.write()


# =============================================================== 4. climbing to the best filter (chapters 2.4, 12.9)
def landscape():
    from dwt_hdphmm.datasets import gallery, training_images_for
    from dwt_hdphmm.examples.wavelets import WZPEvaluator, amplitude_landscape
    from dwt_hdphmm.filter_learning import lm_fit
    from dwt_hdphmm.filters import SQRT2, daub8_start, half_to_amplitude
    pairs = gallery(training_images_for("A"), 30)[0]
    pair, c0 = pairs[12], daub8_start()
    amp = lambda c: half_to_amplitude(c) / SQRT2
    it = [amp(c0)] + [amp(lm_fit(*pair, c0, k)[0]) for k in (1, 2, 3)]
    tops = np.array([amp(lm_fit(*q, c0, 8)[0]) for q in pairs])
    ev = WZPEvaluator([pair])
    db = [ev.mean_psnr_amplitudes(a) for a in it]
    bins = (3, 5)
    gx, gy = np.linspace(0.86, 1.52, 56), np.linspace(-0.16, 0.42, 56)
    Z = amplitude_landscape(ev, it[-1], bins, gx, gy)
    R = Reel("landscape", "Climbing to the best filter of one image pair", colors=64)
    V, x = -np.sqrt(Z.max() - Z), np.arange(8)                         # rings at equal steps of the root of the loss
    levels = np.linspace(V.min(), 0.0, 10)

    def show(a, done, value, caption, ms, dots=0):
        fig = R.figure(caption)
        ax = fig.add_axes([0.085, 0.205, 0.40, 0.59])
        ax.contourf(gx, gy, V, levels=levels, cmap=SEQ_BLUE, alpha=0.35 if dots else 1.0)
        if dots:
            ax.plot(tops[:dots, bins[0]], tops[:dots, bins[1]], "o", color=ORANGE, ms=7, mec="white", mew=1.0)
        else:
            P = np.array([[q[bins[0]], q[bins[1]]] for q in done])
            ax.plot(P[:, 0], P[:, 1], "-", color=ORANGE, lw=2.4)
            ax.plot(P[:-1, 0], P[:-1, 1], "o", color=ORANGE, ms=6)
            ax.plot(P[-1, 0], P[-1, 1], "o", color=ORANGE, ms=13, mec="white", mew=1.8)
        ax.set_xlim(gx[0], gx[-1])
        ax.set_ylim(gy[0], gy[-1])
        ax.set_xlabel("slider 3")
        ax.set_ylabel("slider 5")
        ax.grid(False)
        ax.set_title("the tops of thirty image pairs" if dots else "quality of the image: darker = better")
        ax = fig.add_axes([0.575, 0.205, 0.40, 0.59])
        ax.plot(x, it[0], "--", color=INK2, lw=1.6, label="start: classic wavelet")
        for q in tops[:dots]:
            ax.plot(x, q, color=ORANGE, lw=1.1, alpha=0.6)
        if not dots:
            ax.plot(x, a, "o-", color=ORANGE, lw=2.4, ms=7, label="filter now")
        else:
            ax.plot([], [], color=ORANGE, lw=1.4, label="best filter of each pair")
        ax.set_xlim(-0.2, 7.2)
        ax.set_ylim(-0.15, 1.65)
        ax.set_xticks(x)
        ax.set_xlabel("slider")
        ax.legend(loc="lower left")
        ax.set_title("all seven sliders" if dots else f"all seven sliders: {value:.2f} dB")
        R.add(fig, ms)
    show(it[0], [it[0]], db[0], "For one small and one large image the best filter is the top of a hill.", 2800)
    for k in range(1, len(it)):
        n = max(2, int(np.ceil(np.abs(it[k] - it[k - 1]).max() / 0.035)))
        for t in ease(n):
            a = it[k - 1] + t * (it[k] - it[k - 1])
            show(a, it[:k] + [a], ev.mean_psnr_amplitudes(a), f"Step {k}: slope and curvature say where to go and how far.", 90)
        R.hold(1200)
    show(it[k], it[:k + 1], db[k], f"At the top after three steps: {db[k] - db[0]:.2f} dB better.", 2400)
    for d in range(1, 31):
        show(None, None, None, "Every pair has its own hill. What do the thirty tops have in common?", 90, d)
    R.hold(4200)
    R.write()


# ======================================================= 5. groups without a fixed number (chapters 2.6, 11.3)
def page(fig):
    """Axes in inches over the whole frame."""
    ax = fig.add_axes([0, 0, 1, 1], zorder=-1)
    ax.set_xlim(0, fig.get_figwidth())
    ax.set_ylim(0, fig.get_figheight())
    ax.axis("off")
    return ax


def seat(k: int, r: float) -> np.ndarray:
    a = np.pi / 2 - 2 * np.pi * k / 10
    return (r + 0.13 + 0.17 * (k // 10)) * np.array([np.cos(a), np.sin(a)])


def restaurant():
    from dwt_hdphmm.examples.dp import expected_tables
    from dwt_hdphmm.rng import PortableRNG
    u, alpha, n = PortableRNG(133).uniform(24), 1.0, 18
    R = Reel("restaurant", "The Chinese restaurant: groups without a fixed number", colors=48, accents=(*STATES[:6], INK2))
    X = lambda k: np.array([1.0 + 1.28 * k, 2.95])
    door, z = np.array([4.2, 4.28]), []

    def show(i, pos, caption, ms, weights=True):
        fig = R.figure(caption)
        ax = page(fig)
        cnt = np.bincount(z, minlength=0) if z else np.zeros(0, dtype=int)
        K = len(cnt)
        for k in range(K + 1):
            c = STATES[k] if k < K else AXIS
            ax.add_patch(Circle(X(k), 0.36, fc=c if k < K else "white", ec=c, lw=1.6, ls="-" if k < K else "--", alpha=0.9 if k < K else 1))
            ax.text(*X(k), "new" if k == K else "", ha="center", va="center", color=INK2, fontsize=11)
            if weights:
                w, tot = (cnt[k] if k < K else alpha), len(z) + alpha
                ax.add_patch(Rectangle((X(k)[0] - 0.22, 0.82), 0.44, 1.05 * w / tot, fc=c if k < K else "#d9d9d9", ec="none"))
                ax.plot([X(k)[0] - 0.3, X(k)[0] + 0.3], [0.82, 0.82], color=AXIS, lw=1.2)
                ax.text(X(k)[0], 0.62, f"{w:.0f}/{tot:.0f}", ha="center", va="center", fontsize=12, color=INK)
        if weights:
            ax.text(0.12, 2.13, "probability", fontsize=11, color=INK2, va="center")
        seen = np.zeros(K + 1, dtype=int)
        for k in z:
            ax.add_patch(Circle(X(k) + seat(seen[k], 0.36), 0.075, fc=INK, ec="white", lw=0.6))
            seen[k] += 1
        if pos is not None:
            ax.add_patch(Circle(pos, 0.11, fc=INK, ec="white", lw=0.8, zorder=5))
            ax.text(pos[0] + 0.2, pos[1], f"guest {i + 1}", fontsize=11.5, color=INK, va="center", zorder=6)
        R.add(fig, ms)
    text = ["The first guest opens the first table.", "The next one joins it or opens another: 1 to 1.", "A table draws guests in proportion to those already there,",
            "… and with weight 1 a guest opens a new table."]
    for i in range(n):
        cnt = np.bincount(z) if z else np.zeros(0)
        w = np.r_[cnt, alpha] / (len(z) + alpha)
        k = int(np.searchsorted(np.cumsum(w), u[i]))
        say = text[min(i, 3)] if i < 6 else "Full tables fill up faster: a few large groups and some small ones."
        show(i, door, say, 1500 if i < 4 else 420 if i < 8 else 200)
        end = X(k) + seat(int(cnt[k]) if k < len(cnt) else 0, 0.36)
        for t in ease(5 if i < 8 else 3)[:-1]:
            show(i, door + t * (end - door), say, 60)
        z.append(k)
    show(n, None, f"Nobody fixed the number of groups. It grows slowly: about {expected_tables(100, alpha)[-1]:.0f} for 100 guests, {expected_tables(1000, alpha)[-1]:.0f} for 1,000.", 4800)
    R.write()


# ============================================================ 6. the walk behind the HDP-HMM (chapters 11.6, 11.9)
def franchise():
    from dwt_hdphmm.rng import PortableRNG
    rng, alpha, gamma, n = PortableRNG(4264), 1.0, 1.0, 34
    R = Reel("franchise", "Hidden states that share one menu: the HDP-HMM", colors=48, accents=(*STATES[:4], INK2))
    boxes = [(0.25, 2.72), (3.42, 2.72), (0.25, 1.02), (3.42, 1.02)]
    W, H = 3.0, 1.58
    tables, menu, path = [[]], [], []                                  # restaurant -> [dish, guests]; tables per dish; states so far

    def draw(w):
        return int(np.searchsorted(np.cumsum(w) / np.sum(w), rng.uniform1()))
    X = lambda j, t: np.array([boxes[j][0] + 0.55 + 0.93 * t, boxes[j][1] + 0.68])

    def show(j, pos, caption, ms, plate=None, order=None):
        fig = R.figure(caption)
        ax = page(fig)
        for q in range(4):
            x, y = boxes[q]
            if q >= len(tables):
                ax.add_patch(Rectangle((x, y), W, H, fc="none", ec=AXIS, lw=1.2, ls="--"))
                continue
            ax.add_patch(Rectangle((x, y), W, H, fc="white", ec=STATES[q], lw=3.4 if q == j else 1.2))
            ax.text(x + 0.08, y + H - 0.17, f"from state {q + 1}", fontsize=11, color=STATES[q], va="center", fontweight="bold")
            for t, (d, g) in enumerate(tables[q]):
                ax.add_patch(Circle(X(q, t), 0.25, fc=STATES[d], ec="none", alpha=0.9))
                for k in range(g):
                    ax.add_patch(Circle(X(q, t) + seat(k, 0.25), 0.058, fc=INK, ec="white", lw=0.5))
        ax.text(6.72, 4.17, "common menu", fontsize=12, color=INK, fontweight="bold", va="center")
        for d, m in enumerate(menu):
            ax.add_patch(Circle((6.9, 3.76 - 0.46 * d), 0.15, fc=STATES[d], ec=INK if d == order else "none", lw=1.8))
            ax.text(7.15, 3.76 - 0.46 * d, f"state {d + 1}: {m} table{'s' if m > 1 else ''}", fontsize=11, color=INK, va="center")
        if len(menu) < 4:
            ax.add_patch(Circle((6.9, 3.76 - 0.46 * len(menu)), 0.15, fc="white", ec=AXIS, lw=1.3, ls="--"))
            ax.text(7.15, 3.76 - 0.46 * len(menu), "a new state", fontsize=11, color=INK2, va="center")
        if plate is not None:
            ax.add_patch(Circle(plate[0], 0.15, fc=STATES[plate[1]], ec="white", lw=1, zorder=6))
        for i, k in enumerate(path):
            ax.add_patch(Rectangle((0.25 + 0.228 * i, 0.47), 0.215, 0.3, fc=STATES[k], ec="none"))
        if pos is not None:
            ax.add_patch(Circle(pos, 0.1, fc="white", ec=INK, lw=2.2, zorder=7))
        R.add(fig, ms)
    j, door = 0, lambda q: np.array([boxes[q][0] + W - 0.25, boxes[q][1] + H - 0.2])
    for i in range(n):
        slow = i < 6
        say = ("Every state has a restaurant. A guest there picks a table: its dish is the next state." if i < 3 else
               "A new table orders from the menu that all share: popular states come back." if i < 14 else "So all states send their successors to the same few states.")
        show(j, door(j), say, 1700 if i == 0 else 420 if slow else 110)
        w = np.array([g for _, g in tables[j]] + [alpha], dtype=float)
        t = draw(w)
        new = t == len(tables[j])
        end = X(j, t) + seat(0 if new else tables[j][t][1], 0.25)
        for q in ease(4 if slow else 2)[:-1]:
            show(j, door(j) + q * (end - door(j)), say, 70)
        if new:
            d = draw(np.array(menu + [gamma], dtype=float))
            assert t < 3 and d < 4                                     # this walk fits into the frame, nothing is cut off
            start = np.array([6.9, 3.76 - 0.46 * d])
            for q in ease(5 if slow else 3)[:-1]:
                show(j, end, say, 80, plate=(start + q * (X(j, t) - start), d), order=d)
            if d == len(menu):
                menu.append(0)
                if len(tables) < len(menu):
                    tables.append([])
            menu[d] += 1
            tables[j].append([d, 0])
        tables[j][t][1] += 1
        path.append(tables[j][t][0])
        show(j, None, say, 350 if slow else 90)
        j = path[-1]
    show(None, None, f"{n} steps used {len(menu)} states. More data may open another: the number is not fixed.", 4800)
    R.write()


# ========================================================================== 7. why blocking matters (chapter 10.3)
def ridge():
    from dwt_hdphmm.examples.gibbs import bivariate_theory, blocked_bivariate_normal, gibbs_bivariate_normal
    from dwt_hdphmm.rng import PortableRNG
    rho, n = (0.5, 0.97), 100
    paths = [gibbs_bivariate_normal(r, n, PortableRNG(75), start=q)[1] for r, q in zip(rho, ((-1.4, 1.5), (-2.0, -1.9)))]
    joint = blocked_bivariate_normal(rho[1], n, PortableRNG(2))
    worth = [1.0 / bivariate_theory(r)["iat"] for r in rho]
    R = Reel("gibbs_ridge", "Gibbs sampling walks along the axes", colors=40, accents=(BLUE, ORANGE, INK2))
    a = np.linspace(0, 2 * np.pi, 200)

    def show(m, caption, ms, law=False, block=None):
        """``m`` updates done; ``law`` draws the conditional density of the next one; ``block`` joint draws on the right."""
        fig = R.figure(caption)
        for i, r in enumerate(rho):
            ax = fig.add_axes([0.05 + 0.485 * i, 0.135, 0.425, 0.655])
            L = np.array([[1, 0], [r, np.sqrt(1 - r * r)]])
            for q in (1.0, 2.0):
                e = q * L @ np.array([np.cos(a), np.sin(a)])
                ax.fill(*e, color=BLUE if i == 0 else ORANGE, alpha=0.10, lw=0)
                ax.plot(*e, color=BLUE if i == 0 else ORANGE, lw=1.0, alpha=0.6)
            c = BLUE if i == 0 else ORANGE
            if block is not None and i == 1:
                ax.plot(joint[:block, 0], joint[:block, 1], "o", color=c, ms=5, mec="white", mew=0.5)
                t = f"both at once: {block} draws are worth {block}"
            else:
                P = paths[i][: m + 1]
                ax.plot(P[-13:, 0], P[-13:, 1], color=INK, lw=1.3)
                D = P[::2]
                ax.plot(D[:, 0], D[:, 1], "o", color=c, ms=5, mec="white", mew=0.5)
                ax.plot(P[-1, 0], P[-1, 1], "o", color=INK, ms=8, mec="white", mew=1)
                s = m // 2
                v = s * worth[i]
                t = ("weak link" if i == 0 else "strong link") if s < 8 else f"{s} sweeps are worth {v:.0f} draws" if v >= 9.5 else f"{s} sweeps are worth {v:.1f} draws"
                if law and m < 2 * n:
                    x, y = P[-1]
                    sd, g = np.sqrt(1 - r * r), np.linspace(-3.2, 3.2, 240)
                    mean = r * (y if m % 2 == 0 else x)
                    f = 0.85 * np.exp(-0.5 * ((g - mean) / sd) ** 2)
                    if m % 2 == 0:
                        ax.axhline(y, color=AXIS, lw=1)
                        ax.fill_between(g, y, y + f, color=AQUA, alpha=0.45, lw=0)
                    else:
                        ax.axvline(x, color=AXIS, lw=1)
                        ax.fill_betweenx(g, x, x + f, color=AQUA, alpha=0.45, lw=0)
            ax.set_xlim(-3.1, 3.1)
            ax.set_ylim(-3.1, 3.1)
            bare(ax)
            ax.set_title(t, fontsize=12.5, color=INK, pad=4)
        R.add(fig, ms)
    show(0, "Two unknowns. Hold one, look at the law of the other (green), and draw from it.", 2600, True)
    for m in range(1, 9):
        s = "Two unknowns. Hold one, look at the law of the other (green), and draw from it." if m < 4 else "Where the two are strongly linked, the green law is narrow: only short steps."
        show(m, s, 350)
        show(m, s, 800 if m < 5 else 450, True)
    for m in [*range(10, 41, 2), *range(46, 201, 6), 200]:
        show(m, "After a while the difference shows.", 110)
    show(200, f"A hundred sweeps are worth {100 * worth[0]:.0f} independent draws on the left, {100 * worth[1]:.0f} on the right.", 3400)
    for b in [*range(5, 101, 5)]:
        show(200, "The cure: draw linked quantities together. The method draws a whole path of states at once.", 90, block=b)
    R.hold(4200)
    R.write()


# ================================================================= 8. one sweep over the seven bins (chapters 2.7, 10.6)
def cycle():
    from dwt_hdphmm.inference.core import Problem
    from dwt_hdphmm.rng import PortableRNG
    from dwt_hdphmm.stochastic.chain import PartitionChain, log_target
    f = np.load(RES / "inference" / "pilot_problems.npz")
    pb = Problem(f["Y_A_J1"], f["W_A_J1"])
    y, ch, T = pb.Y[0], PartitionChain(log_target(pb)), 7
    exact = np.array([[ch.pi[ch.parts[:, a] == ch.parts[:, b]].sum() for b in range(T)] for a in range(T)])
    R = Reel("gibbs_cycle", "The sampler asks: which frequencies share one value?", colors=56, accents=(*STATES[:7], INK2))
    rng = PortableRNG(4)
    seed = [0, 0, 0, 0, 1, 1, 1]                                       # large in the passband, small in the stopband (Sect. 2.2)
    x = ch.index(seed)
    col = np.array(seed)                                               # colour of the group of every bin
    same = np.zeros((T, T))

    def options(t):
        """[(partition, probability, colour of the group that bin t joins or None)] given the other six bins."""
        out = []
        for q in np.flatnonzero(ch.nb[t] == ch.nb[t][x]):
            mates = [b for b in range(T) if b != t and ch.parts[q, b] == ch.parts[q, t]]
            out.append((q, ch.p[t][q], col[mates[0]] if mates else None))
        return out

    def show(caption, ms, t=None, opts=None, sweeps=0):
        fig = R.figure(caption)
        ax = fig.add_axes([0.075, 0.20, 0.50, 0.60])
        for c in np.unique(col):
            m = np.flatnonzero(col == c)
            v = np.sum(pb.W[0, m] * y[m]) / np.sum(pb.W[0, m])
            ax.plot([m[0] + 0.72, m[-1] + 1.28], [v, v], color=STATES[c], lw=9, alpha=0.28, solid_capstyle="round", zorder=1)
        for b in range(T):
            ax.plot(b + 1, y[b], "o", color="white" if b == t else STATES[col[b]], ms=15, mec=STATES[col[b]] if b != t else INK, mew=2, zorder=4)
        if opts:
            for _, p, c in sorted(opts, key=lambda o: -o[1]):
                if p < 0.005:
                    continue
                if c is None:
                    ax.text(t + 1, y[t] + (0.17 if t < 4 else 0.33), f"alone {100 * p:.0f} %", ha="center", va="bottom", fontsize=12, color=INK, zorder=6)
                    continue
                m = np.array([b for b in range(T) if col[b] == c and b != t])
                b = m[np.argmin(np.abs(m - t))]
                ax.plot([t + 1, b + 1], [y[t], y[b]], color=STATES[c], lw=1 + 9 * p, alpha=0.8, zorder=2)
                ax.text(b + 1, y[b] - 0.13, f"{100 * p:.0f} %", ha="center", va="top", fontsize=12, color=INK, zorder=6)
        ax.set_xlim(0.4, 7.6)
        ax.set_ylim(-0.33, 1.72)
        ax.set_xticks(range(1, 8), ["coarse", "", "", "medium", "", "", "fine"])
        ax.set_yticks([0, 0.5, 1, 1.5])
        ax.grid(False)
        ax.set_title("best filter of one image pair, coloured by group")
        q = fig.add_axes([0.645, 0.20, 0.335, 0.5625])
        S = same / max(sweeps, 1)
        M = np.where(np.triu(np.ones((T, T)), 1) > 0, exact, S)
        np.fill_diagonal(M, np.nan)
        q.imshow(np.ma.masked_invalid(M), cmap=SEQ_BLUE, vmin=0, vmax=1)
        q.plot([-0.5, T - 0.5], [-0.5, T - 0.5], color=AXIS, lw=1)
        bare(q)
        q.add_patch(Rectangle((-0.5, -0.5), T, T, fill=False, ec=AXIS, lw=1))
        q.set_title("how often two share a group", fontsize=12.5)
        q.text(0.5, -0.035, f"below: {sweeps:,} sweep{'s' if sweeps != 1 else ''}   above: exact", transform=q.transAxes, ha="center", va="top", fontsize=11, color=INK2)
        R.add(fig, ms)
        return np.abs(S - exact)[np.triu_indices(T, 1)].max()

    def update(t):
        nonlocal x
        o = options(t)
        q, _, c = o[min(int(np.searchsorted(np.cumsum([p for _, p, _ in o]), rng.uniform1())), len(o) - 1)]
        x = q
        col[t] = min(set(range(T)) - set(np.delete(col, t))) if c is None else c
    show("Start: two groups. Blue passes the filter, orange is held back.", 2400)
    for s in range(2):
        for t in range(T):
            say = "Take one bin out. Which group fits it, and how well? Then draw." if s == 0 else "Again and again: groups split, merge and exchange bins."
            show(say, (1500 if t < 3 else 900) if s == 0 else 420, t, options(t), s)
            update(t)
            show(say, 420 if s == 0 else 160, None, None, s)
        same += col[:, None] == col[None, :]
    done, d = 2, None
    for goal in (3, 4, 5, 6, 8, 10, 14, 20, 30, 50, 100, 200, 500, 1000, 2000, 5000):
        while done < goal:
            for t in range(T):
                update(t)
            same += col[:, None] == col[None, :]
            done += 1
        d = show("Count over many sweeps who sits together: the lower half fills in.", 260, None, None, done)
    show(f"The sampler's counts (below) match the exact probabilities (above) to {d:.2f}.", 4600, None, None, done)
    R.write()


# ================================================================================ 9. new samples between old ones (chapter 2.9)
def between():
    from scipy.interpolate import CubicSpline
    from dwt_hdphmm import degrade
    from dwt_hdphmm.dwt import wavedec2
    from dwt_hdphmm.interscale import residual_details
    from dwt_hdphmm.transband import cpcf_expand, eval_positions, minmod, spline_expand, transband
    R = Reel("transband", "Where the lost details must be", colors=56, accents=(BLUE, ORANGE, RED, INK2))
    along = np.array([3.1, 4.2, 5.6, 6.1, 5.4, 5.9, 7.2, 8.1, 7.7])
    hill = np.array([0, 0, 0.2, 0.5, 8.4, 9.0, 0.6, 0.2, 0])
    i = np.arange(9)
    fine = np.linspace(0, 8, 321)

    def cpcf(v, s):                                                    # the curve of Sect. 2.9 at any position
        q = np.r_[v[1], v[0], v, v[-1], v[-2]]
        d = q[:-2] - 2 * q[1:-1] + q[2:]
        g = np.minimum(np.floor(s).astype(int), v.size - 2)
        r = s - g
        return v[g] + r * (v[g + 1] - v[g]) + 0.5 * minmod(d[g + 1], d[g + 2]) * r * (r - 1)
    new = eval_positions(9)

    def curves(pen, caption, ms):
        fig = R.figure(caption)
        for k, (v, t) in enumerate(((along, "along an edge: a smooth line"), (hill, "across an edge: a hill"))):
            ax = fig.add_axes([0.05 + 0.485 * k, 0.16, 0.44, 0.625])
            f = fine[fine <= pen]
            sp = CubicSpline(i, v, bc_type="not-a-knot")
            if k == 0:
                ax.plot(f, sp(f), color=BLUE, lw=2.4)
                ax.plot(new[(new <= pen) & (new >= 0)], sp(new[(new <= pen) & (new >= 0)]), "o", color=BLUE, ms=7, mec="white", mew=0.8)
            else:
                ax.plot(f, sp(f), color=RED, lw=1.6, ls="--")
                ax.plot(f, cpcf(v, f), color=BLUE, lw=2.4)
                ax.plot(new[(new <= pen) & (new >= 0)], cpcf(v, new[(new <= pen) & (new >= 0)]), "o", color=BLUE, ms=7, mec="white", mew=0.8)
                ax.text(0.0, 0.97, "red: smooth line\nblue: keeps the\ncurvature", transform=ax.transAxes, va="top", fontsize=11.5, color=INK2, linespacing=1.4)
            ax.axhline(0, color=AXIS, lw=1)
            ax.plot(i, v, "s", color=INK, ms=8)
            ax.set_xlim(-0.4, 8.4)
            ax.set_ylim(-1.9, 10.6 if k else 9.6)
            bare(ax, None)
            ax.set_title(t, fontsize=12.5)
        R.add(fig, ms)
    curves(-1, "Details of the small image (squares). The large image needs twice as many.", 2600)
    for p in np.linspace(0.25, 8, 24):
        curves(p, "New values (dots) go a quarter step beside the old ones.", 100)
    R.hold(900)
    curves(8, "Beside the hill the smooth line dips below zero: a false edge. The blue one does not.", 3400)
    hr = mf.load_test_image("camera")
    lr, h = degrade(hr), fold_a_model().h
    B, W0 = wavedec2(lr, h, 3)[1][0], residual_details(lr, hr, h)[0]
    r, c, n = 26, 74, 48
    S, Tb = spline_expand(B, 1), transband(B, "LH")
    assert np.allclose(cpcf_expand(S, 0), Tb)
    s1, s0 = np.percentile(np.abs(B), 99.3), np.percentile(np.abs(W0), 99.3)
    small, wide = np.abs(B)[r:r + n, c:c + n] / s1, np.abs(S)[r:r + n, 2 * c:2 * c + 2 * n] / s1
    big, true = np.abs(Tb)[2 * r:2 * r + 2 * n, 2 * c:2 * c + 2 * n] / s1, np.abs(W0)[2 * r:2 * r + 2 * n, 2 * c:2 * c + 2 * n] / s0
    A, Bx = [0.05, 0.14, 0.42, 0.66], [0.53, 0.14, 0.42, 0.66]

    def bands(right, caption, ms, title, mark=None, left=small, lt=f"small image: {n} × {n} details"):
        fig = R.figure(caption)
        picture(fig, A, np.clip(left, 0, 1) ** 0.8, lt, cmap=PENCIL, vmax=1).add_patch(Rectangle((0, 0), 1, 1, transform=plt.gca().transAxes, fill=False, ec=AXIS, lw=1))
        ax = picture(fig, Bx, np.clip(right, 0, 1) ** 0.8, title, cmap=PENCIL, vmax=1)
        ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=AXIS, lw=1))
        if mark:
            ax.add_patch(Rectangle(mark[:2], *mark[2:], fc=ORANGE, ec="none", alpha=0.5))
        R.add(fig, ms)
    out = np.zeros((n, 2 * n))
    bands(out, "The same on an image: horizontal edges of a photograph.", 1800, "")
    for k in range(1, 13):
        out[:, : 8 * k] = wide[:, : 8 * k]
        bands(out, "First along the edges …", 90, f"{n} × {2 * n}", (8 * k - 2.5, -0.5, 3, n))
    out = np.repeat(wide, 2, axis=0)
    for k in range(1, 13):
        out[: 8 * k] = big[: 8 * k]
        bands(out, "… then across them.", 90, f"predicted places: {2 * n} × {2 * n}", (-0.5, 8 * k - 2.5, 2 * n, 3))
    bands(big, "… then across them.", 1200, f"predicted places: {2 * n} × {2 * n}")
    bands(true, "The places are mostly right. How strong, and with which sign? That is for the next step.", 4600, "true details of the large image", left=big, lt="predicted places")
    R.write()


# ============================================================== 10. coarse details announce fine ones (chapters 2.10, 18.3)
def scales():
    import run_stochastic as rs
    import run_stochastic_images as ri
    from dwt_hdphmm import degrade
    from dwt_hdphmm.stochastic import wavelet_tree as WT
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    from scipy.stats import spearmanr
    h = fold_a_model().h
    train = [WT.image_bands(X, h, Y)["LH"] for X, Y in ri.fold_gallery("A", 30)]
    std = WT.standardisation(train)
    th, _, _ = ri.learn(train, std, "chains", "gibbs", KernelRNG(22, rs.stream(0, False, 0, 0)))
    hr = mf.load_test_image("camera")
    b = WT.image_bands(degrade(hr), h, hr)["LH"]
    blank = lambda a: np.full_like(a, np.nan)
    seen = [WT.Bands(b.y3, blank(b.y2), blank(b.y1), b.T), WT.Bands(b.y3, b.y2, blank(b.y1), b.T), b]
    guess = [np.sqrt(WT.leaf_average(q, std, th, th.rs2, "chains")) for q in seen]
    truth = np.sqrt((b.W.reshape(b.y1.shape[0], 2, b.y1.shape[1], 2) ** 2).mean(axis=(1, 3)))     # size of the four children
    rho = [spearmanr(g.ravel(), truth.ravel())[0] for g in guess]
    r, c, n = 24, 64, 56                                               # crop at level 1
    big = lambda a, k: np.repeat(np.repeat(a[r // k:(r + n) // k, c // k:(c + n) // k], k, axis=0), k, axis=1)
    band = [big(b.y3, 4), big(b.y2, 2), big(b.y1, 1)]
    top = [np.percentile(a, 99.5) for a in (b.y3, b.y2, b.y1)]
    lo, hi = np.percentile(truth, 20), np.percentile(truth, 99)
    ink = lambda a: np.clip((np.log(a) - np.log(lo)) / (np.log(hi) - np.log(lo)), 0, 1)
    R = Reel("coarse_to_fine", "Coarse details announce fine ones", colors=56, accents=(BLUE, ORANGE, INK2))
    A, B = [0.05, 0.14, 0.42, 0.66], [0.53, 0.14, 0.42, 0.66]
    box = dict(fill=False, ec=AXIS, lw=1)

    def show(left, lt, right, rt, caption, ms, cell=None, rc=INK):
        fig = R.figure(caption)
        a = picture(fig, A, left, lt, cmap=PENCIL, vmax=1)
        a.add_patch(Rectangle((0, 0), 1, 1, transform=a.transAxes, **box))
        q = picture(fig, B, right, rt, rc, cmap=PENCIL, vmax=1)
        q.add_patch(Rectangle((0, 0), 1, 1, transform=q.transAxes, **box))
        if cell:
            for ax in (a, q):
                ax.add_patch(Rectangle((cell[1] - 0.5, cell[0] - 0.5), cell[2], cell[2], fill=False, ec=ORANGE, lw=2.2))
        R.add(fig, ms)
    none = np.zeros((n, n))
    name = ("coarse details (level 3)", "finer (level 2)", "finest of the small image (level 1)")
    say = ("Three transforms down: rough blocks that say where edges are.", "Every block has four children. Large parents have large children …",
           "… but not always. The hidden states learn how often.")
    show(np.clip(band[0] / top[0], 0, 1), name[0], none, "", "The horizontal edges of a small image, seen very coarsely.", 2400)
    old = none
    for k in range(3):
        g = ink(guess[k][r:r + n, c:c + n])
        step = (4, 2, 1)[k]
        now = old.copy()
        rows = list(range(0, n, 8))
        for i in rows:
            now[i:i + 8] = g[i:i + 8]
            show(np.clip(band[k] / top[k], 0, 1), name[k], now, "expected size of the lost details", say[k], 110, (i, 24, 4 * step if k == 0 else 2 * step))
        show(np.clip(band[k] / top[k], 0, 1), name[k], g, f"expected size: rank correlation {rho[k]:.2f}", say[k], 2400)
        old = g
    t = ink(truth[r:r + n, c:c + n])
    show(old, "expected size", t, "true size of the lost details", "The large image shows: places and sizes are mostly right.", 3000, rc=BLUE)
    w = b.W[2 * r:2 * r + 2 * n, 2 * c:2 * c + 2 * n]
    sg = np.sign(w[::2, ::2])
    fig = R.figure("Only the sign stays unknown: up or down is a coin flip. So the filter must earn the sharpness.")
    a = picture(fig, A, old, "expected size", cmap=PENCIL, vmax=1)
    a.add_patch(Rectangle((0, 0), 1, 1, transform=a.transAxes, **box))
    q = fig.add_axes(B)
    rgb = np.ones((n, n, 3))
    for v, col in ((1, BLUE), (-1, ORANGE)):
        cc = np.array([int(col[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        m = sg == v
        rgb[m] = 1 + t[m][:, None] * (cc - 1)
    q.imshow(rgb, interpolation="nearest", aspect="auto")
    bare(q)
    q.set_title("true details, blue: up, orange: down", fontsize=12, color=INK, pad=5)
    q.add_patch(Rectangle((0, 0), 1, 1, transform=q.transAxes, **box))
    R.add(fig, 5200)
    R.write()


# ========================================================================================= 11. blink test (chapter 6)
def blink():
    from dwt_hdphmm import BASELINES, Model, degrade, wzp
    from dwt_hdphmm.imageio_utils import to_uint8_range
    from dwt_hdphmm.metrics import psnr
    R = Reel("blink_test", "Blink test: bicubic against the learned filter", greys=40, colors=64, accents=(BLUE, ORANGE, INK2))
    for name, h, (r, c) in (("document", Model.pretrained().h, (84, 6)), ("camera", fold_a_model().h, (100, 236))):
        hr = mf.load_test_image(name)                                  # both images are unknown to the filter
        lr = degrade(hr)
        both = [to_uint8_range(BASELINES["bicubic"](lr)), to_uint8_range(wzp(lr, h))]
        db = [psnr(hr, q) for q in both]
        cut = (slice(r, r + 84), slice(c, c + 95))
        for i in range(6):
            k = i % 2
            fig = R.figure("Left: the small image at twice its size. Right: distance to the original, dark = wrong.")
            picture(fig, [0.03, 0.12, 0.465, 0.69], both[k][cut], ("bicubic" if k == 0 else "learned filter") + f": {db[k]:.2f} dB", ORANGE if k == 0 else BLUE)
            a = picture(fig, [0.515, 0.12, 0.465, 0.69], 255 - np.clip(255 * np.abs(both[k] - hr)[cut] / (45.0 if name == "camera" else 110.0), 0, 255), "error",
                        ORANGE if k == 0 else BLUE)
            a.add_patch(Rectangle((0, 0), 1, 1, transform=a.transAxes, fill=False, ec=AXIS, lw=1))
            R.add(fig, 1300)
    R.write()


# ========================================================================================== 12. gratings (chapter 13.4)
def gratings():
    from dwt_hdphmm import BASELINES, degrade, wzp
    from dwt_hdphmm.imageio_utils import to_uint8_range
    h = fold_a_model().h
    F = np.r_[np.arange(0.02, 0.2501, 0.0075), np.arange(0.2575, 0.3301, 0.0075)]
    x = np.arange(256)
    R = Reel("gratings", "How fine can a line be?", greys=36, colors=64, accents=(BLUE, ORANGE, INK2))

    def strength(row, f):
        M = np.c_[np.cos(2 * np.pi * f * x), np.sin(2 * np.pi * f * x), np.ones(256)][32:-32]
        q = np.linalg.lstsq(M, row[32:-32], rcond=None)[0]
        return np.hypot(q[0], q[1])
    curves, strips = [], []
    for f in F:
        hr = to_uint8_range(np.tile(128 + 90 * np.sin(2 * np.pi * f * x + 0.4), (32, 1)))
        lr = degrade(hr)
        out = [to_uint8_range(BASELINES["bicubic"](lr)), to_uint8_range(wzp(lr, h))]
        ref = strength(hr[16], f)
        curves.append([strength(o[16], f) / ref for o in out])
        strips.append([hr[:, 96:176], out[0][:, 96:176], out[1][:, 96:176]])
    curves = np.array(curves)

    def show(i, caption, ms):
        f = F[i]
        fig = R.figure(caption)
        for k, (im, t, c) in enumerate(zip(strips[i], ("original", "bicubic", "learned filter"), (INK, ORANGE, BLUE))):
            picture(fig, [0.03, 0.605 - 0.225 * k, 0.43, 0.165], im[:14], None)
            fig.text(0.03, 0.782 - 0.225 * k, t, fontsize=12, color=c, va="bottom")
        ax = fig.add_axes([0.565, 0.205, 0.405, 0.575])
        ax.axvspan(0.25, 0.34, color="#efefef", lw=0)
        ax.text(0.2925, 1.13, "too fine", ha="center", va="top", fontsize=11, color=INK2)
        for k, c in ((0, ORANGE), (1, BLUE)):
            ax.plot(F[: i + 1], curves[: i + 1, k], color=c, lw=2.6)
            ax.plot(f, curves[i, k], "o", color=c, ms=9, mec="white", mew=1)
        ax.set_xlim(0, 0.335)
        ax.set_ylim(0, 1.18)
        ax.set_yticks([0, 0.5, 1], ["0", "50 %", "100 %"])
        ax.set_xticks([0.05, 0.1, 0.2, 0.3], ["1/20", "1/10", "1/5", "0.3"])
        ax.set_xlabel("line pairs per pixel")
        ax.set_title("share of the contrast that comes back", fontsize=12.5)
        R.add(fig, ms)
    for i, f in enumerate(F):
        say = ("Lines are halved in number and doubled again. What comes back?" if f < 0.1 else
               "The finer the lines, the greyer they come back. The learned filter holds on longer." if f <= 0.25 else
               "Beyond the limit both show lines that were never there.")
        show(i, say, 1800 if i == 0 else 190 if f <= 0.25 else 260)
    R.hold(2600)
    j = int(np.argmin(np.abs(F - 0.1775)))
    show(j, f"At {F[j]:.2f} line pairs per pixel: bicubic {100 * curves[j, 0]:.0f} %, learned filter {100 * curves[j, 1]:.0f} % of the contrast.", 4600)
    R.write()


# ================================================================ 13. one question, several engines (chapters 14, 15)
def one_pair():
    """The inference problem of the filter learner for the first image pair of fold A: seven amplitudes, 877 groupings."""
    from dwt_hdphmm.inference.core import Problem
    f = np.load(RES / "inference" / "pilot_problems.npz")
    return Problem(f["Y_A_J1"], f["W_A_J1"])


def engines():
    from dwt_hdphmm import inference as INF
    from dwt_hdphmm.inference.core import canonical
    from dwt_hdphmm.inference.samplers import GibbsRepo
    from dwt_hdphmm.rng import PortableRNG
    pb, N = one_pair(), 6000
    ex = INF.run("exact", pb)
    law = {tuple(int(a) for a in q): w for q, w in zip(ex.partitions, ex.weights)}
    point = {k: canonical(INF.run(k, pb, PortableRNG(1)).map_partition()) for k in ("em", "vb")}
    point = {k: tuple(int(a) for a in v) for k, v in point.items()}
    order = sorted(law, key=lambda k: -law[k])[:8]
    order += [v for v in point.values() if v not in order]
    eng, rng = GibbsRepo(iters=N, burn=0), PortableRNG(1)
    st, path = eng.init_state(pb, rng), []
    for i in range(N):
        path.append(tuple(int(a) for a in canonical(eng.step(pb, st, rng, i)["path"])))
    R = Reel("engines", "One question, three kinds of answers", colors=48, accents=(*STATES[:7], INK2))
    far = lambda q: 0.5 * sum(abs(q.get(k, 0.0) - law.get(k, 0.0)) for k in set(q) | set(law))

    def show(q, col, title, caption, ms, exact=True):
        fig = R.figure(caption)
        ax = fig.add_axes([0.085, 0.335, 0.895, 0.455])
        x = np.arange(len(order), dtype=float) + np.array([0.0] * 8 + [0.35] * (len(order) - 8))
        if q:
            ax.bar(x, [min(q.get(k, 0.0), 0.31) for k in order], width=0.62, color=col, zorder=2)
            for a, k in zip(x, order):
                if q.get(k, 0.0) > 0.31:
                    ax.text(a, 0.318, f"{100 * q[k]:.0f} %", ha="center", va="bottom", fontsize=12.5, color=col, fontweight="bold")
        if exact:
            for a, k in zip(x, order):
                ax.add_patch(Rectangle((a - 0.36, 0), 0.72, max(law[k], 0.0012), fill=False, ec=INK, lw=1.6, zorder=3))
        ax.set_xlim(-0.55, x[-1] + 0.55)
        ax.set_ylim(0, 0.345)
        ax.set_yticks([0, 0.1, 0.2, 0.3], ["0", "10 %", "20 %", "30 %"])
        ax.set_xticks([])
        ax.xaxis.grid(False)
        ax.set_title(title, fontsize=12.5, color=col if q else INK)
        pg = page(fig)
        for a, k in zip(x, order):                                     # the grouping as a stack of seven tiles, coarse on top
            cx = (0.085 + 0.895 * (a + 0.55) / (x[-1] + 1.1)) * 8.4
            for b in range(7):
                pg.add_patch(Rectangle((cx - 0.13, 1.50 - 0.155 * b), 0.26, 0.135, fc=STATES[k[b]], ec="none"))
        pg.text(0.12, 1.44, "coarse", fontsize=10.5, color=INK2, va="center")
        pg.text(0.12, 0.62, "fine", fontsize=10.5, color=INK2, va="center")
        R.add(fig, ms)
    show(None, INK, "the exact probability of each grouping", "Same colour = same group. One image pair leaves open which frequencies belong together.", 4200)
    for n in (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 120, 200, 300, 500, 800, 1200, 2000, 3000, 4500, 6000):
        q = {}
        for k in path[:n]:
            q[k] = q.get(k, 0.0) + 1.0 / n
        show(q, BLUE, f"Gibbs sampling, {n:,} sweep{'s' if n > 1 else ''}: distance {far(q):.2f}", "The sampler visits every grouping as often as it deserves (black: exact).", 1000 if n == 1 else 330)
    R.hold(2800)
    d = far(q)
    e = {k: far({v: 1.0}) for k, v in point.items()}
    show({point["em"]: 1.0}, ORANGE, f"EM with BIC: distance {e['em']:.2f}", "EM gives one grouping and no doubt.", 3000)
    show({point["vb"]: 1.0}, VIOLET, f"variational Bayes: distance {e['vb']:.2f}", "Variational Bayes is just as sure, of another one.", 3000)
    show(q, BLUE, f"Gibbs sampling: distance {d:.2f}; EM {e['em']:.2f}; variational Bayes {e['vb']:.2f}", "One pair leaves doubt, and only the sampler shows it. With thirty pairs the filters agree.", 5000)
    R.write()


# ==================================================================== 14. the sampler as a flow of probability (chapter 16.4)
def flow():
    from dwt_hdphmm.stochastic.chain import PartitionChain, log_target
    ch = PartitionChain(log_target(one_pair()))
    groups = ch.parts.max(axis=1) + 1
    H, cell, x0, mid = 27, np.zeros((ch.size, 2), dtype=int), 0, []
    for g in range(1, 8):                                              # one block of squares per number of groups, the likeliest first
        i = np.flatnonzero(groups == g)
        i = i[np.argsort(-ch.pi[i], kind="stable")]
        w = -(-i.size // H)
        cell[i] = np.c_[np.arange(i.size) % H, x0 + np.arange(i.size) // H]
        mid.append(x0 + (w - 1) / 2)
        x0 += w + 2
    W = x0 - 2
    R = Reel("partition_flow", "The sampler as a flow of probability", colors=56, accents=(BLUE, ORANGE, INK2))

    def grid(p):
        a = np.full((H, W), np.nan)
        a[cell[:, 0], cell[:, 1]] = np.clip((np.log10(np.maximum(p, 1e-9)) + 4) / 4, 0.0, 1.0) * 0.93 + 0.07
        return np.ma.masked_invalid(a)

    def show(mu, title, caption, ms):
        fig = R.figure(caption)
        d = 0.5 * np.abs(mu - ch.pi).sum()
        for k, (p, t) in enumerate(((mu, title), (ch.pi, "goal: the exact posterior"))):
            ax = fig.add_axes([0.035 + 0.485 * k, 0.285, 0.455, 0.51])
            ax.imshow(grid(p), cmap=PENCIL, vmin=0, vmax=1, aspect="auto", interpolation="nearest")
            ax.set_xticks([])
            bare(ax)
            ax.set_title(t, fontsize=12.5, color=INK, pad=6)
            for g, m in enumerate(mid):
                ax.text(m, H + 0.2, str(g + 1), ha="center", va="top", fontsize=11, color=INK2)
        fig.text(0.5, 0.222, "number of groups", ha="center", va="center", fontsize=11, color=INK2)
        ax = fig.add_axes([0.30, 0.125, 0.52, 0.045])
        ax.barh([0], [d], color=ORANGE, height=1)
        ax.set_xlim(0, 1)
        ax.set_ylim(-0.5, 0.5)
        ax.set_yticks([])
        ax.set_xticks([])
        ax.grid(False)
        for sp in ax.spines.values():
            sp.set_visible(True)
        fig.text(0.29, 0.147, "distance to the goal", ha="right", va="center", fontsize=12, color=INK)
        fig.text(0.83, 0.147, f"{d:.3f}", ha="left", va="center", fontsize=12, color=INK)
        R.add(fig, ms)
        return d
    for first, name in ((True, [0] * 7), (False, list(range(7)))):
        mu = np.zeros(ch.size)
        mu[ch.index(name)] = 1.0
        show(mu, "start: all in one group" if first else "another start: all apart",
             "Every square is one of the 877 ways to group seven frequencies. Dark = probable." if first else "Now from the other end.", 3600 if first else 1800)
        for sweep in range(1, 7 if first else 6):
            for t in range(7):
                mu = ch.left(mu, t)[0]
                if sweep <= 2:
                    show(mu, f"sweep {sweep}, frequency {t + 1} drawn again", "Each step redraws the group of one frequency and spreads the probability." if first else "Other squares light up, but the goal is the same.",
                         (520 if sweep == 1 else 220) if first else 130)
            if sweep > 2:
                show(mu, f"after {sweep} sweeps", "After a few sweeps the picture no longer changes: this is the posterior." if first else "The start is forgotten.", 620)
        R.hold(2800 if first else 4600)
    R.write()


# ======================================================================= 15. two explanations of equal weight (chapter 16.5)
def valleys():
    import run_stochastic as rs
    import pandas as pd
    from dwt_hdphmm.stochastic import chain as C
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    r = pd.read_csv(RES / "stochastic" / "chain_ridge.csv").set_index("J").loc[30]
    ch = C.PartitionChain(C.log_target(rs.two_level(30, r.delta)))
    path = [[0] * 7, [0, 0, 0, 0, 0, 0, 1], [0, 0, 0, 0, 0, 1, 1], [0, 0, 0, 0, 1, 1, 1]]
    deep = np.array([-np.log10(ch.pi[ch.index(q)]) for q in path])
    K, (Q, _) = ch.kernel(), C.split_merge(ch)
    Q = Q.toarray()
    n, start = 3000, ch.index(path[0])
    joint = np.array([np.sum(q[4:] == np.bincount(q[:4]).argmax()) for q in ch.parts])       # how many of the last three sit with most of the first four

    def run(M, seed):
        cum, u, x = np.cumsum(M, axis=1), KernelRNG(40, seed).uniform(n), np.empty(n, dtype=int)
        s, now = start, 0
        for t in range(n):
            s = min(int(np.searchsorted(cum[s], u[t])), ch.size - 1)
            now = 0 if joint[s] == 3 else 1 if joint[s] == 0 else now  # half-way counts as the side it came from
            x[t] = now
        return x
    runs = [run(K, VALLEY_SEEDS[0]), run(K @ Q @ Q @ Q, VALLEY_SEEDS[1])]
    relax = [r.t_relax_systematic, r.t_relax_split_merge]
    R = Reel("two_valleys", "Two explanations of equal weight", colors=48, accents=(BLUE, ORANGE, INK2))
    g = np.linspace(-0.45, 3.45, 400)
    f = lambda v: np.where((v >= 0) & (v <= 3), np.interp(v, np.arange(4), deep), deep[0] + 8 * np.maximum(-v, v - 3))
    smooth = np.convolve(np.pad(f(g), 30, mode="edge"), np.hanning(61) / np.hanning(61).sum(), mode="valid")
    at = lambda v: float(np.interp(v, g, smooth))
    low = [g[g < 1.5][np.argmin(smooth[g < 1.5])], g[g > 1.5][np.argmin(smooth[g > 1.5])]]

    def show(m, ball, caption, ms, arc=0.0):
        fig = R.figure(caption)
        for k, (name, c) in enumerate((("one frequency at a time", ORANGE), ("whole groups split or merge", BLUE))):
            ax = fig.add_axes([0.05 + 0.485 * k, 0.40, 0.43, 0.385])
            ax.fill_between(g, smooth, -0.6, color="#e9e9e9", lw=0)
            ax.plot(g, smooth, color=INK2, lw=2)
            ax.plot(ball[k], at(ball[k]) + 0.27 + (arc if k == 1 else 0.0), "o", ms=17, color=c, mec="white", mew=1.5)
            ax.set_ylim(-0.6, 4.6)
            ax.set_xlim(-0.45, 3.45)
            bare(ax)
            ax.set_title(name, fontsize=12.5, color=c)
            pg = page(fig)
            for v, two in ((0.0, 0), (3.0, 1)):                        # the two groupings below the valleys
                cx = (0.05 + 0.485 * k + 0.43 * (v + 0.45) / 3.9) * 8.4 + (0.18 if v == 0 else -0.18)
                for b in range(7):
                    pg.add_patch(Circle((cx + 0.125 * (b - 3), 1.72 + (0.12 if two and b > 3 else 0.0)), 0.05, fc=VIOLET if not (two and b > 3) else AQUA, ec="none"))
            x = runs[k][:m]
            ax = fig.add_axes([0.05 + 0.485 * k, 0.20, 0.43, 0.085])
            im = np.full((1, n), 2.0)
            im[0, :m] = x
            ax.imshow(im, aspect="auto", cmap=TWO, vmin=0, vmax=2, interpolation="nearest")
            bare(ax)
            ax.add_patch(Rectangle((0, 0), 1, 1, transform=ax.transAxes, fill=False, ec=AXIS, lw=1))
            j = int(np.count_nonzero(np.diff(x))) if m > 1 else 0
            fig.text(0.05 + 0.485 * k + 0.215, 0.155, f"{m:,} sweeps, {j} change{'s' if j != 1 else ''} of mind", ha="center", va="center", fontsize=12, color=INK)
        R.add(fig, ms)
    a, b = low
    show(0, [a, a], "One level or two? The data fit both equally well: two valleys of the same depth.", 3400)
    for v in (*np.linspace(a, 0.72, 6), *np.linspace(0.6, a, 5)):
        show(0, [v, a], "A sampler that moves one frequency at a time must climb the ridge between them.", 130)
    R.hold(900)
    for q in np.linspace(0, 1, 9)[1:]:
        x, base = a + (b - a) * q, at(a) + (at(b) - at(a)) * q
        show(0, [a, x], "Splitting a group in one move jumps over it.", 110, arc=base + 3.75 * np.sin(np.pi * q) - at(x))
    R.hold(1200)
    for m in range(40, n + 1, 40):
        now = [low[runs[0][m - 1]], low[runs[1][m - 1]]]
        show(m, now, "Three thousand sweeps of both. The stripe shows which explanation holds.", 110)
    show(n, now, f"The memory of the start lasts {relax[0]:.0f} sweeps on the left and {relax[1]:.0f} on the right.", 5000)
    R.write()


# ==================================================================== 16. the same 400 random starts (chapter 17.3)
def starts():
    import pandas as pd
    d = pd.read_csv(RES / "stochastic" / "ladder.csv")
    d = d[d.problem == "eight states"]
    first, end = {}, {}
    for a in ("EM", "Gibbs, HDP"):
        q = d[d.algorithm == a].sort_values("start")
        first[a] = np.where(q.first_solved > 0, q.first_solved, 10 ** 9)
        end[a] = q.solved_at_end.mean()
    n = len(first["EM"])
    R = Reel("random_starts", "The same 400 random starts", colors=40, accents=(BLUE, ORANGE, INK2))
    steps = np.unique(np.r_[1, 2, 3, 4, 5, 6, 7, 8, 9, 10, np.round(np.geomspace(11, 2000, 34))]).astype(int)

    def show(p, caption, ms, last=False):
        fig = R.figure(caption)
        for k, (a, name, c) in enumerate((("EM", "EM", ORANGE), ("Gibbs, HDP", "Gibbs sampler", BLUE))):
            ok = first[a] <= p
            ax = fig.add_axes([0.035 + 0.335 * k, 0.135, 0.30, 0.65])
            i = np.arange(n)
            ax.scatter(i % 20, i // 20, s=62, c=[c if v else "#dedede" for v in ok], lw=0)
            ax.set_xlim(-0.8, 19.8)
            ax.set_ylim(19.8, -0.8)
            bare(ax)
            ax.set_title(f"{name}: {ok.sum()} of {n}", fontsize=12.5, color=c)
        ax = fig.add_axes([0.75, 0.215, 0.225, 0.57])
        x = np.r_[steps[steps <= p]]
        for a, c in (("EM", ORANGE), ("Gibbs, HDP", BLUE)):
            y = [np.mean(first[a] <= v) for v in x]
            ax.plot(x, y, color=c, lw=2.6)
            ax.plot(x[-1], y[-1], "o", color=c, ms=8, mec="white")
        ax.set_xscale("log")
        ax.set_xlim(0.9, 2600)
        ax.set_ylim(0, 1.04)
        ax.set_yticks([0, 0.5, 1], ["0", "50 %", "100 %"])
        ax.set_xticks([1, 10, 100, 1000], ["1", "10", "100", "1,000"])
        ax.minorticks_off()
        ax.set_xlabel(f"passes: {p:,}")
        ax.set_title("solved", fontsize=12.5)
        R.add(fig, ms)
    show(1, "Eight hidden states. Every dot is one random start; it lights up when the states are found.", 3000)
    for p in steps[1:]:
        show(p, "For ten passes both climb alike." if p <= 10 else "Then EM comes to rest, right or wrong. The sampler goes on.", 330 if p <= 10 else 170)
    show(steps[-1], f"Every sampler run has been at the solution, {100 * end['Gibbs, HDP']:.0f} % are there at the last pass. EM: {100 * end['EM']:.0f} %.", 5000)
    R.write()


# ================================================================= 17. twelve processes whose truth is known (chapter 17.4)
def twelve():
    from dwt_hdphmm.stochastic import processes as P
    from figures_stochastic import PROC_NAME
    z = np.load(RES / "stochastic" / "process_traces.npz")
    keys = [k for k in P.PROCESSES if f"{k}|Y" in z.files]
    data = []
    for k in keys:
        Y, Z = z[f"{k}|Y"], z[f"{k}|Z"]
        y, s = (Y[:3].ravel(), Z[:3].ravel()) if Y.shape[1] < 300 else (Y[0, :300], Z[0, :300]) if k != "drift" else (Y[0], Z[0])
        used = np.unique(Z)
        rank = {v: r for r, v in enumerate(used[np.argsort([Y[Z == v].mean() for v in used])])}
        data.append((y, np.array([rank[v] for v in s])))
    R = Reel("twelve_processes", "Twelve processes whose truth is known", colors=64, accents=(*STATES[:8], INK2))
    steps = 40

    def show(q, caption, ms, col=0):
        """``q`` steps of the numbers are drawn, ``col`` steps of them in the colour of their hidden state."""
        fig = R.figure(caption)
        for i, (k, (y, s)) in enumerate(zip(keys, data)):
            ax = fig.add_axes([0.025 + 0.2425 * (i % 4), 0.645 - 0.268 * (i // 4), 0.2225, 0.195])
            m = int(np.ceil(y.size * q / steps))
            t = np.arange(y.size)
            k0 = int(np.ceil(y.size * col / steps))
            ax.scatter(t[:m], y[:m], s=9 if y.size <= 300 else 6, color=[STATES[v % 12] for v in s[:min(k0, m)]] + ["#8f8f8f"] * (m - min(k0, m)), lw=0)
            a, b = y.min(), y.max()
            ax.set_xlim(-3, y.size + 3)
            ax.set_ylim(a - 0.08 * (b - a), b + 0.08 * (b - a))
            bare(ax)
            ax.axhline(a - 0.07 * (b - a), color=AXIS, lw=1)
            ax.set_title(PROC_NAME[k], fontsize=11.5, color=INK, pad=2)
        R.add(fig, ms)
    for q in range(1, steps + 1):
        show(q, "Each draws a hidden state and shows only a noisy number.", 110)
    R.hold(2600)
    for q in range(4, steps + 1, 4):
        show(steps, "Behind the numbers: the hidden states. The learners see only grey.", 130, q)
    R.hold(5200)
    R.write()


# ================================================================ 18. one pass up, three ways down (chapter 17.1)
def pie(ax, xy, r, large, ring=INK, lw=1.4):
    """A node: share of the state 'large' in orange, clockwise from the top; the rest is 'small', blue."""
    ax.add_patch(Circle(xy, r, fc=BLUE, ec="none", zorder=3))
    if large > 0.999:
        ax.add_patch(Circle(xy, r, fc=ORANGE, ec="none", zorder=4))
    elif large > 0.001:
        ax.add_patch(Wedge(xy, r, 90 - 360 * large, 90, fc=ORANGE, ec="none", zorder=4))
    ax.add_patch(Circle(xy, r, fill=False, ec=ring, lw=lw, zorder=5))


def updown():
    from dwt_hdphmm.rng import PortableRNG
    from dwt_hdphmm.stochastic.reference import upward
    par, y = np.array([-1, 0, 0, 1, 1, 2, 2]), np.array([0.2, 0.9, -0.3, 1.7, 0.2, -1.3, 0.5])
    mu, sd, pi0, Pi = np.array([-0.9, 1.0]), np.array([0.8, 0.8]), np.array([0.6, 0.4]), np.array([[0.85, 0.15], [0.25, 0.75]])
    L = np.exp(-0.5 * ((y[:, None] - mu) / sd) ** 2)
    own = (L / L.sum(axis=1, keepdims=True))[:, 1]
    B, U, _ = upward(par, np.log(L), pi0, Pi)
    up = (B / B.sum(axis=1, keepdims=True))[:, 1]
    G = np.empty((7, 2))                                               # shares given the whole tree
    G[0] = pi0 * B[0] / (pi0 @ B[0])
    cond = lambda i, j: Pi[j] * B[i] / (Pi[j] @ B[i])                   # law of node i given its parent's state
    for i in range(1, 7):
        G[i] = G[par[i], 0] * cond(i, 0) + G[par[i], 1] * cond(i, 1)
    Z = np.array([[(q >> i) & 1 for i in range(7)] for q in range(128)])
    joint = np.array([pi0[z[0]] * np.prod([Pi[z[par[i]], z[i]] for i in range(1, 7)]) * np.prod(L[range(7), z]) for z in Z])
    assert np.allclose(joint @ Z / joint.sum(), G[:, 1])               # the recursion agrees with all 128 configurations
    best, rng, draws = Z[int(np.argmax(joint))], PortableRNG(8), []
    for _ in range(400):
        z = np.zeros(7, dtype=int)
        z[0] = int(rng.uniform1() < G[0, 1])
        for i in range(1, 7):
            z[i] = int(rng.uniform1() < cond(i, z[par[i]])[1])
        draws.append(z)
    draws = np.array(draws)
    R = Reel("up_and_down", "One pass up, three ways down", colors=48, accents=(BLUE, ORANGE, INK2))
    big = np.array([[4.2, 3.72], [2.3, 2.72], [6.1, 2.72], [1.3, 1.52], [3.3, 1.52], [5.1, 1.52], [7.1, 1.52]])
    small = np.array([[1.33, 3.42], [0.68, 2.52], [1.98, 2.52], [0.32, 1.55], [1.02, 1.55], [1.64, 1.55], [2.34, 1.55]])

    def tree(ax, pos, r, share, hot=(), text=True, known=range(7)):
        for i in range(1, 7):
            ax.plot(*zip(pos[i], pos[par[i]]), color=INK if i in hot else AXIS, lw=3.2 if i in hot else 1.6, zorder=1)
        for i in range(7):
            if i in known:
                pie(ax, pos[i], r, share[i])
            else:
                ax.add_patch(Circle(pos[i], r, fc="white", ec=AXIS, lw=1.4, zorder=3))
            if text:
                ax.text(pos[i][0], pos[i][1] - r - 0.17, f"{y[i]:.1f}".replace("-", "−"), ha="center", va="center", fontsize=12, color=INK)

    def key(ax):
        for k, (c, t) in enumerate(((BLUE, "small"), (ORANGE, "large"))):
            ax.add_patch(Rectangle((3.25 + 1.1 * k, 0.60), 0.17, 0.17, fc=c, ec="none"))
            ax.text(3.50 + 1.1 * k, 0.685, t, fontsize=12, color=INK, va="center")

    def one(share, caption, ms, hot=()):
        fig = R.figure(caption)
        ax = page(fig)
        tree(ax, big, 0.37, share, hot)
        key(ax)
        R.add(fig, ms)
    one(own, "Seven coefficients of a wavelet tree. Small or large? Each judged by its own number.", 3800)
    now = own.copy()
    for kids, say in (((3, 4, 5, 6), "Up: every node hears what its children say …"), ((1, 2), "… and passes it on. The top has heard the whole tree.")):
        old = now.copy()
        for t in ease(8):
            for i in {par[k] for k in kids}:
                now[i] = old[i] + t * (up[i] - old[i])
            one(now, say, 130, kids)
        R.hold(1700)
    old = now.copy()
    now[0] = G[0, 1]
    one(now, "Now the answer goes down again. There are three ways.", 2200)

    def three(known, a, caption, ms, title="Gibbs: draw a state"):
        fig = R.figure(caption)
        ax = page(fig)
        for k, (t, c, share) in enumerate(((title, INK, a), ("EM: keep the shares", INK, G[:, 1]), ("hard EM: take the best", INK, best))):
            off = np.array([0.08 + 2.78 * k, 0.0])
            tree(ax, small + off, 0.235, share, text=False, known=known)
            ax.text(off[0] + 1.33, 4.08, t, ha="center", va="center", fontsize=12.5, color=c)
        key(ax)
        R.add(fig, ms)
    for known, say in (((0,), "First the top node …"), ((0, 1, 2), "… then its children, given what the parent became …"), (range(7), "… then theirs. EM keeps doubt, the others decide.")):
        three(known, draws[0], say, 1700)
    for q in range(1, 13):
        three(range(7), draws[q], "The next time EM says the same again. Gibbs draws anew.", 330)
    for m in (1, 2, 3, 5, 8, 12, 20, 30, 50, 80, 130, 200, 400):
        three(range(7), draws[:m].mean(axis=0), "Averaged over many draws, Gibbs says what EM says.", 260, f"average of {m} draw{'s' if m > 1 else ''}")
    R.hold(2600)
    three(range(7), draws[13], "One pass up for all. What travels down is a draw, an average or a decision.", 4800)
    R.write()


# ========================================================================== 19. news travels through a tree (chapter 18.1)
def news():
    import pandas as pd
    from dwt_hdphmm.stochastic.forest import Forest, Observations, Theta, smooth
    d = pd.read_csv(RES / "stochastic" / "image_trees.csv").groupby(["fold", "image", "learner"]).detail_loss.mean().unstack()
    wins, images = int((d["tree, Gibbs"] < d["chains, Gibbs"]).sum()), len(d)
    par = np.array([-1, 0, 0, 1, 1, 2, 2, 3, 4, 5, 6])                 # levels 3, 2, 1 and the lost level 0
    th = Theta.pack([2 / 3, 1 / 3], [[0.9, 0.1], [0.2, 0.8]], [-0.8, 1.0], [0.64, 0.64])
    line = [(0, 1, 3, 7), (0, 1, 4, 8), (0, 2, 5, 9), (0, 2, 6, 10)]   # the four chains, as nodes of the tree
    value = {0: 0.1, 1: 0.2, 2: 0.1, 3: 1.9, 4: 1.6, 6: 1.8, 5: 0.0}
    R = Reel("news_in_the_tree", "News travels through a tree", colors=56, accents=(ORANGE, BLUE, INK2))
    heat = LinearSegmentedColormap.from_list("heat", ["#ffffff", ORANGE])

    def law(seen):
        """Probability of 'large' at every node: (4, 4) on the chains, (11,) on the tree."""
        y = np.array([value[i] if i in seen else np.nan for i in range(11)])
        c = np.array([[y[i] for i in q] for q in line])
        f = Forest.sequences(4, 4)
        return smooth(Observations(f, c.ravel()), th)["marginals"][:, 1].reshape(4, 4), smooth(Observations(Forest(par), y), th)["marginals"][:, 1]
    lev = (3.68, 2.86, 2.04, 1.12)
    cx = [0.62, 1.55, 2.48, 3.41]
    tx = {0: 6.35, 1: 5.42, 2: 7.28, 3: 4.95, 4: 5.88, 5: 6.82, 6: 7.75, 7: 4.95, 8: 5.88, 9: 6.82, 10: 7.75}
    tl = [0, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3]
    dist = np.zeros((11, 11), dtype=int)                               # steps between two nodes of the tree
    for a in range(11):
        for b in range(11):
            up = lambda i: [i] + (up(par[i]) if par[i] >= 0 else [])
            u, v = up(a), up(b)
            k = next(i for i in u if i in v)
            dist[a, b] = u.index(k) + v.index(k)

    def show(c, t, seen, caption, ms, flash=None):
        fig = R.figure(caption)
        ax = page(fig)
        ax.text(2.0, 4.23, "chains: every leaf has its own line", ha="center", fontsize=12.5, color=INK, va="center")
        ax.text(6.35, 4.23, "tree: one family", ha="center", fontsize=12.5, color=INK, va="center")
        ax.plot([4.2, 4.2], [0.8, 4.3], color=AXIS, lw=1)

        def node(x, y, v, i):
            ax.add_patch(Circle((x, y), 0.31, fc=heat(0.95 * v), ec=INK if i in seen else AXIS, lw=2.4 if i in seen else 1.3, zorder=3))
            if i == flash:
                ax.add_patch(Circle((x, y), 0.39, fill=False, ec=BLUE, lw=2.6, zorder=4))
            ax.text(x, y, f"{100 * v:.0f}", ha="center", va="center", fontsize=12, color=INK, zorder=5)
        for q in range(4):
            for k in range(3):
                ax.plot([cx[q]] * 2, [lev[k], lev[k + 1]], color=AXIS, lw=1.6)
            for k in range(4):
                node(cx[q], lev[k], c[q, k], line[q][k])
        for i in range(1, 11):
            ax.plot([tx[i], tx[par[i]]], [lev[tl[i]], lev[tl[par[i]]]], color=AXIS, lw=1.6)
        for i in range(11):
            node(tx[i], lev[tl[i]], t[i], i)
        ax.text(4.2, 0.62, "bottom row: the lost details. Number: chance in % that the detail is large", ha="center", va="center", fontsize=11, color=INK2)
        R.add(fig, ms)

    def tell(seen, i, caption, hold):
        """The coefficient ``i`` becomes known; its news moves one step per picture."""
        c0, t0 = law(seen)
        seen = seen | {i}
        c1, t1 = law(seen)
        far = max(dist[i].max(), 3)
        for k in range(far + 1):
            c = np.array([[c1[q, m] if i in line[q] and abs(m - line[q].index(i)) <= k else c0[q, m] for m in range(4)] for q in range(4)])
            show(c, np.where(dist[i] <= k, t1, t0), seen, caption, 330, i)
        show(c1, t1, seen, caption, hold)
        return seen
    seen = set()
    show(*law(seen), seen, "Is the lost detail large? Before anything is seen: one chance in three.", 3400)
    say = "The coarse coefficients are seen first. They say little here."
    for i in (0, 1, 2):
        seen = tell(seen, i, say, 500)
    R.hold(1500)
    seen = tell(seen, 3, "A large one at the lower left. On the chains one line hears it, in the tree the whole family.", 3600)
    seen = tell(seen, 4, "Its sister is large too. The news climbs up and comes down on the other side.", 2800)
    seen = tell(seen, 6, "Now the far right …", 1500)
    seen = tell(seen, 5, "… and last the third one, neither small nor large. The tree asks its relatives.", 3400)
    c, t = law(seen)
    show(c, t, seen, f"On {wins} of {images} images the tree predicts the lost details better than the chains.", 5200)
    R.write()


# ============================================================================== 20. same seed, same path (chapter 19)
def check():
    import run_stochastic as rs
    from dwt_hdphmm.stochastic import processes as P
    from dwt_hdphmm.stochastic.forest import Observations, Prior
    from dwt_hdphmm.stochastic.kernel import KernelRNG
    from dwt_hdphmm.stochastic.samplers import gibbs
    key, name = "persistent", "Gibbs, true K"
    i, j = rs.KEYS.index(key), [g[0] for g in rs.GIBBS].index(name)
    rng = KernelRNG(7, rs.stream(i, 0))
    y = P.make(key, rng).sample(rng).Y
    obs = Observations.sequences(y)
    K = P.make(key).K
    run = lambda c: gibbs(obs, "finite", K, Prior.scaled(obs.y), 2000, 1000, 10, KernelRNG(8, rs.stream(i, 0, j, c))).cloglik.astype(np.float32)
    stored = np.load(RES / "stochastic" / "process_traces.npz")[f"{key}|{name}|cloglik"]
    again, other = run(0), run(1)
    assert np.array_equal(again, stored)                               # the claim of the figure
    a, n = 1000, 150
    x = np.arange(n)
    lo, hi = np.percentile(np.r_[stored[a:], other[a:]], [0.05, 99.95])
    bins = np.linspace(lo, hi, 33)
    R = Reel("same_seed", "Same seed, same path", colors=40, accents=(BLUE, ORANGE, INK2))

    def show(m, caption, ms, o=0, h=0):
        fig = R.figure(caption)
        ax = fig.add_axes([0.055, 0.205, 0.62, 0.58])
        ax.plot(x, stored[a:a + n], color="#c9c9c9", lw=6, solid_joinstyle="round", label="stored")
        if m:
            ax.plot(x[:m], again[a:a + m], color=BLUE, lw=1.8, label="same seed")
            ax.plot(x[m - 1], again[a + m - 1], "o", color=BLUE, ms=8, mec="white")
        if o:
            ax.plot(x[:o], other[a:a + o], color=ORANGE, lw=1.8, label="another seed")
            ax.plot(x[o - 1], other[a + o - 1], "o", color=ORANGE, ms=8, mec="white")
        ax.set_xlim(-2, n + 2)
        ax.set_ylim(lo - 0.02 * (hi - lo), hi + 0.24 * (hi - lo))
        ax.set_yticks([])
        ax.set_xticks([])
        ax.grid(False)
        ax.set_xlabel("sweeps of a Gibbs sampler")
        ax.legend(loc="upper left", ncol=3, fontsize=11.5, handlelength=1.4, columnspacing=1.6)
        q = fig.add_axes([0.72, 0.205, 0.26, 0.58])
        for v, c, k in ((again, BLUE, h or (m if not o else n)), (other, ORANGE, h or o)):
            if k:
                w = np.histogram(v[a:a + k], bins)[0] / k
                q.step(np.r_[0, w, 0], np.r_[bins[0], bins], where="pre", color=c, lw=2)
        q.set_ylim(lo - 0.02 * (hi - lo), hi + 0.24 * (hi - lo))
        q.set_xlim(0, 0.15)
        q.set_xticks([])
        q.set_yticks([])
        q.grid(False)
        q.set_title(f"how often, {(h or max(m, o)):,} sweeps" if m or o or h else "how often", fontsize=12.5)
        R.add(fig, ms)
    show(0, "The grey line is a stored result: how well a sampler explains the data, sweep by sweep.", 3200)
    for m in range(5, n + 1, 5):
        show(m, f"Computed again with the same seed. Largest difference after {m} sweeps: {np.abs(again[a:a + m] - stored[a:a + m]).max():.0f}.", 110)
    R.hold(2200)
    for o in range(5, n + 1, 5):
        show(n, "Another seed takes another path …", 100, o)
    R.hold(1600)
    for h in (200, 300, 400, 500, 600, 700, 800, 900, 1000):
        show(n, "… but in the long run it visits the same values equally often.", 240, n, h)
    R.hold(2600)
    show(n, "The seed repeats the path. The method repeats the answer.", 5000, n, 1000)
    R.write()


VALLEY_SEEDS = (1, 2)
ALL = {"whole_method": pipeline, "wavelet_split": split, "equalizer": equalizer, "landscape": landscape, "restaurant": restaurant,
       "franchise": franchise, "gibbs_cycle": cycle, "transband": between, "coarse_to_fine": scales, "blink_test": blink, "gibbs_ridge": ridge,
       "cascade": cascade, "gratings": gratings, "engines": engines, "partition_flow": flow, "two_valleys": valleys, "up_and_down": updown,
       "random_starts": starts, "twelve_processes": twelve, "news_in_the_tree": news, "same_seed": check}


def main(argv):
    global SHEET, PICK
    SHEET = "--sheet" in argv
    PICK = [int(i) for a in argv if a.startswith("--frames=") for i in a[9:].split(",")]
    names = [a for a in argv if not a.startswith("--")] or list(ALL)
    unknown = [n for n in names if n not in ALL]
    if unknown:
        raise SystemExit(f"unknown: {', '.join(unknown)}; choose from {', '.join(ALL)}")
    with plt.rc_context(STYLE):
        for n in names:
            ALL[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
