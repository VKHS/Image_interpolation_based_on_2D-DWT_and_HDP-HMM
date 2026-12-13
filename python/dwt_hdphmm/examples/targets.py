"""Synthetic test images that make the effect of an interpolator measurable (docs/13_effect_gallery.md).

Every target is rendered with supersampling (box-averaged sub-pixels), so it is an antialiased
8-bit image whose HR version is exact. Random targets use the portable generator.
"""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np

from ..rng import PortableRNG


def _grid(H: int, W: int, ss: int):
    """Sub-pixel centre coordinates (in pixel units) of an H x W image supersampled ss x ss."""
    y = (np.arange(H * ss) + 0.5) / ss
    x = (np.arange(W * ss) + 0.5) / ss
    return np.meshgrid(y, x, indexing="ij")


def _box_down(F: np.ndarray, ss: int) -> np.ndarray:
    H, W = F.shape[0] // ss, F.shape[1] // ss
    return F.reshape(H, ss, W, ss).mean(axis=(1, 3))


def _to8(F: np.ndarray) -> np.ndarray:
    return np.clip(np.floor(F + 0.5), 0, 255)


def zone_plate(n: int = 256, fmax: float = 0.45) -> np.ndarray:
    """Circular zone plate whose local frequency reaches fmax cycles/pixel at the border."""
    y, x = np.mgrid[0:n, 0:n] + 0.5 - n / 2.0
    r2 = x * x + y * y
    k = np.pi * fmax / (n / 2.0)
    return _to8(127.5 + 127.0 * np.cos(k * r2))


def siemens_star(n: int = 256, spokes: int = 36, ss: int = 8) -> np.ndarray:
    """Anti-aliased Siemens star (supersampled ss x ss)."""
    m = n * ss
    y, x = (np.mgrid[0:m, 0:m] + 0.5) / ss - n / 2.0
    ang = np.arctan2(y, x)
    r = np.hypot(x, y)
    val = np.where(np.cos(spokes * ang) >= 0, 235.0, 20.0)
    val = np.where(r > 0.47 * n, 128.0, val)
    return _to8(val.reshape(n, ss, n, ss).mean(axis=(1, 3)))


def slanted_edge(size: int = 256, angle_deg: float = 5.0, low: float = 50.0, high: float = 200.0,
                 ss: int = 8) -> np.ndarray:
    """Dark/bright half planes separated by a line through the centre, tilted by angle_deg from
    the vertical (the ISO 12233 slanted-edge target)."""
    Y, X = _grid(size, size, ss)
    th = math.radians(angle_deg)
    d = (X - size / 2.0) * math.cos(th) - (Y - size / 2.0) * math.sin(th)
    return _to8(_box_down(np.where(d > 0, high, low), ss))


def sine_gratings(H: int = 256, W: int = 512, freqs=None, mean: float = 128.0, amp: float = 90.0,
                  ss: int = 8):
    """Two rows of sinusoidal gratings, one group per frequency (cycles per HR pixel).

    Top half: vertical bars (horizontal frequency); bottom half: horizontal bars (vertical
    frequency). Returns the image and the column ranges of the groups."""
    if freqs is None:
        freqs = np.array([0.03, 0.06, 0.09, 0.12, 0.15, 0.18, 0.21, 0.24])
    G = len(freqs)
    gw = W // G
    Y, X = _grid(H, W, ss)
    F = np.full(Y.shape, mean)
    groups = []
    for i, f in enumerate(freqs):
        c0, c1 = i * gw, (i + 1) * gw
        m = (X >= c0) & (X < c1)
        top = m & (Y < H / 2)
        bot = m & (Y >= H / 2)
        F[top] = mean + amp * np.cos(2 * np.pi * f * (X[top] - c0))
        F[bot] = mean + amp * np.cos(2 * np.pi * f * (Y[bot] - H / 2))
        groups.append((c0, c1))
    return _to8(_box_down(F, ss)), np.asarray(freqs), groups


def dead_leaves(size: int = 512, rng: PortableRNG | None = None, rmin: float = 1.5,
                rmax: float = 96.0, power: float = 3.0, ss: int = 4, max_leaves: int = 400000) -> np.ndarray:
    """Dead-leaves image: opaque discs with power-law radii p(r) ~ r^-power and uniform grey
    levels, placed front to back until the image is covered (scale-invariant edge statistics)."""
    rng = rng or PortableRNG(11)
    N = size * ss
    F = np.full((N, N), np.nan)
    a = 1.0 - power
    lo, hi = rmin ** a, rmax ** a
    uncovered = N * N
    for _ in range(max_leaves):
        u = rng.uniform(4)
        r = (lo + u[0] * (hi - lo)) ** (1.0 / a) * ss
        cy, cx = u[1] * N, u[2] * N
        grey = 20.0 + 215.0 * u[3]
        y0, y1 = max(int(cy - r), 0), min(int(cy + r) + 1, N)
        x0, x1 = max(int(cx - r), 0), min(int(cx + r) + 1, N)
        if y0 >= y1 or x0 >= x1:
            continue
        yy, xx = np.ogrid[y0:y1, x0:x1]
        disc = (yy + 0.5 - cy) ** 2 + (xx + 0.5 - cx) ** 2 <= r * r
        sub = F[y0:y1, x0:x1]
        new = disc & np.isnan(sub)
        sub[new] = grey
        uncovered -= int(new.sum())
        if uncovered == 0:
            break
    F[np.isnan(F)] = 128.0
    return _to8(_box_down(F, ss))


def fractal_noise(size: int = 512, beta: float = 2.0, rng: PortableRNG | None = None) -> np.ndarray:
    """Gaussian random field with power spectrum ~ 1/f^beta (natural images: beta ~ 2),
    scaled to grey levels 20..235."""
    rng = rng or PortableRNG(13)
    fy = np.fft.fftfreq(size)[:, None]
    fx = np.fft.rfftfreq(size)[None, :]
    f = np.sqrt(fy * fy + fx * fx)
    f[0, 0] = 1.0
    amp = f ** (-beta / 2.0)
    amp[0, 0] = 0.0
    re = rng.normal(f.size).reshape(f.shape)
    im = rng.normal(f.size).reshape(f.shape)
    F = np.fft.irfft2(amp * (re + 1j * im), s=(size, size))
    F = (F - F.min()) / (F.max() - F.min())
    return _to8(20.0 + 215.0 * F)


def rotated_checkerboard(size: int = 256, period: float = 14.0, angle_deg: float = 12.0,
                         ss: int = 8) -> np.ndarray:
    """Checkerboard of square period ``period`` pixels rotated by ``angle_deg``."""
    Y, X = _grid(size, size, ss)
    th = math.radians(angle_deg)
    u = (X - size / 2) * math.cos(th) + (Y - size / 2) * math.sin(th)
    v = -(X - size / 2) * math.sin(th) + (Y - size / 2) * math.cos(th)
    s = np.sign(np.sin(2 * np.pi * u / period)) * np.sign(np.sin(2 * np.pi * v / period))
    return _to8(_box_down(np.where(s > 0, 215.0, 40.0), ss))


# Modified Shepp-Logan phantom: (intensity, a, b, x0, y0, angle in degrees)
_SHEPP_LOGAN = [
    (1.00, 0.6900, 0.9200, 0.0000, 0.0000, 0.0),
    (-0.80, 0.6624, 0.8740, 0.0000, -0.0184, 0.0),
    (-0.20, 0.1100, 0.3100, 0.2200, 0.0000, -18.0),
    (-0.20, 0.1600, 0.4100, -0.2200, 0.0000, 18.0),
    (0.10, 0.2100, 0.2500, 0.0000, 0.3500, 0.0),
    (0.10, 0.0460, 0.0460, 0.0000, 0.1000, 0.0),
    (0.10, 0.0460, 0.0460, 0.0000, -0.1000, 0.0),
    (0.10, 0.0460, 0.0230, -0.0800, -0.6050, 0.0),
    (0.10, 0.0230, 0.0230, 0.0000, -0.6060, 0.0),
    (0.10, 0.0230, 0.0460, 0.0600, -0.6050, 0.0),
]


def shepp_logan(size: int = 256, ss: int = 8) -> np.ndarray:
    """Modified Shepp-Logan head phantom (ten ellipses), grey levels 0..255."""
    Y, X = _grid(size, size, ss)
    x = (X - size / 2) / (size / 2)
    y = (size / 2 - Y) / (size / 2)
    F = np.zeros_like(x)
    for A, a, b, x0, y0, phi in _SHEPP_LOGAN:
        th = math.radians(phi)
        xr = (x - x0) * math.cos(th) + (y - y0) * math.sin(th)
        yr = -(x - x0) * math.sin(th) + (y - y0) * math.cos(th)
        F += np.where((xr / a) ** 2 + (yr / b) ** 2 <= 1.0, A, 0.0)
    return _to8(_box_down(255.0 * np.clip(F, 0.0, 1.0), ss))


def blobs(size: int = 256, rng: PortableRNG | None = None, scale: float = 10.0, ss: int = 4) -> np.ndarray:
    """Binary blobs: a smooth random field (Gaussian-filtered white noise, s.d. ``scale`` pixels)
    thresholded at its median — smooth curved edges at every orientation."""
    from scipy.ndimage import gaussian_filter
    rng = rng or PortableRNG(17)
    N = size * ss
    F = gaussian_filter(rng.normal(N * N).reshape(N, N), scale * ss, mode="wrap")
    return _to8(_box_down(np.where(F > np.median(F), 220.0, 35.0), ss))


DOCUMENT_TEXT = [
    (34, "Wavelet interpolation"),
    (22, "The LR image is the LL sub-band of the HR image."),
    (17, "A learned filter bank restores the mid band that the"),
    (17, "degradation attenuated, and keeps the stopband."),
    (13, "Small print: 0123456789 abcdefghijklmnopqrstuvwxyz"),
    (11, "Smaller print: ABCDEFGHIJKLMNOPQRSTUVWXYZ (sharpness test)"),
]


def document(H: int = 208, W: int = 512, font: str | None = None, ss: int = 4) -> np.ndarray:
    """Dark text of decreasing size on light paper, rendered with DejaVu Sans at ss x resolution
    (each line shrunk until it fits the page width)."""
    from PIL import Image, ImageDraw, ImageFont
    font = font or "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf"

    def load(size):
        return ImageFont.truetype(font, size) if Path(font).exists() else ImageFont.load_default(size)

    img = Image.new("L", (W * ss, H * ss), 235)
    draw = ImageDraw.Draw(img)
    y = 10 * ss
    for size, line in DOCUMENT_TEXT:
        px = size * ss
        f = load(px)
        while draw.textlength(line, font=f) > (W - 24) * ss and px > 6 * ss:
            px -= ss
            f = load(px)
        draw.text((12 * ss, y), line, fill=25, font=f)
        y += int(px * 1.45)
    F = np.asarray(img, dtype=np.float64)
    return _to8(_box_down(F, ss))
