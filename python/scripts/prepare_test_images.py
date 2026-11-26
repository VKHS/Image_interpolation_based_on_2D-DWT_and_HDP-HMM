"""Export the bundled test images (public-domain / CC0) and the synthetic test charts.

Run once from the repository root:  python python/scripts/prepare_test_images.py
Writes 8-bit grayscale PNGs (ITU-R BT.601 luma) to data/test_images/ and colour
versions of the colour photographs to data/test_images/color/.  All sizes are
multiples of 16 so that the LR image (half size) has three exact DWT levels.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "python"))

from dwt_hdphmm.imageio_utils import crop_to_multiple, rgb_to_y, round_half_up  # noqa: E402

OUT = ROOT / "data" / "test_images"
OUT_COLOR = OUT / "color"


def save(name: str, im: np.ndarray) -> None:
    im = crop_to_multiple(im, 16)
    if im.ndim == 3:
        OUT_COLOR.mkdir(parents=True, exist_ok=True)
        Image.fromarray(im.astype(np.uint8)).save(OUT_COLOR / f"{name}.png")
        g = round_half_up(np.clip(rgb_to_y(im), 0, 255))
    else:
        g = im
    Image.fromarray(g.astype(np.uint8)).save(OUT / f"{name}.png")
    print(f"{name:12s} {g.shape}")


def zone_plate(n: int = 256, fmax: float = 0.45) -> np.ndarray:
    """Circular zone plate whose local frequency reaches fmax cycles/pixel at the border."""
    y, x = np.mgrid[0:n, 0:n] + 0.5 - n / 2.0
    r2 = x * x + y * y
    k = np.pi * fmax / (n / 2.0)
    return round_half_up(127.5 + 127.0 * np.cos(k * r2))


def siemens_star(n: int = 256, spokes: int = 36, ss: int = 8) -> np.ndarray:
    """Anti-aliased Siemens star (supersampled ss x ss)."""
    m = n * ss
    y, x = (np.mgrid[0:m, 0:m] + 0.5) / ss - n / 2.0
    ang = np.arctan2(y, x)
    r = np.hypot(x, y)
    val = np.where(np.cos(spokes * ang) >= 0, 235.0, 20.0)
    val = np.where(r > 0.47 * n, 128.0, val)
    val = val.reshape(n, ss, n, ss).mean(axis=(1, 3))
    return round_half_up(val)


def main() -> None:
    import skimage.data as D
    OUT.mkdir(parents=True, exist_ok=True)
    save("camera", D.camera())
    save("astronaut", D.astronaut())
    save("chelsea", D.chelsea())
    save("coffee", D.coffee())
    save("coins", D.coins())
    save("rocket", D.rocket())
    save("text", D.text())
    save("brick", D.brick())
    save("grass", D.grass())
    save("gravel", D.gravel())
    save("hubble", D.hubble_deep_field()[200:712, 250:762])
    save("horse", (~D.horse()).astype(np.uint8) * 255)
    save("ihc", D.immunohistochemistry())
    save("retina", D.retina()[420:932, 330:842])
    save("zoneplate", zone_plate())
    save("siemens", siemens_star())


def extended() -> None:
    """Extended test set: two more CC0 / public-domain photographs and eight synthetic targets."""
    from dwt_hdphmm.examples import targets as T
    out = OUT / "extended"
    out.mkdir(parents=True, exist_ok=True)

    def put(name, im):
        im = crop_to_multiple(np.asarray(im), 16)
        Image.fromarray(im.astype(np.uint8)).save(out / f"{name}.png")
        print(f"extended/{name:13s} {im.shape}")

    try:
        import skimage.data as D
        put("cell", D.cell())                    # CC0 (quantitative phase image)
        put("clock", D.clock())                  # public domain (motion-blurred photograph)
    except ImportError:
        print("scikit-image not installed: the two extended photographs are not re-exported")
    put("slanted_edge", T.slanted_edge(256, 5.0))
    put("gratings", T.sine_gratings(256, 512)[0])
    put("dead_leaves", T.dead_leaves(512))
    put("fractal_noise", T.fractal_noise(512))
    put("checkerboard", T.rotated_checkerboard(256))
    put("phantom", T.shepp_logan(256))
    put("blobs", T.blobs(256))
    put("document", T.document())


if __name__ == "__main__":
    import sys as _sys
    if "--extended-only" not in _sys.argv:
        main()
    extended()
