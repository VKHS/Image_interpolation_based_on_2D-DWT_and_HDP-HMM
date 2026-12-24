"""End-to-end smoke tests: train on a tiny gallery, interpolate, save/load, reproducibility."""

import numpy as np
import pytest

from dwt_hdphmm import BASELINES, Config, Model, degrade, psnr, to_uint8_range, train
from dwt_hdphmm.datasets import ALL_TEST, gallery, image_path, load_test_image


@pytest.fixture(scope="module")
def tiny_model():
    pairs, _ = gallery(["camera", "brick"], 4, patch=64, seed=3)
    return train(pairs, Config.fast()), pairs


def test_bundled_images_exist():
    for n in ALL_TEST:
        assert image_path(n).exists(), n
        im = load_test_image(n)
        assert im.shape[0] % 16 == 0 and im.shape[1] % 16 == 0


def test_end_to_end_interpolation(tiny_model):
    model, _ = tiny_model
    hr = load_test_image("coins")[:96, :128]
    lr = degrade(hr)
    out = model(lr)
    assert out.shape == hr.shape
    assert np.all(np.isfinite(out)) and out.min() >= 0 and out.max() <= 255
    p_bicubic = psnr(hr, to_uint8_range(BASELINES["bicubic"](lr)))
    assert psnr(hr, out) > p_bicubic - 0.5
    Y, parts = model.interpolate(lr, return_parts=True)
    assert len(parts["bands"]) == 3 and parts["bands"][0].shape == lr.shape


def test_save_load_roundtrip(tiny_model, tmp_path):
    model, _ = tiny_model
    lr = degrade(load_test_image("text")[:64, :96])
    for ext in (".mat", ".npz"):
        f = tmp_path / f"model{ext}"
        model.save(f)
        m2 = Model.load(f)
        np.testing.assert_allclose(m2.interpolate(lr), model.interpolate(lr), atol=1e-9)


def test_training_is_reproducible(tiny_model):
    model, pairs = tiny_model
    again = train(pairs, Config.fast())
    np.testing.assert_array_equal(again.c, model.c)
    assert again.filter_result.n_states_trace == model.filter_result.n_states_trace
    other = Config.fast()
    other.seed = 99
    m3 = train(pairs, other)
    assert m3.filter_result.alpha_trace != model.filter_result.alpha_trace


def test_upscale_accepts_files_arrays_and_any_size(tmp_path):
    from PIL import Image

    from dwt_hdphmm import Model, load_gray, upscale
    from dwt_hdphmm.datasets import IMAGE_DIR, ROOT
    model = Model.pretrained()
    stored = Model.load(ROOT / "models" / "dwt_hdphmm_bicubic_x2.npz")
    assert np.array_equal(model.c, stored.c)                           # the copy inside the package is the published model
    x = load_gray(IMAGE_DIR / "camera.png")[:64, :80]
    assert np.array_equal(upscale(x), model(x).astype(np.uint8))
    assert upscale(x[:37, :51]).shape == (74, 102)                     # sizes that are not multiples of 8
    Image.fromarray(x.astype(np.uint8)).save(tmp_path / "a.png")
    out = upscale(tmp_path / "a.png", tmp_path / "b.png", model)
    assert np.array_equal(np.asarray(Image.open(tmp_path / "b.png")), out)
    rgb = np.stack([x, x, x], axis=-1)
    big = upscale(rgb)
    assert big.shape == (128, 160, 3) and np.abs(big[..., 0].astype(int) - upscale(x).astype(int)).max() <= 1      # grey stays grey
    with pytest.raises(ValueError):
        upscale(np.zeros((8, 8, 2)))
