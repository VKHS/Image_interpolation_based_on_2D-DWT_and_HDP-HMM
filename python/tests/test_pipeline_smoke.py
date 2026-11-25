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
