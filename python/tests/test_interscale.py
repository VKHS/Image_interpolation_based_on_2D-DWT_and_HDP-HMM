"""Inter-scale model: chain construction, children ordering, oracle sub-bands, prediction."""

import numpy as np

from dwt_hdphmm.dwt import idwt2, wavedec2, wzp
from dwt_hdphmm.filters import daub8_start, half_to_full
from dwt_hdphmm.interscale import (InterscaleConfig, chain_observations, children, predict_details,
                                   residual_details, train_interscale, upsample_parent)
from dwt_hdphmm.metrics import psnr
from dwt_hdphmm.rng import PortableRNG

H = half_to_full(daub8_start())


def test_chain_observations_follow_the_quadtree():
    X = np.random.default_rng(0).random((32, 32)) * 255
    dec = wavedec2(X, H, 3)
    obs = chain_observations(dec, 0)
    assert obs.shape == (16 * 16, 3)
    r, c = 5, 9
    i = r * 16 + c
    np.testing.assert_allclose(obs[i, 2], np.log2(1 + abs(dec[1][0][r, c])))
    np.testing.assert_allclose(obs[i, 1], np.log2(1 + abs(dec[2][0][r // 2, c // 2])))
    np.testing.assert_allclose(obs[i, 0], np.log2(1 + abs(dec[3][0][r // 4, c // 4])))


def test_children_and_parent_upsampling_are_consistent():
    B0 = np.arange(16.0).reshape(4, 4)
    ch = children(B0)
    np.testing.assert_array_equal(ch[0], [0, 1, 4, 5])
    np.testing.assert_array_equal(ch[3], [10, 11, 14, 15])
    G = np.array([[1.0, 2.0], [3.0, 4.0]])
    np.testing.assert_array_equal(children(upsample_parent(G)), np.repeat(G.ravel()[:, None], 4, axis=1))


def test_oracle_subbands_restore_the_hr_image(smooth_image):
    from dwt_hdphmm.imageio_utils import degrade
    hr = smooth_image
    lr = degrade(hr, "bicubic", quantize=False)
    LH, HL, HH = residual_details(lr, hr, H)
    rec = idwt2(2 * lr, LH, HL, HH, H)
    assert psnr(hr, rec) > 55.0
    assert psnr(hr, rec) > psnr(hr, wzp(lr, H)) + 10.0


def test_training_and_prediction_shapes():
    from dwt_hdphmm.imageio_utils import degrade
    rng = np.random.default_rng(1)
    pairs = []
    for _ in range(3):
        hr = np.cumsum(rng.normal(size=(64, 64)), axis=1) * 4 + 128
        pairs.append((degrade(hr, quantize=False), hr))
    cfg = InterscaleConfig(sweeps=12, burn_in=6, thin=3, max_chains_per_pair=128)
    model = train_interscale(pairs, H, cfg, PortableRNG(2))
    assert set(model.orient) == {"LH", "HL", "HH"}
    assert len(model.orient["LH"].samples) == 2
    bands, gains, shapes = predict_details(pairs[0][0], H, model)
    for b, g, t in zip(bands, gains, shapes):
        assert b.shape == (32, 32) and g.shape == (16, 16) and t.shape == (32, 32)
        assert np.all(np.isfinite(b))
