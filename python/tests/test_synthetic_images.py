"""Synthetic image data of the inference study (dwt_hdphmm/inference/synthetic_images.py)."""

import numpy as np
import pytest

from dwt_hdphmm.inference import synthetic_images as SI


def test_folds_are_well_formed():
    """Gallery and test images of a fold never overlap; MX draws on every family; 16 test images in all."""
    for f in SI.SYNTH_FOLDS:
        assert set(SI.train_names(f)).isdisjoint(SI.test_names(f))
        assert len(SI.test_names(f)) >= 2
    assert set(SI.train_names("MX")) == {n for f in ("DL", "FN", "BL", "CH") for n in SI.train_names(f)}
    assert len(SI.ALL_TEST) == len(set(SI.ALL_TEST)) == 16


@pytest.mark.parametrize("name", ["dl_01", "fn_test_2", "bl_03", "ch_gratings_b", "ch_star_24"])
def test_stored_images_are_reproduced_from_their_seed(name):
    """Every PNG in data/synthetic/ is the image its generator draws from the recorded seed."""
    path = SI.image_path(name)
    if not path.exists():
        pytest.skip("data/synthetic/ not written")
    assert np.array_equal(SI.load_image(name), SI.render(name))


def test_synthetic_fold_problem():
    """A synthetic gallery gives finite observations of the seven bins and positive precision weights."""
    pb, info = SI.synthetic_fold_problem("BL", J=6)
    assert pb.Y.shape == (6, 7) and np.all(np.isfinite(pb.Y)) and np.all(pb.W > 0)
    assert all(n in SI.train_names("BL") for n, _, _ in info)
