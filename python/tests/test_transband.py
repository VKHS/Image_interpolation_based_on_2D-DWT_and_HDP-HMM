"""Trans-band computation: geometry, curvature preservation, no overshoot."""

import numpy as np

from dwt_hdphmm.transband import (cpcf_expand, eval_positions, minmod, spline_expand, spline_matrix,
                                  transband, transband_all)


def test_level0_positions_are_quarter_offsets():
    np.testing.assert_allclose(eval_positions(3), [-0.25, 0.25, 0.75, 1.25, 1.75, 2.25])
    np.testing.assert_allclose(eval_positions(2, "grid"), [0.0, 0.5, 1.0, 1.5])


def test_spline_reproduces_cubics():
    n = 12
    x = np.arange(n, dtype=float)
    f = lambda t: 0.3 * t ** 3 - 2 * t ** 2 + t - 5
    np.testing.assert_allclose(spline_matrix(n) @ f(x), f(eval_positions(n)), atol=1e-9)


def test_cpcf_reproduces_linear_and_quadratic_data():
    x = np.arange(10, dtype=float)
    u = eval_positions(10)
    lin = 3 * x - 7
    np.testing.assert_allclose(cpcf_expand(lin[:, None], 0)[:, 0][1:-1], (3 * u - 7)[1:-1], atol=1e-12)
    quad = 0.5 * (x - 4.3) ** 2
    out = cpcf_expand(quad[:, None], 0)[:, 0]
    np.testing.assert_allclose(out[3:-3], (0.5 * (u - 4.3) ** 2)[3:-3], atol=1e-12)  # gaps away from the border


def test_cpcf_has_no_overshoot_at_a_step_but_keeps_hill_curvature():
    step = np.array([0, 0, 0, 0, 10, 10, 10, 10], dtype=float)
    out = cpcf_expand(step[:, None], 0)[:, 0]
    assert out.min() >= -1e-12 and out.max() <= 10 + 1e-12
    hill = np.array([0, 1, 4, 9, 4, 1, 0], dtype=float)
    out = cpcf_expand(hill[:, None], 0)[:, 0]
    # around the top the fill is concave (above the chord) and never above the peak
    assert out.max() <= 9 + 1e-12
    chord = 9 + 0.25 * (4 - 9)
    assert out[7] >= chord - 1e-12
    assert np.all(minmod(np.array([1.0, -1.0, 2.0]), np.array([3.0, 2.0, 0.5])) == [1.0, 0.0, 0.5])


def test_orientation_rules_and_sizes():
    rng = np.random.default_rng(2)
    B = rng.normal(size=(8, 12))
    for o in ("LH", "HL", "HH"):
        assert transband(B, o).shape == (16, 24)
    # LH: spline along rows then CPCF along columns
    np.testing.assert_allclose(transband(B, "LH"), cpcf_expand(spline_expand(B, 1), 0))
    np.testing.assert_allclose(transband(B, "HL"), cpcf_expand(spline_expand(B, 0), 1))
    np.testing.assert_allclose(transband(B, "HH"), spline_expand(spline_expand(B, 1), 0))
    assert len(transband_all((B, B, B))) == 3
