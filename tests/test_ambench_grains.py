"""The grains of printed IN625 by the model and on NIST's maps (validation.ambench_grains)."""

import numpy as np
import pytest

from morphogen.io.ebsd import mean_intercepts
from morphogen.orientations import euler_to_matrix, random_orientations
from morphogen.validation import ambench_grains
from morphogen.validation.ambench_grains import alignment, grown, smooth


def test_the_filter_removes_the_teeth_of_a_boundary_and_nothing_else():
    straight = np.repeat(np.repeat(np.arange(4), 30)[:, None], 80, axis=1)
    rng = np.random.default_rng(0)
    # each row of the map moves the boundaries by up to two points
    rough = np.stack([np.roll(straight[:, k], rng.integers(-2, 3)) for k in range(80)], axis=1)
    rough[:3], rough[-3:] = 0, 3
    rough[45, 40] = -1  # a point without a grain
    clean = smooth(rough, (1.0, 1.0), 10.0)
    assert clean.min() == 0 and np.array_equal(np.unique(clean), np.arange(4))
    assert np.mean(clean != straight) < 0.02
    assert mean_intercepts(rough, (1.0, 1.0))[1] < 30.0 < 100.0
    assert mean_intercepts(clean, (1.0, 1.0))[1] > 5 * mean_intercepts(rough, (1.0, 1.0))[1]
    assert mean_intercepts(clean, (1.0, 1.0))[0] == pytest.approx(119 / 3, rel=0.01)
    # in space, and nothing to do on boundaries that are straight
    block = np.repeat(straight[:, :20, None], 20, axis=2)
    assert np.array_equal(smooth(block, (1.0, 1.0, 1.0), 6.0), block)


def test_the_alignment_of_the_cube_axes():
    cube = euler_to_matrix(np.zeros((1, 3)))
    assert alignment(cube, [1.0]) == pytest.approx((1.0, 1.0, 1.0))
    turned = euler_to_matrix(np.array([[45.0, 0.0, 0.0]]))
    assert alignment(turned, [2.0]) == pytest.approx((0.5, 0.5, 1.0))
    many = euler_to_matrix(random_orientations(np.random.default_rng(0), 20000))
    assert alignment(many, np.ones(20000)) == pytest.approx((0.6,) * 3, abs=0.005)


def test_columns_along_the_build_direction():
    """A small box low above the plate: the grains are already longer along Z, and the filter
    keeps them longer than the raw ones."""
    found = grown("XY", size=(80.0, 80.0, 60.0), run_in=100.0, cell=5.0)
    assert found.lengths[2] > 1.3 * max(found.lengths[:2])
    assert all(a > b for a, b in zip(found.lengths, found.rough, strict=True))
    assert set(ambench_grains.SCANS) == {"X", "XY"}
