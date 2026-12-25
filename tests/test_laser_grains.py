"""Grains grown behind a melt pool: the octahedra against closed forms, and the model."""

import numpy as np
import pytest
from scipy.optimize import brentq

from morphogen.domain import Domain
from morphogen.kernels.solidification import EMPTY, LIQUID, solidify
from morphogen.models.laser_grains import LaserGrains
from morphogen.orientations import euler_to_matrix, random_orientations

LAW = np.array([2.2196e-3, 1.0533e-4, -1.0302e-7])  # m/s, K
NONE = (np.empty(0, np.int64), np.empty(0))


def grow(grain, axes, liquidus, rate, law, limit, sites=NONE, first=0):
    """The labels, the times of the captures and the number of nuclei that grew."""
    start = np.zeros(grain.shape)
    grew = solidify(grain, axes, liquidus, rate, law, limit, *sites, first,
                    np.zeros((*grain.shape, 3)), np.zeros(grain.shape), start)  # fmt: skip
    return grain, start, grew


@pytest.mark.parametrize("euler", [(0, 0, 0), (45, 0, 0), (30, 40, 20), (10, 54.7, 45)])
def test_a_nucleus_in_a_uniform_liquid_grows_as_an_octahedron(euler):
    n, c = 31, 15
    axes = euler_to_matrix(np.array([euler], dtype=float))
    grain = np.full((n,) * 3, LIQUID, dtype=np.int32)
    # one kelvin under the liquidus, for ever; the velocity is 1 cell/s at 1 K
    site = (np.array([(c * n + c) * n + c]), np.array([0.0]))
    grain, start, grew = grow(grain, axes, np.full(grain.shape, -1e9), 1e-9,
                              np.array([0.0, 1.0, 0.0]), 1e9, site)  # fmt: skip
    assert grew == 1 and np.all(grain == 0)
    x = np.indices(grain.shape).reshape(3, -1).T - c
    exact = np.abs(x @ axes[0].T).sum(axis=1)
    late = (start.ravel() - exact)[exact < 0.95 * c]
    assert late.min() > -1e-6 and late.max() < 1.1  # never early, a cell late at most


@pytest.mark.parametrize("tilt", [0.0, 20.0, 45.0])
@pytest.mark.parametrize("speed, rate", [(0.05, 1e5), (0.2, 5e5)])
def test_the_undercooling_of_a_steady_front(tilt, speed, rate):
    """A crystal pulled in a gradient keeps up with the liquidus when the velocity of its tips
    along the axis closest to it, tilted by ``tilt``, is the speed over the cosine."""
    axes = euler_to_matrix(np.array([[0.0, tilt, 0.0]]))
    law, cell, planes = LAW, 4e-6, 60
    exact = brentq(lambda u: law @ [u, u**2, u**3] - speed / np.cos(np.radians(tilt)), 0, 200)
    grain = np.full((24, 24, planes), LIQUID, dtype=np.int32)
    grain[:, :, 0] = 0
    liquidus = np.broadcast_to(np.arange(planes) * cell / speed, grain.shape).copy()
    _, start, _ = grow(grain, axes, liquidus, rate, law / cell, 210.0)
    under = ((start - liquidus) * rate)[6:-6, 6:-6, -20:-3].mean()
    assert under == pytest.approx(exact, rel=0.02)


def test_the_grains_of_a_steady_front_turn_their_axes_along_it():
    rng, n, planes = np.random.default_rng(0), 40, 60
    axes = euler_to_matrix(random_orientations(rng, n * n // 4))
    grain = np.full((n, n, planes), LIQUID, dtype=np.int32)
    grain[:, :, 0] = rng.integers(len(axes), size=(n, n))
    liquidus = np.broadcast_to(np.arange(planes) * 4e-6 / 0.2, grain.shape).copy()
    grain, _, _ = grow(grain, axes, liquidus, 5e5, LAW / 4e-6, 210.0)
    order = (axes[:, :, 2] ** 4).sum(axis=1)  # 1: an axis along the front, 0.6 at random
    along = [order[grain[:, :, k]].mean() for k in (0, 20, 59)]
    count = [len(np.unique(grain[:, :, k])) for k in (0, 20, 59)]
    assert along[0] == pytest.approx(0.6, abs=0.03)
    assert along[0] + 0.1 < along[1] < along[2] and along[2] > 0.8
    assert count[0] > 3 * count[1] > 3 * count[2]


def test_a_nucleus_ahead_of_the_front_stops_a_grain():
    axes = euler_to_matrix(np.zeros((2, 3)))
    grain = np.full((9, 9, 30), LIQUID, dtype=np.int32)
    grain[:, :, 0] = 0
    liquidus = np.broadcast_to(np.arange(30) * 4e-6 / 0.2, grain.shape).copy()
    # nuclei over the whole plane 15, as soon as it is under the liquidus
    x, y = np.indices((9, 9)).reshape(2, -1)
    sites = np.ravel_multi_index((x, y, np.full(81, 15)), grain.shape)
    axes = np.concatenate([axes[:1], np.repeat(axes[1:], 81, axis=0)])
    grain, _, grew = grow(grain, axes, liquidus, 5e5, LAW / 4e-6, 210.0,
                          (sites, np.full(81, 15 * 2e-5)), first=1)  # fmt: skip
    assert grew == 81
    assert np.all(grain[:, :, :13] == 0) and np.all(grain[:, :, 16:] > 0)


def small(**changes):
    settings = {"width": 60.0, "depth": 30.0, "length": 300.0, "hatch": 40.0, "layer": 20.0,
                "cell": 5.0, "run_in": 40.0} | changes  # fmt: skip
    return LaserGrains(**settings)


def test_the_grains_of_a_part():
    domain = Domain((60.0, 50.0, 40.0), periodic=False, unit="um")
    part = small().generate(domain, 3)
    labels = part.cell_labels
    assert labels.shape == (12, 10, 8) and labels.min() == 0
    assert len(part.orientations) == labels.max() + 1 == len(np.unique(labels))
    assert part.attributes["unmelted"] == 0.0 and np.all(part.phases == 1)
    again = small().generate(domain, 3)
    assert np.array_equal(again.cell_labels, labels)
    assert not np.array_equal(small().generate(domain, 4).cell_labels, labels)
    # the unit of the domain sets that of the lengths
    millimetres = small(width=0.06, depth=0.03, length=0.3, hatch=0.04, layer=0.02, cell=0.005,
                        run_in=0.04, substrate_grain=0.02)  # fmt: skip
    same = millimetres.generate(Domain((0.06, 0.05, 0.04), periodic=False, unit="mm"), 3)
    assert np.array_equal(same.cell_labels, labels)


def test_tracks_too_far_apart_leave_powder_between_them():
    """Tracks along x at a distance of 100 of pools 60 wide: 40 % of the metal is not melted
    at the top of a layer, and more under it."""
    domain = Domain((40.0, 100.0, 40.0), periodic=False, unit="um")
    part = small(angles=(0.0,), hatch=100.0, run_in=0.0).generate(domain, 0)
    empty = part.cell_labels < 0
    assert 0.4 <= part.attributes["unmelted"] < 0.6
    assert np.array_equal(part.phases == 0, empty)
    assert np.all(empty == empty[:1])  # the same along the tracks
    # half a hatch further at each layer, the pool of a layer spares what lies beside it
    shifted = small(angles=(0.0,), hatch=100.0, run_in=0.0, shift=0.5).generate(domain, 0)
    assert 0 < shifted.attributes["unmelted"] < part.attributes["unmelted"]


def test_nuclei_make_the_grains_smaller():
    domain = Domain((80.0, 80.0, 40.0), periodic=False, unit="um")
    few = len(small().generate(domain, 1).orientations)
    many = len(small(nuclei=1e-3).generate(domain, 1).orientations)
    assert many > 2 * few


def test_the_parameters_are_checked():
    domain = Domain((40.0, 40.0, 40.0), periodic=False, unit="um")
    with pytest.raises(ValueError, match="not periodic"):
        small().generate(Domain((40.0, 40.0, 40.0), unit="um"))
    with pytest.raises(ValueError, match="domain in one of"):
        small().generate(Domain((40.0,) * 3, periodic=False, unit="furlong"))
    for wrong, message in (
        ({"cell": 25.0}, "cell"),
        ({"length": 20.0}, "length"),
        ({"angles": ()}, "angles"),
        ({"growth": (0.0, 1e-4, -1e-6)}, "growth"),
        ({"nuclei": -1.0}, "nuclei"),
        ({"hatch": 0.0}, "hatch"),
    ):
        with pytest.raises(ValueError, match=message):
            small(**wrong).generate(domain)
    assert EMPTY == -1
