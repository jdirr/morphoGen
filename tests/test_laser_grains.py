"""Grains grown behind a melt pool: the octahedra against closed forms, and the model."""

import numpy as np
import pytest
import yaml
from scipy.optimize import brentq

from morphogen.cli import _templates
from morphogen.config import ConfigError, load_config
from morphogen.domain import Domain
from morphogen.kernels.solidification import (
    CUBIC,
    EMPTY,
    EXPONENTIAL,
    LIQUID,
    _after,
    _arrival,
    _velocity,
    solidify,
)
from morphogen.models.laser_grains import STEEL_316L, LaserGrains
from morphogen.orientations import euler_to_matrix, random_orientations

LAW = np.array([2.2196e-3, 1.0533e-4, -1.0302e-7])  # m/s, K
NONE = (np.empty(0, np.int64), np.empty(0))


def grow(grain, axes, liquidus, rate, law, limit, sites=NONE, first=0):
    """The labels, the times of the captures and the number of nuclei that grew."""
    laws = np.array([[CUBIC, *law, limit]])
    kinds = np.zeros(len(sites[0]), np.uint8)
    grain, _, start, grew = grow_phases(grain, axes, liquidus, rate, laws, (*sites, kinds), first)
    return grain, start, grew


def grow_phases(grain, axes, liquidus, rate, laws, sites, first=0):
    """The labels, the phases, the times of the captures and the number of nuclei that grew."""
    start, phase = np.zeros(grain.shape), np.zeros(grain.shape, np.uint8)
    grew = solidify(grain, axes, liquidus, rate, laws, *sites, first, phase,
                    np.zeros((*grain.shape, 3)), np.zeros(grain.shape), start)  # fmt: skip
    return grain, phase, start, grew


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


def steel():
    return LaserGrains(**STEEL_316L).laws()


def per_cell(laws, cell):
    """Laws in m/s, with the velocities in cells of ``cell`` metres per second."""
    laws = np.array(laws, dtype=float)
    for law in laws:
        law[[1, 2, 3] if law[0] == CUBIC else [1, 3]] /= cell
    return laws


def test_the_laws_of_growth():
    under = np.array([1.0, 8.0, 20.0, 23.9, 24.9, 60.0])
    austenite, ferrite = LaserGrains(**STEEL_316L).velocities(under)
    assert austenite == pytest.approx(3.1718e-18 * np.minimum(under, 24.9) ** 12.024)
    assert ferrite == pytest.approx(5.6442e-5 * np.exp(0.37259 * np.minimum(under, 23.9)))
    assert np.all(ferrite > austenite)  # every nucleus of 316L is ferrite
    (cubic,) = LaserGrains().velocities(under)
    assert cubic == pytest.approx([LAW @ [u, u**2, u**3] for u in under])
    offset = LaserGrains(growth_law="power", growth=(1e-5, 2.0, 1e-3)).velocities(10.0)
    assert offset == pytest.approx([2e-3])


def test_a_step_of_a_tip_for_every_law():
    """The root of the implicit step against a bracketing solver. Near zero the power law of the
    austenite is so flat that Newton's method alone leaves for infinity."""
    rng = np.random.default_rng(0)
    laws = per_cell([*steel(), [CUBIC, *LAW, 210.0]], 1.25e-6)
    for law in laws:
        for _ in range(400):
            rate, way = 10 ** rng.uniform(4, 7.5), 10 ** rng.uniform(-3, 1)
            under = rng.choice([0.0, rng.uniform(0, 30)])
            delay = rng.choice([0.0, rng.normal() * 10 ** rng.uniform(-8, -3)])
            c = under - rate * delay

            def excess(u, c=c, law=law, target=rate * way):
                return (u - c) * _velocity(u, law) - target

            low = high = max(c, 0.0)
            if excess(low) < 0:
                high = low + 1.0
                while excess(high) < 0:
                    high *= 2
                low = brentq(excess, low, high, xtol=1e-13, rtol=1e-13, maxiter=500)
            assert _after(under, delay, way, rate, law) == pytest.approx(low, rel=1e-8, abs=1e-12)


def test_a_tip_waits_on_the_liquidus():
    """A law with a velocity at the liquidus itself: a tip faster than the liquidus follows it."""
    law = np.array([EXPONENTIAL, 100.0, 0.1, 0.0, 20.0])  # 100 cells/s without undercooling
    assert _arrival(1.0, 0.0, 0.0, 1.0, 1.0, law) == pytest.approx(1.0)
    assert _arrival(1.0, 0.0, 0.0, 0.0, 1e-9, law) == pytest.approx(0.01)


@pytest.mark.parametrize("phase", [0, 1])
def test_the_undercooling_of_a_steady_front_of_each_phase(phase):
    laws, speed, rate, cell, planes = steel(), 0.05, 1e6, 1.25e-6, 60
    exact = brentq(lambda u: _velocity(u, laws[phase]) - speed, 0.1, 23.0)
    grain = np.full((16, 16, planes), LIQUID, dtype=np.int32)
    grain[:, :, 0] = 0
    liquidus = np.broadcast_to(np.arange(planes) * cell / speed, grain.shape).copy()
    # the border grows as the first phase: the law under test is put there
    laws = per_cell(laws[[phase, 1 - phase]], cell)
    _, phases, start, _ = grow_phases(grain, np.eye(3)[None], liquidus, rate, laws,
                                      (*NONE, np.empty(0, np.uint8)))  # fmt: skip
    under = ((start - liquidus) * rate)[4:-4, 4:-4, -20:-3].mean()
    assert under == pytest.approx(exact, rel=0.02) and not phases.any()


def test_the_border_grows_as_the_first_phase_and_a_nucleus_as_its_own():
    """Two grains of one orientation and one law, but for the phase of the nucleus: the phase
    follows the grain through its captures, and the faster one takes over the front."""
    shape, cell, speed, rate = (21, 21, 80), 1.25e-6, 0.1, 2e6
    liquidus = np.broadcast_to(np.arange(80) * cell / speed, shape).copy()
    site = (np.array([np.ravel_multi_index((10, 10, 20), shape)]), np.array([20 * cell / speed]))
    share = {}
    for kind in (0, 1):
        grain = np.full(shape, LIQUID, dtype=np.int32)
        grain[:, :, 0] = 0
        grain, phase, _, grew = grow_phases(
            grain, np.stack([np.eye(3)] * 2), liquidus, rate, per_cell(steel(), cell),
            (*site, np.array([kind], np.uint8)), first=1)  # fmt: skip
        assert grew == 1 and set(np.unique(grain)) == {0, 1}
        assert np.all(phase[grain == 0] == 0) and np.all(phase[grain == 1] == kind)
        share[kind] = (grain[:, :, -1] == 1).mean()
    assert share[1] == 1.0 > share[0]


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


def test_two_phases_of_one_law_are_the_grains_of_one_phase():
    """The second phase only changes the law of growth: with the same one the grains stay, and
    the nuclei, all of the second phase, mark what they made and the tracks did not melt again."""
    domain = Domain((60.0, 50.0, 40.0), periodic=False, unit="um")
    law = {"growth": (2.2196e-3, 1.0533e-4, -1.0302e-7), "nuclei": 3e-4}
    one = small(**law).generate(domain, 5)
    two = small(**law, second_law="cubic", second_growth=law["growth"],
                second_range=210.0).generate(domain, 5)  # fmt: skip
    assert np.array_equal(one.cell_labels, two.cell_labels)
    assert np.array_equal(one.orientations, two.orientations)
    assert np.all(one.phases == 1) and set(np.unique(two.phases)) == {1, 2}
    assert two.attributes["second_phase"] == np.mean(two.phases == 2)
    assert "second_phase" not in one.attributes


def test_ferrite_melted_again_grows_on_as_austenite():
    """In 316L, without nuclei everything is austenite, like the substrate. With them ferrite
    fills the middle of the pools, and the grains that the next tracks cut are of both phases."""
    domain = Domain((60.0, 60.0, 60.0), periodic=False, unit="um")
    settings = STEEL_316L | {"cooling_rate": 2e6, "speed": 750.0}
    none = small(**settings | {"nuclei": 0.0}).generate(domain, 2)
    assert np.all(none.phases == 1) and none.attributes["second_phase"] == 0.0
    part = small(**settings).generate(domain, 2)
    labels, phases = part.cell_labels, part.phases
    assert 0.2 < part.attributes["second_phase"] < 0.95
    both = np.intersect1d(labels[phases == 1], labels[phases == 2])
    assert len(both) > 5
    # the same metal in both phases for the solvers, one orientation per grain
    assert part.orientations.shape == (labels.max() + 1, 3)
    assert np.mean(part.voxelize().data == 2) == part.attributes["second_phase"]


def test_a_nucleus_takes_the_phase_that_grows_the_faster():
    """Laws that cross at 10 K: ``u`` and ``u^2 / 10`` mm/s."""
    model = small(growth=(1e-3, 0.0, 0.0), second_law="power", second_growth=(1e-4, 2.0),
                  freezing_range=50.0, second_range=50.0, nuclei=1e-2,
                  nucleation=(10.0, 3.0))  # fmt: skip
    part = np.full((20, 20, 10), LIQUID, dtype=np.int32)
    liquidus = np.zeros(part.shape)
    sites, times, phases, _ = model._nuclei(part, liquidus, model.laws(), np.random.default_rng(1))
    under = times * model.cooling_rate
    assert len(sites) == part.size
    # at no undercooling both velocities are zero: equal, the second phase
    assert np.array_equal(phases == 1, (under >= 10.0) | (under == 0.0))
    assert 0.4 < phases.mean() < 0.6


def test_the_materials_that_a_configuration_needs():
    """The template of one phase takes no material for a second one; two phases do."""
    data = yaml.safe_load(_templates()["laser_grains"])
    assert load_config(data).model.active_phases() == {0: "void", 1: "grains"}
    data["model"]["second_growth"] = [5.6442e-5, 0.37259]
    with pytest.raises(ConfigError, match=r"no material for phase\(s\) \[2\]"):
        load_config(data)
    data["homogenization"]["materials"][2] = data["homogenization"]["materials"][1]
    assert set(load_config(data).model.active_phases()) == {0, 1, 2}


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
        ({"growth": (1e-3, 1e-4)}, "growth: 3 coefficients"),
        ({"growth_law": "linear"}, "growth: a law among"),
        ({"growth_law": "power", "growth": (1e-5, 0.5)}, "a power of 1"),
        ({"second_growth": (1e-3,)}, "second_growth: 2 or 3 coefficients"),
        ({"second_growth": (-1e-3, 0.1)}, "second_growth: a velocity"),
        ({"second_growth": (1e-3, 0.1), "second_range": 0.0}, "second_range"),
        ({"nuclei": -1.0}, "nuclei"),
        ({"hatch": 0.0}, "hatch"),
    ):
        with pytest.raises(ValueError, match=message):
            small(**wrong).generate(domain)
    assert EMPTY == -1
