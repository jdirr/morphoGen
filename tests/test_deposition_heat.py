"""Heat of deposition (morphogen.laser.deposition_heat): a plate under a path against the
quasi-steady track of morphogen.laser.heat and against the energy brought; sensors found again
from noisy readings with flashes and gaps; the growing wall against its travelling profile, the
fin at rest, the wall without losses and the balance of its heat."""

import math

import numpy as np
import pytest

from morphogen.laser.deposition_heat import (
    BasePlate,
    fin_profile,
    foot_resistance,
    grow_wall,
    growing_wall_profile,
    locate_sensors,
    path_temperature,
)
from morphogen.laser.heat import Beam, ThermalProperties, moving_source

STEEL = ThermalProperties(conductivity=18.0, density=7700.0, heat_capacity=545.0, convection=20.0)


@pytest.mark.parametrize("thickness", [2.0, 12.0])
def test_long_straight_path_is_the_quasi_steady_track(thickness):
    """After a long straight pass, the field about the beam is that of the quasi-steady track,
    on the axis and beside it, at the face and at half depth, to 0.5 %."""
    beam = Beam(power=850.0, speed=6.0, radius=1.5, absorptivity=0.5)
    end = 400.0  # s: 2.4 m
    path = [[0.0, 0.0, 0.0], [end, 6.0 * end, 0.0]]
    xi = np.array([-20.0, -5.0, -1.0, 0.0, 1.0, 2.0])
    for y, z in ((0.0, 0.0), (5.0, 0.0), (3.0, 0.5 * thickness)):
        points = np.column_stack([6.0 * end + xi, np.full(6, y), np.full(6, z)])
        moving = path_temperature(points, [end], path, beam, thickness, STEEL)[:, 0]
        steady = moving_source(xi, y, z, beam, thickness, STEEL)
        np.testing.assert_allclose(moving - 20, steady - 20, rtol=5e-3, atol=0.05)


def test_path_brings_its_energy():
    """The heat found in the plate after a path with a stop of the laser is what it absorbed,
    without losses, and its part ``exp(-beta t)`` of an instant with them; nothing before."""
    calm = ThermalProperties(conductivity=18.0, density=7700.0, heat_capacity=545.0, convection=0.0)
    beam = Beam(power=500.0, speed=8.0, radius=2.0, absorptivity=0.4)
    path = np.array([[1, 0, 0, 1], [3, 16, 0, 1], [3.01, 16, 0, 0], [4, 16, 8, 0], [4.01, 16, 8, 1],
                     [5, 16, 16, 1]], dtype=float)  # fmt: skip
    g = np.arange(-60.0, 80.0, 1.0)
    x, y = np.meshgrid(g, g, indexing="ij")
    points = np.column_stack([x.ravel(), y.ravel()])
    out = path_temperature(points, [0.5, 40.0], path, beam, 3.0, calm)
    assert np.all(out[:, 0] == 20.0)
    heat = calm.rho_c * 3.0 * (out[:, 1] - 20.0).sum()  # even through the plate by then
    assert heat == pytest.approx(500 * 0.4 * (2.0 + 0.99 + 0.01), rel=0.01)


def test_sensors_found_from_their_readings():
    """Four sensors 3 to 9 mm beside a loop walked three times, the second one backwards, their
    readings with 0.5 K of noise, flashes and a gap: found within 0.3 mm, with the properties of
    the plate within 5 %, from guesses 4 mm away; what they read next predicted."""
    turn = np.linspace(0, 2 * np.pi, 201)
    ring = np.column_stack([25 * np.cos(turn), 18 * np.sin(turn)])
    once = np.concatenate([[0], np.cumsum(np.hypot(*np.diff(ring, axis=0).T))]) / 6.0
    rows, t0 = [], 0.0
    for k in range(4):
        way = ring[::-1] if k % 2 else ring
        rows.append(np.column_stack([t0 + once, way, np.ones(len(once))]))
        rows.append([[t0 + once[-1] + 0.05, *way[-1], 0], [t0 + once[-1] + 1.0, *way[-1], 0]])
        t0 += once[-1] + 1.05
    path = np.vstack(rows)
    true = np.array([[-29.0, 3.0], [-33.0, 2.0], [2.0, -21.5], [6.0, -26.0]])
    beam = Beam(power=850.0, speed=6.0, radius=2.0, absorptivity=0.5)
    late = 3 * (once[-1] + 1.05)
    t = np.arange(0.5, late, 0.5)
    rng = np.random.default_rng(0)
    clean = path_temperature(true, t, path, beam, 12.0, STEEL, ambient=0.0)
    read = clean + rng.normal(0, 0.5, clean.shape)
    read[0, rng.integers(0, len(t), 6)] += 300.0
    read[2, 40:60] = np.nan
    guess = true + np.array([[4, 2], [-3, 3], [3, -3], [-4, 1]])
    fit = locate_sensors(t, read, path, guess, radius=2.0, speed=6.0, thickness=9.0, noise=1.5)
    np.testing.assert_allclose(fit.positions, true, atol=0.3)
    assert np.all(np.abs(fit.positions - true) < 6 * fit.uncertainty + 0.05)
    assert fit.diffusivity == pytest.approx(STEEL.diffusivity, rel=0.05)
    assert fit.thickness == pytest.approx(12.0, rel=0.05)
    assert fit.absorptivity(850.0, STEEL.rho_c) == pytest.approx(0.5, rel=0.05)
    assert fit.errors.max() < 0.6
    np.testing.assert_allclose(fit.distances(ring), [4.0, 8.0, 3.6, 8.3], atol=0.5)
    after = np.arange(late + 1, late + 20, 1.0)
    truth = path_temperature(true, after, path, beam, 12.0, STEEL, ambient=0.0)
    np.testing.assert_allclose(fit.predict(after, path, 2.0, speed=6.0), truth, atol=1.5)
    inside = np.array([[-21, 2], [-19, 1], [2, -14], [5, -13]], dtype=float)
    steel = {"diffusivity": STEEL.diffusivity, "hold": ["diffusivity"]}
    other = locate_sensors(
        t, read, path, inside, radius=2.0, speed=6.0, thickness=9.0, noise=1.5, search=2.0, **steel
    )
    assert other.cost > 2 * fit.cost  # the wrong side of the path is seen
    assert other.diffusivity == pytest.approx(STEEL.diffusivity, rel=1e-5)
    with pytest.raises(ValueError, match="hold some of"):
        locate_sensors(t, read, path, guess, radius=2.0, speed=6.0, hold=["power"])
    with pytest.raises(ValueError, match="one start"):
        locate_sensors(t, read, path, guess[:2], radius=2.0, speed=6.0)
    with pytest.raises(ValueError, match="ten readings"):
        locate_sensors(t, np.full(read.shape, np.nan), path, guess, radius=2.0, speed=6.0)


def test_tall_growing_wall_is_its_travelling_profile():
    """A wall 120 mm high, insulated at its foot, layers of 0.2 mm heated without a pause: the
    profile under its top that of the closed form, to 2 % of the rise of the top; without losses
    everywhere what the heat of its layers makes."""
    cool = ThermalProperties(
        conductivity=18.0, density=7700.0, heat_capacity=545.0, convection=60.0
    )
    wall = {"length": 100.0, "thickness": 3.0, "layer": 0.2, "layers": 600, "period": 4.0}
    insulated = BasePlate(resistance=math.inf)
    r = grow_wall(80.0, props=cool, plate=insulated, times=[2399.0], cells=1, **wall)
    top = 120.0
    exact = growing_wall_profile(top - r.heights, 80.0, 100.0, 3.0, 0.05, cool)
    rise = exact.max() - 20.0
    # what lies nearer to the foot remembers the start, and the top sees layers, not a growth
    deep = (r.heights > 60.0) & (r.heights < top - 1.0)
    np.testing.assert_allclose(r.temperature[0, deep], exact[deep], atol=0.02 * rise)
    calm = ThermalProperties(conductivity=18.0, density=7700.0, heat_capacity=545.0, convection=0.0)
    r = grow_wall(80.0, props=calm, plate=insulated, times=[2399.9999], cells=1, **wall)
    even = 80.0 / (calm.rho_c * 0.05 * 100 * 3)
    assert np.mean(r.temperature[0]) - 20 == pytest.approx(even, rel=1e-4)
    assert growing_wall_profile(5.0, 80.0, 100.0, 3.0, 0.05, calm) - 20 == pytest.approx(even)


def test_wall_at_rest_is_a_fin_and_heat_is_kept():
    """A wall of one thick layer heated for long: the steady fin on a cold base, the heat going
    down its foot; on a plate that warms up, the heat brought is in the wall, in the plate and
    lost."""
    cool = ThermalProperties(
        conductivity=18.0, density=7700.0, heat_capacity=545.0, convection=80.0
    )
    r = grow_wall(60.0, 100.0, 3.0, 10.0, 2, 3000.0, cool, times=[5999.0], cells=60)
    # heated over its upper half: against its own cells, a fin with a load spread over them
    z, m = r.heights, math.sqrt(cool.loss_rate(3.0) / cool.diffusivity)
    tall, k = 20.0, cool.k * 300.0
    c = cool.film() / (cool.k * m)  # the top cooled too
    all_of = k * m * (np.cosh(m * tall) + c * np.sinh(m * tall))
    each = [np.sinh(m * np.minimum(z, s))
            * (np.cosh(m * (tall - np.maximum(z, s))) + c * np.sinh(m * (tall - np.maximum(z, s))))
            / all_of for s in np.linspace(10, 20, 401)[:-1] + 0.0125]  # fmt: skip
    np.testing.assert_allclose(r.temperature[0] - 20, 60.0 * np.mean(each, axis=0), rtol=0.01)
    # the load at the top alone is the closed form of the fin
    top = 60.0 * np.sinh(m * z) / all_of
    np.testing.assert_allclose(fin_profile(z, 60.0, 100.0, 3.0, 20.0, cool) - 20, top)
    calm = ThermalProperties(conductivity=18.0, density=7700.0, heat_capacity=545.0, convection=0.0)
    plate = BasePlate(capacity=300.0, resistance=0.05)
    r = grow_wall(60.0, 100.0, 3.0, 0.5, 20, 10.0, calm, plate=plate, times=[100.0, 200.0],
                  heating=8.0)  # fmt: skip
    for row, layers in ((0, 10), (1, 20)):
        inside = calm.rho_c * 300.0 * 0.25 * np.nansum(r.temperature[row] - 20.0)
        assert inside + 300.0 * (r.plate[row] - 20) == pytest.approx(60 * 8 * layers, rel=1e-6)
    assert np.isnan(r.temperature[0, 22:]).all() and np.isfinite(r.temperature[1]).all()
    assert r.top[1] == r.temperature[1, -1]


def test_radiation_and_arguments():
    """A thin wall long after its last layer held by radiation alone at the temperature where its
    faces radiate what it receives; the foot's resistance; what is refused."""
    black = ThermalProperties(conductivity=18.0, density=7700.0, heat_capacity=545.0,
                              convection=0.0, emissivity=0.5)  # fmt: skip
    r = grow_wall(20.0, 100.0, 3.0, 5.0, 1, 4000.0, black, cells=4,
                  plate=BasePlate(resistance=math.inf))  # fmt: skip
    t = r.temperature[-1].mean() + 273.15
    radiated = 0.5 * 5.670374419e-14 * (2 * 100 * 5 + 300) * (t**4 - 293.15**4)
    assert radiated == pytest.approx(20.0, rel=2e-3)
    assert foot_resistance(6.0, 200.0, 12.0, 20.0) == pytest.approx(6 / (2 * 0.02 * 12 * 200))
    with pytest.raises(ValueError, match="within the period"):
        grow_wall(20.0, 100.0, 3.0, 5.0, 1, 10.0, black, heating=11.0)
    with pytest.raises(ValueError, match="one layer"):
        grow_wall(20.0, 100.0, 3.0, 5.0, 0, 10.0, black)
    with pytest.raises(ValueError, match="increasing times"):
        grow_wall(20.0, 100.0, 3.0, 5.0, 1, 10.0, black, times=[2.0, 1.0])
    with pytest.raises(ValueError, match="capacity"):
        BasePlate(capacity=0.0)
    with pytest.raises(ValueError, match="growth"):
        growing_wall_profile(0.0, 1.0, 1.0, 1.0, 0.0, black)
    with pytest.raises(ValueError, match="path of rows"):
        path_temperature([[0, 0]], [1.0], [[0, 0]], Beam(1.0, 1.0, 1.0), 1.0, black)
    with pytest.raises(ValueError, match="increasing"):
        path_temperature([[0, 0]], [1.0], [[1, 0, 0], [0, 0, 0]], Beam(1.0, 1.0, 1.0), 1.0, black)
