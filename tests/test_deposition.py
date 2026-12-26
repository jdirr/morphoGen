"""Heat of a part that grows bead by bead (laser.deposition), against exact solutions."""

import numpy as np
import pytest

from morphogen.laser.deposition import (
    CARBON_STEEL,
    Bead,
    Fixture,
    GrowingPart,
    MetalProperties,
    follow,
    straight_wall,
)
from morphogen.laser.heat import ThermalProperties

PLAIN = MetalProperties(
    conductivity=50.0, heat_capacity=500.0, density=7850.0, convection=0.0, emissivity=0.0
)


def _small_wall(properties=CARBON_STEEL, layers=4, **options):
    beads = straight_wall(40.0, layers, height=1.5, width=5.0, speed=10.0, power=1300.0, pause=10.0)
    return GrowingPart(beads, substrate=(80.0, 60.0, 8.0), properties=properties, **options)


def test_energy_balance():
    """What the beads bring is what the cells hold and what the faces lose."""
    part = _small_wall(fixture=Fixture(50.0, 20.0))
    result = part.run(cooling=60.0)
    e = result.energy
    assert e["input"] == pytest.approx(4 * 4.0 * 1300.0, rel=1e-12)
    assert abs(e["error"]) < 1e-4 * e["input"]
    assert min(e["air"], e["fixture"], e["stored"]) > 0.0
    assert part.deposited_volume == pytest.approx(4 * 40.0 * 5.0 * 1.5, rel=1e-9)


@pytest.mark.parametrize("symmetry", [True, False])
def test_line_source_in_a_plate(symmetry):
    """A pass on a thin plate that loses nothing: the exact field of a line source moving
    over a finite length, once the heat is even through the thickness."""
    thickness, power, speed = 3.0, 1400.0, 10.0
    bead = Bead([[-92.5, 0.0], [92.5, 0.0]], 0.0, 0.2, 4.0, speed, power)
    part = GrowingPart([bead], substrate=(400.0, 400.0, thickness), properties=PLAIN, cell=4.0,
                       growth=1.15, symmetry=symmetry, through=2, across=2)  # fmt: skip
    offsets = np.array([0.0, 10.0, 20.0, 40.0])
    result = part.run([(0.0, y, -thickness) for y in offsets], cooling=45.0, dt=0.2, dt_max=1.0,
                      ratio=1.1)  # fmt: skip
    capacity = PLAIN.density * PLAIN.heat_capacity * 1e-9  # J mm⁻³ K⁻¹
    diffusivity = PLAIN.conductivity * 1e-3 / capacity
    s = (np.arange(4000) + 0.5) / 4000 * bead.duration
    for t in (30.0, 60.0):
        age, x = t - s, -92.5 + speed * s
        green = [np.exp(-(x**2 + y**2) / (4 * diffusivity * age)) / age for y in offsets]
        exact = np.sum(green, axis=1) * power * bead.duration / len(s) / (
            4 * np.pi * diffusivity * capacity * thickness
        )  # fmt: skip
        np.testing.assert_allclose(result.at([t])[0] - 20.0, exact, rtol=0.03)


def test_steady_growth_of_a_tall_wall():
    """A wall that grows at the speed V, its layers short against the time of diffusion:
    under its top the cycle means fall as exp(-m z), with k m² + ρcV m = b, b the losses of
    the sides per volume, from Θ₀ = q / (k m + ρcV)."""
    length, width, height, layers = 10.0, 4.0, 1.0, 100
    film, k, rc = 500.0, 50.0, 7850.0 * 500.0
    metal = PLAIN.with_(convection=film)
    speed, period, power = 40.0, 2.0, 60.0
    beads = straight_wall(length, layers, height=height, width=width, speed=speed,
                          power=power * period * speed / length,
                          pause=period - length / speed)  # fmt: skip
    part = GrowingPart(beads, substrate=(length, width, 1.0), properties=metal, cell=2.0,
                       through=1, radius=20.0)  # fmt: skip
    heights = np.arange(72.5, 92.5, 4.0)
    result = part.run([(0.0, 0.0, z) for z in heights], dt=0.125, dt_max=0.25)
    growth = height / period * 1e-3
    sides = film * 2.0 * (1.0 / width + 1.0 / length) * 1e3
    m = (np.sqrt((rc * growth) ** 2 + 4 * k * sides) - rc * growth) / (2 * k)
    # the last cycle: the mean over the time, its metal's depth from the mean top
    last = result.times > result.times[-1] - period + 1e-9
    steps = np.diff(result.times)[last[1:]]
    mean = (result.temperatures[last] * steps[:, None]).sum(axis=0) / steps.sum() - 20.0
    flux = power / (length * width * 1e-6)
    top = flux / (k * m + rc * growth + film)
    depth = (layers * height - heights) * 1e-3
    slope = -np.polyfit(depth, np.log(mean), 1)[0]
    assert slope == pytest.approx(m, rel=0.03)
    np.testing.assert_allclose(mean, top * np.exp(-m * depth), rtol=0.05)


@pytest.mark.parametrize("power", [200.0, 320.0])
def test_melting_without_losses(power):
    """A part that loses nothing ends uniform, at the temperature of its enthalpy, below the
    solidus or within the melting range."""
    metal = PLAIN.with_(latent_heat=250e3, solidus=1450.0, liquidus=1500.0)
    beads = straight_wall(12.0, 2, height=2.0, width=6.0, speed=2.0, power=power)
    part = GrowingPart(beads, substrate=(12.0, 6.0, 4.0), properties=metal, cell=3.0, across=2)
    result = part.run([(0.0, 0.0, 3.0)], cooling=400.0)
    mass = 12.0 * 6.0 * 8.0 * 1e-9 * metal.density
    enthalpy = 2 * 6.0 * power / mass + 500.0 * 20.0
    sensible = enthalpy / 500.0
    assert (sensible > 1450.0) == (power > 300.0)
    if power > 300.0:
        fraction = (enthalpy - 500.0 * 1450.0) / (250e3 + 500.0 * 50.0)
        assert 0.0 < fraction < 1.0
        sensible = 1450.0 + 50.0 * fraction
    assert np.ptp(result.final) < 0.5
    assert result.temperatures[-1, 0] == pytest.approx(sensible, abs=1.0)
    assert float(metal.enthalpy(result.temperatures[-1, 0])) == pytest.approx(enthalpy, rel=2e-3)


def test_symmetry_computes_the_whole():
    probes = [(0.0, 1.25, -8.0), (10.0, 20.0, 0.0), (5.0, 1.25, 3.0)]
    half = _small_wall(symmetry=True, across=1).run(probes, cooling=20.0)
    full = _small_wall(symmetry=False, across=2).run(probes, cooling=20.0)
    np.testing.assert_allclose(half.temperatures, full.temperatures, atol=0.05, equal_nan=True)
    assert half.energy["input"] == pytest.approx(full.energy["input"])


def test_probes_wait_for_their_metal():
    """A probe has no temperature before its layer is laid; the interpass temperature is
    that at the start of a bead."""
    part = _small_wall()
    result = part.run([(0.0, 0.0, 0.75), (0.0, 0.0, 5.25), (0.0, 0.0, 0.0)], cooling=5.0)
    first = [int(np.flatnonzero(np.isfinite(c))[0]) for c in result.temperatures.T]
    assert result.starts[0] < first[0] <= result.ends[0]
    assert result.starts[3] < first[1] <= result.ends[3]
    assert first[2] == 0
    np.testing.assert_array_equal(result.interpass, result.temperatures[result.starts])
    assert result.interpass[3, 0] > result.interpass[2, 0] > result.interpass[1, 0]


def test_closed_path():
    """A ring of a closed path: the volume of the cells and the balance of the energy."""
    angle = np.linspace(0.0, 2 * np.pi, 49)
    ring = 20.0 * np.stack([np.cos(angle), np.sin(angle)], axis=1)
    beads = [Bead(ring, k * 2.0, 2.0, 5.0, 10.0, 1000.0, 5.0) for k in range(2)]
    part = GrowingPart(beads, substrate=(80.0, 80.0, 6.0), cell=1.25, through=2)
    assert part.deposited_volume == pytest.approx(2 * 2.0 * 5.0 * 2 * np.pi * 20.0, rel=0.03)
    result = part.run([(20.0, 0.0, 1.0), (-20.0, 0.0, 1.0)], dt=0.5)
    first = [int(np.flatnonzero(np.isfinite(c))[0]) for c in result.temperatures.T]
    half = 0.5 * beads[0].duration
    assert result.times[first[1]] - result.times[first[0]] == pytest.approx(half, abs=1.0)
    assert abs(result.energy["error"]) < 1e-3 * result.energy["input"]


def test_bead_geometry():
    bead = Bead([[0.0, 0.0], [10.0, 0.0], [10.0, 5.0]], 0.0, 1.0, 2.0, 5.0, 100.0)
    assert bead.length == 15.0 and bead.duration == 3.0
    distance, arc = bead.project([5.0, 12.0], [1.0, 4.0])
    np.testing.assert_allclose(distance, [1.0, 2.0])
    np.testing.assert_allclose(arc, [5.0, 14.0])
    np.testing.assert_allclose(bead.at([5.0, 12.5]), [[5.0, 0.0], [10.0, 2.5]])
    first, second = straight_wall(20.0, 2, height=1.0, width=4.0, speed=5.0, power=[1.0, 2.0])
    np.testing.assert_allclose(first.points, second.points[::-1])
    assert (first.power, second.power, second.bottom) == (1.0, 2.0, 1.0)


def test_metal_properties():
    """The laws of EN 1993-1-2 at the ends of their pieces, and the ways to give a law."""
    np.testing.assert_allclose(CARBON_STEEL.k([20.0, 800.0, 1200.0]), [53.334, 27.3, 27.3])
    np.testing.assert_allclose(
        CARBON_STEEL.c([20.0, 735.0, 900.0]), [439.8, 5000.0, 650.0], rtol=1e-3
    )
    table = PLAIN.with_(
        conductivity=[(0.0, 50.0), (100.0, 40.0)], heat_capacity=lambda t: 500 + 0 * t
    )
    np.testing.assert_allclose(table.k([-10.0, 50.0, 200.0]), [50.0, 45.0, 40.0])
    assert float(table.enthalpy(100.0)) == pytest.approx(50e3)
    sheet = ThermalProperties()
    assert float(MetalProperties.from_config(sheet).k(20.0)) == sheet.conductivity
    assert MetalProperties.from_config({"density": 8000.0}).density == 8000.0


@pytest.mark.parametrize(
    "make, message",
    [
        (lambda: Bead([[0, 0], [0, 0]], 0, 1, 1, 1, 1), "two distinct points"),
        (lambda: Bead([[0, 0], [1, 0]], 0, 1, 1, 0, 1), "speed"),
        (lambda: straight_wall(10, 0, height=1, width=1, speed=1, power=1), "one layer"),
        (lambda: GrowingPart([], substrate=(1, 1, 1)), "one bead"),
        (lambda: _small_wall(growth=0.9), "growth"),
        (lambda: _small_wall(centre=(0.0, 40.0)), "leave the substrate"),
        (lambda: _small_wall(symmetry=True, centre=(0.0, 5.0)), "symmetry"),
        (lambda: _small_wall().run([(0.0, 0.0, 99.0)]), "out of the grid"),
        (lambda: _small_wall().run([(0.0, 20.0, 3.0)]), "out of the part"),
        (lambda: PLAIN.with_(conductivity=[(100.0, 1.0), (0.0, 1.0)]), "increasing"),
        (lambda: PLAIN.with_(latent_heat=1.0, solidus=10.0, liquidus=5.0), "solidus"),
        (lambda: Fixture(-1.0), "fixture"),
    ],
)
def test_errors(make, message):
    with pytest.raises(ValueError, match=message):
        make()


def test_follow_a_history():
    """A model of metallurgy sees each point from the step where its metal is there."""

    class Clock:
        ambient = 20.0

        def initial_state(self, n):
            return {"rise": np.zeros(n), "time": 0.0}

        def step(self, state, old, new, dt):
            state["rise"] += new - old
            state["time"] += dt

        def finish(self, state):
            state["done"] = True

    result = _small_wall().run([(0.0, 0.0, 0.75), (0.0, 0.0, 5.25)], cooling=5.0)
    state = follow(Clock(), result)
    assert state["done"] and state["time"] == pytest.approx(result.times[-1])
    np.testing.assert_allclose(state["rise"], result.temperatures[-1] - 20.0)
    one = follow(Clock(), result, probes=[1])
    np.testing.assert_allclose(one["rise"], state["rise"][1:])
