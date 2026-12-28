"""The ferrite of printed 316L by the model and on the section of Rolchigo et al. (2027)."""

import math

import numpy as np
import pytest

from morphogen.domain import Domain
from morphogen.models.laser_grains import STEEL_316L, LaserGrains
from morphogen.orientations import euler_to_matrix, random_orientations
from morphogen.validation import two_phase_steel
from morphogen.validation.two_phase_steel import (
    LIQUIDUS,
    _multiples,
    cross_section,
    in_the_last_layer,
    last_layer,
    track,
)


@pytest.mark.parametrize("angle", [0.0, 30.0, 131.0])
def test_the_metal_that_the_last_layer_melted(angle):
    """A first layer whose tracks are far apart: what they leave as powder is what they did not
    melt."""
    model = LaserGrains(width=60.0, depth=40.0, length=300.0, hatch=100.0, layer=30.0, cell=3.0,
                        angles=(angle,), run_in=0.0)  # fmt: skip
    part = model.generate(Domain((150.0, 120.0, 30.0), periodic=False, unit="um"), 4)
    melted = in_the_last_layer(part)
    assert 0.2 < melted.mean() < 0.7
    assert np.array_equal(melted, part.phases > 0)
    assert part.attributes["last_scan"][0] == pytest.approx(angle)


def test_the_length_of_a_track_by_conduction():
    """Far behind a beam the metal cools as behind a point source (Rosenthal 1946): the length is
    ``P / (2 pi k dT)`` and the rate ``2 pi k v dT² / P``. The simulation of the calibration part
    gives a pool more than twice as long."""
    power, speed, k = 0.36 * 200.0, 0.75, 35.4
    over = LIQUIDUS - 300.0
    length, rate = track(200.0, 750.0, 125.0)
    assert length == pytest.approx(1e6 * power / (2 * math.pi * k * over), rel=0.15)
    assert rate == pytest.approx(2 * math.pi * k * speed * over**2 / power, rel=0.05)
    assert two_phase_steel.POOL["length"] > 2 * length
    assert two_phase_steel.POOL["cooling_rate"] < rate / 5
    p22 = track(350.0, 1050.0, 125.0)
    assert (two_phase_steel.P22["length"], two_phase_steel.P22["cooling_rate"]) == pytest.approx(
        p22, rel=0.02)  # fmt: skip


def test_the_ferrite_of_the_last_layer():
    """The sign of each effect, in a small box with coarse cells: more nuclei make more ferrite in
    smaller grains, and without them there is none."""
    box = {"size": (150.0, 30.0, 150.0), "cell": 5.0, "run_in": 0.0}
    few, many = (last_layer(1, **box, nuclei=n) for n in (1e-4, 8e-4))
    assert 0.1 < few.share < many.share < 1.0
    assert many.grain < few.grain
    larger = last_layer(1, **box, nuclei=8e-4, smallest=100.0)
    assert larger.share == many.share and larger.grain > many.grain
    none = last_layer(1, **box, nuclei=0.0)
    assert none.share == none.grain == 0.0
    with pytest.raises(ValueError, match="whole number of cells"):
        last_layer(cell=4.0)
    assert STEEL_316L["nuclei"] == pytest.approx(2.72e14 * 1e-18)


def test_the_densities_of_the_axes_along_a_direction():
    crystals = euler_to_matrix(random_orientations(np.random.default_rng(0), 100_000))
    assert _multiples(crystals[:, :, 2], np.ones(100_000), 15.0) == pytest.approx(
        [1.0] * 3, abs=0.02
    )
    # a crystal in the frame of the part: a <100> axis along z, and none of the others near it
    full = 1.0 / (3 * (1 - math.cos(math.radians(15.0))))
    assert _multiples(np.eye(3)[2:], np.ones(1), 15.0) == pytest.approx([full, 0.0, 0.0])
    diagonal = np.ones((1, 3)) / math.sqrt(3)
    assert _multiples(diagonal, np.ones(1), 15.0) == pytest.approx([0.0, 0.0, 0.75 * full])


def test_a_horizontal_section():
    """The section holds whole numbers of cells, and one phase gives other grains than two."""
    box = {"size": (150.0, 150.0), "run_in": 50.0, "cell": 7.5}
    one, two = (cross_section(0, phases=k, **box) for k in (1, 2))
    assert one != two
    for section in (one, two):
        assert 7.5**2 <= section.median <= section.mean < 150.0**2
        assert (150.0**2 / section.mean) == pytest.approx(round(150.0**2 / section.mean))
        assert min(section.along_y + section.along_z) >= 0.0
