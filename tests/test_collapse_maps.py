"""Yield against buckling: the numbers of a family of lattices (interpolation, frames against
the closed forms of a square array of columns that sway, a gyroid of walls), and their map for a
solid that does not relax, for one that does, and for a printed polylactide."""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize import brentq

from morphogen.homogenization import (
    CollapseMap,
    RelativeStrengths,
    SpaceFrame,
    collapse_map,
    relative_strengths,
)
from morphogen.homogenization.thermoplastics import Thermoplastic
from morphogen.mesh import sheet_mesh

pytest.importorskip("clarabel")

#: Walls that stretch: stiffness and limit load as the density, buckling as its cube
FAMILY = RelativeStrengths([0.4, 0.1, 0.2], [0.16, 0.04, 0.08], [0.2, 0.05, 0.1],
                           [0.064, 0.001, 0.008])  # fmt: skip


def test_relative_strengths():
    np.testing.assert_allclose(FAMILY.density, [0.1, 0.2, 0.4])
    np.testing.assert_allclose(FAMILY.critical_strain, [0.025, 0.1, 0.4])
    exponents = FAMILY.exponents()
    assert exponents["stiffness"] == pytest.approx(1.0)
    assert exponents["buckling"] == pytest.approx(3.0)
    between = FAMILY.at([0.15])
    assert between.plastic[0] == pytest.approx(0.075)
    assert between.buckling[0] == pytest.approx(0.15**3)
    with pytest.raises(ValueError, match="within those computed"):
        FAMILY.at(0.05)
    with pytest.raises(ValueError, match="as many values"):
        RelativeStrengths([0.1], [0.1, 0.2], [0.1], [0.1])
    with pytest.raises(ValueError, match="positive"):
        RelativeStrengths([0.1], [0.1], [0.0], [0.1])
    with pytest.raises(ValueError, match="distinct"):
        RelativeStrengths([0.1, 0.1], [0.1, 0.1], [0.1, 0.1], [0.1, 0.1])


def test_a_solid_that_does_not_relax():
    """It buckles where ``b E < p Y``: below the density of ``rho^2 = Y / 2 E`` here, which
    falls as the flow stress with the temperature."""
    temperatures = np.array([300.0, 400.0, 500.0, 600.0])
    found = collapse_map(FAMILY, (100.0, lambda t: 8.0 * (1 - (t - 300.0) / 200.0) + 1e-3),
                         temperatures[:3])  # fmt: skip
    assert isinstance(found, CollapseMap)
    np.testing.assert_allclose(found.plastic[0], 8.001 * FAMILY.plastic)
    np.testing.assert_allclose(found.buckling[1], 100.0 * FAMILY.buckling)
    np.testing.assert_allclose(found.transition()[:2], np.sqrt([0.040005, 0.020005]), rtol=1e-6)
    assert found.transition()[2] == 0.0 and not found.buckles[2].any()
    assert collapse_map(FAMILY, (1.0, 1.0), [300.0]).transition()[0] == math.inf
    np.testing.assert_allclose(found.strain[1, 0], FAMILY.critical_strain[0])
    np.testing.assert_allclose(1 / found.rankine, 1 / found.plastic + 1 / found.buckling)
    np.testing.assert_allclose(found.stress, np.minimum(found.plastic, found.buckling))
    finer = collapse_map(FAMILY, (100.0, 8.0), [300.0], densities=[0.15, 0.25])
    assert finer.buckles.tolist() == [[True, False]]


def test_columns_that_sway():
    """A cubic lattice of square arrays of struts compressed along them: the modulus and the
    limit load of the struts, and the sway of a whole floor, of wavelength long: the root of
    ``(x^2 - 36) / 12 = x cot x`` (columns between beams that turn at both ends), the closed form
    being for slender struts (the shear of these lowers nothing here, 2 %)."""
    frames = [SpaceFrame.lattice_of("cubic", radius=r, elements=3) for r in (0.02, 0.04)]
    found = relative_strengths(frames)
    areas = np.pi * np.array([0.02, 0.04]) ** 2
    np.testing.assert_allclose(found.density, 3 * areas, rtol=1e-6)
    np.testing.assert_allclose(found.stiffness, areas, rtol=1e-3)
    np.testing.assert_allclose(found.plastic, areas, rtol=1e-3)
    x = brentq(lambda x: (x * x - 36) / 12 - x / np.tan(x), 2.0, 3.1)
    euler = x**2 * np.pi / 4 * np.array([0.02, 0.04]) ** 4
    np.testing.assert_allclose(found.buckling, euler, rtol=0.02)
    assert found.waves.shape == (2, 3) and found.waves[0, 2] > 0.0
    bent = relative_strengths(
        [SpaceFrame.lattice_of("kelvin", radius=r, elements=2) for r in (0.02, 0.03)]
    )
    exponents = bent.exponents()
    assert exponents["stiffness"] == pytest.approx(2.0, abs=0.1)
    assert exponents["plastic"] == pytest.approx(1.5, abs=0.1)
    assert exponents["buckling"] == pytest.approx(2.0, abs=0.1)


def test_a_gyroid_of_walls():
    """A coarse gyroid of 6 % walls: its modulus (FFT: 0.0625), its limit load by the kinematic
    bound (from above) and its buckling stress; a solid weaker in tension lowers the second."""
    mesh = sheet_mesh("gyroid", 0.06, cells=8)
    found = relative_strengths(mesh, waves=[[1.0, 0.0, 0.0]])
    assert found.density[0] == pytest.approx(3.0915 * 0.06 - 4 * np.pi / 3 * 0.06**3, rel=1e-3)
    assert found.stiffness[0] == pytest.approx(0.0625, rel=0.02)
    assert 0.0916 < found.plastic[0] < 0.097
    assert found.buckling[0] == pytest.approx(0.00836, rel=0.07)


def test_a_solid_that_relaxes():
    """One branch of modulus ``E exp(-t / tau)`` under a constant rate ``r``: the stress of the
    solid is ``r E tau (1 - x)``, ``x = exp(-t / tau)``, and the lattice buckles once ``e r tau (1
    - x) = b x``."""
    # an incompressible solid, whose spring is a hundred thousand times softer than its branch
    law = Thermoplastic(1e-3, 0.5 - 1e-9, shear=((100.0 / 3.0, 10.0),), bulk=((0.0, 1.0),))
    rate = 1e-2
    e, b = FAMILY.stiffness, FAMILY.buckling
    x = e * rate * 10.0 / (b + e * rate * 10.0)
    found = collapse_map(FAMILY, law, [300.0], rate=rate)
    assert np.isinf(found.plastic).all() and found.buckles.all()
    np.testing.assert_allclose(found.buckling[0], b * 100.0 * x, rtol=2e-3)
    np.testing.assert_allclose(found.strain[0], -np.log(x) * 10.0 * rate, rtol=2e-3)
    fast = collapse_map(FAMILY, law, [300.0], rate=1e4)
    np.testing.assert_allclose(fast.buckling[0], b * 100.0, rtol=1e-3)


def test_a_printed_polylactide():
    """Cold, the walls of half a critical strain of 10 % yield; past the glass transition the solid
    never reaches its flow stress at small strains, and they buckle."""
    found = collapse_map(FAMILY, "polylactide", 273.15 + np.array([25.0, 50.0, 70.0]))
    np.testing.assert_array_equal(found.buckles, [[True, False, False], [True, False, False],
                                                  [True, True, True]])  # fmt: skip
    below = found.transition()
    assert 0.1 < below[1] < below[0] < 0.2 and below[2] == math.inf
    assert (np.diff(found.stress, axis=0) < 0).all()


def test_flow_stress():
    """The closed form against the bar pulled and pressed, once its stress is steady."""
    law = Thermoplastic.from_config("polylactide")
    for sense, sign in (("compression", -1.0), ("tension", 1.0)):
        for rate, temperature in ((1e-3, 298.15), (1e-1, 318.15)):
            there = replace(law, temperature=temperature)
            strain = np.linspace(0.0, 0.25 * sign, 501)
            bar = there.uniaxial(strain, np.abs(strain) / rate, finite=False)
            flow = law.flow_stress(rate, sense=sense, temperature=temperature)
            assert abs(bar.stress[-1]) == pytest.approx(flow, rel=2e-3)
    other = replace(Thermoplastic.from_config("pa12_vertical"), kinematic=())
    strain = np.linspace(0.0, -0.1, 401)
    bar = other.uniaxial(strain, np.abs(strain) / 1e-3, finite=False)
    flow = other.flow_stress(1e-3, strain=bar.plastic_strain[-1])
    assert -bar.stress[-1] == pytest.approx(flow, rel=5e-3)
    with pytest.raises(ValueError, match="strain"):
        other.flow_stress(1e-3)
    with pytest.raises(ValueError, match="sense"):
        law.flow_stress(1e-3, sense="shear")
    with pytest.raises(ValueError, match="rate"):
        law.flow_stress(0.0)
    elastic = Thermoplastic(young=100.0, poisson=0.4)
    assert elastic.flow_stress(1.0) == math.inf


def test_errors():
    with pytest.raises(TypeError, match="meshes"):
        relative_strengths([np.zeros(3)])
    with pytest.raises(ValueError, match="alike"):
        relative_strengths(SpaceFrame.lattice_of("cubic", radius=0.05), asymmetry=1.3)
    with pytest.raises(ValueError, match="rate"):
        collapse_map(FAMILY, (1.0, 1.0), [300.0], rate=0.0)
