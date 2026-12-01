"""The buckling of hierarchical lattices of struts, level by level
(morphogen.homogenization.hierarchy_buckling, theory.md §137).

Exact references: one level is the linear buckling of its frame of beams under the strain
of the macroscopic stress; the levels pass their axial moduli up (the struts of a level
of the modulus ``1 / S33`` of the lattice below) and their stresses down (the lattice in a
strut under the stress of its most compressed fibre); the critical stress of a lattice of
slender solid struts scales as ``ρ²`` and that of an optimal hierarchy of two levels as
``ρ^1.5`` (Lakes 1993), all its levels buckling together; with tubes at the last level,
``ρ^((n+2)/(n+1))`` (Rayneau-Kirkhope, Mao & Farr 2012), their walls buckling as shells.
"""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization.frames import SpaceFrame
from morphogen.homogenization.hierarchy_buckling import (
    COMPRESSION,
    corner_waves,
    frame_buckling,
    lattice_frame,
    lattice_levels,
    level_buckling,
    optimal_levels,
    shell_buckling,
    tube_kappa,
)


def test_one_level_is_the_buckling_of_its_frame():
    """A lattice of solid struts alone: the factor of the linear buckling of its frame
    under the strain of the stress (given as a tensor or by its six components), its
    relative density; a stress that compresses no strut buckles none."""
    found = level_buckling([("octet", 0.03)], 2.0, 0.3, elements=2, sampling=1,
                           timoshenko=False)  # fmt: skip
    frame = SpaceFrame.lattice_of("octet", radius=0.03, young=2.0, poisson=0.3, elements=2)
    strain = np.diag((np.linalg.inv(frame.macroscopic_stiffness()) @ [0, 0, -1.0, 0, 0, 0])[:3])
    assert found.factor == pytest.approx(frame.buckling(strain, modes=1)[0][0], rel=1e-10)
    assert found.relative_density == pytest.approx(frame.relative_density())
    assert found.weakest == 0 and found.levels[0].modulus == 2.0
    voigt = level_buckling([{"kind": "octet", "radius": 0.03}], 2.0, 0.3, [0, 0, -1, 0, 0, 0],
                           elements=2, sampling=1, timoshenko=False)  # fmt: skip
    assert voigt.factor == pytest.approx(found.factor, rel=1e-12)
    pulled = level_buckling([("octet", 0.03)], 2.0, 0.3, np.eye(3), elements=2)
    assert math.isinf(pulled.factor)


def test_the_columns_of_a_cubic_lattice_buckle_pinned():
    """Under a compression along its struts, the columns of a cubic lattice buckle in
    alternate cells (a wave of the corner of the Brillouin zone) at Euler's load of a
    pinned column of the length of the cell, ``π² E I / L²``, four times below the
    periodic mode of one cell (clamped); with the transverse shear of Timoshenko's
    beams, at Engesser's ``P_E / (1 + P_E / κGA)``."""
    r, young, poisson = 0.05, 1.0, 0.3
    area, inertia = math.pi * r**2, math.pi * r**4 / 4
    euler = math.pi**2 * young * inertia  # (cell of length 1)
    fraction = 3 * area  # (the struts along z carry the load: 1/3 of them)
    for timoshenko in (False, True):
        found = level_buckling([("cubic", r)], young, poisson, timoshenko=timoshenko)
        load = euler
        if timoshenko:
            load = euler / (1.0 + euler / (6.0 / 7.0 * young / (2 * (1 + poisson)) * area))
        assert found.factor == pytest.approx(load / area * fraction / 3, rel=5e-3)
    periodic = level_buckling([("cubic", r)], young, poisson, sampling=1, timoshenko=False)
    assert periodic.factor == pytest.approx(4 * euler / area * fraction / 3, rel=1e-2)  # (4 beams)
    frame = lattice_frame("cubic", r, young, 0.4)
    assert len(corner_waves(frame)) == 8 and len(corner_waves(frame, 3)) == 27
    assert frame_buckling(frame, -np.eye(3) * 0.0) == math.inf


def test_the_levels_pass_their_moduli_up_and_their_stresses_down():
    """Two levels: the struts of the first have the axial modulus of the lattice of the
    second; the first buckles as its frame of struts of that modulus; the second, under
    the uniaxial compression of the most compressed fibre of the struts of the first,
    at its own critical stress over that fibre stress; without the bending moments, the
    fibre stress is the axial stress of the struts."""
    found = level_buckling([("octet", 0.05), ("cubic", 0.04)], 1.0, 0.25, elements=2,
                           sampling=1)  # fmt: skip
    first, second = found.levels
    assert first.modulus == pytest.approx(second.axial_modulus, rel=1e-12)
    assert first.shear == pytest.approx(1.0 / np.linalg.inv(second.stiffness)[3, 3])
    outer = lattice_frame("octet", 0.05, first.modulus, first.shear, elements=2)
    strain = np.diag((np.linalg.inv(outer.macroscopic_stiffness()) @ [0, 0, -1.0, 0, 0, 0])[:3])
    assert first.factor == pytest.approx(outer.buckling(strain, modes=1)[0][0], rel=1e-10)
    inner = lattice_frame("cubic", 0.04, 1.0, 0.4, elements=2)
    unit = np.linalg.inv(inner.macroscopic_stiffness()) @ [0, 0, -1.0, 0, 0, 0]
    critical = inner.buckling(np.diag(unit[:3]), modes=1)[0][0]
    assert second.factor == pytest.approx(critical / first.fibre, rel=1e-10)
    np.testing.assert_allclose(second.load, first.fibre * COMPRESSION)
    assert found.factor == min(first.factor, second.factor)
    assert found.relative_density == pytest.approx(first.relative_density
                                                   * second.relative_density)  # fmt: skip
    axial = level_buckling([("octet", 0.05), ("cubic", 0.04)], 1.0, 0.25, elements=2,
                           sampling=1, bending=False).levels[0]  # fmt: skip
    forces, _ = outer.axial_forces(strain)
    assert axial.fibre == pytest.approx(np.max(-forces / outer.area), rel=1e-10)
    assert first.fibre > axial.fibre  # (the bending at the nodes adds to the compression)
    entries = found.entries()
    assert entries["factor_1"] == second.factor and entries["weakest"] == found.weakest


@pytest.mark.slow
def test_optimal_hierarchies_scale_as_lakes():
    """The critical stress of the optimal octet lattice of solid struts scales as ``ρ²``,
    that of the optimal hierarchy of two octet lattices as ``ρ^1.5`` (2 % at ρ = 10⁻³, the
    struts of finite slenderness), both levels buckling together; at 10⁻³ the hierarchy
    carries five times more."""
    factors = {}
    for n in (1, 2):
        for density in (1e-3, 2.5e-4):
            found = optimal_levels(["octet"] * n, density, 1.0, 0.3, elements=2, sampling=1)
            assert found.relative_density == pytest.approx(density, rel=1e-6)
            levels = [level.factor for level in found.levels]
            assert max(levels) == pytest.approx(min(levels), rel=1e-3)
            factors[n, density] = found.factor
    exponent = {n: math.log(factors[n, 1e-3] / factors[n, 2.5e-4]) / math.log(4.0)
                for n in (1, 2)}  # fmt: skip
    assert exponent[1] == pytest.approx(2.0, abs=1e-3)
    assert exponent[2] == pytest.approx(1.5, abs=0.04)
    assert factors[2, 1e-3] > 4.0 * factors[1, 1e-3]


def test_the_levels_of_a_hierarchy_of_lattices():
    """The kinds and the radii (relative to their cells) of a model hierarchy of lattices of
    struts and of its realization, its copies of generations; the levels it cannot take."""
    octet = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "strut_radius": 0.08}
    cubic = {"type": "strut_lattice", "cell": "cubic", "cell_size": 2.0, "strut_radius": 0.1}
    model = mg.models.Hierarchy(models=[octet, cubic], scales=[0.05], frames=["members"],
                                generations=2, ratio=0.2)  # fmt: skip
    assert lattice_levels(model) == [("octet", 0.08), ("cubic", 0.05), ("cubic", 0.05)]
    structure = model.generate(mg.Domain.cube(1.0, periodic=True), seed=1)
    found = level_buckling(structure, 70e9, 0.33, elements=2)
    assert [level.kind for level in found.levels] == ["octet", "cubic", "cubic"]
    assert found.levels[2].modulus == 70e9
    gyroid = {"type": "gyroid", "cell_size": 1.0, "volume_fraction": 0.2}
    hollow = {**cubic, "wall_thickness": 0.02}  # (tubes: at the last level only)
    tubes = mg.models.Hierarchy(models=[octet, hollow], scales=[0.05], frames=["members"])
    assert lattice_levels(tubes) == [("octet", 0.08), ("cubic", 0.05, 0.01)]
    assert level_buckling(tubes, 70e9, 0.33, elements=2, sampling=1).levels[1].wall == 0.01
    for change, match in (
        ({"frames": ["global"]}, "members"),
        ({"models": [octet, gyroid]}, "strut_lattice"),
        ({"models": [{**octet, "wall_thickness": 0.02}, cubic]}, "last level"),
    ):
        spec = {"models": [octet, cubic], "scales": [0.05], "frames": ["members"], **change}
        with pytest.raises(ValueError, match=match):
            lattice_levels(mg.models.Hierarchy(**spec))
    with pytest.raises(ValueError, match="one of"):
        level_buckling([("fcc", 0.05)], 1.0, 0.3)
    with pytest.raises(ValueError, match="radius"):
        level_buckling([("octet", 0.6)], 1.0, 0.3)


def test_the_yield_of_the_last_level_and_the_struts_in_tension():
    """The struts of an octet truss yield under ``ρ σ_y / 3`` (Deshpande, Fleck & Ashby
    2001) when slender; the yield of the last level of two, the stress of its most
    stressed fibre, and the structure fails at the least of the buckling of its levels
    and of that yield. Under a tension along z, the struts in the plane of the octet
    truss are compressed and buckle, and the lattice inside its stretched struts buckles
    by its transverse struts, which the tension compresses."""
    found = level_buckling([("octet", 0.01)], 1.0, 0.3, elements=2, sampling=1,
                           bending=False, yield_stress=2.0)  # fmt: skip
    assert found.yield_factor == pytest.approx(2.0 * found.relative_density / 3, rel=3e-3)
    assert found.factor == min(found.buckling, found.yield_factor)
    assert found.governs == "buckling of level 0"  # (slender struts buckle before they yield)
    stocky = level_buckling([("octet", 0.03), ("octet", 0.03)], 1.0, 0.3, elements=2,
                            sampling=1, yield_stress=1e-3)  # fmt: skip
    last = stocky.levels[-1]
    assert stocky.yield_factor == pytest.approx(1e-3 / max(last.fibre, last.fibre_tension))
    assert stocky.governs == "yield" and stocky.factor == stocky.yield_factor
    assert stocky.entries()["yield_factor"] == stocky.yield_factor
    pulled = level_buckling([("octet", 0.03), ("octet", 0.02)], 1.0, 0.3, np.diag([0, 0, 1.0]),
                            elements=2, sampling=1)  # fmt: skip
    first, second = pulled.levels
    assert first.fibre > 0.0 and math.isfinite(first.factor)  # (its struts in the xy plane)
    assert second.tension == first.fibre_tension > first.fibre
    assert math.isfinite(second.factor) and pulled.weakest == 1


def test_tubes_buckle_as_columns_and_their_walls_locally():
    """The columns of a cubic lattice of tubes buckle at Euler's load of their inertia
    ``π (R⁴ − r⁴) / 4`` — with their transverse shear, at Engesser's, Cowper's coefficient
    of a tube —, and their walls at the stress of a cylinder under axial compression,
    ``E t / (R √(3 (1 − ν²)))``, the struts along z carrying the stress over their area;
    the solid fraction is that of their area. Thin walls buckle first, locally; a wall of
    the whole radius is a solid strut; tubes are the last level's alone."""
    r, wall, young, poisson = 0.05, 0.01, 1.0, 0.3
    bore = r - wall
    area, inertia = math.pi * (r**2 - bore**2), math.pi * (r**4 - bore**4) / 4
    euler = math.pi**2 * young * inertia  # (cell of length 1, pinned in alternate cells)
    shear = tube_kappa(bore / r) * young / (2 * (1 + poisson)) * area
    for timoshenko in (False, True):
        found = level_buckling([("cubic", r, wall)], young, poisson, timoshenko=timoshenko)
        load = euler / (1.0 + euler / shear) if timoshenko else euler
        assert found.factor == pytest.approx(load, rel=5e-3)
    found = level_buckling([("cubic", r, wall)], young, poisson)
    assert found.relative_density == pytest.approx(3 * area, rel=1e-12)
    walls = shell_buckling(young, poisson, r, wall)
    assert walls == pytest.approx(young * wall / ((r - wall / 2) * math.sqrt(3 * (1 - poisson**2))))
    assert found.shell_factor == pytest.approx(walls * area, rel=1e-10)
    assert found.governs == "buckling of level 0" and found.levels[0].wall == wall
    thin = level_buckling([{"kind": "cubic", "radius": r, "wall": 5e-4}], young, poisson)
    assert thin.governs == "local buckling of the tubes" and thin.factor == thin.shell_factor
    assert thin.entries()["shell_factor"] == thin.shell_factor and thin.entries()["wall"] == 5e-4
    knocked = level_buckling([("cubic", r, 5e-4)], young, poisson, knockdown=0.5)
    assert knocked.shell_factor == pytest.approx(0.5 * thin.shell_factor, rel=1e-12)
    assert tube_kappa(0.0) == pytest.approx(6 / 7) and tube_kappa(1.0) == pytest.approx(0.5)
    solid = level_buckling([("cubic", r)], young, poisson)
    assert math.isinf(solid.shell_factor) and "shell_factor" not in solid.entries()
    assert level_buckling([("cubic", r, r)], young, poisson).factor == solid.factor
    with pytest.raises(ValueError, match="last level"):
        level_buckling([("octet", 0.05, 0.01), ("cubic", 0.05)], young, poisson)
    with pytest.raises(ValueError, match="wall"):
        level_buckling([("cubic", 0.05, 0.06)], young, poisson)


@pytest.mark.slow
def test_optimal_hierarchies_of_tubes_scale_as_rayneau_kirkhope():
    """With tubes at their last level, the ratio of their walls to their radius free, the
    critical stress of the optimal hierarchy of ``n`` octet trusses scales as
    ``ρ^((n+2)/(n+1))`` — 3/2 for one level, 4/3 for two: the tubes are worth a level
    (Rayneau-Kirkhope, Mao & Farr 2012) —, its levels and the walls of its tubes buckling
    together; at 10⁻³, a lattice of tubes carries fifty times more than one of solid
    struts. Without the bending of the struts at their nodes, a correction of the order
    of their slenderness, slow to vanish: to 1 %."""
    factors = {}
    for n in (1, 2):
        for density in (1e-3, 2.5e-4):
            found = optimal_levels(["octet"] * n, density, 1.0, 0.3, elements=2, sampling=1,
                                   bending=False, tubes=True)  # fmt: skip
            assert found.relative_density == pytest.approx(density, rel=1e-6)
            failures = [level.factor for level in found.levels] + [found.shell_factor]
            assert max(failures) == pytest.approx(min(failures), rel=1e-3)
            factors[n, density] = found.factor
    exponent = {n: math.log(factors[n, 1e-3] / factors[n, 2.5e-4]) / math.log(4.0)
                for n in (1, 2)}  # fmt: skip
    assert exponent[1] == pytest.approx(1.5, abs=0.01)
    assert exponent[2] == pytest.approx(4.0 / 3.0, abs=0.01)
    solid = optimal_levels(["octet"], 1e-3, 1.0, 0.3, elements=2, sampling=1, bending=False)
    assert factors[1, 1e-3] > 20.0 * solid.factor
