"""Food microstructures of particles: the espresso puck (``coffee_bed``) and the endosperm of
wheat (``wheat_endosperm``), and the flow through packed beds.

The coffee bed against its closed forms: Kawakita's law and its inverse, the solid fraction of
the realizations (within the last grain), their exact specific surface against the mean area
of the law of the irregular grains, the share of the fines in the lower half of the puck,
``sqrt(R) / (1 + sqrt(R))`` for an exponential profile, the volumes of swollen grains. The
flow: Kozeny and Carman for spheres, Darcy and its inverse, the localization of the Poiseuille
flows between plates and in a tube (closed forms, and the lattice Boltzmann flow of a slit),
the permeability of a dense packing of spheres against Kozeny and Carman, the mass balance
and the equilibrium of the extraction. The endosperm: granules apart and inside their cells,
half a wall from their faces (their support functions against the planes of the cells), the
fractions of the two populations and the share of the B-type granules in number, the porosity
of a mealy endosperm, the debonded granules, the stiffness by FFT within the bounds of
Hashin and Shtrikman and its fall with the porosity."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize, stokes_flow
from morphogen.homogenization.bounds import hashin_shtrikman_bulk, hashin_shtrikman_shear
from morphogen.homogenization.packed_beds import (
    bed_flow,
    darcy_flow,
    darcy_permeability,
    extraction,
    flow_localization,
    kozeny_carman,
)
from morphogen.kernels import convex as K
from morphogen.models.coffee import (
    kawakita_compaction,
    kawakita_fraction,
    kawakita_pressure,
    mean_surface_ratio,
)
from morphogen.models.particles import overlapping
from morphogen.models.wheat import PORE, PROTEIN, STARCH, WALL, cell_planes

#: A small coffee bed (unitless lengths, the coarse grains of about 1)
SMALL_BED = {
    "coarse_diameter": {"type": "normal", "mean": 1.0, "std": 0.1, "low": 0.8, "high": 1.2},
    "fines_diameter": {"type": "normal", "mean": 0.25, "std": 0.05, "low": 0.15, "high": 0.35},
}
#: A small endosperm (micrometres, the granules and the cells shrunk)
SMALL_ENDOSPERM = {
    "cell_size": 26.0,
    "wall_thickness": 1.0,
    "starch_fraction": 0.4,
    "b_fraction": 0.2,
    "a_diameter": {"type": "uniform", "low": 5.0, "high": 6.0},
    "b_diameter": {"type": "uniform", "low": 2.2, "high": 2.6},
    "sweeps": 800,
}


# -- coffee ---------------------------------------------------------------------------------------


def test_kawakita_law_and_its_inverse():
    """Kawakita's law: the poured bed at zero pressure, ``phi_0 / (1 - a)`` at infinite
    pressure, half the fall at ``1 / b``; the inverse gives back the pressure; the model's
    fraction is the law's at its tamping pressure."""
    phi0, a, b = 0.4, 0.35, 0.05
    assert kawakita_fraction(0.0, phi0, a, b) == pytest.approx(phi0)
    assert kawakita_fraction(1e12, phi0, a, b) == pytest.approx(phi0 / (1 - a))
    assert kawakita_compaction(1 / b, a, b) == pytest.approx(a / 2)
    p = np.array([5.0, 37.0, 400.0])
    np.testing.assert_allclose(kawakita_pressure(kawakita_fraction(p, phi0, a, b), phi0, a, b), p)
    assert np.isinf(kawakita_pressure(phi0 / (1 - a), phi0, a, b))
    model = mg.models.CoffeeBed()
    th = model.theory()
    assert th["solid_fraction"] == pytest.approx(kawakita_fraction(37.0, phi0, a, b))
    assert th["porosity"] == pytest.approx(1 - th["solid_fraction"])
    assert th["fines_fraction"] == pytest.approx(0.28 * th["solid_fraction"])


@pytest.mark.slow
def test_coffee_bed_fractions_surface_and_round_trip():
    """A dry bed of irregular grains: none overlap, the coarse grains and the fines at their
    fractions (within the last grain of each), the porosity of the voxels that of the exact
    volumes, the exact specific surface that of the theory (the mean area of the law of the
    shapes, by 2000 hulls; 24 shapes in the realization), the round trip."""
    model = mg.models.CoffeeBed(**SMALL_BED, solid_fraction=0.5, fines_fraction=0.2)
    domain = mg.Domain.cube(5.0, periodic=True)
    bed = model.generate(domain, seed=2)
    out = bed.summary()
    assert out["fines_missing"] == 0 and out["smallest_scale"] == 1.0
    assert not overlapping(bed.bodies, domain.lengths, True)
    assert out["coarse_fraction"] == pytest.approx(0.4, abs=math.pi * 1.2**3 / 6 / 125)
    assert out["fines_fraction"] == pytest.approx(0.1, abs=math.pi * 0.35**3 / 6 / 125)
    assert bed.porosity(shape=100) == pytest.approx(1 - out["solid_fraction"], abs=0.01)
    th = model.theory()
    surface = bed.specific_surface() / out["solid_fraction"] * 0.5
    assert surface == pytest.approx(th["specific_surface"], rel=0.03)
    assert th["specific_surface"] / th["sauter_diameter"] > 0  # both defined
    assert mean_surface_ratio(20, 0.6) == pytest.approx(model.surface_ratio())
    back = mg.models.Microstructure.from_dict(json.loads(json.dumps(bed.to_dict())))
    assert type(back).__name__ == "CoffeeBedStructure"
    assert np.array_equal(back.labels(shape=32).data, bed.labels(shape=32).data)
    np.testing.assert_array_equal(back.fines, bed.fines)


@pytest.mark.parametrize("ratio", [1.0, 4.0])
def test_fines_migration_follows_its_profile(ratio):
    """Dilute fines among a few coarse grains (no crowding) of an exponential profile along
    z: their share in the lower half of the puck is ``sqrt(R) / (1 + sqrt(R))`` (2/3 for R =
    4, 1/2 spread evenly) within four standard deviations of the volumes of the fines, all of
    them on the profile; the volumes of their bands follow ``exp(-lambda t)``."""
    model = mg.models.CoffeeBed(
        **SMALL_BED, grain_shape="sphere", solid_fraction=0.05, fines_fraction=0.9,
        migration=ratio,
    )  # fmt: skip
    bed = model.generate(mg.Domain.cube(6.0, periodic=True), seed=3)
    out = bed.summary()
    assert out["fines_off_profile"] == 0
    expected = model.theory()["fines_lower_half"]
    assert expected == pytest.approx(math.sqrt(ratio) / (1 + math.sqrt(ratio)))
    v = bed.grain_volumes[bed.fines]
    n_eff = v.sum() ** 2 / np.sum(v**2)
    sigma = math.sqrt(expected * (1 - expected) / n_eff)
    assert out["fines_lower_half"] == pytest.approx(expected, abs=4 * sigma)
    lam = math.log(ratio)
    t = np.linspace(0.0, 1.0, 5)
    law = np.diff(1 - np.exp(-lam * t)) / (1 - np.exp(-lam)) * 4 if ratio > 1 else np.ones(4)
    assert np.abs(bed.fines_profile(4) - law).max() < 0.2


def test_swollen_grains_overlap_and_close_the_pores():
    """Grains swollen by 10 % keep their centres: their volumes grow by 1.1^3, they overlap
    at their contacts, and the solid fraction of the voxels lies between that of the dry bed
    and ``phi (1 + s)^3``."""
    dry = mg.models.CoffeeBed(**SMALL_BED, grain_shape="sphere", solid_fraction=0.5)
    wet = mg.models.CoffeeBed(**SMALL_BED, grain_shape="sphere", solid_fraction=0.5,
                              swelling=0.1)  # fmt: skip
    domain = mg.Domain.cube(4.0, periodic=True)
    a, b = dry.generate(domain, seed=4), wet.generate(domain, seed=4)
    np.testing.assert_allclose(b.grain_volumes, a.grain_volumes * 1.1**3)
    np.testing.assert_allclose(b.bodies.centers, a.bodies.centers)
    assert overlapping(b.bodies, domain.lengths, True)
    solid = 1 - b.porosity(shape=80)
    assert 1 - a.porosity(shape=80) < solid < wet.theory()["swollen_fraction"]
    assert wet.theory()["swollen_fraction"] == pytest.approx(0.5 * 1.1**3)


def test_coffee_bed_errors():
    with pytest.raises(ValueError, match=r"4\.5 bounding radii"):
        mg.models.CoffeeBed(**SMALL_BED).generate(mg.Domain.cube(3.0, periodic=True), seed=1)
    with pytest.raises(ValueError, match="migration"):
        mg.models.CoffeeBed(migration=0.5)
    with pytest.raises(ValueError, match="kawakita_a"):
        mg.models.CoffeeBed(loose_fraction=0.7, kawakita_a=0.35)
    with pytest.raises(ValueError, match="grain_shape"):
        mg.models.CoffeeBed(grain_shape="cube")
    with pytest.raises(ValueError, match="no room"):
        mg.models.CoffeeBed(
            **SMALL_BED, grain_shape="sphere", solid_fraction=0.68, fines_fraction=0.45
        ).generate(mg.Domain.cube(3.0, periodic=True), seed=1)


# -- flow -----------------------------------------------------------------------------------------


def test_kozeny_carman_and_darcy():
    """Kozeny and Carman for spheres, ``e^3 d^2 / (180 (1 - e)^2)``; Darcy's flow rate of an
    espresso and its inverse."""
    e, d = 0.4, 2.0
    assert kozeny_carman(e, 6 * (1 - e) / d) == pytest.approx(e**3 * d**2 / (180 * (1 - e) ** 2))
    out = darcy_flow(1e-15, height=0.01, pressure=9e5, diameter=0.058, viscosity=3e-4,
                     volume=40e-6)  # fmt: skip
    q = 1e-15 * 9e5 / (3e-4 * 0.01)
    assert out["darcy_velocity"] == pytest.approx(q)
    assert out["flow_rate"] == pytest.approx(q * math.pi * 0.029**2)
    assert out["time"] == pytest.approx(40e-6 / out["flow_rate"])
    k = darcy_permeability(out["flow_rate"], height=0.01, pressure=9e5, diameter=0.058,
                           viscosity=3e-4)  # fmt: skip
    assert k == pytest.approx(1e-15)


def _poiseuille_plates(n=4000):
    s = (np.arange(n) + 0.5) / n * 2 - 1
    field = np.zeros((1, n, 1, 3))
    field[0, :, 0, 0] = 1 - s**2
    return field, np.ones((1, n, 1), dtype=bool)


def _poiseuille_tube(n=801):
    x = (np.arange(n) + 0.5) / n * 2 - 1
    X, Y = np.meshgrid(x, x, indexing="ij")
    r2 = X**2 + Y**2
    field = np.zeros((n, n, 1, 3))
    field[:, :, 0, 2] = np.where(r2 < 1, 1 - r2, 0.0)
    return field, (r2 < 1)[:, :, None]


def test_localization_of_poiseuille_flows():
    """Closed forms of the Poiseuille flows: between plates, the fastest 10 % carry 0.1495
    of the flux, 0.347 of the volume carries half of it, the Gini coefficient is 1/4 and
    the participation 7/10; in a tube, 0.19, 1 - 1/sqrt(2), 1/3 and 5/9."""
    field, fluid = _poiseuille_plates()
    out = flow_localization(field, fluid, (1, 0, 0), fractions=(0.1, 0.5))
    assert out["channelling_index"] == pytest.approx(0.1495, abs=2e-4)
    assert out["flux_share_0.5"] == pytest.approx(0.75 - 0.0625, abs=2e-4)
    assert out["half_flux_volume"] == pytest.approx(2 * math.cos(math.radians(80)), abs=1e-3)
    assert out["gini"] == pytest.approx(0.25, abs=1e-4)
    assert out["participation"] == pytest.approx(0.7, abs=1e-4)
    assert out["backflow"] == 0.0
    field, fluid = _poiseuille_tube()
    out = flow_localization(field, fluid, (0, 0, 1))
    assert out["channelling_index"] == pytest.approx(0.19, abs=2e-3)
    assert out["half_flux_volume"] == pytest.approx(1 - 1 / math.sqrt(2), abs=2e-3)
    assert out["gini"] == pytest.approx(1 / 3, abs=2e-3)
    assert out["participation"] == pytest.approx(5 / 9, abs=2e-3)
    plug = np.zeros((4, 4, 4, 3))
    plug[..., 2] = 1.0
    flat = flow_localization(plug, np.ones((4, 4, 4), bool))
    assert flat["gini"] == pytest.approx(0.0, abs=1e-12) and flat["participation"] == 1.0


def test_localization_of_the_lattice_boltzmann_flow_of_a_slit():
    """The lattice Boltzmann flow between two plates (40 nodes across): its localization that
    of the parabola sampled at the nodes, near the closed forms."""
    width = 40
    data = np.ones((1, width + 4, 1), np.uint8)
    data[0, :width, 0] = 0
    image = mg.VoxelImage(data, 1.0, periodic=True)
    flow = stokes_flow(image, [1, 0, 0], pores=0, fields=True, tol=1e-6)
    out = flow_localization(flow.field, data == 0, (1, 0, 0))
    j = np.arange(width) + 0.5
    nodes = np.zeros((1, width, 1, 3))
    nodes[0, :, 0, 0] = j * (width - j)
    exact = flow_localization(nodes, np.ones((1, width, 1), bool), (1, 0, 0))
    for key in ("channelling_index", "gini", "participation"):
        assert out[key] == pytest.approx(exact[key], rel=1e-3)
    assert out["gini"] == pytest.approx(0.25, abs=0.01)


@pytest.mark.slow
def test_dense_spheres_against_kozeny_carman():
    """A dense packing of spheres (porosity 0.45, 18 voxels per diameter): connected pores
    that join the faces, a tortuosity above 1, and the lattice Boltzmann permeability within
    20 % of Kozeny and Carman's of the measured porosity and surface (the scatter of the
    constant 180 for random packings of spheres); Darcy's rate follows from it."""
    model = mg.models.CoffeeBed(
        coarse_diameter=1.0, fines_fraction=0.0, grain_shape="sphere", solid_fraction=0.55
    )
    bed = model.generate(mg.Domain.cube(3.0, periodic=True), seed=5)
    image = bed.voxelize(shape=54)
    out = bed_flow(image, pores=0, axis=2, length_unit=1e-4, tol=1e-4)
    assert out["porosity"] == pytest.approx(0.45, abs=0.01)
    assert out["percolates"] == 1.0 and out["connected_pores"] > 0.99
    assert 1.0 < out["tortuosity"] < 1.5
    assert out["permeability_over_kozeny_carman"] == pytest.approx(1.0, abs=0.2)
    assert 0.1 < out["channelling_index"] < 0.5 and 0.0 < out["participation"] < 1.0
    assert out["permeability_m2"] == pytest.approx(out["permeability"] * 1e-8)
    assert out["flow_rate"] == pytest.approx(
        darcy_flow(out["permeability_m2"])["flow_rate"], rel=1e-12
    )


def test_extraction_balance_and_equilibrium():
    """The extraction of two families of grains through a bed: the mass balance holds, the
    yield grows and stays below ``c_s0 phi / (rho phi)``; without flow the water of a bed
    rich in solubles reaches saturation, its grains keeping ``(phi c_s0 - e c_sat) / phi``."""
    run = extraction([20e-6, 175e-6], [0.15, 0.65], darcy_velocity=1e-3, time=30.0,
                     cells=20, shells=8)  # fmt: skip
    assert run.balance < 1e-4
    assert np.all(np.diff(run.extracted) >= -1e-12)
    assert 0.0 < run.yield_[-1] < 310.0 / 1000.0
    assert run.left[0, -1] < run.left[1, -1]  # the fines are emptied first
    still = extraction([50e-6], [0.8], darcy_velocity=0.0, time=2000.0, cells=4, shells=6,
                       diffusivity=1e-8)  # fmt: skip
    assert still.balance < 1e-4
    assert still.outlet[-1] == pytest.approx(212.4, rel=1e-3)
    assert still.left[0, -1] == pytest.approx((0.8 * 310 - 0.2 * 212.4) / 0.8, rel=1e-3)


# -- wheat ----------------------------------------------------------------------------------------


def _inside_cells(structure) -> float:
    """The smallest room left between the granules and the faces of their cells moved inwards
    by half a wall (their support functions against the planes of the cells)."""
    b = structure.granules.bodies
    box = structure.domain.lengths
    germs = structure.cells.germs - structure.domain.lower
    ptr, planes = cell_planes(germs, box)
    pos = b.centers - structure.domain.lower
    room = np.inf
    margin = 0.5 * structure.wall_thickness
    for i in range(len(b)):
        cell = K._nearest_germ(np.mod(pos[i], box), germs, box)
        room = min(room, K._cell_room(
            i, np.mod(pos[i], box), b.rotations[i], 1.0, cell, germs, planes, ptr, margin,
            box, *b.kernel_args()[:7], *b.table.kernel_args()[:3],
        ))  # fmt: skip
    return room


@pytest.fixture(scope="module")
def vitreous():
    model = mg.models.WheatEndosperm(**SMALL_ENDOSPERM)
    return model, model.generate(mg.Domain.cube(40.0, periodic=True), seed=1)


@pytest.fixture(scope="module")
def mealy():
    model = mg.models.WheatEndosperm(**SMALL_ENDOSPERM, porosity=0.06)
    return model, model.generate(mg.Domain.cube(40.0, periodic=True), seed=1)


@pytest.mark.slow
def test_vitreous_endosperm(vitreous):
    """A vitreous endosperm: the granules apart and inside their cells, half a wall from
    their faces; the starch, its two populations and the B-type granules in number near the
    theory; no pores; the phases of the voxels those of random points; the round trip."""
    model, s = vitreous
    out = s.summary()
    assert out["b_missing"] == 0
    assert 0.9 < out["smallest_scale"] <= 1.0 and 0.5 < out["b_smallest_scale"] <= 1.0
    assert not overlapping(s.granules.bodies, s.domain.lengths, True)
    assert _inside_cells(s) >= -1e-9
    th = model.theory()
    assert out["starch_fraction"] == pytest.approx(s.granule_volumes().sum() / 40.0**3)
    assert 0.95 * th["starch_fraction"] < out["starch_fraction"] <= th["starch_fraction"] + 0.01
    assert out["b_fraction"] == pytest.approx(th["b_fraction"], abs=0.015)
    share = out["n_b_type"] / (out["n_a_type"] + out["n_b_type"])
    assert share == pytest.approx(th["b_number_share"], abs=0.02)
    f = s.phase_fractions(100_000)
    assert f["pores"] == 0.0
    assert f["starch_points"] == pytest.approx(f["starch"], abs=0.01)
    assert f["walls"] > 0.0 and f["protein"] > 0.0
    image = s.voxelize(shape=64)
    counts = np.bincount(image.data.ravel(), minlength=4) / image.data.size
    assert counts[PORE] == 0.0
    assert counts[STARCH] == pytest.approx(f["starch"], abs=0.02)
    assert counts[WALL] == pytest.approx(f["walls"], abs=0.02)
    labels = s.labels(shape=32).data
    assert np.array_equal(s.cell_phases[labels], s.voxelize(shape=32).data)
    back = mg.models.Microstructure.from_dict(json.loads(json.dumps(s.to_dict())))
    assert np.array_equal(back.labels(shape=24).data, s.labels(shape=24).data)


@pytest.mark.slow
def test_mealy_endosperm_and_debonded_granules(vitreous, mealy):
    """A mealy endosperm: the air spaces at the solved porosity (random points of another
    seed, voxels), farther than the coating from every granule and wall; the gaps of
    debonded granules (a third of the granules of the vitreous endosperm, 0.4 um) add pores
    about them, as many as their measure at the generation."""
    _, s = mealy
    assert s.coating > 0.0 and 0 in s.implicit_phases()
    f = s.phase_fractions(200_000, seed=5)
    assert f["pores"] == pytest.approx(0.06, abs=0.005)
    image = s.voxelize(shape=100)
    assert np.mean(image.data == PORE) == pytest.approx(0.06, abs=0.01)
    _, v = vitreous
    debonded = mg.models.WheatEndosperm(**SMALL_ENDOSPERM, debonded_fraction=0.3, gap=0.4)
    d = debonded.generate(mg.Domain.cube(40.0, periodic=True), seed=1)
    assert d.summary()["n_debonded"] == round(0.3 * d.n_granules)
    np.testing.assert_allclose(d.granules.bodies.centers, v.granules.bodies.centers)
    gaps = d.phase_fractions(200_000, seed=5)["pores"]
    assert 0.0 < gaps == pytest.approx(d.summary()["gaps"], abs=0.005)
    assert d.coating is None


@pytest.mark.slow
def test_endosperm_stiffness_within_bounds_and_porosity(vitreous, mealy):
    """The stiffness of the endosperm by FFT (starch 7 GPa, protein 3 GPa, walls 3 GPa,
    assumptions): within the bounds of Hashin and Shtrikman of its phases, and lower when
    the endosperm is mealy."""
    starch = Material(young=7.0, poisson=0.3)
    protein = Material(young=3.0, poisson=0.35)
    materials = {PORE: Material(void=True), STARCH: starch, PROTEIN: protein, WALL: protein}
    moduli = []
    for _, s in (vitreous, mealy):
        image = s.voxelize(shape=40)
        res = homogenize(image, materials, properties=["bulk_modulus", "shear_modulus"])
        k, mu = res["bulk_modulus.periodic"].value, res["shear_modulus.periodic"].value
        moduli.append((k, mu))
        if not np.any(image.data == PORE):
            f = np.bincount(image.data.ravel(), minlength=4)[1:] / image.data.size
            kk = [m.bulk for m in (starch, protein, protein)]
            gg = [m.shear for m in (starch, protein, protein)]
            lo, hi = hashin_shtrikman_bulk(f, kk, gg)
            assert lo - 1e-6 < k < hi + 1e-6
            lo, hi = hashin_shtrikman_shear(f, kk, gg)
            assert lo - 1e-6 < mu < hi + 1e-6
    assert moduli[1][0] < 0.97 * moduli[0][0] and moduli[1][1] < 0.97 * moduli[0][1]


def test_wheat_theory_and_errors():
    """The defaults: 92 % of the granules B-type in number (more than 90 %, McNelly et al.
    2024) for 22.2 % of the volume; the lens of the A-type granules; the errors."""
    th = mg.models.WheatEndosperm().theory()
    assert th["b_number_share"] == pytest.approx(0.92, abs=0.01)
    assert th["b_fraction"] == pytest.approx(0.222 * 0.55)
    rim, psi = mg.models.WheatEndosperm().lens_ratios()
    assert rim > 1.0 and psi > 1.0
    with pytest.raises(ValueError, match="porosity"):
        mg.models.WheatEndosperm(starch_fraction=0.6, porosity=0.45)
    with pytest.raises(ValueError, match="a_aspect_ratio"):
        mg.models.WheatEndosperm(a_aspect_ratio=1.2)
    with pytest.raises(ValueError, match=r"4\.5 bounding radii"):
        mg.models.WheatEndosperm().generate(mg.Domain.cube(60.0, periodic=True), seed=1)
