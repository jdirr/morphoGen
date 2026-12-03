"""Foam-core tubes (:mod:`morphogen.models.foam_core`)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.models.foam_core import (
    CORTEX,
    FOAM,
    VOID,
    FoamCoreTube,
    closed_cell_modulus,
    foam_filled_buckling,
    local_buckling_stress,
    section_moments,
)
from morphogen.models.wood import wall_layer

#: A small tube in a cube of edge 8: cells growing towards the centre, four stiffeners
TUBE = {"radius": 3.5, "cortex_thickness": 0.35, "cell_size": 1.0, "wall_thickness": 0.12,
        "size_gradient": 0.5, "layer_fractions": (0.3, 0.7), "sectors": 4, "stiffeners": 4,
        "stiffener_depth": 0.4}  # fmt: skip
#: Measured compressive strengths of porcupine quills (Wang et al. 2016, Fig. 28; MPa)
WHOLE = {"african": 185.2, "american": 62.9}
CORTEX_ALONE = {"african": 132.3, "american": 20.5}


def moduli(c):
    return 1.0 / np.diag(np.linalg.inv(c))


# -- closed forms ------------------------------------------------------------------------------


def test_the_local_buckling_of_the_quills():
    """Wang et al. 2016, Eq. 9 with nu = 0.3: 83.9 MPa for the African quill (E = 2.6 GPa) and
    26.0 MPa for the American quill (E = 1 GPa), the ratios a/t of the quills (not printed)
    18.76 and 23.28; 135.2 (132.3 in Fig. 28) and 20.5 MPa measured on the cortices."""
    root = math.sqrt(3.0 * (1.0 - 0.3**2))
    assert 2600.0 / (83.9 * root) == pytest.approx(18.76, abs=0.005)
    assert 1000.0 / (26.0 * root) == pytest.approx(23.28, abs=0.005)
    african = local_buckling_stress(2600.0, 18.76)
    american = local_buckling_stress(1000.0, 23.28)
    assert round(african, 1) == 83.9 and round(american, 1) == 26.0
    assert CORTEX_ALONE["african"] / african == pytest.approx(1.58, abs=0.01)  # axial fibres
    assert CORTEX_ALONE["american"] / american == pytest.approx(0.79, abs=0.01)
    with pytest.raises(ValueError, match="positive"):
        local_buckling_stress(-1.0, 10.0)


def test_the_foam_filled_tube_of_karam_and_gibson():
    """Chen et al. 2012, Eqs. 1.6 and 1.7: without a core, Eq. 9 and its axisymmetric
    wavelength; for thin tubes, the core an elastic foundation at 0.685 (E/E_c)^(1/3) (0.69
    printed, nu = nu_c = 0.3) and the stress of a wrinkling face 1.5 k E_c lambda/t."""
    hollow = foam_filled_buckling(2600.0, 18.76, 0.0)
    assert hollow["stress"] == pytest.approx(local_buckling_stress(2600.0, 18.76), rel=1e-12)
    assert hollow["wavelength"] ** 2 == pytest.approx(18.76 / math.sqrt(12.0 * 0.91), rel=1e-12)
    k = 2.0 / (2.7 * 1.3)
    assert (6.0 * 0.91 * k) ** (-1.0 / 3.0) == pytest.approx(0.6850, abs=1e-4)
    thin = foam_filled_buckling(1000.0, 1e6, 10.0)
    assert thin["foundation"] == pytest.approx(0.6850 * 100.0 ** (1.0 / 3.0), rel=1e-4)
    assert thin["wavelength"] == pytest.approx(thin["foundation"], rel=1e-3)
    assert thin["stress"] == pytest.approx(1.5 * k * 10.0 * thin["foundation"], rel=1e-3)
    # the foam of the African quill (27.4 MPa) under the cortices of the two quills
    african = foam_filled_buckling(2600.0, 18.76, 27.4)
    american = foam_filled_buckling(1000.0, 23.28, 27.4)
    assert african["stress"] == pytest.approx(119.2, abs=0.05)
    assert american["stress"] == pytest.approx(61.5, abs=0.05)
    # the gain of the foam on the African quill, against the measured whole quill / cortex
    gain = african["stress"] / african["hollow"]
    assert gain == pytest.approx(WHOLE["african"] / CORTEX_ALONE["african"], rel=0.02)
    # with the core, a shorter wave than the thin-tube limit of Eq. 1.7 (2.16 t against 3.15 t)
    assert african["wavelength"] == pytest.approx(2.156, abs=1e-3)
    assert african["foundation"] == pytest.approx(3.124, abs=1e-3)


def test_the_closed_cell_foams_of_gibson_and_ashby():
    """Chen et al. 2012, Eq. 1.2: the faces alone give the relative density, the edges alone
    its square; the gas adds P_0 (1 - 2 nu*) / (E_s (1 - rho))."""
    assert closed_cell_modulus(0.1) == pytest.approx(0.1)
    assert closed_cell_modulus(0.1, 1.0) == pytest.approx(0.01)
    assert closed_cell_modulus(0.1, 0.8) == pytest.approx(0.64 * 0.01 + 0.2 * 0.1)
    gas = closed_cell_modulus(0.1, gas_pressure=0.1, solid_young=1000.0, foam_poisson=0.25)
    assert gas == pytest.approx(0.1 + 0.1 * 0.5 / 900.0)
    with pytest.raises(ValueError, match="solid_young"):
        closed_cell_modulus(0.1, gas_pressure=0.1)
    with pytest.raises(ValueError, match="relative density"):
        closed_cell_modulus(1.5)


def test_the_section_moments():
    """Sullivan et al. 2017, Eqs. 6 and 7 for the circular tube; a rectangle of sharp corners,
    and the cortex of a realization against random points (4.5 standard errors)."""
    r, t = 2.0, 0.3
    m = section_moments(r, t)
    full = math.pi * (r**4 - (r - t) ** 4)
    assert m["I_u"] == pytest.approx(full / 4) and m["J"] == pytest.approx(full / 2)
    assert m["area"] == pytest.approx(math.pi * (r**2 - (r - t) ** 2))
    box = section_moments(1e-9, 0.5, (3.0, 2.0))  # sharp corners
    assert box["I_u"] == pytest.approx(4.0 / 3.0 * (3.0 * 8.0 - 2.5 * 1.5**3), rel=1e-9)
    assert box["I_v"] == pytest.approx(4.0 / 3.0 * (2.0 * 27.0 - 1.5 * 2.5**3), rel=1e-9)
    stadium = section_moments(2.0, 0.5, (2.0, 2.0))
    assert stadium["J"] == pytest.approx(section_moments(2.0, 0.5)["J"], rel=1e-12)
    model = FoamCoreTube(radius=0.8, half_widths=(3.6, 2.4), cortex_thickness=0.5,
                         cell_size=1.0)  # fmt: skip
    micro = model.generate(mg.Domain((8.0, 6.0, 1.0)), seed=1)
    exact = micro.section_moments()
    rng = np.random.default_rng(2)
    n = 1_000_000
    p = micro.domain.lower + rng.random((n, 3)) * micro.domain.lengths
    inside = micro.phases_at(p) == CORTEX
    u, v = (p[:, :2] - micro.centre).T
    for key, values in (("area", inside * 1.0), ("I_u", inside * v**2), ("I_v", inside * u**2)):
        values = 48.0 * values
        assert abs(values.mean() - exact[key]) < 4.5 * values.std() / math.sqrt(n), key


# -- realizations ------------------------------------------------------------------------------


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize(
    "params",
    [
        TUBE,
        {"radius": 0.3, "half_widths": (3.0, 2.0), "cortex_thickness": 0.6, "cell_size": 0.7,
         "wall_thickness": 0.1, "stiffeners": 6, "stiffener_thickness": 0.15},
        {"radius": 1.2, "half_widths": (3.6, 2.4), "cortex_thickness": 0.4, "cell_size": 0.5,
         "wall_thickness": 0.08, "size_gradient": 1.5, "regularity": 0.0},
        {"radius": 2.8, "cortex_thickness": 0.5, "cell_size": 0.0, "stiffeners": 3,
         "stiffener_depth": 0.9},
    ],
    ids=["circle", "sharp-inner-corners", "rounded-poisson", "hollow"],
)  # fmt: skip
def test_the_fractions_are_exact(params, periodic):
    """The cells partition the core (but the stiffeners) to round-off; the exact fractions
    against 5e5 random points within 4.5 standard errors."""
    domain = mg.Domain((8.0, 7.2, 1.0), periodic=periodic)
    micro = FoamCoreTube(**params).generate(domain, seed=7)
    areas = micro.areas()
    assert micro.cell_areas().sum() == pytest.approx(areas["core"] - areas["stiffeners"],
                                                     abs=1e-12)  # fmt: skip
    exact = micro.phase_fractions()
    assert math.isclose(sum(exact.values()), 1.0)
    assert micro.layer_fractions_of_box().sum() == pytest.approx(exact[CORTEX], rel=1e-12)
    rng = np.random.default_rng(0)
    n = 500_000
    phases = micro.phases_at(domain.lower + rng.random((n, 3)) * domain.lengths)
    for k, f in exact.items():
        assert abs(np.mean(phases == k) - f) < 4.5 * math.sqrt(f * (1 - f) / n), k


def test_voxels_labels_and_functions_agree_with_the_points():
    micro = FoamCoreTube(**TUBE).generate(mg.Domain((8.0, 8.0, 1.0)), seed=2)
    image = micro.voxelize(shape=(80, 80, 2))
    points = image.grid().center_points()
    phases = micro.phases_at(points)
    assert np.array_equal(phases.reshape(image.shape), image.data)
    labels = micro.labels(grid=image.grid()).data
    assert np.array_equal(micro.labels_at(points).reshape(image.shape), labels)
    first = 1 + 2 * 4  # the outside, then the eight sectors of the two layers
    void = image.data == VOID
    assert np.all(void[labels == 0]) and np.all((labels[void] == 0) | (labels[void] >= first))
    assert np.all((image.data == CORTEX) == ((labels >= 1) & (labels < first)))
    assert set(np.unique(labels[labels >= first]) - first) <= set(range(len(micro.germs)))
    functions = micro.phase_level_sets_at(points)
    for k, f in functions.items():
        assert np.all(((f < 0) == (phases == k)) | (np.abs(f) < 1e-9))
    # the cortex: the exact signed distance, of slope 1
    line = np.column_stack([np.linspace(0.0, 8.0, 4001), np.full(4001, 4.3), np.zeros(4001)])
    phi = micro.level_set_at(line)
    assert np.max(np.abs(np.diff(phi))) <= 8.0 / 4000 * (1 + 1e-9)
    assert phi.min() == pytest.approx(-0.175, abs=2e-3)  # the middle of the cortex
    assert np.all(micro.contains(points) == (phases == CORTEX))
    # a periodic box: the points beyond its faces are their images in it (random points: the
    # voxel centres on the diagonals tie between two sectors)
    p = np.random.default_rng(1).random((20_000, 3)) * 8.0
    shifted = p + np.array([8.0, -16.0, 3.0])
    assert np.array_equal(micro.labels_at(shifted), micro.labels_at(p))


def test_the_frames_of_the_layers():
    """The fibres of the outer layer run around the tube, those of the inner layer along it;
    the axis 1 of each sector along its normal; the flat walls of a rounded rectangle in the
    sectors of their normals."""
    model = FoamCoreTube(radius=1.0, half_widths=(3.0, 3.6), cortex_thickness=0.5, cell_size=0.8,
                         layer_angles=(90.0, 0.0, 35.0), sectors=8)  # fmt: skip
    micro = model.generate(mg.Domain((8.0, 8.0, 1.0)), seed=1)
    f = micro.fibre_directions
    z = np.array([0.0, 0.0, 1.0])
    theta = 2.0 * np.pi * np.arange(8) / 8
    normals = np.column_stack([np.cos(theta), np.sin(theta), np.zeros(8)])
    hoop, axial, helix = f[1:9], f[9:17], f[17:25]
    assert np.allclose(hoop @ z, 0.0) and np.allclose(np.einsum("ij,ij->i", hoop, normals), 0)
    assert np.allclose(np.cross(normals, hoop), z)  # counterclockwise, seen from +z
    assert np.allclose(axial, z)
    assert np.allclose(helix @ z, math.cos(math.radians(35.0)))
    assert np.allclose(np.cross(normals, helix) @ z, math.sin(math.radians(35.0)))
    # points of the flat walls (the outer layer) lie in the sectors of their normals
    c = micro.centre
    walls = (((2.9, 0.4), 0), ((-0.3, 3.5), 2), ((-2.9, -0.2), 4), ((1.0, -3.5), 6))
    for (du, dv), sector in walls:
        assert micro.labels_at([[c[0] + du, c[1] + dv, 0.5]])[0] == 1 + sector
    assert micro.n_labels == 1 + 3 * 8 + len(micro.germs)


def test_the_cells_grow_towards_the_centre():
    """A linear growth of the width with the depth: the cells of the inner third of the depth
    against those of the outer third, against the law weighted by the density of the germs
    (1.55 for a growth of 1 in a circle; 2.02 for 2); as many germs as hexagons, and their walls
    a few per cent above those of regular hexagons."""

    def expected(g):
        x = np.linspace(0.0, 1.0, 200_001)
        w, s = (1.0 - x) / (1.0 + g * x) ** 2, 1.0 + g * x
        outer, inner = x < 1.0 / 3.0, x > 2.0 / 3.0
        return np.average(s[inner], weights=w[inner]) / np.average(s[outer], weights=w[outer])

    domain = mg.Domain((20.0, 20.0, 1.0))
    for g in (0.0, 1.0, 2.0):
        model = FoamCoreTube(radius=10.0, cortex_thickness=0.5, cell_size=0.8,
                             wall_thickness=0.06, size_gradient=g)  # fmt: skip
        theory = model.theory()
        stats = [model.generate(domain, seed=s).statistics() for s in range(4)]
        assert all(s["n_cells"] == round(theory["cells"]) for s in stats)
        ratio = np.mean([s["size_ratio"] for s in stats])
        assert ratio == pytest.approx(expected(g), rel=0.06)
        density = np.mean([s["relative_density"] for s in stats])
        assert 1.0 < density / theory["hexagonal_relative_density"] < 1.04


def test_the_stiffeners():
    """Radial walls from the cortex, reaching their share of the way to the centre, apart."""
    model = FoamCoreTube(radius=3.5, cortex_thickness=0.3, cell_size=0.0, stiffeners=5,
                         stiffener_thickness=0.1, stiffener_depth=0.6)  # fmt: skip
    micro = model.generate(mg.Domain((8.0, 8.0, 1.0)), seed=4)
    assert micro.implicit_phases() == [VOID, CORTEX, FOAM]
    assert np.allclose(np.diff(micro.stiffener_angles), 2.0 * np.pi / 5)
    inner = 3.2
    end = 0.4 * inner
    # each stiffener a strip from its end to the cortex: its area in closed form
    h = 0.05
    strip = 2 * h * (math.sqrt(inner**2 - h**2) - end) + inner**2 * math.asin(h / inner) - h * (
        math.sqrt(inner**2 - h**2))  # fmt: skip
    assert micro.areas()["stiffeners"] == pytest.approx(5 * strip, rel=1e-12)
    c = micro.centre
    a = micro.stiffener_angles[0]
    on = [[c[0] + r * math.cos(a), c[1] + r * math.sin(a), 0.5] for r in (end + 0.01, 3.1)]
    off = [[c[0] + r * math.cos(a), c[1] + r * math.sin(a), 0.5] for r in (end - 0.01, 0.0)]
    assert np.all(micro.phases_at(on) == FOAM) and np.all(micro.phases_at(off) == VOID)
    with pytest.raises(ValueError, match="meet"):
        FoamCoreTube(radius=3.5, cortex_thickness=0.3, cell_size=0.0, stiffeners=12,
                     stiffener_thickness=0.3, stiffener_depth=0.95)  # fmt: skip


def test_a_hollow_tube_and_the_theory():
    model = FoamCoreTube(radius=3.0, cortex_thickness=0.4, cell_size=0.0)
    micro = model.generate(mg.Domain((8.0, 8.0, 1.0), periodic=False), seed=0)
    assert micro.implicit_phases() == [VOID, CORTEX] and len(micro.germs) == 0
    cortex = math.pi * (9.0 - 2.6**2)
    assert micro.phase_fractions()[CORTEX] == pytest.approx(cortex / 64.0, rel=1e-12)
    assert model.expected_count(micro.domain) is None
    theory = FoamCoreTube(**TUBE).theory(mg.Domain.cube(8.0))
    assert theory["cortex_fraction"] == pytest.approx(math.pi * (3.5**2 - 3.15**2) / 64)
    assert theory["radius_to_thickness"] == pytest.approx(9.5)
    assert FoamCoreTube(**TUBE).expected_count(mg.Domain.cube(8.0)) == round(theory["cells"])
    with pytest.raises(ValueError, match="does not fit"):
        model.generate(mg.Domain((5.0, 8.0, 1.0)), seed=0)


# -- homogenization ----------------------------------------------------------------------------


def test_the_axial_modulus_is_the_rule_of_mixtures():
    """Isotropic phases of one Poisson's ratio carry uniform strains along the tube: the FFT
    solver gives the rule of mixtures of the fractions of the voxels to round-off, that of
    the exact fractions within the error of the voxels (walls of 0.12 in voxels of 0.167)."""
    materials = {VOID: Material(void=True), CORTEX: Material(young=2.6, poisson=0.3),
                 FOAM: Material(young=1.3, poisson=0.3)}  # fmt: skip
    micro = FoamCoreTube(**TUBE).generate(mg.Domain((8.0, 8.0, 0.125)), seed=3)
    image = micro.voxelize(shape=(48, 48, 1))
    res = homogenize(image, materials, properties=["stiffness"])
    e3 = res["stiffness.periodic"]["E3"]
    voxels = 2.6 * np.mean(image.data == CORTEX) + 1.3 * np.mean(image.data == FOAM)
    assert e3 == pytest.approx(voxels, rel=1e-6)
    assert micro.axial_modulus(materials) == pytest.approx(voxels, rel=0.03)
    # the foam alone: its relative density, the faces of Gibson and Ashby's closed cells
    foam = homogenize(image, {**materials, CORTEX: Material(void=True)}, properties=["stiffness"])
    density = np.mean(image.data == FOAM) / micro.statistics()["core"]
    assert foam["stiffness.periodic"]["E3"] / 1.3 / micro.statistics()["core"] == pytest.approx(
        closed_cell_modulus(density), rel=1e-6)  # fmt: skip


def test_a_cortex_of_longitudinal_fibres():
    """The fibres along the axis turn the material by the frames of the labels: with the
    Poisson's ratio of the walls along them, the strains stay uniform and the FFT solver meets
    the laminate of the cortex to round-off."""
    fibre = wall_layer(3.3, 1.0, 0.4, 0.3, 0.4)
    model = FoamCoreTube(radius=3.5, cortex_thickness=0.5, cell_size=1.0, wall_thickness=0.12,
                         layer_angles=(0.0,), sectors=8)  # fmt: skip
    micro = model.generate(mg.Domain((8.0, 8.0, 0.125)), seed=3)
    image = micro.voxelize(shape=(48, 48, 1))
    res = homogenize(image, {VOID: Material(void=True), CORTEX: fibre,
                             FOAM: Material(young=1.0, poisson=0.3)},
                     properties=["stiffness"], grains=micro.labels(grid=image.grid()),
                     orientations=micro.orientations)  # fmt: skip
    assert micro.cortex_axial_modulus(fibre) == pytest.approx(3.3, rel=1e-9)
    voxels = 3.3 * np.mean(image.data == CORTEX) + np.mean(image.data == FOAM)
    assert res["stiffness.periodic"]["E3"] == pytest.approx(voxels, rel=1e-6)
    # around the tube, the modulus across the fibres
    hoop = FoamCoreTube(radius=3.5, cortex_thickness=0.5, cell_size=0.0, layer_angles=(90.0,))
    micro = hoop.generate(mg.Domain((8.0, 8.0, 0.125)), seed=3)
    assert micro.cortex_axial_modulus(fibre) == pytest.approx(1.0, rel=1e-9)


def test_invalid_parameters():
    with pytest.raises(ValueError, match="cortex_thickness"):
        FoamCoreTube(radius=1.0, cortex_thickness=1.2, cell_size=0.1)
    with pytest.raises(ValueError, match="half_widths"):
        FoamCoreTube(radius=2.0, half_widths=(3.0, 1.5), cortex_thickness=0.2, cell_size=0.1)
    with pytest.raises(ValueError, match="wall_thickness"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=0.1, wall_thickness=0.2)
    with pytest.raises(ValueError, match="size_gradient"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=0.1, size_gradient=-1.0)
    with pytest.raises(ValueError, match="regularity"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=0.1, regularity=0.95)
    with pytest.raises(ValueError, match="layer_fractions"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=0.1, layer_fractions=(1.0,))
    with pytest.raises(ValueError, match="layer_angles"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=0.1, layer_angles=(120.0,))
    with pytest.raises(ValueError, match="cell_size"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=-1.0)
    with pytest.raises(ValueError, match="stiffener_depth"):
        FoamCoreTube(radius=2.0, cortex_thickness=0.2, cell_size=0.1, stiffener_depth=1.0)


@pytest.mark.slow
def test_the_quill_of_the_american_porcupine():
    """The template: a quill 1.6 mm across, a/t = 23.3, cells growing from 45 to 81 um, walls of
    4 um in voxels of 5 um (25 s): the FFT solver along the quill, the rule of mixtures of the
    voxels, within 0.1 % of that of the exact fractions."""
    model = FoamCoreTube(radius=800.0, cortex_thickness=33.6, cell_size=45.0, wall_thickness=4.0,
                         size_gradient=0.8, layer_angles=(0.0,))  # fmt: skip
    micro = model.generate(mg.Domain((1600.0, 1600.0, 5.0)), seed=1)
    assert micro.statistics()["radius_to_thickness"] == pytest.approx(23.31, abs=0.01)
    assert local_buckling_stress(1000.0, micro.statistics()["radius_to_thickness"]) == (
        pytest.approx(26.0, abs=0.05))  # fmt: skip
    keratin = Material(young=1.0, poisson=0.3)
    materials = {VOID: Material(void=True), CORTEX: keratin, FOAM: keratin}
    image = micro.voxelize(voxel_size=5.0)
    res = homogenize(image, materials, properties=["stiffness"], tol=1e-4)
    e3 = res["stiffness.periodic"]["E3"]
    assert e3 == pytest.approx(np.mean(image.data != VOID), rel=1e-6)
    assert e3 == pytest.approx(micro.axial_modulus(materials), rel=1e-3)
