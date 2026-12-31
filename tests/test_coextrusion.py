"""Wires of accumulative drawing and bundling (morphogen.models.coextrusion) and their
multiscale homogenization (morphogen.homogenization.coextrusion): the hexagonal patches and
the sizes of the stacking against the widths of Gu et al. (2017, 2019), the phases of the
voxels against the theory, the chain of composite cylinders against Gu et al. (2017,
Table 5) and the finite elements of hexagonal arrays of filaments, Dingle's size effect
against Gu et al. (2017, Table 2) and Orowan's strength, the flow of phases strained as
one, the twisted wires, the implicit functions of the phases, the section ``coextrusion``
of a run."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest
import yaml
from scipy import ndimage
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

import morphogen as mg
from morphogen.config import ConfigError, load_config
from morphogen.homogenization.coextrusion import (
    FREE_PATH_PRODUCTS,
    axial_flow,
    from_gu,
    gu_constants,
    hierarchical_wire,
    orowan_strength,
    polycrystal_material,
    proof_stress,
    size_conductivity,
)
from morphogen.homogenization.materials import Material
from morphogen.homogenization.unidirectional import Hill, composite_cylinders, hill_moduli
from morphogen.mesh.conforming import mmg_executable
from morphogen.models import Microstructure, model_from_config
from morphogen.models.coextrusion import (
    Coextrusion,
    best_turn,
    patch_nodes,
    patch_radius,
    patch_share,
    wire_sizes,
)
from morphogen.models.implicit import band_of
from morphogen.pipeline import run

#: The filamentary wire of 85^2 filaments of Gu et al. (2019, Table 2): Nb, Cu-0, Cu-1, Cu-2
FILAMENTARY = (0.447, 0.152, 0.175, 0.226)
#: The co-cylindrical wire of 85^3 filaments of Gu et al. (2017, IJSS): the filaments
#: (Cu-f in Nb-t), Cu-0 ... Cu-3, the cores 4.5 % of the wire
COCYLINDRICAL = (0.253, 0.177, 0.096, 0.199, 0.275)
CORE = 4.5 / 25.3


def transversely_isotropic(moduli: Hill, conductivity=None) -> Material:
    c = moduli.stiffness
    return Material.hexagonal(c[0, 0], c[0, 1], c[0, 2], c[2, 2], c[3, 3],
                              conductivity=conductivity)  # fmt: skip


#: The polycrystals of the wires of Gu et al. (2017, Table 4, elongated grains; GPa) and
#: their conductivities (micro-ohm^-1 cm^-1)
COPPER = transversely_isotropic(from_gu(141.45, 0.327, 153.88, 46.43, 46.86), 0.568)
NIOBIUM = transversely_isotropic(from_gu(95.85, 0.408, 185.65, 39.48, 37.04), 0.060)


def _has_mmg2d() -> bool:
    try:
        mmg_executable(None, "mmg2d")
    except (FileNotFoundError, RuntimeError, ImportError):
        return False
    return True


def test_hexagonal_patches():
    """The patches of hexagons that a bundle stacks: whole rings, or less their six
    corners (85 = 91 - 6, 55 = 61 - 6); turned by 30 degrees in their hexagon when that
    fits them better."""
    for count in (1, 7, 19, 37, 55, 61, 85, 91, 121, 127):
        nodes = patch_nodes(count)
        assert len(nodes) == count == len(np.unique(nodes, axis=0))
        assert np.array_equal(np.sort(-nodes, axis=0), np.sort(nodes, axis=0))  # symmetric
    assert best_turn(85) == pytest.approx(math.pi / 6) and best_turn(55) == 0.0
    assert patch_share(85, math.pi / 6) == pytest.approx(0.8824, abs=1e-4)
    assert patch_share(7, 0.0, "disc") < patch_share(85, 0.0, "disc") < math.pi / (2 * 3**0.5)
    for count in (2, 10, 80):
        with pytest.raises(ValueError, match="hexagonal patch"):
            patch_nodes(count)


def test_sizes_of_the_stacking():
    """The widths of the channels of the wire of 85^2 filaments of 0.29 mm within 4 % of
    those of Gu et al. (2019, Table 2), of the first scales of the co-cylindrical wire of
    0.506 mm within 12 % (Gu et al. 2017: its outer channels measured on a thinned wire);
    the filaments and the hexagons of each stage cover their fractions exactly."""
    s = wire_sizes(0.29, 2, FILAMENTARY, 85)
    for width, gu in zip(s.channels, (0.310e-3, 3.09e-3, 17.65e-3), strict=True):
        assert width == pytest.approx(gu, rel=0.04)
    assert 85**2 * (s.filament / s.diameter) ** 2 == pytest.approx(0.447, rel=1e-12)
    inner = np.cumsum(FILAMENTARY)
    for k, width in enumerate(s.elements):  # N_e^(n-k) hexagons of stage k: F_(k+1) of the disc
        area = 85 ** (2 - k) * 0.5 * 3**0.5 * width**2
        assert area == pytest.approx(inner[k + 1] * math.pi * 0.29**2 / 4, rel=1e-12)
    assert s.shares == pytest.approx((0.447 / 0.599, 0.599 / 0.774), rel=1e-12)
    c = wire_sizes(0.506, 3, COCYLINDRICAL, 85, core=CORE)
    for width, gu in zip((c.tube, c.core, *c.channels[:2]), (88e-6, 130e-6, 93e-6, 360e-6),
                         strict=True):  # fmt: skip
        assert width == pytest.approx(gu, rel=0.12)
    assert c.core == pytest.approx(c.filament * CORE**0.5)
    assert c.to_dict()["tube"] == pytest.approx(c.tube)
    with pytest.raises(ValueError, match="jacket Cu-2 too thin"):
        wire_sizes(1.0, 2, (0.6, 0.2, 0.15, 0.05), 85)
    with pytest.raises(ValueError, match="Cu-1 too thin"):
        wire_sizes(1.0, 2, (0.6, 0.2, 0.01, 0.19), 85)
    with pytest.raises(ValueError, match="filaments overlap"):
        wire_sizes(1.0, 2, (0.6, 0.02, 0.18, 0.2), 85)
    with pytest.raises(ValueError, match="4 positive values"):
        wire_sizes(1.0, 2, (0.6, 0.2, 0.2), 85)


def test_phases_of_the_wire():
    """The voxels of a co-cylindrical wire of 19^2 filaments against the volume fractions
    of the theory, its filaments counted, the point queries and the round trip."""
    model = Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25), core=0.3)
    domain = mg.Domain(size=(1.0, 1.2, 0.01), periodic=False, unit="mm")
    micro = model.generate(domain)
    assert micro.n_filaments == 361 == model.expected_count(domain)
    image = micro.voxelize(shape=(1000, 1200, 1))
    theory = model.theory(domain)
    assert theory["filaments"] == 361
    for phase, name in model.active_phases().items():
        measured = float(np.mean(image.data == phase))
        assert measured == pytest.approx(theory[f"volume_fraction_{phase}"], abs=2e-3), name
    _, count = ndimage.label(image.data[:, :, 0] == 1)
    assert count == 361  # the niobium tubes
    _, count = ndimage.label(image.data[:, :, 0] == 5)
    assert count == 361  # their cores
    points = image.grid().center_points()[::997]
    assert np.array_equal(micro.phases_at(points), image.data.reshape(-1)[::997])
    assert np.array_equal(micro.contains(points), image.data.reshape(-1)[::997] == 1)
    back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
    assert np.array_equal(back.voxelize(shape=(100, 120, 1)).data,
                          micro.voxelize(shape=(100, 120, 1)).data)  # fmt: skip
    fraction = micro.voxelize(shape=(100, 120, 1), supersampling=4)
    assert fraction.data.max() <= 1.0 and float(fraction.data.mean()) == pytest.approx(
        theory["volume_fraction_1"], abs=3e-3)  # fmt: skip
    turned = Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25), turn=20.0)
    assert not np.array_equal(turned.generate(domain).voxelize(shape=(200, 240, 1)).data,
                              Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25))
                              .generate(domain).voxelize(shape=(200, 240, 1)).data)  # fmt: skip


@pytest.mark.parametrize(
    ("params", "match"),
    [
        ({"elements": 10}, "hexagonal patch"),
        ({"stages": 0}, "at least 1"),
        ({"fractions": (0.5, 0.2, 0.3)}, "4 values"),
        ({"fractions": (0.5, 0.2, 0.3, -0.1)}, "positive"),
        ({"fractions": (0.6, 0.2, 0.15, 0.05)}, "too thin"),
        ({"core": 1.0}, "core"),
        ({"axis": 3}, "axis"),
        ({"center": (0.5,)}, "two coordinates"),
        ({"diameter": -1.0}, "diameter"),
    ],
)
def test_invalid_wires(params, match):
    with pytest.raises(ValueError, match=match):
        Coextrusion(**params)


def test_the_wire_fits_its_box():
    domain = mg.Domain(size=(1.0, 2.0, 0.1), periodic=False)
    assert Coextrusion().generate(domain).sizes.diameter == 1.0  # the narrowest side
    with pytest.raises(ValueError, match="does not fit"):
        Coextrusion(diameter=1.5).generate(domain)
    with pytest.raises(ValueError, match="does not fit"):
        Coextrusion(diameter=1.0, center=(0.4, 1.0)).generate(domain)
    along_x = Coextrusion(axis=0, stages=1, elements=7, fractions=(0.5, 0.2, 0.3))
    image = along_x.generate(mg.Domain(size=(0.05, 1.0, 1.0), periodic=False)).voxelize(
        shape=(2, 100, 100))  # fmt: skip
    assert np.array_equal(image.data[0], image.data[1])


def test_twisted_wires():
    """A twisted wire, along each axis: its section at ``z`` is that of the straight wire
    turned by ``2 pi z / L`` about the axis (right-handed for ``L > 0``), the same again a
    lay length further; the twist of a stage below turns each bundle about its own centre;
    each section keeps the volume fractions of the straight wire."""
    fractions = (0.38, 0.2, 0.22, 0.2)
    rng = np.random.default_rng(0)
    for axis in (0, 1, 2):
        size = [1.0, 1.0, 1.0]
        size[axis] = 2.0
        domain = mg.Domain(size=tuple(size), periodic=False)
        straight = Coextrusion(stages=2, elements=19, fractions=fractions, axis=axis)
        reference = straight.generate(domain)
        points = rng.uniform(0.0, 1.0, (20000, 3))
        points[:, axis] = 0.0
        centre = np.full(3, 0.5)
        centre[axis] = 0.0
        unit = np.eye(3)[axis]
        for lay in (2.0, -3.0):
            wire = Coextrusion(stages=2, elements=19, fractions=fractions, axis=axis,
                               twist=lay).generate(domain)  # fmt: skip
            assert wire.twisted and wire.pitches == (lay, 0.0)
            for z in (0.3, 1.1):
                turn = Rotation.from_rotvec(2.0 * math.pi * z / lay * unit)
                moved = turn.apply(points - centre) + centre
                moved[:, axis] = z
                assert np.array_equal(wire.phases_at(moved), reference.phases_at(points))
                moved[:, axis] = z + abs(lay)
                assert np.array_equal(wire.phases_at(moved), reference.phases_at(points))
    # the bundles of the first stage turn about their own centres
    domain = mg.Domain(size=(1.0, 1.0, 1.0), periodic=False)
    reference = Coextrusion(stages=2, elements=19, fractions=fractions).generate(domain)
    wire = Coextrusion(stages=2, elements=19, fractions=fractions, twist=(0.0, 0.5))
    micro = wire.generate(domain)
    width = micro.sizes.elements[1]
    centres = patch_nodes(19) @ np.array([[width, 0.5 * width], [0.0, 0.5 * 3**0.5 * width]]).T
    pick = centres[rng.integers(0, 19, 20000)] + 0.5
    radius = 0.49 * width * np.sqrt(rng.uniform(0.0, 1.0, 20000))
    phi = rng.uniform(0.0, 2.0 * math.pi, 20000)
    plane = pick + np.column_stack([radius * np.cos(phi), radius * np.sin(phi)])
    for z in (0.1, 0.35):
        angle = 2.0 * math.pi * z / 0.5
        c, s = math.cos(angle), math.sin(angle)
        d = plane - pick
        moved = pick + np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1]])
        at = np.column_stack([moved, np.full(len(moved), z)])
        before = np.column_stack([plane, np.zeros(len(plane))])
        assert np.array_equal(micro.phases_at(at), reference.phases_at(before))
    # the sections keep their volume fractions; the helix angles at the rims of the patches
    image = Coextrusion(stages=2, elements=19, fractions=fractions, twist=(1.5, -0.4)).generate(
        domain).voxelize(shape=(300, 300, 3))  # fmt: skip
    theory = wire.theory(domain)
    for k in range(3):
        for phase in (1, 2, 3, 4):
            measured = float(np.mean(image.data[:, :, k] == phase))
            assert measured == pytest.approx(theory[f"volume_fraction_{phase}"], abs=4e-3)
    summary = micro.summary()
    rim = patch_radius(19) * micro.sizes.elements[0]  # the patch of the hexagons of stage 0
    assert summary["helix_angle_0"] == 0.0
    assert summary["helix_angle_1"] == pytest.approx(
        math.degrees(math.atan(2.0 * math.pi * rim / 0.5)))  # fmt: skip
    # the round trips of the model and of the realization
    assert model_from_config(wire.to_config()) == wire
    assert model_from_config({"type": "coextrusion", "twist": 2.0}).pitches() == (2.0, 0.0)
    back = Microstructure.from_dict(json.loads(json.dumps(micro.to_dict())))
    assert back.pitches == micro.pitches
    assert np.array_equal(back.voxelize(shape=(60, 60, 4)).data,
                          micro.voxelize(shape=(60, 60, 4)).data)  # fmt: skip


def test_twisted_patches_fit_their_hexagons():
    """A twisted patch turns in the circle inscribed in its hexagon: a share of
    ``N_e / (4 R^2)`` of the hexagon at most (0.75 for 19 elements, 0.81 for 85)."""
    assert 19 / (4 * patch_radius(19) ** 2) == pytest.approx(0.75)
    assert 85 / (4 * patch_radius(85) ** 2) == pytest.approx(255 / 316)  # R^2 = 79 / 3
    Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25), twist=1.0)
    with pytest.raises(ValueError, match="crosses its sides"):  # the share 0.8 of stage 1
        Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25), twist=(1.0, 1.0))
    with pytest.raises(ValueError, match="at most 2 finite lay lengths"):
        Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25), twist=(1, 2, 3))
    with pytest.raises(ValueError, match="finite lay lengths"):
        Coextrusion(twist=math.inf)


def test_implicit_functions_of_the_wire():
    """The implicit functions of the phases of a wire, distances in its section: their
    values at known points, negative in the phase of each point and nowhere else, never
    farther than the points of the other phases, nor much nearer near the interfaces, the
    same at the centres of the voxels as on the grid; those of a twisted wire, the
    functions of the straight one turned with its patch, within their bound of slopes."""
    model = Coextrusion(stages=2, elements=19, fractions=(0.4, 0.2, 0.15, 0.25), core=0.3)
    domain = mg.Domain(size=(1.0, 1.2, 0.5), periodic=False)
    micro = model.generate(domain)
    s = micro.sizes
    rim = 0.5 * s.diameter - patch_radius(19) * s.elements[1]  # the thinnest jacket
    points = np.array([[0.5, 0.6, 0.1], [1.0 - 0.25 * rim, 0.6, 0.2], [0.5, 1.12, 0.3]])
    f = micro.phase_level_sets_at(points)
    assert sorted(f) == micro.implicit_phases() == [0, 1, 2, 3, 4, 5]
    assert micro.phases_at(points).tolist() == [5, 4, 0]
    assert (f[5][0], f[1][0]) == pytest.approx((-0.5 * s.core, 0.5 * s.core))  # the centre
    assert (f[4][1], f[0][1]) == pytest.approx((-0.25 * rim, 0.25 * rim))  # in the jacket
    assert (f[0][2], f[4][2]) == pytest.approx((-0.02, 0.02))  # outside the wire
    rng = np.random.default_rng(4)
    lower, lengths = domain.lower[:2], domain.lengths[:2]
    plane = lower + rng.uniform(0.0, 1.0, (3000, 2)) * lengths
    cloud = lower - 0.1 + rng.uniform(0.0, 1.0, (300_000, 2)) * (lengths + 0.2)
    pts = np.column_stack([plane, rng.uniform(0.0, 0.5, len(plane))])
    phases = micro.phases_at(pts)
    labels = micro.phases_at(np.column_stack([cloud, np.zeros(len(cloud))]))
    for k, value in micro.phase_level_sets_at(pts).items():
        assert np.array_equal(value < 0.0, phases == k), k
        inside = cKDTree(cloud[labels == k]).query(plane)[0]
        outside = cKDTree(cloud[labels != k]).query(plane)[0]
        nearest = np.where(phases == k, outside, inside)  # an upper bound of the distance
        assert np.all(np.abs(value) <= nearest + 1e-12), k
        near = np.abs(value) < 0.002  # the narrowest channels: 0.0028 and 0.0049
        assert np.mean(nearest[near] - np.abs(value[near])) < 0.003, k  # the cloud's spacing
    grid = micro.grid((41, 47, 3))
    band = band_of(grid)
    at = micro.phase_level_sets_at(grid.center_points(), band)
    image = micro.voxelize(grid=grid).data.ravel()
    for k in micro.implicit_phases():
        sampled = np.asarray(micro.phase_level_set(k, grid=grid).data, dtype=float).ravel()
        assert np.allclose(at[k], sampled, atol=1e-6 * band) and np.array_equal(
            sampled < 0.0, image == k)  # fmt: skip
    assert micro.lipschitz == 1.0
    # a twisted wire: the functions of the straight one, the points turned back
    straight = Coextrusion(stages=1, elements=7, fractions=(0.4, 0.3, 0.3)).generate(domain)
    twisted = Coextrusion(stages=1, elements=7, fractions=(0.4, 0.3, 0.3), twist=1.5)
    twisted = twisted.generate(domain)
    angle = 2.0 * math.pi * pts[:, 2] / 1.5
    c, s = np.cos(angle), np.sin(angle)
    d = plane - [0.5, 0.6]
    back = np.column_stack([0.5 + c * d[:, 0] + s * d[:, 1], 0.6 + c * d[:, 1] - s * d[:, 0],
                            pts[:, 2]])  # fmt: skip
    a, b = twisted.phase_level_sets_at(pts), straight.phase_level_sets_at(back)
    assert all(np.allclose(a[k], b[k], atol=1e-12) for k in a)
    step = rng.normal(size=pts.shape)
    step /= np.linalg.norm(step, axis=1)[:, None]
    moved = twisted.phase_level_sets_at(pts + 1e-7 * step)
    slope = max(float(np.max(np.abs(moved[k] - a[k]))) for k in a) / 1e-7
    assert 1.0 < slope <= twisted.lipschitz


def test_size_effects():
    """Dingle's law (Thilly's form) against the conductivities of the channels of Gu et al.
    (2017, Table 2: micro-ohm^-1 cm^-1, of rounded widths; their niobium filaments at the
    conductivity of the bulk, 1.2 % above the law), continuous where its forms meet (but
    for 0.07 % at 0.467); Orowan's strength of the channels Cu-0 of 310 nm (500 MPa)."""
    free_path = FREE_PATH_PRODUCTS["copper"] * 0.568e8  # metres
    assert free_path == pytest.approx(37.49e-9, rel=1e-3)
    for width, sigma in ((50.9e-9, 0.327), (511.8e-9, 0.537), (5.82e-6, 0.565),
                         (270e-9, 0.508), (2.67e-6, 0.562), (15.14e-6, 0.567),
                         (192.2e-9, 0.485), (1.93e-6, 0.560), (32.99e-6, 0.568)):  # fmt: skip
        assert size_conductivity(0.568, width, free_path) == pytest.approx(sigma, abs=1e-3)
    niobium = FREE_PATH_PRODUCTS["niobium"] * 0.060e8
    assert size_conductivity(0.060, 323.8e-9, niobium) == pytest.approx(0.060, rel=0.015)
    below, above = (size_conductivity(1.0, 3.0 * (1 + s * 1e-12), 1.0) for s in (-1, 1))
    assert below == pytest.approx(above, abs=1e-9)
    below, above = (size_conductivity(1.0, 0.467 * (1 + s * 1e-12), 1.0) for s in (-1, 1))
    assert below == pytest.approx(above, rel=1e-3)
    thin = [size_conductivity(1.0, w, 1.0) for w in np.geomspace(1e-3, 1e3, 200)]
    assert np.all(np.diff(thin) > 0.0) and thin[0] < 0.01 and thin[-1] > 0.999
    strength = orowan_strength(310e-9, bulk=350.0, shear_modulus=42.5e3, burgers=0.256e-9)
    assert strength == pytest.approx(499.5, abs=0.5)
    with pytest.raises(ValueError):
        size_conductivity(1.0, 0.0, 1.0)
    with pytest.raises(ValueError):
        orowan_strength(1e-10, bulk=350.0, shear_modulus=42.5e3, burgers=0.256e-9)


def test_flow_of_phases_strained_as_one():
    """The axial stress of elastic-perfectly plastic phases at one strain, and its proof
    stress at 0.2 % (the line of the elastic modulus shifted), in closed form."""
    moduli, strengths, fractions = [100.0, 200.0], [0.3, math.inf], [0.5, 0.5]
    assert axial_flow(moduli, strengths, fractions, 0.001) == pytest.approx(0.15)
    assert axial_flow(moduli, strengths, fractions, 0.01) == pytest.approx(0.15 + 1.0)
    assert axial_flow(moduli, strengths, fractions, -0.01) == pytest.approx(-1.15)
    # beyond the yield of the first: 0.15 + 100 eps = 150 (eps - 0.002)
    eps = (0.15 + 0.3) / 50.0
    assert proof_stress(moduli, strengths, fractions) == pytest.approx(0.15 + 100.0 * eps)
    both = proof_stress([100.0, 100.0], [0.3, 0.5], [0.5, 0.5])
    assert both == pytest.approx(0.4)  # all plastic: the mean of the yield stresses
    assert proof_stress([100.0], [math.inf], [1.0]) == math.inf
    assert proof_stress([100.0], [0.3], [1.0]) == pytest.approx(0.3)
    with pytest.raises(ValueError):
        axial_flow([1.0], [1.0, 2.0], [1.0], 0.01)


def test_the_chain_of_gu():
    """The scales of the co-cylindrical wire of 85^3 filaments of Gu et al. (2017, Table 5,
    the generalized self-consistent scheme, from their polycrystals of Table 4) within
    0.1 %; the wire within the 5 % of its measured axial Young's modulus (131.2 GPa); the
    axial conductivity of every scale the mean of its phases."""
    wire = hierarchical_wire(NIOBIUM, COPPER, COCYLINDRICAL, core=COPPER, core_share=CORE)
    assert wire.stages == 3
    gsc = {"H1": [119.62, 0.367, 168.07, 42.93, 41.77],
           "H2": [123.64, 0.360, 165.33, 43.55, 42.64],
           "H3": [128.56, 0.351, 162.06, 44.32, 43.75]}  # fmt: skip
    constants = wire.constants()
    for scale, values in gsc.items():
        found = [constants[scale][k] for k in ("E1", "nu12", "K23", "mu12", "mu23")]
        assert np.allclose(found, values, rtol=1e-3), scale
    assert constants["S"]["E1"] == pytest.approx(131.2, rel=0.05)
    f = np.asarray(COCYLINDRICAL) / sum(COCYLINDRICAL)
    axial = f[0] * (CORE * 0.568 + (1 - CORE) * 0.060) + f[1:].sum() * 0.568
    assert constants["S"]["conductivity_axial"] == pytest.approx(axial, rel=1e-12)
    assert constants["S"]["conductivity_transverse"] < axial
    # Gu's constants and Hill's moduli, one from the other
    assert gu_constants(from_gu(*gsc["H1"])) == pytest.approx(
        dict(zip(("E1", "nu12", "K23", "mu12", "mu23"), gsc["H1"], strict=True)))  # fmt: skip
    # filamentary: the filaments straight in Cu-0
    plain = hierarchical_wire(NIOBIUM, [COPPER] * 3, FILAMENTARY)
    first = composite_cylinders(NIOBIUM, COPPER, 0.447 / 0.599)
    assert plain.levels[0].moduli.m == pytest.approx(first.moduli.m, rel=1e-12)
    with pytest.raises(ValueError, match="materials of the channels"):
        hierarchical_wire(NIOBIUM, [COPPER] * 2, FILAMENTARY)
    with pytest.raises(ValueError, match="cores"):
        hierarchical_wire(NIOBIUM, COPPER, FILAMENTARY, core_share=0.2)
    with pytest.raises(ValueError, match="positive fractions"):
        hierarchical_wire(NIOBIUM, COPPER, (0.5, 0.5))


def test_polycrystals_of_the_phases():
    """The polycrystals H0 of crystals: random (isotropic), or textured along the wire;
    isotropic materials and those already transversely isotropic kept as they are."""
    crystal = Material.cubic(245.6, 138.7, 29.3, conductivity=53.7, expansion=7.3e-6)
    random = polycrystal_material(crystal)
    h = hill_moduli(random)
    assert h.m == pytest.approx(h.p, rel=1e-9) and random.conductivity == 53.7
    textured = polycrystal_material(crystal, [(1.0, (1, 1, 0), 6.5)], aspect=100.0)
    constants = gu_constants(hill_moduli(textured))
    assert constants["E1"] == pytest.approx(95.85, rel=3e-3)  # Gu et al. (Table 4)
    assert polycrystal_material(NIOBIUM) is NIOBIUM
    steel = Material(young=200.0, poisson=0.3)
    assert polycrystal_material(steel) is steel
    with pytest.raises(ValueError, match="texture of a crystal"):
        polycrystal_material(steel, [(1.0, (1, 0, 0), 0.0)])


@pytest.mark.skipif(not _has_mmg2d(), reason="mmg2d (pymmg) is not installed")
def test_the_assemblage_against_hexagonal_arrays():
    """The composite cylinders of a stage (the niobium filaments in Cu-0, the share of the
    wire of 85^2 filaments) against the finite elements of their hexagonal array (curved
    quadratic triangles): the elastic constants within 0.01 %, the conductivity along the
    filaments exact, across them below Hashin's (an upper bound: the matrix conducts the
    better) by less than 2 %."""
    from morphogen.homogenization.apparent import conductivity_tensor, stiffness_tensor
    from morphogen.homogenization.plane import PlaneElasticProblem, PlaneThermalProblem
    from morphogen.mesh.triangles import disc_mesh

    share = 0.447 / 0.599
    radius = math.sqrt(share * math.sqrt(3.0) / (2 * math.pi))
    model = mg.models.LongFibers(radius=radius, volume_fraction=share, arrangement="hexagonal")
    micro = model.generate(mg.Domain(size=(2.0, 2.0 * math.sqrt(3.0), 0.1), periodic=True),
                           seed=1)  # fmt: skip
    mesh = disc_mesh(micro, size=0.1, order=2)
    materials = {0: COPPER, 1: NIOBIUM}
    c, _ = stiffness_tensor(PlaneElasticProblem(mesh, materials, "periodic"))
    k, _ = conductivity_tensor(PlaneThermalProblem(mesh, materials, "periodic"))
    found = Hill(0.5 * (c[0, 0] + c[0, 1]), c[0, 2], c[2, 2], 0.5 * (c[0, 0] - c[0, 1]), c[3, 3])
    assert c[5, 5] == pytest.approx(found.m, rel=1e-6)  # transversely isotropic
    assemblage = composite_cylinders(NIOBIUM, COPPER, share)
    expected, measured = gu_constants(assemblage.moduli), gu_constants(found)
    for name, value in expected.items():
        assert measured[name] == pytest.approx(value, rel=1e-4), name
    across, along = assemblage.conductivity
    assert k[2, 2] == pytest.approx(along, rel=1e-6)
    assert 0.98 * across < k[0, 0] < across


def wire_config(tmp_path, **coextrusion):
    spec = {
        "model": {"type": "coextrusion", "stages": 2, "elements": 85,
                  "fractions": list(FILAMENTARY), "diameter": 0.29},
        "domain": {"size": [0.3, 0.3, 0.003], "periodic": False, "unit": "mm"},
        "outputs": {"directory": str(tmp_path), "name": "wire"},
        "coextrusion": {
            "materials": {"units": "GPa", 1: {"cubic": [245.6, 138.7, 29.3],
                                              "electrical_conductivity": 6.0e6},
                          2: {"cubic": [167.2, 120.68, 75.65],
                              "electrical_conductivity": 5.68e7}},
            **coextrusion,
        },
    }  # fmt: skip
    return spec


def test_runs_homogenize_the_wire(tmp_path):
    """The section coextrusion of a run: the report of the scales, the conductivities with
    the size effects of the widths of the stacking, the strengths and the proof stress,
    the columns of the wire; the template."""
    spec = wire_config(tmp_path, textures={1: [{"direction": [1, 1, 0], "spread": 10}]},
                       grain_aspect=10, conduction={1: {"free_path_product": "niobium"},
                                                    2: {"free_path_product": 6.6e-16}},
                       strength={1: "elastic", 2: {"bulk": "350 MPa", "shear_modulus": 42.5,
                                                   "burgers": "0.256 nm"}},
                       widths={4: "20 um"})  # fmt: skip
    cfg = load_config(spec)
    options = cfg.coextrusion
    assert options["length_unit"] == 1e-3  # the domain in mm
    assert options["conduction"][3] == options["conduction"][2]  # Cu-1 takes Cu-0's
    assert options["conduction"][2]["free_path"] == pytest.approx(37.49e-6, rel=1e-3)  # mm
    assert options["strength"][2]["bulk"] == pytest.approx(0.35)  # GPa, the materials'
    assert options["strength"][2]["burgers"] == pytest.approx(0.256e-6)
    assert options["widths"] == {4: pytest.approx(0.02)}
    rows = run(cfg)
    report = json.loads((tmp_path / "wire_0000_coextrusion.json").read_text())
    assert set(report["scales"]) == {"H1", "H2", "S"}
    phases = report["phases"]
    sizes = wire_sizes(0.29, 2, FILAMENTARY, 85)
    assert phases["2"]["width"] == pytest.approx(sizes.channels[0])
    assert phases["4"]["width"] == pytest.approx(0.02) and phases["4"]["width_of_the_stacking"]\
        == pytest.approx(sizes.channels[2])  # fmt: skip
    sigma = size_conductivity(5.68e7, sizes.channels[0], 37.488e-6)
    assert phases["2"]["electrical_conductivity"] == pytest.approx(sigma, rel=1e-9)
    assert phases["1"]["strength"] is None and phases["2"]["strength"] == pytest.approx(
        orowan_strength(sizes.channels[0] * 1e-3, bulk=0.35, shear_modulus=42.5,
                        burgers=0.256e-9))  # fmt: skip
    s = report["scales"]["S"]
    axial = sum(p["fraction"] * p["electrical_conductivity"] for p in phases.values())
    assert s["conductivity_axial"] == pytest.approx(axial, rel=1e-12)
    assert 0.40 < report["proof_stress"] < 0.50  # GPa
    assert len(report["flow"]["strain"]) == len(report["flow"]["stress"])
    row = rows[0] if isinstance(rows, list) else None
    csv = (tmp_path / "results.csv").read_text()
    assert "coextrusion.E1" in csv and "coextrusion.proof_stress" in csv
    if row is not None:
        assert row["coextrusion.E1"] == pytest.approx(s["E1"])


def test_values_written_with_an_exponent(tmp_path):
    """A value that YAML reads as a text, 3.5e2, is in the units of the materials and of the
    domain as the number is; a text with a unit keeps it, and one without a unit in the
    files of the library is in SI units."""
    from morphogen.library.units import quantity

    for stress, width in ((350.0, 0.2), ("3.5e2", "2e-1"), ("350 MPa", "200 um")):
        spec = wire_config(tmp_path, strength={1: "elastic", 2: stress}, widths={4: width})
        spec["coextrusion"]["materials"] = {"units": "MPa", 1: "niobium", 2: "copper"}
        options = load_config(spec).coextrusion
        assert options["strength"][2] == pytest.approx(350.0), stress  # MPa
        assert options["widths"][4] == pytest.approx(0.2), width  # mm
    assert quantity("70e9", "stress") == 70e9


def test_runs_without_size_effects(tmp_path):
    """Without conduction nor strength: the conductivities of the materials, no proof
    stress; isotropic phases of the library."""
    spec = wire_config(tmp_path)
    spec["coextrusion"]["materials"] = {"units": "GPa", 1: "niobium", 2: "copper"}
    run(load_config(spec))
    report = json.loads((tmp_path / "wire_0000_coextrusion.json").read_text())
    assert "proof_stress" not in report
    assert report["phases"]["2"]["electrical_conductivity"] == pytest.approx(59.6e6)
    assert report["scales"]["S"]["E1"] == pytest.approx(
        0.447 * 104.9 + 0.553 * report["phases"]["2"]["E1"], rel=0.01)  # fmt: skip


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"materials": {1: {"young": 100.0, "poisson": 0.4}}}, "none for phase"),
        ({"materials": {0: "copper", 1: "niobium", 2: "copper"}}, "phase 0 is not"),
        ({"textures": {9: [{"direction": [1, 1, 1]}]}}, "phase 9"),
        ({"textures": {1: [{"direction": [1, 1]}]}}, "direction"),
        ({"textures": {1: [{"direction": [1, 1, 1], "spread": -2}]}}, "spread"),
        ({"textures": {1: [{"direction": [1, 1, 1], "tilt": 3}]}}, "unknown keys"),
        ({"grain_aspect": 0}, "grain_aspect"),
        ({"conduction": {1: {"bulk": 6e6}}}, "free_path or free_path_product"),
        ({"conduction": {1: {"free_path": 1e-6, "free_path_product": 1e-15}}}, "one of them"),
        ({"conduction": {1: {"free_path_product": "gold"}}}, "copper"),
        ({"conduction": {1: {"bulk": "6 MPa", "free_path": 1e-6}}}, "bulk"),
        ({"strength": {2: 0.35}}, r"none for phase\(s\) \[1\]"),
        ({"strength": {1: "elastic", 2: {"bulk": 0.35}}}, "missing keys"),
        ({"strength": {1: -1.0, 2: 0.35}}, "strength.1"),
        ({"widths": {2: 0.0}}, "widths.2"),
        ({"length_unit": "furlong"}, "length_unit"),
        ({"transverse_shear": "mori"}, "transverse_shear"),
        ({"unknown": 1}, "unknown keys"),
    ],
)
def test_configuration_errors(tmp_path, change, match):
    spec = wire_config(tmp_path)
    if "materials" in change and 0 not in change["materials"]:
        spec["coextrusion"]["materials"] = {"units": "GPa", **change.pop("materials")}
    elif "materials" in change:
        spec["coextrusion"]["materials"] = change.pop("materials")
    spec["coextrusion"].update(change)
    with pytest.raises(ConfigError, match=match):
        load_config(spec)


def test_configuration_needs_its_model_and_units(tmp_path):
    spec = wire_config(tmp_path, conduction={1: {"free_path_product": "niobium"}})
    spec["domain"].pop("unit")
    with pytest.raises(ConfigError, match="unit of the lengths"):
        load_config(spec)
    spec["coextrusion"]["length_unit"] = "um"
    assert load_config(spec).coextrusion["length_unit"] == 1e-6
    other = {"model": {"type": "boolean_spheres", "radius": 1.0, "volume_fraction": 0.2},
             "domain": {"size": 5.0}, "coextrusion": {"materials": {1: "copper"}}}  # fmt: skip
    with pytest.raises(ConfigError, match="model 'coextrusion'"):
        load_config(other)


def test_the_template_runs(tmp_path):
    from importlib import resources

    text = (resources.files("morphogen") / "templates" / "coextruded_wire.yaml").read_text()
    spec = yaml.safe_load(text)
    spec["outputs"]["directory"] = str(tmp_path)
    run(load_config(spec))
    report = json.loads((tmp_path / "wire_0000_coextrusion.json").read_text())
    s = report["scales"]["S"]
    assert 125.0 < s["E1"] < 140.0  # GPa
    assert 3.0e7 < s["conductivity_axial"] < 3.5e7  # S/m: 0.33 micro-ohm^-1 cm^-1
    assert 0.40 < report["proof_stress"] < 0.50
