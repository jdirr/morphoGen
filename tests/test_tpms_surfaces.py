"""The ten TPMS surfaces, their three solids and the graded TPMS (theory.md §6, §140, §471)."""

import numpy as np
import pytest

import morphogen as mg
from morphogen import analysis, io, pipeline
from morphogen.config import load_config
from morphogen.kernels import implicit
from morphogen.models.base import Microstructure
from morphogen.models.tpms import TPMS, level_of_fraction, thickness_of_fraction, wall_fraction

SURFACES = list(implicit.SURFACES)


def test_gradients_symmetry_and_period():
    """The derivatives of every surface are those of its function (central differences);
    every function has the cubic symmetry of the cyclic permutation of the axes and the
    period 2 pi."""
    rng = np.random.default_rng(0)
    h = 1e-6
    for name, code in implicit.SURFACES.items():
        for X, Y, Z in rng.uniform(0.0, 2.0 * np.pi, (40, 3)):
            v, *g = implicit.tpms_value_gradient(code, X, Y, Z)
            assert implicit.tpms_value(code, X, Y, Z) == pytest.approx(v, abs=1e-12)
            for a in range(3):
                e = np.zeros(3)
                e[a] = h
                up = implicit.tpms_value(code, *(np.array([X, Y, Z]) + e))
                down = implicit.tpms_value(code, *(np.array([X, Y, Z]) - e))
                assert g[a] == pytest.approx((up - down) / (2 * h), abs=1e-6), name
            assert implicit.tpms_value(code, Y, Z, X) == pytest.approx(v, abs=1e-12), name
            shifted = implicit.tpms_value(code, X + 2 * np.pi, Y - 2 * np.pi, Z + 4 * np.pi)
            assert shifted == pytest.approx(v, abs=1e-9), name


def test_published_forms():
    """The nodal forms at a point, against their published expressions (Lord & Mackay
    2003): Schoen's I-WP and F-RD, Fischer–Koch S, the lidinoid, split P and I2-Y."""
    X, Y, Z = 0.3, 1.1, -0.7
    s, c = np.sin, np.cos
    cyclic = s(2 * X) * c(Y) * s(Z) + s(X) * s(2 * Y) * c(Z) + c(X) * s(Y) * s(2 * Z)
    pairs = c(2 * X) * c(2 * Y) + c(2 * Y) * c(2 * Z) + c(2 * Z) * c(2 * X)
    expected = {
        "schoen_iwp": 2 * (c(X) * c(Y) + c(Y) * c(Z) + c(Z) * c(X))
        - (c(2 * X) + c(2 * Y) + c(2 * Z)),
        "schoen_frd": 4 * c(X) * c(Y) * c(Z) - pairs,
        "fischer_koch_s": c(2 * X) * s(Y) * c(Z) + c(X) * c(2 * Y) * s(Z) + s(X) * c(Y) * c(2 * Z),
        "lidinoid": 0.5 * cyclic - 0.5 * pairs + 0.15,
        "split_p": 1.1 * cyclic - 0.2 * pairs - 0.4 * (c(2 * X) + c(2 * Y) + c(2 * Z)),
        "i2_y": -2 * cyclic + pairs,
    }
    for name, value in expected.items():
        assert implicit.tpms_value(implicit.SURFACES[name], X, Y, Z) == pytest.approx(value)


@pytest.mark.parametrize("surface", SURFACES)
@pytest.mark.parametrize("variant", ["network", "sheet", "upper_network"])
def test_fraction_level_set_and_points(surface, variant):
    """Each solid at a target fraction: the fraction of its voxels, its level set negative
    exactly where its voxels are solid, its points, and periodic tiles."""
    model = TPMS(surface=surface, cell_size=1.0, variant=variant, volume_fraction=0.3)
    assert model.theory()["volume_fraction"] == pytest.approx(0.3, abs=5e-3)
    micro = model.generate(mg.Domain.cube(1.0))
    img = micro.voxelize(shape=48)
    assert analysis.volume_fraction(img) == pytest.approx(0.3, abs=0.012)
    assert np.array_equal(micro.level_set(shape=48).data <= 0, img.data == 1)
    pts = img.grid().center_points()
    assert np.array_equal(micro.contains(pts).reshape(img.shape), img.data == 1)
    two = model.generate(mg.Domain.cube(2.0)).voxelize(shape=96).data
    assert np.array_equal(np.tile(img.data, (2, 2, 2)), two)


@pytest.mark.parametrize("surface", ["schoen_iwp", "lidinoid", "gyroid"])
def test_upper_network_is_the_complement(surface):
    """The other network at the fraction f is the complement of the network at 1 - f:
    the same level, the other side."""
    upper = TPMS(surface=surface, variant="upper_network", volume_fraction=0.35)
    lower = TPMS(surface=surface, variant="network", volume_fraction=0.65)
    assert upper.iso_level == pytest.approx(lower.iso_level, abs=1e-9)
    a = upper.generate(mg.Domain.cube(1.0)).voxelize(shape=32).data
    b = lower.generate(mg.Domain.cube(1.0)).voxelize(shape=32).data
    assert np.mean(a + b == 1) > 0.999


def test_balanced_networks_are_alike():
    """Schwarz P is balanced: its other network is its network moved by half a cell, at
    the opposite level; the I-WP is not: the levels of its two networks at a fraction are
    not opposite (its function is skewed)."""
    p = mg.Domain.cube(1.0)
    lower = TPMS(surface="schwarz_p", volume_fraction=0.25).generate(p).voxelize(shape=32).data
    upper = TPMS(surface="schwarz_p", variant="upper_network", volume_fraction=0.25)
    moved = np.roll(upper.generate(p).voxelize(shape=32).data, (16, 16, 16), axis=(0, 1, 2))
    assert np.array_equal(lower, moved)
    for surface, balanced in (("schwarz_p", True), ("schoen_iwp", False), ("lidinoid", False)):
        t = level_of_fraction(surface, "network", 0.25)
        u = level_of_fraction(surface, "upper_network", 0.25)
        assert (abs(t + u) < 1e-3) == balanced, surface


def test_graded_fraction_profile():
    """A graded TPMS: the fraction of each slab of one cell follows the prescribed
    profile (two and three fractions), and the mean fraction is the theory's."""
    domain = mg.Domain(size=(8.0, 2.0, 2.0), periodic=False)
    for profile in ((0.15, 0.45), (0.2, 0.5, 0.2)):
        model = TPMS(surface="gyroid", variant="sheet", fraction_gradient=profile)
        micro = model.generate(domain)
        img = micro.voxelize(shape=(256, 64, 64))
        slabs = img.data.reshape(8, 32, 64, 64).mean(axis=(1, 2, 3))
        x = (np.arange(8) + 0.5) / 8
        target = np.interp(x, np.linspace(0, 1, len(profile)), profile)
        assert np.max(np.abs(slabs - target)) < 0.02
        assert img.data.mean() == pytest.approx(model.theory()["volume_fraction"], abs=0.01)
        assert np.array_equal(micro.level_set(shape=(128, 32, 32)).data <= 0,
                              micro.voxelize(shape=(128, 32, 32)).data == 1)  # fmt: skip
    model = TPMS(surface="schoen_iwp", fraction_gradient=(0.1, 0.4), gradient_axis=2)
    micro = model.generate(mg.Domain(size=(2.0, 2.0, 6.0), periodic=False))
    data = micro.voxelize(shape=(32, 32, 96)).data
    assert data[:, :, :16].mean() < 0.17 < 0.33 < data[:, :, -16:].mean()


def test_graded_distance_and_round_trip(tmp_path):
    """The level set of a graded TPMS is a distance near its surface (its slope about 1
    across the surface), and the realization is written and read back."""
    model = TPMS(surface="split_p", fraction_gradient=(0.2, 0.4), cell_size=1.0)
    domain = mg.Domain(size=(4.0, 1.0, 1.0), periodic=False)
    micro = model.generate(domain)
    rng = np.random.default_rng(3)
    pts = rng.uniform(domain.lower, domain.upper, (4000, 3))
    phi = micro.level_set_at(pts)
    near = pts[np.abs(phi) < 0.01]
    g = []
    for p in near[:200]:
        grad = [
            (micro.level_set_at(p + e)[0] - micro.level_set_at(p - e)[0]) / 2e-5
            for e in 1e-5 * np.eye(3)
        ]
        g.append(np.linalg.norm(grad))
    assert np.median(g) == pytest.approx(1.0, abs=0.05)
    path = tmp_path / "graded.json"
    io.save_microstructure(micro, path)
    back = io.load_microstructure(path)
    assert isinstance(back, Microstructure)
    assert np.array_equal(back.voxelize(shape=(64, 16, 16)).data,
                          micro.voxelize(shape=(64, 16, 16)).data)  # fmt: skip


def test_graded_levels_and_errors():
    """The levels of a graded TPMS are those of its fractions; errors."""
    model = TPMS(surface="gyroid", fraction_gradient=(0.2, 0.6))
    levels = model.graded_levels()
    assert levels[0] == pytest.approx(level_of_fraction("gyroid", "network", 0.2))
    assert levels[-1] == pytest.approx(level_of_fraction("gyroid", "network", 0.6))
    assert np.all(np.diff(levels) > 0)
    with pytest.raises(ValueError, match="non-periodic"):
        model.generate(mg.Domain.cube(1.0))
    with pytest.raises(ValueError, match="exactly one"):
        TPMS(volume_fraction=0.3, fraction_gradient=(0.2, 0.4))
    with pytest.raises(ValueError, match="two positions"):
        TPMS(fraction_gradient=(0.2,))
    with pytest.raises(ValueError, match="fraction_gradient"):
        TPMS(fraction_gradient=(0.2, 1.2))
    with pytest.raises(ValueError, match="gradient_axis"):
        TPMS(fraction_gradient=(0.2, 0.4), gradient_axis=3)
    with pytest.raises(ValueError, match="variant"):
        TPMS(variant="skeleton", volume_fraction=0.3)


def test_graded_in_a_configuration(tmp_path):
    """A graded TPMS from a configuration, its surface written as STL."""
    config = {
        "model": {"type": "tpms", "surface": "schoen_frd", "variant": "sheet",
                  "fraction_gradient": [0.15, 0.35], "gradient_axis": 0},
        "domain": {"size": [4.0, 1.0, 1.0], "periodic": False},
        "voxels": {"shape": [64, 16, 16]},
        "outputs": {"directory": str(tmp_path), "name": "frd", "surface": ["stl"]},
    }  # fmt: skip
    outdir = pipeline.run(load_config(config))
    stl = list(outdir.rglob("frd*.stl"))
    assert stl and stl[0].stat().st_size > 1000


#: The area and the Euler characteristic of four surfaces in a cell of edge 1: integrals of
#: |grad phi| and of the Gaussian curvature over the surface.
_TUBES = {"gyroid": -8, "schwarz_p": -4, "schwarz_d": -16, "neovius": -16}


def _area(surface, n=160):
    """The area of the surface in the unit cell: the volume of the points within a few voxels of
    it, by a smooth weight of the first-order distance."""
    phi, grad = np.empty((n,) * 3), np.empty((n,) * 3)
    implicit.tpms_fields(implicit.SURFACES[surface], np.full(3, 2.0 * np.pi), np.zeros(3),
                         np.zeros(6), np.zeros(3), np.full(3, 1.0 / n),
                         np.array((n,) * 3), phi, grad)  # fmt: skip
    d, w = np.abs(phi) / np.maximum(grad, 1e-12), 2.0 / n
    return np.mean(np.where(d < w, (1.0 + np.cos(np.pi * d / w)) / 2.0, 0.0)) / w


@pytest.mark.parametrize("surface", list(_TUBES))
def test_wall_thickness_follows_the_tube_formula(surface):
    """The fraction of walls of constant thickness is the volume of a tube about the surface
    (Weyl 1939), ``S t + pi chi t^3 / 6``, until they touch; the thickness of a fraction is
    its inverse."""
    area, chi = _area(surface), _TUBES[surface]
    for t in (0.03, 0.06, 0.09):
        tube = area * t + np.pi * chi * t**3 / 6.0
        assert wall_fraction(surface, t) == pytest.approx(tube, rel=4e-3)
        assert thickness_of_fraction(surface, tube) == pytest.approx(t, rel=4e-3)
    # three cells of 6 mm: the lengths scale, the fraction does not
    assert wall_fraction(surface, 0.6, 6.0) == pytest.approx(wall_fraction(surface, 0.1))


def test_wall_thickness_of_printed_lattices():
    """The wall thicknesses that Khalil et al. (2026, table 1) drew for the relative densities
    of 20, 30, 40 and 50 % in cells of 6 mm."""
    drawn = {"gyroid": (0.390, 0.589, 0.795, 1.009), "schwarz_p": (0.513, 0.776, 1.049, 1.334),
             "schwarz_d": (0.315, 0.475, 0.641, 0.814),
             "neovius": (0.344, 0.521, 0.704, 0.901)}  # fmt: skip
    for surface, thicknesses in drawn.items():
        for f, t in zip((0.2, 0.3, 0.4, 0.5), thicknesses, strict=True):
            assert wall_fraction(surface, t, 6.0) == pytest.approx(f, abs=0.003), surface


@pytest.mark.parametrize("surface", SURFACES)
def test_wall_distance_is_a_distance(surface):
    """The level set of a wall of constant thickness is the distance to it: its gradient is of
    length one near the wall, its zero half the thickness away from the surface, on both
    sides; the voxels, the points and the fraction agree."""
    t = 0.04
    model = TPMS(surface=surface, variant="sheet", wall_thickness=t)
    micro = model.generate(mg.Domain.cube(1.0))
    img = micro.voxelize(shape=48)
    fraction = micro.voxelize(shape=48, supersampling=3).data.mean()
    assert fraction == pytest.approx(model.theory()["volume_fraction"], abs=0.002)
    assert np.array_equal(micro.level_set(shape=48).data <= 0, img.data == 1)
    rng = np.random.default_rng(1)
    pts = rng.random((4000, 3))
    d = micro.level_set_at(pts)
    near = np.abs(d) < 0.012
    assert near.sum() > 50
    h = 1e-5
    grad = np.stack([(micro.level_set_at(pts[near] + e) - micro.level_set_at(pts[near] - e))
                     / (2 * h) for e in h * np.eye(3)], axis=1)  # fmt: skip
    assert np.allclose(np.linalg.norm(grad, axis=1), 1.0, atol=1e-3)
    # down the normal by the distance: the boundary of the wall
    foot = pts[near] - d[near, None] * grad
    assert np.abs(micro.level_set_at(foot)).max() < 1e-4
    assert np.array_equal(micro.contains(pts), d <= 0)


def test_wall_thickness_around_a_cylinder_and_round_trip(tmp_path):
    """Cells wrapped around an axis keep the thickness of their walls where the sheet of a
    level thickens with the radius; the realization is written and read back; errors."""
    domain = mg.Domain(size=(6.0, 6.0, 1.0), periodic=False)
    micro = TPMS(surface="gyroid", variant="sheet", wall_thickness=0.1, cells_around=8)
    assert micro.theory() == {}
    micro = micro.generate(domain)
    pts = np.random.default_rng(2).uniform(domain.lower, domain.upper, (3000, 3))
    r = np.linalg.norm(pts[:, :2] - domain.center[:2], axis=1)
    d = micro.level_set_at(pts)
    near = (np.abs(d) < 0.02) & (r > 1.0) & (r < 2.9)
    h = 1e-5
    grad = np.stack([(micro.level_set_at(pts[near] + e) - micro.level_set_at(pts[near] - e))
                     / (2 * h) for e in h * np.eye(3)], axis=1)  # fmt: skip
    assert np.allclose(np.linalg.norm(grad, axis=1), 1.0, atol=5e-3)
    path = tmp_path / "walls.json"
    io.save_microstructure(micro, path)
    back = io.load_microstructure(path)
    assert back.wall_thickness == 0.1
    assert np.array_equal(back.voxelize(shape=(48, 48, 8)).data,
                          micro.voxelize(shape=(48, 48, 8)).data)  # fmt: skip
    for wrong in ({"variant": "network", "wall_thickness": 0.1},
                  {"variant": "sheet", "wall_thickness": 1.5},
                  {"variant": "sheet", "wall_thickness": -0.1}):  # fmt: skip
        with pytest.raises(ValueError, match="wall_thickness"):
            TPMS(**wrong)
    with pytest.raises(ValueError, match="exactly one"):
        TPMS(variant="sheet", wall_thickness=0.1, volume_fraction=0.2)
    with pytest.raises(ValueError, match="no level"):
        _ = TPMS(variant="sheet", wall_thickness=0.1).iso_level
