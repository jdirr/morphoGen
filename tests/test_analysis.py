"""Morphological measurements on synthetic images with known answers."""

import math

import numpy as np
import pytest
from scipy.spatial import cKDTree

import morphogen as mg
from morphogen import analysis
from morphogen.analysis.surface import DIRECTIONS_3, DIRECTIONS_13, crofton_weights


def _image(data, spacing=1.0, periodic=False):
    return mg.VoxelImage(np.asarray(data), spacing=spacing, periodic=periodic)


def test_fractions():
    data = np.zeros((4, 4, 4), np.uint8)
    data[:2] = 1
    data[0, 0, 0] = 2
    img = _image(data)
    assert analysis.volume_fraction(img, 1) == pytest.approx(31 / 64)
    assert analysis.phase_fractions(img) == pytest.approx({0: 0.5, 1: 31 / 64, 2: 1 / 64})
    frac = _image(np.full((3, 3, 3), 0.25, np.float32))
    assert analysis.volume_fraction(frac) == pytest.approx(0.25)
    assert analysis.volume_fraction(frac, 0) == pytest.approx(0.75)


def test_crofton_weights():
    for dirs in (DIRECTIONS_3, DIRECTIONS_13):
        w = crofton_weights(dirs)
        assert w.sum() == pytest.approx(1.0) and np.all(w > 0)
    np.testing.assert_allclose(crofton_weights(DIRECTIONS_3), 1 / 3)
    w = crofton_weights(DIRECTIONS_13)
    # symmetric weights: axes, face diagonals and body diagonals
    assert np.ptp(w[:3]) < 1e-12 and np.ptp(w[3:9]) < 1e-12 and np.ptp(w[9:]) < 1e-12
    # directions of one plane: their sectors of the circle, here on pixels of 1 x 2
    plane = [(1, 0, 0), (0, 1, 0), (1, 1, 0), (1, -1, 0)]
    a = math.atan(2.0) / math.pi
    np.testing.assert_allclose(crofton_weights(plane), 0.25, rtol=1e-12)
    np.testing.assert_allclose(crofton_weights(plane, (1, 2, 1)), [a, 0.5 - a, 0.25, 0.25])
    assert crofton_weights([(0, 0, 1)]).tolist() == [1.0]


def test_specific_surface_of_planes_and_spheres():
    # two planes normal to x in a periodic box of edge 32: S_V = 2 / 32
    data = np.zeros((32, 32, 32), np.uint8)
    data[8:24] = 1
    img = _image(data, periodic=True)
    # P_L(d) = |cos(d, x)| * 2 / 32 exactly; the weighted sum over directions approximates
    # the spherical mean of |cos| (1/2): about -7 % for planes, the worst anisotropy
    d = np.array(DIRECTIONS_13, float)
    cos = np.abs(d[:, 0]) / np.linalg.norm(d, axis=1)
    expected13 = 2 * np.sum(crofton_weights(DIRECTIONS_13) * cos) * 2 / 32
    assert analysis.specific_surface(img) == pytest.approx(expected13, rel=1e-12)
    assert expected13 == pytest.approx(2 / 32, rel=0.08)
    assert analysis.specific_surface(img, directions=3) == pytest.approx(2 / 32 * 2 / 3)
    # a large ball: S_V = 4 pi R^2 / V (periodic image: the test lines cover the whole box;
    # non-periodic estimates refer to the slightly smaller box spanned by voxel centres)
    n, r = 80, 25.0
    x = np.arange(n) + 0.5 - n / 2
    ball = (x[:, None, None] ** 2 + x[None, :, None] ** 2 + x[None, None, :] ** 2) <= r * r
    s = analysis.specific_surface(_image(ball.astype(np.uint8), spacing=0.1, periodic=True))
    assert s == pytest.approx(4 * math.pi * (r * 0.1) ** 2 / (n * 0.1) ** 3, rel=0.01)
    with pytest.raises(ValueError):
        analysis.specific_surface(_image(np.zeros((4, 4, 4), np.float32)))


def _reading(periodic):
    """``S_V / L_A`` and ``M_V / chi_A`` of the medium that an image one voxel thick stands for."""
    return (1.0, math.pi) if periodic else (4.0 / math.pi, 2.0 * math.pi)


def test_surface_of_images_one_voxel_thick():
    """A disc and a ring in an image one voxel thick along each axis, of square and of
    elongated pixels, thin and thick. In a box it is a section of an isotropic medium: ``S_V = 4
    L_A / π`` and ``M_V = 2 π χ_A``. Periodic, it repeats along its thickness, a cylinder and a
    tube: ``S_V = L_A``, ``M_V = π χ_A`` and ``χ_V = 0``. (1.6.0 gave 0.42 ``L_A`` in a box, as
    the lines across the thickness counted for nothing; in a periodic image 2 to 11 % less than
    ``L_A``, by the thickness, and a third less than ``π χ_A``.)"""
    side, radius = 32.0, 12.0
    for pixel in ((0.1, 0.1), (0.1, 0.16)):
        x, y = (h * (np.arange(round(side / h)) + 0.5) - 0.5 * side for h in pixel)
        r = np.hypot(x[:, None], y[None, :])
        for hole, pieces in ((0.0, 1), (5.0, 0)):  # a disc; a ring: one piece, one hole
            plane = ((r <= radius) & (r >= hole)).astype(np.uint8)
            length, chi = 2.0 * math.pi * (radius + hole) / side**2, pieces / side**2
            for axis, thickness in ((0, 0.1), (1, 0.02), (2, 0.3), (2, 5.0)):
                for periodic in (False, True):
                    image = _image(np.expand_dims(plane, axis), np.insert(pixel, axis, thickness),
                                   periodic)  # fmt: skip
                    walls, bend = _reading(periodic)
                    measured = analysis.minkowski(image)
                    surface = measured.specific_surface
                    assert surface == pytest.approx(walls * length, rel=0.01)
                    assert measured.mean_curvature == pytest.approx(bend * chi, rel=1e-12)
                    slab = 0.0 if periodic else chi / thickness  # no section gives it
                    assert measured.euler_density == pytest.approx(slab, rel=1e-12)
                    assert analysis.boundary_density(image) == surface
                    assert analysis.specific_surface(image, 0) == surface
                    axes = analysis.specific_surface(image, directions=3)  # the two of the plane
                    assert axes == pytest.approx(walls * length, rel=0.01)


def test_surface_of_walls_and_layers_one_voxel_thick():
    """Walls along the pixels of a planar cell, the worst case of the four directions of a
    plane: 5 % too low. Layers across a line of voxels: exact, one line crosses them all; in a
    box, twice their number per unit length (an isotropic medium). One voxel: no line."""
    band = np.zeros((32, 32, 1), np.uint8)
    band[8:24] = 1
    expected = 2 / 32 * math.pi / 8 * (1.0 + math.sqrt(2.0))
    wall = analysis.specific_surface(_image(band, periodic=True))
    assert wall == pytest.approx(expected, rel=1e-14)
    assert expected == pytest.approx(2 / 32, rel=0.055)
    line = np.reshape([0, 0, 1, 1, 1, 0, 1, 0], (1, 8, 1))
    for periodic, ratio, pairs in ((False, 2.0, 7), (True, 1.0, 8)):
        image = _image(line, (0.3, 0.5, 2.0), periodic)
        layers = analysis.specific_surface(image)
        assert layers == pytest.approx(ratio * 4 / (pairs * 0.5), rel=1e-14)
        assert analysis.specific_surface(_image(np.ones((1, 1, 1), np.uint8), 1.0, periodic)) == 0.0
    assert analysis.minkowski(image).mean_curvature == 0.0  # of flat walls


def test_measures_of_a_thin_image_against_those_of_its_plane():
    """Random sections of square pixels, through the measures of configurations: to rounding,
    ``S_V`` is 4 / π times the length of their boundaries per unit area in a box, as
    ``describe`` and ``parallel_sets`` read them, and this length in a periodic image; ``M_V``
    is 2 π, or π, times their Euler characteristic per unit area."""
    from morphogen.morphology.identification import (
        boundary_length_density,
        describe,
        euler_density_2d,
    )

    rng = np.random.default_rng(11)
    for shape, spacing in (((41, 30, 1), 1.0), ((48, 64, 1), (0.25, 0.25, 3.0))):
        for fraction in (0.05, 0.3, 0.6):
            data = (rng.random(shape) < fraction).astype(np.uint8)
            for periodic in (False, True):
                image = _image(data, spacing, periodic)
                length, chi = boundary_length_density(image), euler_density_2d(image)
                walls, bend = _reading(periodic)
                out = analysis.measure(image, ["specific_surface", "minkowski"])
                assert out["specific_surface"] == pytest.approx(walls * length, rel=1e-13)
                assert out["S_V"] == out["specific_surface"] == analysis.specific_surface(image)
                assert out["M_V"] == pytest.approx(bend * chi, rel=1e-13)
                assert out["V_V"] == data.mean()
                section = describe(image).specific_surface  # a section, whatever its faces
                assert section == pytest.approx(4.0 / math.pi * length, rel=1e-13)
                at = analysis.parallel_sets(image, radii=[0.0])
                assert at["specific_surface"][0] == pytest.approx(section, rel=1e-13)


def test_boundaries_of_planar_cells_one_voxel_thick():
    """The labels of 400 planar Poisson-Voronoi cells per unit area, whose boundaries have a
    length of ``2 √400``: the measure ``cells`` gives it of a periodic image, and 4 / π times
    it, the boundaries of the grains of an isotropic volume, in a box."""
    n, count = 512, 400
    x = (np.arange(n) + 0.5) / n
    pixels = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
    germs = np.random.default_rng(3).random((count, 2))
    cells = cKDTree(germs, boxsize=1.0).query(pixels)[1].reshape(n, n, 1)
    for periodic in (False, True):
        labels = _image(cells, 1.0 / n, periodic)
        density = analysis.measure(labels, ["cells"], labels=labels)["boundary_density"]
        expected = _reading(periodic)[0] * 2.0 * math.sqrt(count)
        assert density == pytest.approx(expected, rel=0.015)


def test_a_section_of_spheres_and_a_cell_of_parallel_fibres():
    """The two readings against closed forms. The sections of six realizations of Boolean
    spheres in their box give the surface and the mean curvature of the spheres (1.6.0: a
    surface of 0.24 for 0.75); a periodic cell of parallel fibres that do not touch gives their
    lateral surface, and ``π`` times their number per unit area."""
    side, n = 24.0, 128
    spheres = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3)
    box = mg.Domain([side, side, side / n], periodic=False)
    found = [
        analysis.minkowski(spheres.generate(box, seed=seed).voxelize(shape=(n, n, 1)))
        for seed in range(6)
    ]
    theory = spheres.theory()
    assert np.mean([m.specific_surface for m in found]) == pytest.approx(
        theory["specific_surface"], rel=0.05
    )
    assert np.mean([m.mean_curvature for m in found]) == pytest.approx(
        theory["mean_curvature_density"], rel=0.1
    )
    fibres = mg.models.LongFibers(radius=0.35, volume_fraction=0.3, min_gap=0.15)
    cell = mg.Domain([8.0, 8.0, 0.04], periodic=True)
    one = analysis.minkowski(fibres.generate(cell, seed=0).voxelize(shape=(200, 200, 1)))
    theory = fibres.theory(cell)
    assert one.specific_surface == pytest.approx(theory["specific_surface"], rel=0.01)
    assert one.mean_curvature == pytest.approx(math.pi * theory["intensity"], rel=0.01)


def test_covariance_estimators():
    rng = np.random.default_rng(0)
    data = (rng.random((40, 30, 20)) < 0.3).astype(np.uint8)  # white noise: C(h) = p^2, h > 0
    for periodic in (True, False):
        cov = analysis.covariance(_image(data, periodic=periodic), max_lag=6)
        p = data.mean()
        for axis in "xyz":
            assert cov.values[axis][0] == pytest.approx(p)
            np.testing.assert_allclose(cov.values[axis][1:], p * p, atol=0.01)
    # exact values on a periodic stripe pattern along x (period 4: 1 1 0 0)
    stripes = np.zeros((8, 4, 4), np.uint8)
    stripes[0::4] = stripes[1::4] = 1
    cov = analysis.covariance(_image(stripes, periodic=True), max_lag=4)
    np.testing.assert_allclose(cov.values["x"], [0.5, 0.25, 0.0, 0.25, 0.5])
    np.testing.assert_allclose(cov.values["y"], 0.5)
    cmap = analysis.covariance_map(_image(stripes, periodic=True))
    assert cmap[4, 2, 2] == pytest.approx(0.5) and cmap[6, 2, 2] == pytest.approx(0.0)


def test_connected_components_and_percolation():
    data = np.zeros((10, 10, 10), np.uint8)
    data[1:3, 1:3, 1:3] = 1  # isolated cube
    data[:, 5, 5] = 1  # rod along x touching both faces
    img = _image(data)
    comp = analysis.connected_components(img)
    assert comp.n_components == 2
    assert comp.percolating == {"x": True, "y": False, "z": False}
    assert comp.spanning_fraction == pytest.approx(10 / 18)
    # a cluster crossing the periodic boundary counts once
    data = np.zeros((10, 10, 10), np.uint8)
    data[0:2, 3, 3] = data[8:10, 3, 3] = 1
    assert analysis.connected_components(_image(data, periodic=True)).n_components == 1
    assert analysis.connected_components(_image(data, periodic=False)).n_components == 2
    # 26-connectivity joins diagonal neighbours
    diag = np.zeros((4, 4, 4), np.uint8)
    diag[0, 0, 0] = diag[1, 1, 1] = 1
    assert analysis.connected_components(_image(diag), connectivity=26).n_components == 1
    assert analysis.connected_components(_image(diag), connectivity=6).n_components == 2


def test_cell_statistics():
    labels = np.zeros((4, 2, 2), np.int32)
    labels[2:] = 1
    labels[3, 1, 1] = 2
    img = _image(labels, spacing=0.5)
    np.testing.assert_allclose(analysis.cell_volumes(img), np.array([8, 7, 1]) * 0.125)
    pairs = analysis.cell_adjacency(img).tolist()
    assert pairs == [[0, 1], [1, 2]]
    assert analysis.cell_neighbors(img).tolist() == [1, 2, 1]
    periodic = _image(labels, periodic=True)
    assert analysis.cell_adjacency(periodic).tolist() == [[0, 1], [0, 2], [1, 2]]
    # negative labels (no cell, e.g. an untransformed matrix) are ignored
    labels[0] = -1
    img = _image(labels)
    np.testing.assert_allclose(analysis.cell_volumes(img), [4, 7, 1])
    assert analysis.cell_adjacency(img).tolist() == [[0, 1], [1, 2]]
    assert analysis.cell_neighbors(_image(np.full((2, 2, 2), -1))).tolist() == []


def _sierpinski_carpet(level):
    carpet = np.ones((1, 1), dtype=np.uint8)
    for _ in range(level):
        empty = np.zeros_like(carpet)
        carpet = np.block(
            [[carpet, carpet, carpet], [carpet, empty, carpet], [carpet, carpet, carpet]]
        )
    return carpet[:, :, None]


def test_box_counting_dimension():
    cube = np.ones((32, 32, 32), dtype=np.uint8)
    assert analysis.box_dimension(cube) == pytest.approx(3.0)
    plane = np.zeros((32, 32, 32), dtype=np.uint8)
    plane[:, :, 7] = 1
    assert analysis.box_dimension(plane) == pytest.approx(2.0)
    line = np.zeros((32, 32, 32), dtype=np.uint8)
    line[3, 5, :] = 1
    assert analysis.box_dimension(_image(line)) == pytest.approx(1.0)
    carpet = _sierpinski_carpet(4)  # 81 x 81: D = log 8 / log 3 exactly with sizes 3^k
    out = analysis.box_counting(carpet, sizes=[1, 3, 9, 27])
    assert out["counts"] == [8**4, 8**3, 8**2, 8]
    assert out["dimension"] == pytest.approx(math.log(8) / math.log(3))
    out = analysis.measure(_image(cube), ["fractal_dimension"])
    assert out == {"box_dimension": pytest.approx(3.0)}
    with pytest.raises(ValueError, match="exceed"):
        analysis.box_counting(cube, sizes=[1, 64])


def test_measure_registry():
    micro = mg.models.BooleanSpheres(radius=1.0, volume_fraction=0.3).generate(
        mg.Domain.cube(8.0), seed=1
    )
    img = micro.voxelize(shape=40)
    out = analysis.measure(
        img, ["volume_fraction", "specific_surface", "connectivity", "phase_fractions"]
    )
    assert {
        "volume_fraction",
        "specific_surface",
        "n_components",
        "percolates_x",
        "fraction_0",
        "fraction_1",
    } <= set(out)
    with pytest.raises(ValueError, match="unknown measure"):
        analysis.measure(img, ["porosity"])
    with pytest.raises(ValueError, match="tessellation"):
        analysis.measure(img, ["cells"])
