"""The image of a part of the box of a structure (a plane, a block, the slabs of a file) is that
part of the image of the whole, where the small cubes of ``test_phases_at.py`` do not tell: voxels
of other shapes, thick slabs of a field of long waves, the faces of a periodic box, cells
smoothed on their own lattice, a box of some nanometres."""

import numpy as np
import pytest
from scipy import ndimage

import morphogen as mg
from morphogen import io
from morphogen.io.dem import particle_spheres, sphere_surfaces
from morphogen.mesh.conforming import node_level_set
from morphogen.mesh.surface import SurfaceMesh
from morphogen.models import PrimitiveUnion, model_from_config
from morphogen.models.implicit import implicit_functions, phases_kept
from morphogen.models.mesh_particles import MeshParticles
from morphogen.primitives import Spheres
from test_models_base import CONFIGS

GYROID = {"type": "tpms", "surface": "gyroid", "cell_size": 4.0, "volume_fraction": 0.2}
SPHERES = {"type": "boolean_spheres", "radius": 0.5, "volume_fraction": 0.2}


def generate(model: dict, size: float = 8.0, periodic: bool = True):
    return model_from_config(model).generate(mg.Domain.cube(size, periodic=periodic), seed=1)


def image_and_files(micro, shape, folder, slabs) -> np.ndarray:
    """The image of a structure made at once, after its files written by slabs of so many layers."""
    whole = micro.voxelize(shape=shape).data
    for slab in slabs:
        file = io.voxelize_to_file(micro, folder / "slabs.xdmf", shape, slab=slab)
        np.testing.assert_array_equal(io.load_image(file).data, whole)
    return whole


@pytest.mark.parametrize("model", [
    {"type": "gaussian_excursion", "correlation_length": 1.5, "volume_fraction": 0.4},
    {"type": "gaussian_excursion", "correlation_length": 1.5, "phase_fractions": [0.3, 0.3]},
    {"type": "markov_jump_function", "phase_fractions": [0.6, 0.4], "correlation_length": 1.0},
])  # fmt: skip
def test_thick_slabs_of_a_periodic_field(model, tmp_path):
    """The Fourier transform that gives a periodic field on its box has the period of the grid: a
    slab of more than two voxels for each of the waves had a field of its own."""
    micro = generate(model)
    assert len(np.unique(image_and_files(micro, 32, tmp_path, (16, 24)))) > 1
    if "volume_fraction" not in model:
        return
    values, shape = node_level_set(micro, 8.0 / 32)  # (one node more than the box has cells)
    along = [np.linspace(0.0, 8.0, n + 1) for n in shape]
    nodes = np.stack(np.meshgrid(*along, indexing="ij"), axis=-1).reshape(-1, 3)
    np.testing.assert_allclose(values.ravel(), micro.level_set_at(nodes), atol=1e-5)


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("shape", [(25, 25, 5), (28, 28, 4), (8, 8, 40)])
def test_the_coat_of_flat_and_of_long_voxels(shape, periodic, tmp_path):
    """A plane of an image has the thickness of its voxels, be it four times their width or a
    quarter of it: it was taken for a plane without any, and given another."""
    micro = generate({"type": "coating", "model": GYROID, "thickness": 0.6}, periodic=periodic)
    whole = image_and_files(micro, shape, tmp_path, (1, 3))
    grid = micro.grid(shape=shape)
    for axis in range(3):
        for index in (0, shape[axis] // 2):
            plane = micro.voxelize(grid=grid.plane(axis, index)).data
            np.testing.assert_array_equal(plane, np.take(whole, [index], axis))
    # the voxels within the thickness of one of the solid, in three periods: from centre to centre,
    # less the half of a voxel along the line between them
    inner, mode = whole == 1, "wrap" if periodic else "constant"
    around = np.pad(inner, [(n, n) for n in shape], mode=mode)
    steps = np.stack(np.indices((9, 9, 9)), axis=-1) - 4
    length, voxels = (np.linalg.norm(n, axis=-1) for n in (steps * grid.spacing, steps))
    near = length * (1.0 - 0.5 / np.maximum(voxels, 1.0)) <= 0.6
    assert not near[[0, -1]].any() and not near[:, [0, -1]].any() and not near[..., [0, -1]].any()
    coat = ndimage.binary_dilation(around, near) & ~around
    np.testing.assert_array_equal(whole == 2, coat[tuple(slice(n, 2 * n) for n in shape)])
    assert np.mean(whole == 2) > 0.1


@pytest.mark.parametrize("side", ["outside", "inside"])
@pytest.mark.parametrize("thickness", [0.4, 0.2, 0.05])
def test_the_layer_of_a_sheet_thinner_than_its_pixels(thickness, side):
    """The thickness of a slab of one voxel is no resolution: the layer in its image is that of
    its function, measured between the pixels (half of the thickness was taken off, instead of
    half a pixel, and the coat was too thin by a third)."""
    cells = {"type": "voronoi", "n_cells": 12, "phase_fractions": [0.6, 0.4]}
    model = {"type": "coating", "model": cells, "thickness": 0.7, "side": side}
    if side == "inside":  # (the layer is what is deeper than the thickness: the core)
        model["core_phase"] = 2
    box = mg.Domain((8.0, 8.0, thickness), periodic=True)
    micro = model_from_config(model).generate(box, seed=3)
    grid = micro.grid(shape=(20, 20, 1))
    image = micro.voxelize(grid=grid).data
    for k in micro.implicit_phases():
        np.testing.assert_array_equal(micro.phase_level_set(k, grid=grid).data < 0, image == k)
    inner = np.tile(micro.inner.voxelize(grid=grid).data[:, :, 0] == 1, (3, 3))
    distance = ndimage.distance_transform_edt(inner == (side == "inside"), sampling=0.4) - 0.2
    near, own = distance[20:40, 20:40] <= 0.7, inner[20:40, 20:40]
    layer = near & ~own if side == "outside" else ~near & own
    np.testing.assert_array_equal(image[:, :, 0] == 2, layer)


@pytest.mark.parametrize("side", ["outside", "inside"])
@pytest.mark.parametrize("pixels", [3, 5])
def test_the_layer_of_one_voxel_through_a_thicker_sheet(pixels, side):
    """An image of one voxel through a box of a few pixels is the middle plane of that of cubes
    of the size of the pixels: the layer was measured in the plane alone as long as this voxel was
    not four times as long as the pixels (up to 11 % of the pixels were wrong)."""
    cells = {"type": "voronoi", "n_cells": 40, "phase_fractions": [0.6, 0.4]}
    model = {"type": "coating", "model": cells, "thickness": 0.7, "side": side}
    if side == "inside":
        model["core_phase"] = 2
    for periodic in (True, False):
        box = mg.Domain((8.0, 8.0, 0.4 * pixels), periodic=periodic)
        micro = model_from_config(model).generate(box, seed=3)
        cubes, one = micro.grid(shape=(20, 20, pixels)), micro.grid(shape=(20, 20, 1))
        middle, image = pixels // 2, micro.voxelize(grid=one).data
        np.testing.assert_array_equal(image[..., 0], micro.voxelize(grid=cubes).data[..., middle])
        for k in micro.implicit_phases():
            function = micro.phase_level_set(k, grid=one).data
            np.testing.assert_array_equal(function < 0, image == k)
            whole = micro.phase_level_set(k, grid=cubes).data
            np.testing.assert_allclose(function[..., 0], whole[..., middle], atol=1e-5)


LEAVES = {"type": "dead_leaves", "radius": 1.2, "phase_fractions": [0.5, 0.5]}
SPHEROIDS = {**LEAVES, "shape": "spheroid", "aspect_ratio": 2.0}


@pytest.mark.parametrize("model", [
    {"type": "transparent_dead_leaves", "radius": 1.2, "transparency": 0.4,
     "volume_fraction": 0.4},
    {**LEAVES, "rank": 2}, LEAVES, SPHEROIDS, {**SPHEROIDS, "rank": 2},
], ids=["transparent", "second", "first", "spheroids", "second-spheroids"])  # fmt: skip
@pytest.mark.parametrize("thickness", [2.0, 1.0, 0.5])
def test_leaves_wider_than_the_thickness_of_a_periodic_box(model, thickness, tmp_path):
    """Where every leaf counts (transparent ones, the second ones from the top), a leaf that is
    wider than its box is thick covers a voxel once, as in the whole image: once for each of its
    periodic images in a part (up to 42 % of the voxels of a block, 39 % of a section)."""
    box = mg.Domain((8.0, 8.0, thickness), periodic=True)
    micro = model_from_config(model).generate(box, seed=1)
    shape = (32, 32, 6)
    whole, grid = image_and_files(micro, shape, tmp_path, (1, 4)), micro.grid(shape=shape)
    assert 0.2 < np.mean(whole) < 0.8
    for first, end in ((0, 0, 2), (32, 32, 3)), ((3, 5, 1), (20, 9, 6)):
        block = tuple(map(slice, first, end))
        part = grid.part(first, end)
        np.testing.assert_array_equal(micro.voxelize(grid=part).data, whole[block])
        if "rank" not in model:  # (the second leaves are known by voxels alone)
            function = micro.level_set(grid=grid).data
            np.testing.assert_array_equal(function < 0, whole == 1)
            np.testing.assert_allclose(micro.level_set(grid=part).data, function[block], atol=1e-5)


@pytest.mark.parametrize("aspect", [1.0, 2.5, 0.4])
@pytest.mark.parametrize("rank", [1, 2])
@pytest.mark.parametrize("size", [(6.0, 6.0, 1.0), (2.0, 6.0, 6.0), (3.0, 3.0, 3.0)])
def test_every_image_of_a_leaf_covers(size, rank, aspect):
    """A spheroid wider than its periodic box covers a point by any of its images: the nearest one
    along each axis was alone in the image of the whole box and at points, and cut the leaves (in
    up to 14 % of the voxels, 27 % where the second leaf counts)."""
    shape = {} if aspect == 1.0 else {"shape": "spheroid", "aspect_ratio": aspect}
    model = {"type": "dead_leaves", "radius": 1.0, "phase_fractions": [0.5, 0.5], **shape}
    micro = model_from_config({**model, "rank": rank})
    micro = micro.generate(mg.Domain(size, periodic=True), seed=2)
    grid = micro.grid(voxel_size=0.33)
    points, lengths = grid.center_points(), np.array(size)
    around = np.ceil(2.5 / lengths + 0.5).astype(int)
    shifts = (np.stack(np.unravel_index(range(np.prod(2 * around + 1)), 2 * around + 1), axis=1)
              - around) * lengths  # fmt: skip
    count, seen = np.zeros(len(points), dtype=int), np.full(len(points), -1)
    for leaf, (centre, radius) in enumerate(zip(micro.centers, micro.radii, strict=True)):
        away = points[:, None] - centre - shifts[None]
        square = (away**2).sum(axis=-1) / radius**2
        if aspect != 1.0:
            along = (away @ micro.axes[leaf]) ** 2 / radius**2
            square += along * (1.0 / aspect**2 - 1.0)
        covered = (square <= 1.0).any(axis=1)
        count += covered
        seen[covered & (count == rank) & (seen < 0)] = leaf
    assert (seen >= 0).all()
    np.testing.assert_array_equal(micro.labels(grid=grid).data.ravel(), seen)
    np.testing.assert_array_equal(micro.leaf_of(points), seen)
    plane = micro.labels(grid=grid.plane(1, 2)).data
    np.testing.assert_array_equal(plane[:, 0], seen.reshape(grid.shape)[:, 2])
    if rank == 1:  # the functions of the phases: on the grid, in a plane, at points
        at = micro.phase_level_sets_at(points, 0.5)
        for k in micro.implicit_phases():
            whole = micro.phase_level_set(k, grid=grid).data
            np.testing.assert_array_equal(
                whole < 0, micro.leaf_phases[seen].reshape(grid.shape) == k
            )
            part = micro.phase_level_set(k, grid=grid.plane(1, 2)).data
            np.testing.assert_allclose(part[:, 0], whole[:, 2], atol=1e-5)
            np.testing.assert_array_equal(at[k] < 0, whole.ravel() < 0)
            if aspect == 1.0:
                np.testing.assert_allclose(at[k], np.clip(whole.ravel(), -0.5, 0.5), atol=1e-5)


@pytest.mark.parametrize("inner", [
    {"type": "random_laminate", "thickness": 0.5, "spacing": 1.0},
    {"type": "combination", "operation": "union", "models": [SPHERES, GYROID]},
    {"type": "boolean_polyhedra", "mean_volume": 0.5, "volume_fraction": 0.2},
], ids=lambda model: model["type"])  # fmt: skip
def test_a_coat_across_the_faces_of_a_periodic_box(inner, tmp_path):
    """Structures that are asked beyond the faces of their box, where they do not have the images
    that they have in it: the voxels around a slab are read at their places in the box."""
    micro = generate({"type": "coating", "model": inner, "thickness": 0.5})
    assert (image_and_files(micro, 24, tmp_path, (8, 1)) == 2).mean() > 0.1
    values, _ = node_level_set(micro, 8.0 / 24, 2)
    for axis in range(3):
        faces = np.take(values, 0, axis), np.take(values, -1, axis)
        np.testing.assert_allclose(*faces, atol=1e-6)


def test_the_cells_of_a_lattice_in_its_own_voxels(tmp_path):
    """Voxels of the size of the cells show the cells, in the image and in its parts (which had
    their smoothed boundaries); finer ones show these, in both."""
    micro = generate({"type": "cellular_automaton", "rule": "conserved", "volume_fraction": 0.4,
                      "steps": 3, "cell_size": 0.25, "smoothing": 1.0})  # fmt: skip
    whole = image_and_files(micro, 32, tmp_path, (16, 1))
    np.testing.assert_array_equal(whole, micro.phases)
    grid = micro.grid(shape=32).finer(2)
    fine = micro.voxelize(grid=grid).data
    assert np.mean(fine != np.kron(whole, np.ones((2, 2, 2)))) > 0.01
    block = micro.voxelize(grid=grid.part((5, 0, 7), (20, 64, 9))).data
    np.testing.assert_array_equal(block, fine[5:20, :, 7:9])


@pytest.mark.parametrize("size", [1.0, 1e-8])
def test_a_box_of_nanometres_in_metres(size, tmp_path):
    """A slab is a part of a box of ten nanometres as of one of a metre."""
    gyroid = {**GYROID, "cell_size": size / 2}
    for model in ({"type": "dead_leaves", "radius": size / 8, "phase_fractions": [0.5, 0.5]},
                  {"type": "coating", "model": gyroid, "thickness": 0.06 * size}):  # fmt: skip
        image_and_files(generate(model, size), 20, tmp_path, (5, 19))


@pytest.mark.parametrize("name", ["coextrusion", "osteons", "patchy_tiles"])
def test_the_functions_kept_are_those_of_the_same_grid(name):
    """A plane of flat voxels has their band, a grid one voxel thick at the same place that of its
    pixels: the functions kept for the grid last asked are not those of the other one."""
    params, periodic = CONFIGS[name]
    micro = generate({"type": name, **params}, periodic=periodic)
    grid = micro.grid(shape=(16, 16, 4))
    phase = micro.implicit_phases()[-1]
    whole = micro.phase_level_set(phase, grid=grid).data
    plane = grid.plane(2, 1)
    alone = micro.phase_level_set(phase, grid=mg.Grid(plane.domain, plane.shape)).data
    kept = micro.phase_level_set(phase, grid=plane).data
    np.testing.assert_allclose(kept, whole[:, :, 1:2], atol=1e-5)
    assert np.abs(alone).max() < np.abs(kept).max()


def _turn_a_phase(steel):
    steel.label_phase = np.where(np.asarray(steel.label_phase) == 1, 2, 1)


def _turn_a_phase_in_place(steel):
    steel.label_phase[:] = np.where(np.asarray(steel.label_phase) == 1, 2, 1)


def _add_a_particle(particles):
    ball = particles.surfaces[0]
    particles.surfaces.append(SurfaceMesh(ball.vertices - 3.0, ball.faces))


def _move_a_particle(particles):
    particles.surfaces[0].vertices[:] -= 2.0


def _turn_the_cells_under_a_coat(coat):
    coat.inner.cell_phases[:] = 1 - coat.inner.cell_phases


@pytest.mark.parametrize("change", [
    _turn_a_phase, _turn_a_phase_in_place, _add_a_particle, _move_a_particle,
    _turn_the_cells_under_a_coat,
])  # fmt: skip
def test_the_functions_are_those_of_the_structure_as_it_is(change):
    """The distances between voxels are those of the structure when they are asked, after a change
    of an array in place, of a list or of the structure inside another too."""
    if change in (_turn_a_phase, _turn_a_phase_in_place):
        params, periodic = CONFIGS["steel"]
        micro = generate({"type": "steel", **params}, periodic=periodic)
    elif change is _turn_the_cells_under_a_coat:
        cells = {"type": "voronoi", "n_cells": 30, "phase_fractions": [0.6, 0.4]}
        micro = generate({"type": "coating", "model": cells, "thickness": 0.5})
    else:
        ball = PrimitiveUnion(mg.Domain.cube(8.0), Spheres(np.full((1, 3), 5.0), np.array([1.5])))
        particles = sphere_surfaces(particle_spheres(ball), level=1)
        micro = MeshParticles(mg.Domain.cube(8.0), particles)
    grid = micro.grid(shape=16)
    before = micro.phase_level_set(1, grid=grid).data
    change(micro)
    after, image = micro.phase_level_set(1, grid=grid).data, micro.voxelize(grid=grid).data
    np.testing.assert_array_equal(after < 0, image == 1)
    assert np.any((before < 0) != (after < 0))


def test_the_phases_are_computed_once_for_functions_asked_together(monkeypatch):
    """The functions of steel are distances between its voxels: their phases are computed once for
    those of all its phases (:func:`implicit_functions`), again for another grid."""
    params, periodic = CONFIGS["steel"]
    steel, seen = generate({"type": "steel", **params}, periodic=periodic), []
    voxelize = steel.voxelize
    monkeypatch.setattr(
        steel, "voxelize", lambda grid: seen.append(grid.shape) or voxelize(grid=grid)
    )
    alone = {k: steel.phase_level_set(k, shape=16).data for k in steel.implicit_phases()}
    assert len(seen) == len(alone) > 1
    seen.clear()
    for name, image in implicit_functions(steel, 16):
        np.testing.assert_array_equal(image.data, alone[int(name.removeprefix("_phase"))])
    assert seen == [(16, 16, 16)]
    with phases_kept():
        for shape in (16, 12, 12):
            steel.phase_level_set(1, shape=shape)
    assert seen[1:] == [(16, 16, 16), (12, 12, 12)]


@pytest.mark.parametrize("model", [
    GYROID,
    {"type": "gaussian_excursion", "correlation_length": 1.5, "volume_fraction": 0.4,
     "anisotropy": [1.3, 1.0, 1.0]},
    {"type": "coating", "model": GYROID, "thickness": 0.6},
    SPHERES,
], ids=["gyroid", "stretched", "coat", "spheres"])  # fmt: skip
def test_the_partial_volumes_of_a_part(model):
    """The voxels cut in two along each axis, for the partial volume of phase 1 in each, are
    those of the whole image too."""
    micro = generate(model)
    grid = micro.grid(shape=(15, 20, 9))
    whole = micro.voxelize(grid=grid, supersampling=2).data
    assert len(np.unique(whole)) > 3
    for first, end in ((0, 0, 3), (15, 20, 4)), ((4, 0, 2), (11, 13, 9)), ((9, 0, 0), (15, 20, 9)):
        part = micro.voxelize(grid=grid.part(first, end), supersampling=2).data
        np.testing.assert_array_equal(part, whole[tuple(map(slice, first, end))])


@pytest.mark.parametrize("model", [
    {"type": "coating", "model": GYROID, "thickness": 0.6},
    {**SPHERES, "anisotropy": [1, 1, 2, 30, 20, 0]},
], ids=["coat", "turned"])  # fmt: skip
def test_the_partial_volumes_of_a_plane_without_thickness(model, monkeypatch):
    """The thickness of a plane is no resolution: cut in two voxels as the pixels are, that of a
    mesh (1e-4 of the size of the box) had the layers around it made of voxels as thin (a minute
    for 24 pixels)."""
    micro, sizes = generate(model, periodic=model["type"] == "coating"), []
    thin = mg.Domain((8.0, 8.0, 1e-3), origin=(0.0, 0.0, 3.0), periodic=False)
    made = micro._phases_on
    monkeypatch.setattr(micro, "_phases_on", lambda grid: sizes.append(grid.shape) or made(grid))
    share = micro.voxelize(grid=mg.Grid(thin, (24, 24, 1)), supersampling=2)
    assert sizes == [(48, 48, 1)] and share.name == "fraction"
    fine = micro.voxelize(grid=mg.Grid(thin, (48, 48, 1))).data[..., 0] == 1
    means = fine.reshape(24, 2, 24, 2).mean(axis=(1, 3))
    np.testing.assert_array_equal(share.data[..., 0], means.astype(np.float32))
    assert 0.0 < means.mean() < 1.0
    # a thickness of the size of the voxels is cut as they are
    thick = mg.Domain((8.0, 8.0, 0.25), origin=(0.0, 0.0, 3.0), periodic=False)
    micro.voxelize(grid=mg.Grid(thick, (24, 24, 1)), supersampling=2)
    assert (48, 48, 2) in sizes
