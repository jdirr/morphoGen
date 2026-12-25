"""Nested models: Cox spheres, coatings and hollow members, hierarchical lattices of
tubes, fractal sponges and nested combinations."""

import dataclasses
import itertools
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen._utils import warn_once
from morphogen.analysis.fractal import box_counting
from morphogen.models.hierarchical import FCC_NODES, frame

CUBE = mg.Domain.cube(1.0, periodic=True)


def test_cox_spheres():
    """Germs in the aggregates only, as many as a Poisson process of their intensity in
    the aggregates realized; the fraction of a Cox Boolean model of small spheres."""
    aggregates = {"type": "boolean_spheres", "radius": 0.15, "volume_fraction": 0.3}
    model = mg.models.CoxSpheres(aggregates=aggregates, radius=0.01, local_fraction=0.25)
    domain = mg.Domain.cube(1.5, periodic=True)
    micro = model.generate(domain, seed=4)
    centers = micro.spheres.centers
    assert micro.aggregates.contains(centers).all()
    grid = micro.grid((150,) * 3)
    inside = micro.aggregates.voxelize(grid=grid).data == 1
    p = inside.mean()
    theta_in, theta_out = model.intensities
    assert theta_out == 0.0
    expected = theta_in * p * domain.volume
    assert abs(len(centers) - expected) < 4.0 * math.sqrt(expected)
    q = math.exp(-theta_in * model.mean_volume)
    measured = (micro.voxelize(grid=grid).data == 1).mean()
    assert measured == pytest.approx(p * (1.0 - q), rel=0.05)
    t = model.theory()
    assert t["aggregate_fraction"] == pytest.approx(0.3) and t["volume_fraction"] == pytest.approx(
        0.3 * 0.25
    )
    # the aggregates as a phase of their own, around the spheres
    model = mg.models.CoxSpheres(
        aggregates=aggregates, radius=0.02, local_fraction=0.2, aggregate_phase=3
    )
    assert not model.has_level_set and model.active_phases()[3].startswith("aggregates")
    micro = model.generate(CUBE, seed=1)
    img = micro.voxelize((64,) * 3).data
    agg = micro.aggregates.voxelize((64,) * 3).data == 1
    assert set(np.unique(img)) == {0, 1, 3} and np.all(agg[img == 3]) and not agg[img == 0].any()
    back = mg.models.Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize((32,) * 3).data, micro.voxelize((32,) * 3).data)


def test_hardcore_and_nested_cox_spheres():
    """Hard-core spheres among the germs: no overlap, the local fraction in the
    aggregates; Cox spheres in Cox spheres (three scales)."""
    model = mg.models.CoxSpheres(
        aggregates={"type": "hardcore_spheres", "radius": 0.2, "volume_fraction": 0.25},
        radius=0.03,
        local_fraction=0.2,
        hardcore=True,
        min_gap=0.002,
    )
    micro = model.generate(CUBE, seed=2)
    s = micro.spheres
    assert micro.aggregates.contains(s.centers).all()
    d = s.centers[:, None, :] - s.centers[None, :, :]
    d -= np.rint(d)  # periodic
    dist = np.linalg.norm(d, axis=-1) + np.eye(len(s.centers)) * 10
    assert np.all(dist >= s.radii[:, None] + s.radii[None, :] + 0.002 - 1e-12)
    agg = micro.aggregates.voxelize((96,) * 3).data == 1
    volume = 4.0 / 3.0 * math.pi * np.sum(s.radii**3)
    assert volume / (agg.mean() * CUBE.volume) == pytest.approx(0.2, rel=0.05)
    with pytest.raises(ValueError, match="local_fraction"):
        mg.models.CoxSpheres(aggregates=model.aggregates, intensity=10.0, hardcore=True)
    deep = mg.models.CoxSpheres(
        aggregates={
            "type": "cox_spheres",
            "aggregates": {"type": "boolean_spheres", "radius": 0.25, "volume_fraction": 0.3},
            "radius": 0.06,
            "local_fraction": 0.5,
        },
        radius=0.01,
        local_fraction=0.3,
    )
    micro = deep.generate(CUBE, seed=1)
    assert micro.aggregates.aggregates.contains(micro.aggregates.spheres.centers).all()
    assert micro.aggregates.contains(micro.spheres.centers).all()
    with pytest.raises(ValueError, match="exactly one"):
        mg.models.CoxSpheres(aggregates=deep.aggregates)


def test_coatings_and_shells():
    """Coating of Boolean spheres: the dilated Boolean model; hollow spheres: exact
    shells; shells of other structures from the distance transform."""
    base = mg.models.BooleanSpheres(radius=0.05, volume_fraction=0.2)
    model = mg.models.Coating(model=base, thickness=0.015)
    micro = model.generate(CUBE, seed=3)
    img = micro.voxelize((128,) * 3).data
    t = model.theory()
    assert (img == 2).mean() == pytest.approx(t["coating_fraction"], rel=0.06)
    assert np.array_equal(img == 1, micro.inner.voxelize((128,) * 3).data == 1)
    assert not model.has_level_set and model.active_phases()[2] == "coating"
    hollow = mg.models.Coating(
        model={"type": "hardcore_spheres", "radius": 0.1, "volume_fraction": 0.15},
        thickness=0.03,
        side="inside",
    )
    assert hollow.has_level_set
    micro = hollow.generate(CUBE, seed=1)
    img = micro.voxelize((96,) * 3)
    n = len(micro.inner.spheres)
    exact = n * 4.0 / 3.0 * math.pi * (0.1**3 - 0.07**3)
    assert img.data.mean() == pytest.approx(exact, rel=0.03)
    points = img.grid().center_points()
    assert np.array_equal(micro.contains(points).reshape(img.shape), img.data == 1)
    ls = micro.level_set(grid=img.grid()).data
    assert np.mean((ls < 0) == (img.data == 1)) > 0.99
    filled = mg.models.Coating(model=hollow.model, thickness=0.03, side="inside", core_phase=2)
    img = filled.generate(CUBE, seed=1).voxelize((48,) * 3).data
    assert set(np.unique(img)) == {0, 1, 2}
    gyroid = mg.models.TPMS(surface="gyroid", cell_size=1.0, volume_fraction=0.5)
    shell = mg.models.Coating(model=gyroid, thickness=0.04, side="inside")
    fraction = shell.generate(CUBE, seed=0).voxelize((96,) * 3).data.mean()
    surface = mg.analysis.measure(gyroid.generate(CUBE).voxelize((96,) * 3), ["specific_surface"])
    assert fraction == pytest.approx(surface["specific_surface"] * 0.04, rel=0.15)
    for bad, match in (
        ({"thickness": 0.0}, "thickness"),
        ({"side": "around"}, "side"),
        ({"phase": 1}, "phase"),
        ({"core_phase": 1}, "core_phase"),
    ):
        with pytest.raises(ValueError, match=match):
            mg.models.Coating(**{"model": base, "thickness": 0.01, **bad})


LEAVES = {"type": "dead_leaves", "radius": 1.0, "phase_fractions": [0.3, 0.3, 0.4]}
CELLS = {"type": "voronoi", "intensity": 0.12, "phase_fractions": [0.3, 0.3, 0.4]}
CLUSTERS = {
    "type": "cox_spheres", "radius": 0.5, "local_fraction": 0.3, "aggregate_phase": 2,
    "aggregates": {"type": "boolean_spheres", "radius": 1.6, "volume_fraction": 0.4},
}  # fmt: skip
#: The same in aggregates that have no functions at points
MOSAICS = [{"type": "voronoi", "intensity": 0.05}, {"type": "voronoi", "intensity": 0.03}]
IN_SUPERPOSED = {
    **CLUSTERS, "aggregates": {"type": "superposed_tessellation", "components": MOSAICS},
}  # fmt: skip


@pytest.mark.parametrize("inner", [LEAVES, CELLS, CLUSTERS], ids=lambda c: c["type"])
@pytest.mark.parametrize("layer", [
    {"type": "coating", "phase": 3},
    {"type": "coating", "side": "inside", "core_phase": 3},
    {"type": "coating", "side": "inside"},
    {"type": "hierarchical_mosaic", "law": {"type": "uniform", "low": 0.1, "high": 0.3}},
], ids=["coating", "filled", "hollow", "mosaic"])  # fmt: skip
def test_the_phases_of_the_structure_inside(layer, inner):
    """A coating, a shell or a mosaic of a structure of three phases: they are all in its
    lists, each with a function of the sign of its voxels, and the layer changes the phase
    0 or the phase 1 alone."""
    if layer["type"] == "coating":
        config = {**layer, "model": inner, "thickness": 0.3}
    else:
        parameter = {"dead_leaves": "radius", "voronoi": "intensity"}.get(inner["type"])
        tessellation = {"type": "stit_tessellation", "surface_density": 0.2}
        config = {**layer, "inner": inner, "tessellation": tessellation,
                  "parameter": parameter or "local_fraction"}  # fmt: skip
        if parameter == "radius":
            config["law"] = {"type": "uniform", "low": 0.8, "high": 1.2}
    model = mg.models.model_from_config(config)
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    image = micro.voxelize(16)
    present = {int(k) for k in np.unique(image.data)}
    assert 2 in present and present <= set(micro.implicit_phases())
    assert set(micro.implicit_phases()) <= set(model.active_phases())
    for k in micro.implicit_phases():
        function = micro.phase_level_set(k, 16).data
        assert np.array_equal(function < 0, image.data == k)
    if layer["type"] == "coating":
        kept = micro.inner.voxelize(16).data
        changed = image.data != kept
        assert set(np.unique(kept[changed])) == {0 if model.side == "outside" else 1}
        assert changed.any() and not (changed & (image.data == 2)).any()
    else:
        assert np.array_equal(micro.phases_at(image.grid().center_points()), image.data.ravel())


def test_the_cells_of_a_mosaic_read_in_images():
    """Cells filled with coated gyroids: the gyroids are known at points; the layers, made by
    distances between voxels, are read in images of the blocks that hold the cells, of one
    spacing whatever their number (128 voxels per edge for each of 263 cells took 45 s)."""
    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 4.0, "volume_fraction": 0.3}
    model = mg.models.model_from_config({
        "type": "hierarchical_mosaic", "parameter": "thickness",
        "tessellation": {"type": "stit_tessellation", "surface_density": 0.6},
        "inner": {"type": "coating", "model": gyroid, "thickness": 0.2},
        "law": {"type": "uniform", "low": 0.3, "high": 0.5}})  # fmt: skip
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    grid = mg.Grid.for_domain(micro.domain, shape=24)
    image, points = micro.voxelize(grid=grid).data.ravel(), grid.center_points()
    cells = micro.labels(grid=grid).data.ravel()
    assert micro.pointwise and set(np.unique(image)) == {0, 1, 2}
    read, changed = 0, 0
    for c in np.unique(cells):
        inner, at = micro.inner[c], cells == c
        np.testing.assert_array_equal(image[at] == 1, inner.contains(points[at]))
        ((spacing, voxels),) = inner.__dict__["_lookup_voxels"].items()
        assert spacing == 8.0 / 128
        read += voxels
        changed += np.count_nonzero(inner.phases_at(points[at]) != image[at])
    assert micro.n_cells > 20 and read < 4 * 128**3 and changed < 0.02 * image.size
    # the function of the gyroids is theirs, those of the others are interpolated in the images
    np.testing.assert_array_equal(micro.level_set(grid=grid).data.ravel() < 0, image == 1)
    functions = [micro.phase_level_set(phase, grid=grid).data.ravel() for phase in (0, 1, 2)]
    for phase in (0, 1):
        np.testing.assert_array_equal(functions[phase] < 0, image == phase)
    differ = (functions[2] < 0) != (image == 2)  # (at less than a voxel of the gyroid)
    assert 0 < np.mean(differ) < 0.03 and np.abs(functions[2][differ]).max() < 8.0 / 24
    # the thickness of a section is not the size of its voxels
    flat = mg.Grid(mg.Domain((8.0, 8.0, 1e-4), periodic=False), (24, 24, 1))
    assert set(np.unique(micro.voxelize(grid=flat).data)) == {0, 1, 2}


def test_the_function_of_a_phase_takes_no_more_than_it_needs(monkeypatch):
    """The function of the phase 1 of a coat or of a shell is that of a distance, and each of
    the other phases takes its own alone: neither those of the others (which made the cost of
    all the phases grow as the square of their number) nor what aggregates without functions
    at points do not have."""
    micro = mg.models.model_from_config(IN_SUPERPOSED).generate(mg.Domain.cube(8.0), seed=1)
    kind, asked = type(micro.aggregates), []
    level_set = kind.level_set
    monkeypatch.setattr(kind, "level_set", lambda *a, **k: asked.append(1) or level_set(*a, **k))
    grid = mg.Grid.for_domain(micro.domain, shape=16)
    points = grid.center_points()
    for side, own in (("outside", 3), ("inside", 3), ("inside", 0)):
        model = mg.models.Coating(model=micro.model, thickness=0.2, side=side, phase=3,
                                  core_phase=own)  # fmt: skip
        coat, counts = model.generate(micro.domain, seed=1), {}
        image = coat.voxelize(grid=grid).data
        for k in coat.implicit_phases():
            asked.clear()
            assert np.array_equal(coat.phase_level_set(k, grid=grid).data < 0, image == k)
            counts[k] = len(asked)
        assert counts == {0: 1, 1: 0, 2: 1} | ({3: int(side == "outside")} if own else {})
        found = coat.level_set_at(points, 0.4)
        assert np.array_equal(found < 0, image.ravel() == 1)
        with pytest.raises(NotImplementedError, match="point-wise level set"):
            coat.phase_level_sets_at(points)


@pytest.mark.parametrize("thickness", [0.22, 0.3])
@pytest.mark.parametrize("model", [
    {"type": "voronoi", "n_cells": 30, "phase_fractions": [0.7, 0.3]},
    {"type": "tpms", "surface": "gyroid", "cell_size": 4.0, "volume_fraction": 0.2},
], ids=lambda model: model["type"])  # fmt: skip
def test_a_coat_in_voxels_longer_than_wide(model, thickness):
    """The coat of a structure known by its voxels has its thickness whatever their shape: that
    around a voxel is always the same, half a voxel being counted along the line to its centre, and
    the coat of the structure is made of those of its voxels, without a hole beside one of them
    (half the shortest side was taken off: a coat thinner than the longest one lost up to three
    quarters)."""
    model = {"type": "coating", "model": model, "thickness": thickness}
    micro, shares = mg.models.model_from_config(model).generate(mg.Domain.cube(8.0), seed=1), []
    for shape in ((20, 20, 20), (20, 20, 40), (80, 20, 20), (40, 40, 20), (20, 40, 80)):
        image, h = micro.voxelize(shape=shape).data, 8.0 / np.array(shape)
        inner, coat = image == 1, np.zeros(shape, dtype=bool)
        reach = np.ceil((thickness + 0.5 * h.max()) / h).astype(int)
        for step in np.ndindex(*(2 * reach + 1)):
            length, voxels = (np.linalg.norm((step - reach) * a) for a in (h, 1.0))
            if voxels > 0 and length * (1.0 - 0.5 / voxels) <= thickness + 1e-7:
                coat |= np.roll(inner, step - reach, axis=(0, 1, 2))
        np.testing.assert_array_equal(image == 2, coat & ~inner)
        for k in (0, 1, 2):
            np.testing.assert_array_equal(micro.phase_level_set(k, shape).data < 0, image == k)
        shares.append(np.mean(image == 2))
    fine = np.mean(micro.voxelize(shape=160).data == 2)
    assert shares == pytest.approx([fine] * 5, rel=0.35)  # (0.4 is the side of some voxels)


@pytest.mark.parametrize("side", ["outside", "inside"])
def test_a_layer_that_no_voxel_holds_is_told(side, caplog):
    """Thinner than half a voxel, around a structure known by its voxels: the coat, or the whole
    shell, is not in the image. Spheres are coated exactly, whatever the voxels. One as thick as
    half a voxel, to the round-off, is there."""
    warn_once.cache_clear()
    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 0.5, "volume_fraction": 0.4}
    spheres = {"type": "boolean_spheres", "radius": 0.1, "volume_fraction": 0.3}
    box, phase = mg.Domain.cube(1.0, periodic=True), 2 if side == "outside" else 1
    for inner, told in ((spheres, False), (gyroid, True)):
        coated = mg.models.Coating(model=inner, thickness=0.02, side=side).generate(box, seed=1)
        assert np.any(coated.voxelize(26).data == phase) and not caplog.text
        for _ in range(2):
            assert np.any(coated.voxelize(20).data == phase) != told
        assert caplog.text.count("give voxels 1.3 times smaller") == told
    caplog.clear()
    for n in (6, 7, 11, 13, 14, 19, 22, 23):
        coat = mg.models.Coating(model=gyroid, thickness=0.5 * (1.0 / n), side=side)
        assert np.any(coat.generate(box, seed=1).voxelize(n).data == phase)
        thick = mg.models.Coating(model=gyroid, thickness=1.0 / (2.0 * n) - 1e-17, side=side)
        assert np.any(thick.generate(box, seed=1).voxelize(n).data == phase)
    assert not caplog.text


@pytest.mark.parametrize("side", ["outside", "inside"])
@pytest.mark.parametrize(("shape", "size", "thickness"), [
    ((10, 15, 12), (7.0, 10.5, 8.4), 1.05), ((20, 20, 20), (4.0,) * 3, 0.3),
    ((10, 10, 20), (4.0,) * 3, 0.6),
])  # fmt: skip
def test_a_layer_as_thick_as_some_half_voxels(shape, size, thickness, side):
    """The voxels just at the thickness of a layer are all in it, for its functions too: rounding
    put a part of them out of it (those along the axis of 12 voxels, for 1.05 in cubes of 0.7)."""
    cells, images = {"type": "voronoi", "n_cells": 12, "phase_fractions": [0.6, 0.4]}, []
    for t in (thickness, thickness * (1 + 1e-5), thickness * (1 - 1e-5)):
        model = mg.models.Coating(model=cells, thickness=t, side=side, core_phase=2)
        micro = model.generate(mg.Domain(size), seed=1)
        images.append(micro.voxelize(shape=shape).data)
        for k in micro.implicit_phases():
            function = micro.phase_level_set(k, shape).data
            np.testing.assert_array_equal(function < 0, images[-1] == k)
    np.testing.assert_array_equal(images[0], images[1])
    assert (images[0] != images[2]).any()


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("side", ["outside", "inside"])
def test_the_layer_around_points_is_made_alone(side, periodic, monkeypatch):
    """The layer of a gyroid, made by distances between voxels: that of a section or of a
    corner is computed on the voxels around them, and is that of the whole image (which a
    fine section of a mosaic made for each of its cells: 3 GB each at 512 pixels)."""
    from morphogen.models import nested

    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 4.0, "volume_fraction": 0.4}
    model = mg.models.Coating(model=gyroid, thickness=0.3, side=side, core_phase=3)
    micro = model.generate(mg.Domain.cube(8.0, periodic=periodic), seed=1)
    image, computed = micro.voxelize(shape=64), []
    assert set(np.unique(image.data)) == {0, 1, 2 if side == "outside" else 3}
    monkeypatch.setattr(nested, "_SLAB", 1)  # by slabs as thin as can be
    assert np.array_equal(micro.voxelize(shape=64).data, image.data)

    def distance(mask, *args):
        computed.append(mask.size)
        return distance_outside(mask, *args)

    distance_outside = nested.distance_outside
    monkeypatch.setattr(nested, "distance_outside", distance)
    x, y, z = (image.grid().centers(a) for a in range(3))
    for part in (np.s_[:, :, 5:6], np.s_[:5, -4:, 30:33]):
        points = np.stack(np.meshgrid(x[part[0]], y[part[1]], z[part[2]], indexing="ij"), axis=-1)
        found = micro.phases_at(points.reshape(-1, 3), spacing=8.0 / 64)
        assert np.array_equal(found, image.data[part].ravel())
    assert 0 < sum(computed) < 0.8 * 64**3 and "_lookup_images" not in vars(micro)
    for k in range(64):  # the whole image, kept, as soon as it costs less than its parts
        points = np.stack(np.meshgrid(x, y, z[k], indexing="ij"), axis=-1).reshape(-1, 3)
        found = micro.phases_at(points, spacing=8.0 / 64)
        assert np.array_equal(found, image.data[:, :, k].ravel())
    assert sum(computed) < 5 * 64**3 and list(vars(micro)["_lookup_images"]) == [8.0 / 64]


@pytest.mark.parametrize("side", ["outside", "inside"])
def test_a_thin_layer_at_points(side):
    """At points, a layer thinner than the voxels in which it is read has the volume of its
    thickness times the surface that it covers, alone and in a level of a hierarchy; at the
    centres of the voxels, it is that of the image."""
    gyroid = {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.3}
    box = mg.Domain.cube(1.0, periodic=True)
    surface, points = 2.88, np.random.default_rng(0).random((400000, 3))  # (from its equation)
    layer = 2 if side == "outside" else 1
    for thickness in (0.0005, 0.002, 0.004):  # in voxels of 0.0078
        coat = {"type": "coating", "model": gyroid, "thickness": thickness, "side": side}
        levels = {"type": "hierarchy", "models": [{**gyroid, "volume_fraction": 0.5}, coat],
                  "cells": [1.0], "scales": [0.5], "texture": 128}  # fmt: skip
        for model, share in ((coat, 1.0), (levels, 0.5)):
            micro = mg.models.model_from_config(model).generate(box, seed=1)
            found = np.mean(micro.phases_at(points) == layer) / share
            assert found == pytest.approx(surface * thickness, rel=0.3)
    for shape in (24, 40):
        grid = mg.Grid.for_domain(box, shape=shape)
        micro = mg.models.model_from_config({**coat, "thickness": 0.03}).generate(box, seed=1)
        found = micro.phases_at(grid.center_points(), spacing=1.0 / shape)
        np.testing.assert_array_equal(found, micro.voxelize(grid=grid).data.ravel())


@pytest.mark.parametrize("model", [
    {"type": "coating", "model": {"type": "tpms", "surface": "gyroid", "cell_size": 4.0,
                                  "volume_fraction": 0.3}, "thickness": 0.3},
    {"type": "fractal_sponge"},
], ids=lambda model: model["type"])  # fmt: skip
def test_any_number_of_samples(model):
    """The partial volume of the phase 1 in a voxel, from as many samples as wanted."""
    micro = mg.models.model_from_config(model).generate(mg.Domain.cube(8.0), seed=1)
    fine = micro.voxelize(shape=56).data.reshape(8, 7, 8, 7, 8, 7)
    partial = micro.voxelize(shape=8, supersampling=7).data
    np.testing.assert_allclose(partial, (fine == 1).mean(axis=(1, 3, 5)), atol=1e-6)


@pytest.mark.parametrize("model", [
    {"type": "voronoi", "n_cells": 30, "phase_fractions": [0.0, 0.6, 0.4]},
    {"type": "harmonic", "particle_diameter": {"type": "lognormal", "mean": 2.5, "std": 0.3},
     "shell_fraction": 0.35, "fine_grain_size": 0.5, "coarse_grain_size": 1.2},
], ids=lambda model: model["type"])  # fmt: skip
def test_the_shell_of_a_structure_without_phase_0(model):
    """A filled shell has the phase 0 only if its structure has it (it was announced, wanted a
    material and stopped the surfaces); a hollow one has it in its core."""
    domain = mg.Domain.cube(8.0)
    for core in (0, 3):
        shell = mg.models.Coating(model=model, thickness=0.3, side="inside", core_phase=core)
        micro = shell.generate(domain, seed=1)
        image = micro.voxelize(shape=24).data
        held = [int(k) for k in np.unique(image)]
        assert held == [1, 2, 3] if core else held == [0, 1, 2]
        assert micro.implicit_phases() == sorted(shell.active_phases()) == held
        for k in held:
            assert np.array_equal(micro.phase_level_set(k, shape=24).data < 0, image == k)


@pytest.mark.parametrize("option, side", [("phase", "outside"), ("core_phase", "inside")])
def test_a_layer_saved_in_a_phase_of_the_model_is_read_again(option, side):
    """A structure saved before its model was refused is still read, without this model and
    with a warning: its geometry is whole, its layer one phase with that of the model."""
    model = mg.models.Coating(model=CLUSTERS, thickness=0.3, side=side, **{option: 3})
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    saved = micro.to_dict()
    saved["model"][option] = saved["geometry"][option] = 2
    with pytest.warns(UserWarning, match=f"{option}: 2 is a phase of the model already"):
        read = mg.models.Microstructure.from_dict(saved)
    image = micro.voxelize(16).data
    merged = np.where(image == 3, 2, image)
    assert (image == 3).any() and (image == 2).any()
    assert read.model is None and read.implicit_phases() == [0, 1, 2]
    assert np.array_equal(read.voxelize(16).data, merged)
    for k in (0, 1, 2):
        assert np.array_equal(read.phase_level_set(k, 16).data < 0, merged == k)


def test_a_layer_has_a_phase_of_its_own():
    for option, side in (("phase", "outside"), ("core_phase", "inside")):
        with pytest.raises(ValueError, match=f"{option}: 2 is a phase of the model already"):
            mg.models.Coating(model=LEAVES, thickness=0.1, side=side, **{option: 2})
    with pytest.raises(ValueError, match="phase: 2 is a phase of the model already"):
        mg.models.Coating(model=CLUSTERS, thickness=0.1)  # its default
    with pytest.raises(ValueError, match="steel has no phase 0, on which a coating is laid"):
        mg.models.Coating(model=mg.models.model_from_config({"type": "steel"}), thickness=0.1,
                          phase=3)  # fmt: skip
    # the walls of the cells of a STIT started from others have no distance
    cells = {"type": "stit_tessellation", "surface_density": 0.2, "initial": "voronoi",
             "initial_intensity": 0.02}  # fmt: skip
    model = mg.models.model_from_config({"type": "hierarchical_mosaic", "tessellation": cells})
    assert not model.has_level_set
    micro = model.generate(mg.Domain.cube(8.0, periodic=False), seed=1)
    with pytest.raises(NotImplementedError, match="initial: voronoi or dead_leaves"):
        micro.level_set(8)


def test_hollow_strut_lattice():
    model = mg.models.StrutLattice(cell="octet", cell_size=0.5, strut_radius=0.05,
                                   wall_thickness=0.015)  # fmt: skip
    micro = model.generate(CUBE, seed=0)
    # walls of two voxels alias on a grid aligned with the struts: sample points instead
    points = np.random.default_rng(0).random((200_000, 3))
    fraction = micro.contains(points).mean()
    expected = model.theory()["volume_fraction"]
    assert fraction == pytest.approx(expected, abs=4.0 * math.sqrt(expected / len(points)))
    img = micro.voxelize((64,) * 3).data
    solid = mg.models.StrutLattice(cell="octet", cell_size=0.5, strut_radius=0.05)
    assert np.all(solid.generate(CUBE).voxelize((64,) * 3).data[img == 1] == 1)
    assert img.mean() < 0.6 * solid.theory()["volume_fraction"]
    # hollow struts: the fraction peaks once the bores fill the cell
    cubic = mg.models.StrutLattice(
        cell="cubic", cell_size=0.5, volume_fraction=0.04, wall_thickness=0.01
    )
    r, t = cubic.radius / 0.5, 0.02  # exact for cubic cells
    exact = 3 * math.pi * (r * r - (r - t) ** 2) - 8 * math.sqrt(2) * (r**3 - (r - t) ** 3)
    assert exact == pytest.approx(0.04, rel=1e-4)
    with pytest.raises(ValueError, match=r"at most 0\.05"):
        _ = dataclasses.replace(cubic, volume_fraction=0.1).radius
    octet = mg.models.StrutLattice(cell="octet", cell_size=0.5, volume_fraction=0.08,
                                   wall_thickness=0.02)  # fmt: skip
    assert octet.theory()["volume_fraction"] == pytest.approx(0.08, rel=1e-3)
    fraction = octet.generate(CUBE, seed=0).contains(points).mean()
    assert fraction == pytest.approx(0.08, rel=0.03)
    with pytest.raises(ValueError, match="wall_thickness"):
        mg.models.StrutLattice(strut_radius=0.05, wall_thickness=0.06)


def test_frames_of_hierarchical_lattices():
    """Frames of generation 1: columns of regular octahedra (all edges equal) between the
    nodes; generation 2: the compressed edges replaced by frames."""
    p, q = np.zeros(3), np.array([0.0, 0.0, 1.0])
    for n in (1, 2, 4):
        tubes, owners = frame(p, q, 1, (n,))
        lengths = np.array([np.linalg.norm(b - a) for a, b in tubes])
        edge = 1.0 / (math.sqrt(2.0 / 3.0) * (n + 2))
        assert len(tubes) == 9 * (n + 1) and np.allclose(lengths, edge)
        ends = np.array([e for t in tubes for e in t])
        assert np.allclose(ends.min(axis=0)[2], 0.0) and np.allclose(ends.max(axis=0)[2], 1.0)
        assert owners.count(1) == 3 * (n + 1)  # tension: the triangles
    tubes, owners = frame(p, q, 2, (2, 3))
    assert len(tubes) == 9 + 18 * 36 and owners.count(2) == 9 and owners.count(0) == 18 * 24
    model = mg.models.HierarchicalLattice(generations=2, cells=(2, 2), tube_radius=0.0004)
    unit = model.unit_tubes()
    bonds = 4 * (6 + 3)
    assert len(unit) == bonds * (9 + 18 * 27)
    # the edges of the frames on the nearest (sqrt 1/2) and next-nearest (1) bonds
    shrink = math.sqrt(2.0 / 3.0) * 4
    expected = np.array([b / shrink**k for b in (math.sqrt(0.5), 1.0) for k in (1, 2)])
    assert np.allclose(np.abs(unit.lengths[:, None] - expected).min(axis=1), 0.0, atol=1e-9)
    assert np.allclose(model.edges, [math.sqrt(0.5), *expected[:2]])
    assert model.edges[-1] == pytest.approx(math.sqrt(0.5) / (math.sqrt(2.0 / 3.0) * 4) ** 2)
    radii = mg.models.HierarchicalLattice(generations=1, cells=2, tube_radius=(0.01, 0.004)).radii
    assert radii == (0.01, 0.004)
    with pytest.raises(ValueError, match="blobs"):
        mg.models.HierarchicalLattice(generations=2, cells=4, tube_radius=0.01)
    with pytest.raises(ValueError, match="one per generation"):
        mg.models.HierarchicalLattice(generations=2, cells=(2, 2, 2))


def test_hierarchical_lattices():
    """Generation 0 is the fcc lattice of nearest and next-nearest neighbours; periodic
    tilings repeat the cell; hollow tubes keep less material."""
    plain = mg.models.HierarchicalLattice(generations=0, tube_radius=0.03)
    start, end = plain.bonds()
    assert len(start) == 4 * 9
    lengths = np.linalg.norm(end - start, axis=1)
    assert np.isclose(lengths, math.sqrt(0.5)).sum() == 24 and np.isclose(lengths, 1).sum() == 12
    assert np.allclose(start[::9], FCC_NODES)
    model = mg.models.HierarchicalLattice(generations=1, cells=2, tube_radius=0.008)
    one = model.generate(CUBE, seed=0).voxelize((64,) * 3).data
    two = model.generate(mg.Domain.cube(2.0, periodic=True)).voxelize((128,) * 3).data
    assert np.array_equal(two[:64, 64:, :64], one)
    hollow = mg.models.HierarchicalLattice(
        generations=1, cells=2, tube_radius=0.008, wall_thickness=0.003
    )
    frac = hollow.generate(CUBE).voxelize((128,) * 3).data.mean()
    solid = model.generate(CUBE).voxelize((128,) * 3).data.mean()
    assert 0.3 * solid < frac < 0.8 * solid
    t = model.theory()
    assert t["tubes_per_cell"] == 36 * 27 and 0 < t["volume_fraction"] < 0.05


def test_fractal_sponges():
    menger = mg.models.FractalSponge(level=3)
    img = menger.generate(CUBE).voxelize((81,) * 3)
    t = menger.theory()
    assert img.data.mean() == pytest.approx((20 / 27) ** 3, abs=1e-12) == t["volume_fraction"]
    dim = box_counting(img, sizes=[3, 9, 27])["dimension"]
    assert dim == pytest.approx(math.log(20) / math.log(3), abs=1e-9) == t["fractal_dimension"]
    for pattern, kept in (("vicsek", 7), ("cantor_dust", 8)):
        m = mg.models.FractalSponge(pattern=pattern, level=2)
        assert m.generate(CUBE).voxelize((27,) * 3).data.mean() == pytest.approx((kept / 27) ** 2)
    custom = mg.models.FractalSponge(subdivisions=2, kept=[[0, 0, 0], [1, 1, 1]], level=4)
    data = custom.generate(mg.Domain.cube(2.0, periodic=True)).voxelize((32,) * 3).data
    assert data.mean() == pytest.approx((2 / 8) ** 4)
    assert np.array_equal(data[:16, :16, :16], data[16:, 16:, 16:])
    frac = custom.generate(CUBE).voxelize((8,) * 3, supersampling=2).data
    assert frac.mean() == pytest.approx((2 / 8) ** 4)
    for bad, match in (
        ({"pattern": "koch"}, "pattern"),
        ({"subdivisions": 4}, "3 x 3 x 3"),
        ({"kept": [[3, 0, 0]]}, "kept"),
        ({"level": 0}, "level"),
    ):
        with pytest.raises(ValueError, match=match):
            mg.models.FractalSponge(**bad)
    with pytest.raises(ValueError, match="whole cubes"):
        menger.generate(mg.Domain.cube(1.5, periodic=True))


def test_nested_combination():
    """Each model fills the phase 1 of the previous one, keeping its other phases."""
    model = mg.models.Combination(
        operation="nested",
        models=[
            {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.5},
            {
                "type": "cox_spheres",
                "aggregates": {"type": "boolean_spheres", "radius": 0.1, "volume_fraction": 0.3},
                "radius": 0.02,
                "local_fraction": 0.3,
                "aggregate_phase": 2,
            },
        ],
    )
    assert model.active_phases()[2].startswith("aggregates")
    micro = model.generate(CUBE, seed=5)
    img = micro.voxelize((64,) * 3).data
    host = micro.parts[0].voxelize((64,) * 3).data == 1
    assert set(np.unique(img)) == {0, 1, 2} and not (img[~host] != 0).any()
    points = micro.grid((64,) * 3).center_points()
    assert np.array_equal(micro.contains(points).reshape(img.shape), img == 1)
    lattice = mg.models.Combination(
        operation="nested",
        models=[
            {"type": "tpms", "surface": "gyroid", "cell_size": 1.0, "volume_fraction": 0.5},
            {"type": "strut_lattice", "cell": "cubic", "cell_size": 0.125, "strut_radius": 0.02},
        ],
    )
    t = lattice.theory()
    sub = mg.models.StrutLattice(cell="cubic", cell_size=0.125, strut_radius=0.02).theory()
    assert t["volume_fraction"] == pytest.approx(0.5 * sub["volume_fraction"])
    micro = lattice.generate(CUBE)
    ls = micro.level_set((48,) * 3).data
    assert np.mean((ls < 0) == (micro.voxelize((48,) * 3).data == 1)) > 0.97
    for a, b in itertools.pairwise(micro.parts):
        assert a.domain == b.domain
