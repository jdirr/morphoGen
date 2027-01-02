"""Arrangements of cells of several models, and the junctions between them (theory.md §477,
§478)."""

import itertools

import numpy as np
import pytest

import morphogen as mg
from morphogen.analysis.connectivity import connected_components
from morphogen.models import CellArrangement, CellArrangementStructure, Hybrid
from morphogen.models.base import Microstructure
from morphogen.morphology.junctions import junction_columns, junctions

GYROID = {"type": "tpms", "surface": "gyroid", "variant": "sheet", "volume_fraction": 0.25}
PRIMITIVE = {"type": "tpms", "surface": "schwarz_p", "variant": "sheet", "volume_fraction": 0.18}
OCTET = {"type": "strut_lattice", "cell": "octet", "cell_size": 1.0, "volume_fraction": 0.24}
BCC = {**OCTET, "cell": "bcc"}


def _cells(domain, **params) -> np.ndarray:
    return CellArrangement(models=(GYROID, PRIMITIVE), **params).cells(domain)


def test_patterns():
    """The model of each cell: layers in an order that repeats, a column and a core centred
    in the block, a map repeated over the domain."""
    block = mg.Domain((4.0, 4.0, 4.0), periodic=False)
    layers = _cells(block)
    assert np.array_equal(layers[0, 0], [0, 1, 0, 1]) and np.ptp(layers, axis=(0, 1)).max() == 0
    assert np.array_equal(_cells(block, order=(0, 1, 1), axis=0)[:, 0, 0], [0, 1, 1, 0])
    column = _cells(block, pattern="column", axis=1)
    assert np.array_equal(column[:, 0, :] == 0, np.pad(np.ones((2, 2)), 1) == 1)
    assert np.ptp(column, axis=1).max() == 0 and np.mean(column == 0) == 0.25
    core = _cells(block, pattern="core")
    assert np.array_equal(np.argwhere(core == 0).min(axis=0), [1, 1, 1])
    assert np.mean(core == 0) == 0.125
    # an odd block keeps an odd core: 3 of 5, 1 of 3
    odd = _cells(mg.Domain((5.0, 3.0, 3.0), periodic=False), pattern="core")
    assert np.sum(odd == 0) == 3
    slab = _cells(block, pattern="core", inner=(4, 2, 2))
    assert np.sum(slab == 0) == 16
    checker = _cells(block, pattern="map", map=[[[0, 1], [1, 0]], [[1, 0], [0, 1]]])
    i, j, k = np.indices((4, 4, 4))
    assert np.array_equal(checker, (i + j + k) % 2)


def test_two_halves_are_a_hybrid():
    """Two cells across a plane give the linear hybrid of the two models, to the digit."""
    domain = mg.Domain((1.0, 1.0, 4.0), periodic=False)
    pair = (GYROID, PRIMITIVE)
    cells = CellArrangement(models=pair, cell_size=(1.0, 1.0, 2.0), width=0.15).generate(domain, 0)
    hybrid = Hybrid(models=pair, width=0.15).generate(domain, 0)
    a, b = (m.level_set(shape=(16, 16, 64)).data for m in (cells, hybrid))
    assert np.allclose(a, b, atol=1e-6)
    assert cells.lipschitz >= hybrid.lipschitz


@pytest.mark.parametrize("periodic", [True, False])
@pytest.mark.parametrize("width", [0.02, 0.1, 0.5])
def test_weights(periodic, width):
    """The weights add up to one everywhere, are the same at the points and on the grids,
    repeat with a periodic domain, and leave each cell to its model far from its faces."""
    cells = np.random.default_rng(3).integers(0, 3, (3, 2, 4))
    domain = mg.Domain((3.0, 2.0, 4.0), periodic=periodic, origin=(-1.0, 0.5, 2.0))
    micro = CellArrangement(
        models=(GYROID, PRIMITIVE, OCTET), pattern="map", map=cells.tolist(), width=width
    ).generate(domain, 0)
    grid = micro.grid((30, 20, 40))
    pts = grid.center_points()
    weights = micro.weights(pts)
    assert np.allclose(weights.sum(axis=0), 1.0, atol=1e-12) and weights.min() >= 0.0
    assert np.allclose(micro._grid_weights(grid).reshape(3, -1), weights, atol=1e-12)
    if periodic:
        shifted = micro.weights(pts + np.array([3.0, -2.0, 4.0]))
        assert np.allclose(shifted, weights, atol=1e-9)
    if width == 0.02:
        middle = np.array(list(itertools.product(*(np.arange(n) + 0.5 for n in cells.shape))))
        of_cell = micro.weights(middle + domain.lower)
        assert np.allclose(of_cell[cells.ravel(), np.arange(cells.size)], 1.0, atol=1e-9)
    assert micro.shares == pytest.approx(np.bincount(cells.ravel(), minlength=3) / cells.size)


def test_three_models_keep_their_densities():
    """Where three models mix, the level put together from their pairs keeps the density of
    the mixture within 3 %, while the bare blend loses more than half of it; the slope of the
    function stays below its bound, and the points agree with the voxels."""
    cells = np.random.default_rng(0).integers(0, 3, (3, 3, 3)).tolist()
    domain = mg.Domain.cube(3.0)
    density = {}
    for junction in ("density", "blend"):
        micro = CellArrangement(
            models=(GYROID, PRIMITIVE, OCTET), pattern="map", map=cells, width=0.3,
            junction=junction,
        ).generate(domain, 0)  # fmt: skip
        grid = micro.grid(72)
        weights, functions, blend = micro.grid_fields(grid)
        mixed = sum(a * (f <= 0).mean() for a, f in zip(weights, functions, strict=True))
        density[junction] = float((blend <= 0).mean() / mixed.mean())
        slope = max(np.abs(np.diff(blend, axis=a)).max() / grid.spacing[a] for a in range(3))
        assert slope < micro.lipschitz
        pts = np.random.default_rng(1).choice(grid.center_points(), 500)
        inside = micro.voxelize(grid=grid).data
        index = tuple(np.floor((pts - domain.lower) / grid.spacing).astype(int).T)
        assert np.array_equal(micro.contains(pts), inside[index] == 1)
    assert density["density"] == pytest.approx(1.0, abs=0.03)
    assert density["blend"] < 0.5


def test_a_periodic_arrangement():
    """The image of two periods is that of one, repeated; the realization is read back; a
    model without period forbids it."""
    params = {"models": (PRIMITIVE, GYROID), "width": 0.1}
    one = CellArrangement(**params).generate(mg.Domain((1.0, 1.0, 2.0)), 0)
    two = CellArrangement(**params).generate(mg.Domain((1.0, 1.0, 4.0)), 0)
    image = one.voxelize((20, 20, 40)).data
    again = two.voxelize((20, 20, 80)).data
    assert np.mean(np.tile(image, (1, 1, 2)) != again) < 2e-3  # two samplings of the levels
    assert one.level_set_at([[0.2, 0.3, 0.1]]) == pytest.approx(
        one.level_set_at([[1.2, 0.3, 2.1]]), abs=1e-12
    )
    back = Microstructure.from_dict(one.to_dict())
    assert isinstance(back, CellArrangementStructure)
    assert np.array_equal(back.voxelize((20, 20, 40)).data, image)
    hybrid = {"type": "hybrid", "models": [GYROID, PRIMITIVE]}
    bounded = CellArrangement(models=(hybrid, GYROID))
    assert not bounded.supports_periodic and CellArrangement(**params).supports_periodic
    with pytest.raises(ValueError, match="periodic"):
        bounded.generate(mg.Domain((1.0, 1.0, 2.0)))


def test_junctions_of_layers():
    """The two sides of a junction are joined when, and only when, the layers of a periodic
    stack are one body; the density kept makes the least section of two sheets three times
    that of the bare blend, and the models alone are measured in the same sections."""
    domain = mg.Domain((1.0, 1.0, 2.0))
    found = {}
    for name, second in (("gyroid", GYROID), ("octet", OCTET), ("bcc", BCC)):
        for junction in ("density", "blend"):
            micro = CellArrangement(
                models=({**PRIMITIVE, "volume_fraction": 0.24}, second), width=0.1,
                junction=junction,
            ).generate(domain, 0)  # fmt: skip
            (one,) = junctions(micro, voxel_size=1.0 / 40)
            through = connected_components(micro.voxelize((40, 40, 80))).percolating["z"]
            assert one.joined == through == (one.section > 0), (name, junction)
            assert (one.models, one.across, one.faces) == ((0, 1), "z", 2)
            assert one.reach == pytest.approx(0.22)
            assert one.density <= one.density_mixed * 1.05 and one.section_alone > 0.05
            assert ("NOT JOINED" in str(one)) != one.joined
            found[name, junction] = one
    assert found["gyroid", "density"].section > 3 * found["gyroid", "blend"].section
    assert found["octet", "density"].joined and not found["octet", "blend"].joined
    assert not found["bcc", "density"].joined
    for name in ("gyroid", "octet"):
        kept = found[name, "density"]
        assert kept.density == pytest.approx(kept.density_mixed, rel=0.08)


def test_junctions_of_struts():
    """Two cubic lattices of struts of radii 0.15 and 0.25, whose sections are known: alone,
    that of the thinner strut halfway between two nodes, where a transition as wide as the
    cells reaches, and the joint between it and that of the thicker one; the sections around a
    cylinder and a sphere of the same lattices; a core has junctions across its six faces."""
    thin, thick = ({"type": "strut_lattice", "cell": "cubic", "cell_size": 1.0,
                    "strut_radius": r} for r in (0.15, 0.25))  # fmt: skip
    block = mg.Domain.cube(4.0, periodic=False)
    micro = CellArrangement(models=(thick, thin), pattern="core", width=0.25).generate(block, 0)
    found = junctions(micro)
    assert [one.across for one in found] == ["x", "y", "z"]
    for one in found:
        assert one.joined and one.faces == 8
        assert one.section_alone == pytest.approx(np.pi * 0.15**2, rel=0.05)
        assert np.pi * 0.15**2 * 0.98 < one.section < np.pi * 0.25**2 * 1.02
    columns = junction_columns(micro)
    assert columns["junctions"] == 3 and columns["junctions_joined"] == 1
    assert columns["junction_section"] == min(one.section for one in found)
    for transition in ("linear", "cylindrical", "spherical"):
        hybrid = Hybrid(models=(thick, thin), transition=transition, radius=1.2, width=0.1)
        (one,) = junctions(hybrid.generate(block, 0))
        assert one.joined and 0 < one.section_alone <= one.section * 1.05
        assert one.to_dict()["across"] == one.across
    alike = CellArrangement(models=(thick, thin), order=(1,)).generate(block, 0)
    assert junctions(alike) == [] and junction_columns(alike) == {"junctions": 0.0}
    with pytest.raises(ValueError, match="hybrid"):
        junctions(micro.parts[0])
    away = Hybrid(models=(thick, thin), position=9.0).generate(block, 0)
    with pytest.raises(ValueError, match="outside"):
        junctions(away)


def test_in_a_configuration(tmp_path):
    """The template of a column, coarse: its junctions in the results, its surface."""
    import csv
    from importlib import resources

    import yaml

    from morphogen import pipeline
    from morphogen.config import load_config

    text = (resources.files("morphogen") / "templates/cell_arrangement.yaml").read_text()
    config = yaml.safe_load(text)
    config["voxels"] = {"voxel_size": 0.5}
    config["outputs"] |= {"directory": str(tmp_path), "surface": []}
    outdir = pipeline.run(load_config(config))
    (row,) = csv.DictReader((outdir / "results.csv").open())
    assert float(row["junctions"]) == 2 and float(row["junctions_joined"]) == 1
    assert float(row["junction_section"]) == pytest.approx(0.13, abs=0.01)
    assert row["cells"] == "4x4x4" and float(row["c0_share"]) == 0.25


@pytest.mark.parametrize(
    ("params", "message"),
    [
        ({"models": (GYROID,)}, "at least two"),
        ({"pattern": "rings"}, "pattern"),
        ({"axis": 3}, "axis"),
        ({"cell_size": (1.0, 2.0)}, "one edge, or three"),
        ({"width": 0.0}, "width"),
        ({"order": (0, 2)}, "ranks"),
        ({"order": ()}, "at least one"),
        ({"pattern": "core", "order": (0, 1)}, "for the pattern layers"),
        ({"inner": (1, 1)}, "column and core"),
        ({"pattern": "column", "inner": (1, 1, 1)}, "2 numbers"),
        ({"pattern": "core", "models": (GYROID, PRIMITIVE, OCTET)}, "two models"),
        ({"pattern": "map"}, "the model of each cell"),
        ({"pattern": "map", "map": [[0, 1]]}, "nested lists"),
        ({"pattern": "map", "map": [[[0, 1], [0]]]}, "nested lists"),
        ({"pattern": "map", "map": [[[0, 0.5]]]}, "whole numbers"),
        ({"pattern": "map", "map": [[[0, 2]]]}, "ranks"),
        ({"junction": "thick"}, "junction"),
        ({"models": (GYROID, {"type": "voronoi", "n_cells": 10})}, "level set"),
    ],
)
def test_errors(params, message):
    with pytest.raises(ValueError, match=message):
        CellArrangement(**{"models": (GYROID, PRIMITIVE), **params})


def test_errors_of_the_domain():
    domain = mg.Domain((4.0, 4.0, 3.0), periodic=False)
    for params, message in (
        ({"cell_size": (1.5,)}, "whole number of cells"),
        ({"pattern": "core", "inner": (2, 2, 2)}, "centred"),
        ({"pattern": "map", "map": [[[0, 1]]]}, "do not repeat"),
    ):
        with pytest.raises(ValueError, match=message):
            _cells(domain, **params)
    parts = [mg.model_from_config(PRIMITIVE).generate(domain, 0)] * 2
    with pytest.raises(ValueError, match="ranks"):
        CellArrangementStructure(domain, parts, [[[2]]], 0.1, 0.1)
    with pytest.raises(ValueError, match="pairs"):
        CellArrangementStructure(domain, parts, [[[1]]], 0.1, 0.1, [[0.0], [0.0]])
