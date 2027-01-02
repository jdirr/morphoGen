"""Lattices of several kinds of cells (:mod:`morphogen.lattices.zones`, docs/theory.md §500):
the maps of their zones, the struts that two kinds share, and the same answer by the whole
frame and cell by cell."""

import math

import numpy as np
import pytest

from morphogen.lattices import (
    analyze,
    decompose,
    effective_stiffness,
    fixed,
    force,
    lattice_structure,
)
from morphogen.lattices.zones import (
    CellKind,
    cell_kind,
    cell_zones,
    joined,
    kind_cells,
    strut_factors,
    zoned_lattice,
    zones_of,
)

MATERIAL = {"young": 1.0, "poisson": 0.3}
OCTAHEDRON = {"module": "expanded_octahedron", "radius": [0.075, 0.0425]}


def test_layers():
    z = cell_zones((2, 3, 5))
    assert z.shape == (2, 3, 5)
    assert np.all(z == np.array([0, 1, 0, 1, 0]))
    z = cell_zones((4, 2, 1), "layers", axis="x", order=[2, 0])
    assert z[:, 0, 0].tolist() == [2, 0, 2, 0]


def test_blocks_one_within_another():
    """The concentric zones of a punched lattice: 4 cells under the punch, 28 around them, the
    other 184 of a cube of 6."""
    z = cell_zones((6, 6, 6), "core", inner=[[2, 2, 1], [4, 4, 2]], at={"z": "max"})
    assert np.bincount(z.ravel()).tolist() == [4, 28, 184]
    assert np.all(z[2:4, 2:4, 5] == 0) and z[2, 2, 4] == 1 and z[2, 2, 3] == 2
    column = cell_zones((5, 3, 4), "column", inner=[1, 1])
    assert np.all(column[2, 1] == 0) and np.bincount(column.ravel()).tolist() == [4, 56]
    low = cell_zones((4, 4, 4), "core", inner=[1, 2, 3], at=["min", "max", "min"])
    assert np.argwhere(low == 0).max(axis=0).tolist() == [0, 3, 2]
    given = cell_zones((2, 2, 4), "map", map=[[[0, 1]]])
    assert np.all(given == np.array([0, 1, 0, 1]))


def test_refused_maps():
    for options, words in (
        ({"pattern": "rings"}, "pattern"),
        ({"pattern": "core", "inner": [1, 2, 2]}, "both even or both odd"),
        ({"pattern": "core", "inner": [5, 2, 2]}, "within the structure"),
        ({"pattern": "core", "inner": [[2, 2, 2], [4, 1, 4]]}, "one within another"),
        ({"pattern": "column"}, "inner"),
        ({"pattern": "core", "inner": [2, 2, 2], "at": "top"}, "zones.at"),
        ({"pattern": "map", "map": [[[0, 1, 2]]]}, "whole number"),
        ({"order": []}, "order"),
    ):
        with pytest.raises(ValueError, match=words):
            cell_zones((4, 4, 4), **options)


def test_one_kind_is_the_lattice_itself():
    """Zones of equal kinds build the structure without zones."""
    kind = CellKind(("bcc", "cubic"), (0.1, 0.05))
    a = zoned_lattice((3, 2, 2), 2.0, [kind, kind], {"pattern": "layers"})
    b = lattice_structure((3, 2, 2), 2.0, ("bcc", "cubic"), (0.1, 0.05))
    assert np.array_equal(a.struts, b.struts) and np.allclose(a.nodes, b.nodes)
    assert np.allclose(a.radii, b.radii)


def test_a_face_between_two_kinds():
    """The strut of a face has the mean radius of the two cells that hold its family, and that
    of the one cell where the other does not hold it."""
    thick, thin = CellKind("cubic", 0.2), CellKind("cubic", 0.1)
    s = zoned_lattice((2, 1, 1), 1.0, [thick, thin], {"axis": "x"})
    middle = np.isclose(s.nodes[s.struts].mean(axis=1)[:, 0], 1.0)
    assert np.allclose(s.radii[middle], 0.15)
    other = zoned_lattice((2, 1, 1), 1.0, [thick, CellKind("bcc", 0.1)], {"axis": "x"})
    middle = np.isclose(other.nodes[other.struts].mean(axis=1)[:, 0], 1.0)
    assert middle.sum() == 4 and np.allclose(other.radii[middle], 0.2)
    assert other.n_struts == 12 + 8
    assert joined(other) == {"nodes": {(0, 1): 4}, "parts": 1}


def test_kinds_of_modules():
    """A kind made of a tensegrity module holds its struts and cables; its periodic cell is two
    cells long where its neighbours are mirror images."""
    kind = cell_kind({**OCTAHEDRON, "orientation": "rotated_2", "name": "turned"})
    assert kind.name == "turned" and kind.mirrored == (0, 1, 2)
    assert [f.label for f in kind.families] == ["rotated_2_struts", "rotated_2_cables"]
    assert kind.cell().shape == (2, 2, 2)
    assert np.allclose(kind.scaled(2.0).radius, (0.15, 0.085))
    with pytest.raises(ValueError, match="unknown keys"):
        cell_kind({**OCTAHEDRON, "height": 2})
    with pytest.raises(ValueError, match="module"):
        cell_kind({"module": "cube", "radius": 0.1})


def _layered(cells, offset):
    """Layers of the octahedron on its cube and of its mirrored turned copies, in cells of the
    heights and the pitch of each."""
    pitch, low = math.sqrt(1.25), 2 / math.sqrt(5)
    kinds = [
        {**OCTAHEDRON, "box": (pitch, 1.0, 1.0)},
        {**OCTAHEDRON, "orientation": "rotated_1", "offset": (offset, 0.0, 0.0)},
    ]
    return zoned_lattice((*cells, 4), (pitch, 1.0, [1.0, low, low, 1.0]), kinds,
                         {"order": [0, 1, 1, 0]})  # fmt: skip


def test_layers_of_two_orientations():
    """The two modules meet when one is moved by a fifth of the pitch, and only then; the
    lattice then repeats, its nodes beyond the faces of the cell those of the next one."""
    apart, met = _layered((1, 1), 0.0), _layered((1, 1), -0.2)
    assert joined(apart)["parts"] == 3 and joined(met)["parts"] == 1
    one = effective_stiffness(met, MATERIAL, joints="none").stiffness
    four = effective_stiffness(_layered((2, 2), -0.2), MATERIAL, joints="none").stiffness
    assert np.allclose(one, four, atol=1e-10 * one.max())
    assert np.linalg.eigvalsh(one)[0] > 0
    # layers in series: between the moduli of the two alone across them
    young = 1 / np.linalg.inv(one)[2, 2]
    pitch = math.sqrt(1.25)
    cells = [
        cell_kind({**OCTAHEDRON, "box": (pitch, 1.0, 1.0)}).cell((pitch, 1.0, 1.0)),
        cell_kind({**OCTAHEDRON, "orientation": "rotated_1"}).cell((pitch, 1.0, 2 / 5**0.5)),
    ]
    alone = [1 / np.linalg.inv(effective_stiffness(c, MATERIAL, joints="none").stiffness)[2, 2]
             for c in cells]  # fmt: skip
    assert min(alone) < young < max(alone)


def test_the_same_answer_cell_by_cell():
    """A zoned lattice, the joints of each kind of cells its own, solved as one frame and by the
    condensation of its cells."""
    kind = cell_kind(OCTAHEDRON)
    s = zoned_lattice((4, 4, 3), 1.0, [kind.scaled(1.6), kind],
                      {"pattern": "core", "inner": [2, 2, 1], "at": {"z": "max"}})  # fmt: skip
    loads = [fixed({"plane": {"z": "min"}}), force({"plane": {"z": "max"}}, [0.1, 0.0, -1.0])]
    factor = strut_factors(s, [2.0, 1.3])
    inside = zones_of(s)[s.sharing[:, 0]] == 0
    assert factor.min() == 1.3 and factor.max() == 2.0 and np.all(factor[inside] >= 1.65)
    whole = analyze(s, loads, MATERIAL, factor=factor)
    parts = decompose(s, MATERIAL, conditions=loads, factor=factor).solve(loads)
    assert parts.compliance == pytest.approx(whole.compliance, rel=1e-8)
    softer = analyze(s, loads, MATERIAL, factor=1.3)
    assert softer.compliance > whole.compliance


def test_zones_by_a_function_and_their_refusals():
    kind = cell_kind(OCTAHEDRON)
    s = zoned_lattice((3, 3, 1), 2.0, [kind, kind.scaled(0.5)], lambda p: p[:, 0] > 2.0)
    assert zones_of(s).reshape(3, 3, 1)[:, 0, 0].tolist() == [0, 1, 1]
    assert s.metadata["kinds"] == ["regular", "regular"]
    with pytest.raises(ValueError, match="ranks"):
        zoned_lattice((2, 1, 1), 1.0, [kind], {"axis": "x"})
    with pytest.raises(ValueError, match="array of shape"):
        zoned_lattice((2, 1, 1), 1.0, [kind], np.zeros(3, int))
    with pytest.raises(ValueError, match="the zones of its kinds"):
        zoned_lattice((2, 1, 1), 1.0, [kind, kind])
    with pytest.raises(ValueError, match="zoned_lattice"):
        zones_of(lattice_structure((1, 1, 1), 1.0, "bcc", 0.1))
    with pytest.raises(ValueError, match="one value per kind"):
        strut_factors(s, [1.5])
    with pytest.raises(ValueError, match="above zero"):
        CellKind("bcc", 0.0)


def test_the_cell_of_each_kind():
    """The periodic cells read back from a zoned structure are those of its kinds, in the sizes
    that they have there, after a round trip by its file too."""
    from morphogen.lattices import LatticeStructure

    s = LatticeStructure.from_dict(_layered((1, 1), -0.2).to_dict())
    cube, turned = kind_cells(s)
    assert cube.shape == (1, 1, 1) and turned.shape == (1, 1, 2)
    low = 2 / math.sqrt(5)
    spec = {**OCTAHEDRON, "orientation": "rotated_1", "offset": (-0.2, 0, 0)}
    alone = cell_kind(spec).cell((math.sqrt(1.25), 1.0, low))
    a, b = (effective_stiffness(c, MATERIAL).stiffness for c in (turned, alone))
    assert np.allclose(a, b, atol=1e-12 * b.max())
    plain = kind_cells(lattice_structure((2, 2, 2), 1.0, "bcc", 0.1))
    assert len(plain) == 1 and plain[0].n_struts == 8


def _settings(tmp_path, **analysis):
    return {
        "lattice": {
            "cells": [4, 4, 2],
            "cell_size": 10.0,
            "kinds": [
                {"module": "expanded_octahedron", "radius": [1.2, 0.68], "name": "core"},
                {"module": "expanded_octahedron", "radius": [0.75, 0.425], "name": "around"},
            ],
            "zones": {"pattern": "core", "inner": [2, 2, 1], "at": {"z": "max"}},
        },
        "material": {"young": 2000.0, "poisson": 0.35},
        "analysis": {
            "conditions": [
                {"type": "fixed", "where": {"plane": {"z": "min"}}},
                {"type": "force", "where": {"plane": {"z": "max"}}, "value": [0, 0, -10.0]},
            ],
            **analysis,
        },
        "homogenization": True,
        "outputs": {"directory": str(tmp_path), "figures": False, "vtu": False},
    }


def test_a_configuration_of_zones(tmp_path):
    """The kinds, their zones and a factor of the joints for each from a configuration file; the
    homogenization gives the modes and the affine estimate."""
    from morphogen.lattices.run import load_lattice_config, run_lattice

    cfg = load_lattice_config(_settings(tmp_path, factor=[2.0, 1.3]))
    assert np.bincount(zones_of(cfg.structure)).tolist() == [4, 28]
    summary, out = run_lattice(cfg)
    loads = cfg.conditions
    expected = analyze(cfg.structure, loads, cfg.material,
                       factor=strut_factors(cfg.structure, [2.0, 1.3]))  # fmt: skip
    assert summary["analysis"]["compliance"] == pytest.approx(expected.compliance)
    h = summary["homogenization"]
    assert h["modes"]["extremal"] in ("nullmode", "unimode", "bimode", "trimode")
    assert min(h["affine"]["ratios"]) > 1.0
    assert (out / "lattice.json").exists()


def test_a_configuration_with_fitted_joints(tmp_path):
    from morphogen.lattices.run import load_lattice_config, run_lattice

    settings = _settings(tmp_path, factor="fitted", fit={"shape": 32, "tol": 1e-3})
    cfg = load_lattice_config(settings)
    summary, _ = run_lattice(cfg)
    assert [j["kind"] for j in summary["joints"]] == ["core", "around"]
    assert all(j["factor"] > 1.0 for j in summary["joints"])
    assert summary["analysis"]["compliance"] > 0


def test_refused_configurations(tmp_path):
    from morphogen.config import ConfigError
    from morphogen.lattices.run import load_lattice_config

    def refused(change, words, **analysis):
        settings = _settings(tmp_path, **analysis)
        change(settings["lattice"])
        with pytest.raises(ConfigError, match=words):
            load_lattice_config(settings)

    refused(lambda s: s.update(radius=0.1), "families and radius")
    refused(lambda s: s.pop("zones"), "where the kinds")
    refused(lambda s: s.pop("kinds"), "with the kinds")
    refused(lambda s: None, "one per kind", factor=[1.5])
    refused(lambda s: None, "factor fitted", fit={"shape": 32})
    refused(lambda s: None, "penalized joints", factor="fitted", joints="rigid")
    refused(lambda s: None, "one kind of cells", solver="decomposition",
            surrogate={"lower": 0.02, "upper": 0.12})  # fmt: skip


@pytest.mark.parametrize("solver", ["frame", "decomposition"])
def test_the_radii_of_zones_are_optimized(solver):
    """The derivatives of the compliance to the radii of each cell, those of the families that
    the cell holds alone, against differences; the optimum is stiffer at the same volume."""
    from morphogen.lattices import RadiusOptimization

    kinds = [CellKind("bcc", 0.1), CellKind("cubic", 0.1)]
    s = zoned_lattice((2, 2, 2), 1.0, kinds, {"axis": "x"})
    loads = [fixed({"plane": {"z": "min"}}), force({"plane": {"z": "max"}}, [0.2, 0.0, -1.0])]
    problem = RadiusOptimization(s, loads, MATERIAL, solver=solver)
    assert problem.parameters.size == 8  # one family in each cell
    pairs = problem.check_gradient(step=1e-5)
    assert np.allclose(pairs[:, 0], pairs[:, 1], rtol=1e-5)
    best = problem.run(maxiter=15)
    assert best.objective < 0.95 * best.initial_objective
    assert best.density <= problem.limit * (1 + 1e-6)
    assert best.structure.n_struts == s.n_struts
    assert np.array_equal(best.structure.cell_radii > 0, s.cell_radii > 0)
