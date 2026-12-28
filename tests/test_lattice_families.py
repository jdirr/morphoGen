"""Strut lattices: the octahedral and rhombic dodecahedral cells, reinforcements along an
axis, curved struts and custom cells (theory.md §144)."""

import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.design.frames import Framework
from morphogen.models.base import Microstructure
from morphogen.models.lattice import (
    CellSpec,
    StrutLattice,
    lattice_struts,
    periodic_struts,
    strut_fraction,
    unit_cell_struts,
)


def _length_per_cell(cell) -> float:
    unit = mg.Domain.cube(1.0)
    start, end = periodic_struts(*lattice_struts(cell, 1.0, unit.lower, unit.upper), unit)
    return float(np.linalg.norm(end - start, axis=1).sum())


def test_new_cells():
    """The octahedral cell (12 struts of length sqrt(2)/2, coordination 8, stretching-
    dominated) and the rhombic dodecahedron (32 struts of length sqrt(3)/4 per cell,
    coordination 4 and 8, bending-dominated); their lengths per cell and the fraction of
    thin struts, pi r^2 L_V to first order."""
    octa = unit_cell_struts("octahedral")
    assert len(octa) == 12
    assert np.allclose(np.linalg.norm(octa[:, 1] - octa[:, 0], axis=1), math.sqrt(0.5))
    rd = unit_cell_struts("rhombic_dodecahedron")
    assert np.allclose(np.linalg.norm(rd[:, 1] - rd[:, 0], axis=1), math.sqrt(3.0) / 4.0)
    assert _length_per_cell("octahedral") == pytest.approx(12 * math.sqrt(0.5))
    assert _length_per_cell("rhombic_dodecahedron") == pytest.approx(32 * math.sqrt(3.0) / 4.0)
    rigid = Framework.lattice("octahedral", 2).rigidity()
    assert rigid["coordination"] == pytest.approx(8.0) and rigid["stretching_dominated"]
    floppy = Framework.lattice("rhombic_dodecahedron", 2).rigidity()
    assert floppy["coordination"] == pytest.approx(16 / 3) and not floppy["stretching_dominated"]
    r = 0.01
    for cell in ("octahedral", "rhombic_dodecahedron"):
        thin = math.pi * r * r * _length_per_cell(cell)
        assert strut_fraction(cell, r, 0.0, 256) == pytest.approx(thin, rel=0.1)
        model = StrutLattice(cell=cell, volume_fraction=0.2)
        image = model.generate(mg.Domain.cube(2.0), seed=1).voxelize(shape=96)
        assert image.data.mean() == pytest.approx(0.2, abs=0.01)


def test_reinforcements():
    """The four edges of the cube along an axis add one edge per cell (each shared by four
    cells), the axis through the centre one strut; a bcc-z lattice is stiffer along z than
    across (its struts along z), and the radius of a fraction is solved with them."""
    bcc = _length_per_cell("bcc")
    edges = CellSpec("bcc", reinforcement="edges", axis=2)
    axis = CellSpec("octahedral", reinforcement="axis", axis=0)
    assert _length_per_cell(edges) == pytest.approx(bcc + 1.0)
    assert _length_per_cell(axis) == pytest.approx(_length_per_cell("octahedral") + 1.0)
    struts = unit_cell_struts(axis)
    along_x = struts[np.isclose(np.abs(struts[:, 1, 0] - struts[:, 0, 0]), 1.0)]
    assert len(along_x) == 1 and np.allclose(along_x[0, :, 1:], 0.5)
    model = StrutLattice(cell="fcc", volume_fraction=0.15, reinforcement="edges")
    plain = StrutLattice(cell="fcc", volume_fraction=0.15)
    assert model.radius < plain.radius  # more struts for the same fraction
    image = model.generate(mg.Domain.cube(2.0), seed=1).voxelize(shape=96)
    assert image.data.mean() == pytest.approx(0.15, abs=0.01)
    column = image.data[:, :, :].reshape(2, 48, 2, 48, 96)[:, :2, :, :2].mean()
    assert column > 0.9  # the edges along z at the corners of the cells


def test_curved_struts():
    """Struts inside the cell bent into circular arcs: the pieces on the circle through
    the ends, of the sagitta asked for, bulging away from the centre; the struts on the
    faces and through the centre straight; a curved octahedron at a fraction."""
    spec = CellSpec("octahedral", curvature=0.2, segments=8)
    pieces = unit_cell_struts(spec)
    assert len(pieces) == 12 * 8
    straight = unit_cell_struts("octahedral")
    p, q = straight[0]
    arc = pieces[:8]
    assert np.allclose(arc[0, 0], p) and np.allclose(arc[-1, 1], q)
    length = np.linalg.norm(q - p)
    middle = arc[3, 1]  # the middle of the arc
    m = 0.5 * (p + q)
    assert np.linalg.norm(middle - m) == pytest.approx(0.2 * length, rel=1e-9)
    assert np.linalg.norm(middle - 0.5) > np.linalg.norm(m - 0.5)  # away from the centre
    inward = unit_cell_struts(CellSpec("octahedral", curvature=-0.2))
    assert np.linalg.norm(inward[3, 1] - 0.5) < np.linalg.norm(m - 0.5)
    on_faces = unit_cell_struts(CellSpec("fcc", curvature=0.2))
    assert len(on_faces) == len(unit_cell_struts("fcc"))
    assert _length_per_cell(spec) > _length_per_cell("octahedral")
    model = StrutLattice(cell="octahedral", volume_fraction=0.15, curvature=0.15)
    image = model.generate(mg.Domain.cube(2.0), seed=1).voxelize(shape=96)
    assert image.data.mean() == pytest.approx(0.15, abs=0.01)


def test_custom_cells_and_round_trip():
    """A custom cell of the struts of the octet is the octet; a custom cell of the cube
    edges the cubic lattice; a reinforced curved lattice read back."""
    octet = unit_cell_struts("octet")
    custom = StrutLattice(cell="custom", struts=[[*a, *b] for a, b in octet], volume_fraction=0.2)
    assert custom.radius == pytest.approx(StrutLattice(cell="octet", volume_fraction=0.2).radius)
    edges = [[0, 0, 0, 1, 0, 0], [0, 0, 0, 0, 1, 0], [0, 0, 0, 0, 0, 1]]
    cubic = StrutLattice(cell="custom", struts=edges, strut_radius=0.1)
    a = cubic.generate(mg.Domain.cube(2.0), seed=1).voxelize(shape=48).data
    b = StrutLattice(cell="cubic", strut_radius=0.1).generate(mg.Domain.cube(2.0), 1)
    assert np.array_equal(a, b.voxelize(shape=48).data)
    model = StrutLattice(cell="bcc", volume_fraction=0.2, reinforcement="edges", curvature=0.1)
    micro = model.generate(mg.Domain.cube(2.0), seed=2)
    back = Microstructure.from_dict(micro.to_dict())
    assert np.array_equal(back.voxelize(shape=32).data, micro.voxelize(shape=32).data)


def test_errors():
    with pytest.raises(ValueError, match="cell"):
        StrutLattice(cell="truncated_octahedron", volume_fraction=0.2)
    with pytest.raises(ValueError, match="struts"):
        StrutLattice(cell="custom", volume_fraction=0.2)
    with pytest.raises(ValueError, match="six"):
        StrutLattice(cell="custom", struts=[[0, 0, 0, 1, 1]], volume_fraction=0.2)
    with pytest.raises(ValueError, match="custom"):
        StrutLattice(cell="octet", struts=[[0, 0, 0, 1, 1, 1]], volume_fraction=0.2)
    with pytest.raises(ValueError, match="reinforcement"):
        StrutLattice(cell="octet", reinforcement="diagonals", volume_fraction=0.2)
    with pytest.raises(ValueError, match="curvature"):
        StrutLattice(cell="octet", curvature=0.6, volume_fraction=0.2)
