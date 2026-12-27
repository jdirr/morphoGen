"""The beam models of a lattice cell against its solid (``morphogen.lattices.validation``):
the cubic cell, whose modulus along an edge is that of its struts along it; and a solid cell
against the moduli published for it."""

import itertools
import math

import numpy as np
import pytest

import morphogen as mg
from morphogen.homogenization import Material, homogenize
from morphogen.lattices import beam_versus_solid, lattice_structure, solid_stiffness


def test_the_cubic_cell_as_beams_and_as_a_solid():
    """Along an edge, the struts without joints carry ``E π r²`` exactly; the solid, whose
    joints add material, is stiffer, and its stiffened joints come closer to it than
    rigid ones; its voxels hold the volume ``3π r² - 8√2 r³`` of the cell."""
    r = 0.1
    (row,) = beam_versus_solid(["cubic"], [r], {"young": 1.0, "poisson": 0.3}, shape=40)
    assert row["E1_none"] == pytest.approx(math.pi * r**2, rel=1e-3)
    assert row["E1_none"] < row["E1_solid"] < row["E1_rigid"]
    assert row["penalized"] < row["rigid"] and row["penalized"] < 0.15
    assert row["density"] == pytest.approx(3 * math.pi * r**2 - 8 * math.sqrt(2) * r**3, rel=0.05)
    cell = lattice_structure((1, 1, 1), 1.0, ["cubic"], r)
    c, density = solid_stiffness(cell, {"young": 1.0, "poisson": 0.3}, shape=40)
    assert density == pytest.approx(row["density"])
    assert c[0, 0] == pytest.approx(c[1, 1], rel=1e-6) and c[0, 0] == pytest.approx(
        c[2, 2], rel=1e-6
    )


#: The cubic-diagonal cell: the edges of the cube and its body diagonals (their halves, from
#: the eight corners to the centre)
CUBIC_DIAGONAL = [[*c, 0.5, 0.5, 0.5] for c in itertools.product((0, 1), repeat=3)] + [
    [0, 0, 0, *axis] for axis in ((1, 0, 0), (0, 1, 0), (0, 0, 1))
]


@pytest.mark.parametrize("voxels", [32, pytest.param(64, marks=pytest.mark.slow)])
def test_the_published_cubic_diagonal_cell(voxels):
    """The design of a cell of polyamide 12 by the FFT solvers of others (Lucarini, Cobian,
    Voitus & Segurado 2022, table 1): struts of 0.9 mm in a cell of 6.2 mm, 14.2 % dense, and
    of E = 1700 MPa and nu = 0.4; an effective modulus of 45.76 MPa (Galerkin) and 46.25 MPa
    (displacements), a Poisson's ratio of 0.314 and 0.313, on 216 voxels a side. (On grids
    whose voxels miss the struts along the edges, as 48, the density is wrong, and with it
    the modulus.)"""
    model = mg.models.StrutLattice(cell="custom", struts=CUBIC_DIAGONAL, strut_radius=0.45 / 6.2)
    image = model.generate(mg.Domain.cube(1.0, periodic=True), seed=0).voxelize(shape=voxels)
    phases = {0: Material(void=True), 1: Material(young=1700.0, poisson=0.4)}
    out = homogenize(image, phases, properties=["stiffness"])
    s = np.linalg.inv(np.asarray(out["stiffness.periodic"]["tensor"]))
    assert (np.asarray(image.data) != 0).mean() == pytest.approx(0.142, abs=0.002)
    assert 1.0 / s[0, 0] == pytest.approx(46.0, rel=0.03)
    assert -s[1, 0] / s[0, 0] == pytest.approx(0.3135, abs=0.0065)
