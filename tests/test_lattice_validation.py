"""The beam models of a lattice cell against its solid (``morphogen.lattices.validation``):
the cubic cell, whose modulus along an edge is that of its struts along it."""

import math

import pytest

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
