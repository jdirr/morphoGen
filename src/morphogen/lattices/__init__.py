"""Finite lattice structures of struts: built cell by cell, analysed as frames of beams with
stiffened joints, decomposed into their cells, reduced and optimized.

* :mod:`~morphogen.lattices.grading`: the gradients of the radii, of the sizes of the cells
  and of their materials, and the expressions of the positions;
* :mod:`~morphogen.lattices.structure`: the structure of a block of cells of one or more
  families of struts, with its removed cells, random radii and nodes, mappings and trims;
* :mod:`~morphogen.lattices.joints`: the stiffened ends of the struts at their joints
  (penalized or rigid; Cadart et al. 2025);
* :mod:`~morphogen.lattices.conditions`: the boundary conditions and loads on the nodes;
* :mod:`~morphogen.lattices.analysis`: the frame of Timoshenko beams of a structure, its
  static analysis, the sensitivities of its compliance to the radii, and the effective
  stiffness of a periodic cell.

Typical use::

    from morphogen.lattices import analyze, fixed, force, lattice_structure

    lattice = lattice_structure((6, 3, 3), 5.0, ("bcc", "cubic"), (0.5, 0.3),
                                gradients=[{"property": "radius", "along": "x",
                                            "values": [1.0, 1.6]}])
    result = analyze(lattice, [fixed({"plane": {"x": "min"}}),
                               force({"plane": {"x": "max"}}, [0, 0, -100])],
                     {"young": 2500.0, "poisson": 0.35})
    result.write_vtu("lattice.vtu")
"""

from morphogen.lattices.analysis import (
    BeamModel,
    BeamResult,
    Homogenized,
    analyze,
    effective_stiffness,
    periodic_cell,
)
from morphogen.lattices.conditions import (
    Load,
    NodeSelection,
    displacement,
    fixed,
    force,
    gravity,
    moment,
    pinned,
)
from morphogen.lattices.grading import Expression, Gradient
from morphogen.lattices.joints import Joints, joint_lengths
from morphogen.lattices.structure import (
    LatticeStructure,
    coordinates,
    cylindrical,
    lattice_structure,
    surface,
)

__all__ = [
    "BeamModel",
    "BeamResult",
    "Expression",
    "Gradient",
    "Homogenized",
    "Joints",
    "LatticeStructure",
    "Load",
    "NodeSelection",
    "analyze",
    "coordinates",
    "cylindrical",
    "displacement",
    "effective_stiffness",
    "fixed",
    "force",
    "gravity",
    "joint_lengths",
    "lattice_structure",
    "moment",
    "periodic_cell",
    "pinned",
    "surface",
]
