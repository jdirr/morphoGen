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
  stiffness of a periodic cell;
* :mod:`~morphogen.lattices.decomposition`: the decomposition of a structure into its
  cells condensed on their interfaces, solved by conjugate gradients;
* :mod:`~morphogen.lattices.reduced`: the surrogates of the Schur complements of the cells
  (a greedy reduced basis, its coefficients interpolated in the radii);
* :mod:`~morphogen.lattices.optimization`: the optimization of the radii (global, per
  family, per cell or graded) for the compliance or a displacement, the density bounded;
* :mod:`~morphogen.lattices.roughness`: rough struts (self-affine surfaces), voxelized for
  the homogenization of their cells;
* :mod:`~morphogen.lattices.validation`: the beam models of a cell against its solid,
  voxelized and homogenized;
* :mod:`~morphogen.lattices.run`: the configuration files of ``morphogen lattice``.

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
from morphogen.lattices.decomposition import Decomposition, DecompositionResult, decompose
from morphogen.lattices.grading import Expression, Gradient
from morphogen.lattices.joints import Joints, joint_lengths
from morphogen.lattices.optimization import (
    OptimizationResult,
    RadiusOptimization,
    optimize_radii,
    parameterization,
)
from morphogen.lattices.reduced import SchurSurrogate, UnitCell, train_surrogate
from morphogen.lattices.roughness import Roughness, rough_image, rough_stiffness
from morphogen.lattices.structure import (
    LatticeStructure,
    coordinates,
    cylindrical,
    lattice_structure,
    surface,
)
from morphogen.lattices.validation import beam_versus_solid, solid_stiffness

__all__ = [
    "BeamModel",
    "BeamResult",
    "Decomposition",
    "DecompositionResult",
    "Expression",
    "Gradient",
    "Homogenized",
    "Joints",
    "LatticeStructure",
    "Load",
    "NodeSelection",
    "OptimizationResult",
    "RadiusOptimization",
    "Roughness",
    "SchurSurrogate",
    "UnitCell",
    "analyze",
    "beam_versus_solid",
    "coordinates",
    "cylindrical",
    "decompose",
    "displacement",
    "effective_stiffness",
    "fixed",
    "force",
    "gravity",
    "joint_lengths",
    "lattice_structure",
    "moment",
    "optimize_radii",
    "parameterization",
    "periodic_cell",
    "pinned",
    "rough_image",
    "rough_stiffness",
    "solid_stiffness",
    "surface",
    "train_surrogate",
]
