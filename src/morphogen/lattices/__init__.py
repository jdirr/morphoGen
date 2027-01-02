"""Finite lattice structures of struts: built cell by cell, analysed as frames of beams with
stiffened joints, decomposed into their cells, reduced and optimized.

* :mod:`~morphogen.lattices.grading`: the gradients of the radii, of the sizes of the cells
  and of their materials, and the expressions of the positions;
* :mod:`~morphogen.lattices.structure`: the structure of a block of cells of one or more
  families of struts, with its removed cells, random radii and nodes, mappings and trims;
* :mod:`~morphogen.lattices.zones`: several kinds of cells in one structure, by layers, in
  blocks one within another or by a map;
* :mod:`~morphogen.lattices.tensegrity`: struts held apart by cables: their self-stresses and
  mechanisms, their stiffness under prestress, their large deformations, and the cells of
  printed lattices drawn from them;
* :mod:`~morphogen.lattices.formfinding`: the shapes at which a tensegrity holds itself;
* :mod:`~morphogen.lattices.joints`: the stiffened ends of the struts at their joints
  (penalized or rigid; Cadart et al. 2025);
* :mod:`~morphogen.lattices.jointfit`: these joints fitted on the solid cell of a lattice;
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
* :mod:`~morphogen.lattices.asbuilt`: struts as built by powder bed fusion (stair steps,
  dross, dense or beaded, stuck powder particles, by the angle of each strut from the
  build plate), their diameters as a scan measures them and their mechanical diameter,
  the structure whose struts bear as built and the offset that gives a cell its measured
  density;
* :mod:`~morphogen.lattices.tolerances`: the tolerances of the radii of the struts as
  printed: the probability that the structure misses its requirement, by smoothed Monte
  Carlo with its pathwise derivatives and by FORM, and the tolerances allocated for a
  target probability;
* :mod:`~morphogen.lattices.validation`: the beam models of a cell against its solid,
  voxelized and homogenized;
* :mod:`~morphogen.lattices.buckling`: the linear buckling of a finite structure (a lattice
  column between plates, say), and the level that governs each mode: the structure as a
  whole, a level of its hierarchy or its struts, in the bulk or near its boundaries;
* :mod:`~morphogen.lattices.nonlinear`: frames in large rotations (corotational beams):
  their paths through buckling and beyond, the strains of their struts and the rotations of
  their nodes;
* :mod:`~morphogen.lattices.hierarchy`: hierarchical structures with the levels of their
  members: lattices whose struts are lattice beams, and fractal frames;
* :mod:`~morphogen.lattices.layout`: the layouts of trusses, the pin-jointed truss of least
  volume chosen among the bars of a ground structure by linear programming, its members
  added adaptively, for parts under one or several load cases and for periodic cells
  under macroscopic stresses;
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
    affine_stiffness,
    analyze,
    effective_stiffness,
    periodic_cell,
)
from morphogen.lattices.asbuilt import (
    SINTERED_PA12,
    AsBuilt,
    as_built,
    as_built_image,
    as_built_stiffness,
    axial_diameter,
    bending_diameters,
    effective_diameters,
    offset_for_density,
    section_circles,
    strut_angles,
    strut_image,
    strut_measures,
)
from morphogen.lattices.buckling import (
    BucklingResult,
    Level,
    ModeReport,
    StrutFrame,
    column_conditions,
    linear_buckling,
    strut_frame,
    with_plates,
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
from morphogen.lattices.formfinding import Form, force_density_form, longest_struts
from morphogen.lattices.grading import Expression, Gradient
from morphogen.lattices.hierarchy import LatticeBeam, fractal_column, nested_lattice
from morphogen.lattices.jointfit import JointFit, fit_joints, fit_kinds
from morphogen.lattices.joints import Joints, joint_lengths
from morphogen.lattices.layout import (
    GroundStructure,
    TrussLayout,
    cell_layout,
    ground_structure,
    ground_structure_of,
    least_density,
    truss_layout,
)
from morphogen.lattices.nonlinear import FramePath, NonlinearFrame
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
from morphogen.lattices.tensegrity import (
    Tensegrity,
    expanded_octahedron,
    prism,
    truncated_tetrahedron,
)
from morphogen.lattices.tolerances import ToleranceStudy
from morphogen.lattices.validation import beam_versus_solid, solid_stiffness
from morphogen.lattices.zones import CellKind, cell_zones, joined, strut_factors, zoned_lattice

__all__ = [
    "SINTERED_PA12",
    "AsBuilt",
    "BeamModel",
    "BeamResult",
    "BucklingResult",
    "CellKind",
    "Decomposition",
    "DecompositionResult",
    "Expression",
    "Form",
    "FramePath",
    "Gradient",
    "GroundStructure",
    "Homogenized",
    "JointFit",
    "Joints",
    "LatticeBeam",
    "LatticeStructure",
    "Level",
    "Load",
    "ModeReport",
    "NodeSelection",
    "NonlinearFrame",
    "OptimizationResult",
    "RadiusOptimization",
    "Roughness",
    "SchurSurrogate",
    "StrutFrame",
    "Tensegrity",
    "ToleranceStudy",
    "TrussLayout",
    "UnitCell",
    "affine_stiffness",
    "analyze",
    "as_built",
    "as_built_image",
    "as_built_stiffness",
    "axial_diameter",
    "beam_versus_solid",
    "bending_diameters",
    "cell_layout",
    "cell_zones",
    "column_conditions",
    "coordinates",
    "cylindrical",
    "decompose",
    "displacement",
    "effective_diameters",
    "effective_stiffness",
    "expanded_octahedron",
    "fit_joints",
    "fit_kinds",
    "fixed",
    "force",
    "force_density_form",
    "fractal_column",
    "gravity",
    "ground_structure",
    "ground_structure_of",
    "joined",
    "joint_lengths",
    "lattice_structure",
    "least_density",
    "linear_buckling",
    "longest_struts",
    "moment",
    "nested_lattice",
    "offset_for_density",
    "optimize_radii",
    "parameterization",
    "periodic_cell",
    "pinned",
    "prism",
    "rough_image",
    "rough_stiffness",
    "section_circles",
    "solid_stiffness",
    "strut_angles",
    "strut_factors",
    "strut_frame",
    "strut_image",
    "strut_measures",
    "surface",
    "train_surrogate",
    "truncated_tetrahedron",
    "truss_layout",
    "with_plates",
    "zoned_lattice",
]
