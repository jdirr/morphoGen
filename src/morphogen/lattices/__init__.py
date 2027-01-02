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
* :mod:`~morphogen.lattices.damage`: the structure without each of its joints or struts under
  many load cases: its stresses, displacements and buckling, and its critical joints
  (:mod:`~morphogen.lattices.stability`: the exact stiffness of a strut under an axial force, and
  the verdict on the stability of a frame);
* :mod:`~morphogen.lattices.sizing`: the radii of the struts for the least mass under limits on
  stresses, buckling and displacements, for many load cases and for any lost joint or strut;
* :mod:`~morphogen.lattices.failsafe`: the trusses of least volume that carry their loads after
  the loss of any bar or joint, with the proof of it;
* :mod:`~morphogen.lattices.resistance`: the electrical resistance of a network of struts, and
  its change at each broken strut;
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
from morphogen.lattices.damage import (
    DamageReport,
    Hit,
    Limits,
    LoadedFrame,
    damage_check,
    joint_hits,
    strut_hits,
    support_paths,
    zone_hits,
)
from morphogen.lattices.decomposition import Decomposition, DecompositionResult, decompose
from morphogen.lattices.failsafe import FailSafeLayout, failsafe_layout, load_factor
from morphogen.lattices.grading import Expression, Gradient
from morphogen.lattices.hierarchy import LatticeBeam, fractal_column, nested_lattice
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
from morphogen.lattices.resistance import StrutNetwork
from morphogen.lattices.roughness import Roughness, rough_image, rough_stiffness
from morphogen.lattices.sizing import SizingResult, size_struts
from morphogen.lattices.structure import (
    LatticeStructure,
    coordinates,
    cylindrical,
    lattice_structure,
    surface,
)
from morphogen.lattices.tolerances import ToleranceStudy
from morphogen.lattices.validation import beam_versus_solid, solid_stiffness

__all__ = [
    "SINTERED_PA12",
    "AsBuilt",
    "BeamModel",
    "BeamResult",
    "BucklingResult",
    "DamageReport",
    "Decomposition",
    "DecompositionResult",
    "Expression",
    "FailSafeLayout",
    "FramePath",
    "Gradient",
    "GroundStructure",
    "Hit",
    "Homogenized",
    "Joints",
    "LatticeBeam",
    "LatticeStructure",
    "Level",
    "Limits",
    "Load",
    "LoadedFrame",
    "ModeReport",
    "NodeSelection",
    "NonlinearFrame",
    "OptimizationResult",
    "RadiusOptimization",
    "Roughness",
    "SchurSurrogate",
    "SizingResult",
    "StrutFrame",
    "StrutNetwork",
    "ToleranceStudy",
    "TrussLayout",
    "UnitCell",
    "analyze",
    "as_built",
    "as_built_image",
    "as_built_stiffness",
    "axial_diameter",
    "beam_versus_solid",
    "bending_diameters",
    "cell_layout",
    "column_conditions",
    "coordinates",
    "cylindrical",
    "damage_check",
    "decompose",
    "displacement",
    "effective_diameters",
    "effective_stiffness",
    "failsafe_layout",
    "fixed",
    "force",
    "fractal_column",
    "gravity",
    "ground_structure",
    "ground_structure_of",
    "joint_hits",
    "joint_lengths",
    "lattice_structure",
    "least_density",
    "linear_buckling",
    "load_factor",
    "moment",
    "nested_lattice",
    "offset_for_density",
    "optimize_radii",
    "parameterization",
    "periodic_cell",
    "pinned",
    "rough_image",
    "rough_stiffness",
    "section_circles",
    "size_struts",
    "solid_stiffness",
    "strut_angles",
    "strut_frame",
    "strut_hits",
    "strut_image",
    "strut_measures",
    "support_paths",
    "surface",
    "train_surrogate",
    "truss_layout",
    "with_plates",
    "zone_hits",
]
