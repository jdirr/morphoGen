"""Topology optimization of periodic cells by inverse homogenization.

* :mod:`morphogen.optimization.cell`: homogenized tensors of voxel cells with graded
  moduli and their exact sensitivities (FFT-preconditioned conjugate gradients);
* :mod:`morphogen.optimization.filters`: density filter, Heaviside projection, symmetry;
* :mod:`morphogen.optimization.mma`: method of moving asymptotes (Svanberg);
* :mod:`morphogen.optimization.topology`: objectives (bulk and shear moduli, Poisson's
  ratio, conductivity, target stiffness or conductivity tensor) and methods (OC, MMA,
  BESO, hybrid cellular automaton, TOBS); the bounds of two-phase conductors;
* :mod:`morphogen.optimization.tobs`: topology optimization of binary structures
  (Sivapuram & Picelli 2018), the variables 0 or 1 at every iteration, each step an
  integer linear program;
* :mod:`morphogen.optimization.units`: designs of units, whose variables are the units of
  a microstructure, each kept or removed whole: the particles of Boolean or Cox models and
  packings, the fibres of networks, the struts of lattices, the grains of tessellations;
* :mod:`morphogen.optimization.intensity`: designs of the intensity of random models, the
  retention field of an independent thinning of their units, for the properties of their
  realizations (the random model designed: ``thinned``);
* :mod:`morphogen.optimization.shape`: shape sensitivities on conforming meshes, the
  derivatives of homogenized tensors with respect to the parameters of an implicit
  geometry through the velocity of the nodes of its interfaces;
* :mod:`morphogen.optimization.run`: configuration files and outputs
  (``morphogen optimize``);
* :mod:`morphogen.optimization.morphing`: the inverse design of active structures, the
  layout of materials that expand with a stimulus for target shapes at equilibrium or in
  time;
* :mod:`morphogen.optimization.fracture`: the cells of the plane designed for their fracture,
  stochastic fracture topology optimization (Berkovich & Buehler 2026): the conditional value
  at risk of their work over realizations of a disordered solid and random directions;
* :mod:`morphogen.optimization.family`: the families of a cell, thickened and thinned about its
  skeleton, their conductivity and stiffness as laws of the density, and frames;
* :mod:`morphogen.optimization.joints`: how well heat crosses from one cell to another;
* :mod:`morphogen.optimization.heat`: parts designed for the conduction of heat, of solid or of
  graded cells, and the certified lower bound of the compliance of every structure of their
  volume; :mod:`morphogen.optimization.heat_parts`, their finite elements (grids, CAD files);
  :mod:`morphogen.optimization.heat_run`, their configuration files (``morphogen optimize``);
* :mod:`morphogen.optimization.stiffness`: parts designed for their stiffness, their natural
  frequencies or their mass, solid and void, and the proved bound of every design of their grid;
  :mod:`morphogen.optimization.stiffness_parts`, their voxels, zones, supports, loads and carried
  masses; :mod:`morphogen.optimization.multigrid`, the solver;
  :mod:`morphogen.optimization.stiffness_stress`, the limits on their stresses;
  :mod:`morphogen.optimization.stiffness_body`, the smooth body of a design, meshed and solved
  again; :mod:`morphogen.optimization.stiffness_cad`, its CAD body;
  :mod:`morphogen.optimization.stiffness_shape`, this body corrected from its stresses;
  :mod:`morphogen.optimization.stiffness_run`, their configuration files;
* :mod:`morphogen.optimization.stiffness_architecture`: the same parts made of walls or struts
  turned along what they bear; :mod:`morphogen.optimization.stiffness_drawing`, the walls and the
  struts themselves, drawn with a least thickness on finer voxels.
"""

from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.family import (
    CellFamily,
    DensityLaw,
    cell_frame,
    model_law,
    sample_law,
)
from morphogen.optimization.filters import DensityFilter, Symmetry, heaviside
from morphogen.optimization.fracture import FractureDesign, cvar, optimize_fracture
from morphogen.optimization.heat import (
    ConductionBound,
    HeatDesign,
    HeatOptimization,
    conduction_bound,
    wall_conductivity,
)
from morphogen.optimization.heat_parts import GridPart, MeshPart
from morphogen.optimization.heat_run import load_heat_config, run_heat_design
from morphogen.optimization.intensity import IntensityDesign, IntensityOptimization
from morphogen.optimization.joints import CellJoint, cell_joint
from morphogen.optimization.mma import MMA
from morphogen.optimization.morphing import (
    MorphingDesign,
    MorphingOptimization,
    MorphingTarget,
    hat_filter,
)
from morphogen.optimization.run import load_optimization_config, run_optimization
from morphogen.optimization.stiffness import (
    StiffnessBound,
    StiffnessDesign,
    StiffnessOptimization,
)
from morphogen.optimization.stiffness_architecture import (
    ArchitectedDesign,
    ArchitectedOptimization,
    Architecture,
)
from morphogen.optimization.stiffness_body import DesignBody
from morphogen.optimization.stiffness_parts import StiffnessPart, StiffnessState, Zone
from morphogen.optimization.stiffness_run import load_stiffness_config, run_stiffness_design
from morphogen.optimization.stiffness_stress import StressLimits
from morphogen.optimization.topology import (
    METHODS,
    OBJECTIVES,
    CellDesign,
    CellOptimization,
    conductivity_bounds,
    count_hinges,
    initial_density,
    tensor_properties,
)
from morphogen.optimization.units import (
    Coverage,
    UnitDesign,
    UnitOptimization,
    UnitSet,
    fibre_chains,
    unit_coverage,
)

__all__ = [
    "METHODS",
    "MMA",
    "OBJECTIVES",
    "ArchitectedDesign",
    "ArchitectedOptimization",
    "Architecture",
    "CellDesign",
    "CellFamily",
    "CellJoint",
    "CellOptimization",
    "ConductionBound",
    "Coverage",
    "DensityFilter",
    "DensityLaw",
    "DesignBody",
    "FractureDesign",
    "GridPart",
    "HeatDesign",
    "HeatOptimization",
    "IntensityDesign",
    "IntensityOptimization",
    "MeshPart",
    "MorphingDesign",
    "MorphingOptimization",
    "MorphingTarget",
    "PeriodicCell",
    "StiffnessBound",
    "StiffnessDesign",
    "StiffnessOptimization",
    "StiffnessPart",
    "StiffnessState",
    "StressLimits",
    "Symmetry",
    "UnitDesign",
    "UnitOptimization",
    "UnitSet",
    "Zone",
    "cell_frame",
    "cell_joint",
    "conduction_bound",
    "conductivity_bounds",
    "count_hinges",
    "cvar",
    "fibre_chains",
    "hat_filter",
    "heaviside",
    "initial_density",
    "load_heat_config",
    "load_optimization_config",
    "load_stiffness_config",
    "model_law",
    "optimize_fracture",
    "run_heat_design",
    "run_optimization",
    "run_stiffness_design",
    "sample_law",
    "tensor_properties",
    "unit_coverage",
    "wall_conductivity",
]
