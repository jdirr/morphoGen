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
  at risk of their work over realizations of a disordered solid and random directions.
"""

from morphogen.optimization.cell import PeriodicCell
from morphogen.optimization.filters import DensityFilter, Symmetry, heaviside
from morphogen.optimization.fracture import FractureDesign, cvar, optimize_fracture
from morphogen.optimization.intensity import IntensityDesign, IntensityOptimization
from morphogen.optimization.mma import MMA
from morphogen.optimization.morphing import (
    MorphingDesign,
    MorphingOptimization,
    MorphingTarget,
    hat_filter,
)
from morphogen.optimization.run import load_optimization_config, run_optimization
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
    "CellDesign",
    "CellOptimization",
    "Coverage",
    "DensityFilter",
    "FractureDesign",
    "IntensityDesign",
    "IntensityOptimization",
    "MorphingDesign",
    "MorphingOptimization",
    "MorphingTarget",
    "PeriodicCell",
    "Symmetry",
    "UnitDesign",
    "UnitOptimization",
    "UnitSet",
    "conductivity_bounds",
    "count_hinges",
    "cvar",
    "fibre_chains",
    "hat_filter",
    "heaviside",
    "initial_density",
    "load_optimization_config",
    "optimize_fracture",
    "run_optimization",
    "tensor_properties",
    "unit_coverage",
]
