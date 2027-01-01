"""Structures from CAD files: the envelope of a part read from its CAD file
(:mod:`morphogen.io.cad`), computed with the homogenized behaviour of an architecture of
morphoGen, or filled with that architecture.

* :mod:`~morphogen.structures.material`: the effective stiffness of the periodic cell of a
  model at its relative density (or a stiffness given), its axes turned in the part, the
  stresses of its solid under a macroscopic strain, and its effective conductivity, thermal
  expansion and heat capacity;
* :mod:`~morphogen.structures.conditions`: the boundary conditions and loads, on CAD faces
  or on geometric selections;
* :mod:`~morphogen.structures.problem`: the linear elastic static analysis of the part
  (4-node or 10-node tetrahedra), its displacements, macroscopic strains and stresses,
  compliance, reactions, and the local stresses of the architecture at the most loaded
  points; the thermal strains of a temperature of the part;
* :mod:`~morphogen.structures.thermal`: the conduction of heat in the part, steady or
  transient (the θ-method), under temperatures, fluxes, exchanges with a fluid and sources;
  its temperature strains the part;
* :mod:`~morphogen.structures.connections`: the points joined to faces without added
  stiffness: the masses that the part carries, the forces that act away from it;
* :mod:`~morphogen.structures.vibration`: the natural frequencies and modes of the part, with
  the masses that it carries;
* :mod:`~morphogen.structures.buckling`: by how much its loads can grow before it buckles;
* :mod:`~morphogen.structures.grains`: the grains of a part of a polycrystal, the stress of
  each from the homogenized analysis (the grains are not meshed), and the law of the largest;
* :mod:`~morphogen.structures.resolved`: the analysis grain by grain, on a mesh that follows
  the grain boundaries (:mod:`morphogen.mesh.grains`);
* :mod:`~morphogen.structures.domains`: the mesh shared between the processes of a cluster
  (or the threads of a machine), a grain whole on one of them, and its solver by adaptive
  multipreconditioned FETI;
* :mod:`~morphogen.structures.exports`: the fields for ParaView (VTU, XDMF), and the
  inputs of Abaqus, CalculiX and Code_Aster with the homogenized anisotropic material; the
  analysis solved by CalculiX, its results for ParaView with the script that shows them,
  and its fields compared with those of morphoGen (:func:`solve_with_calculix`);
* :mod:`~morphogen.structures.run`: the configuration files (``morphogen structure``) and
  the part filled with the architecture;
* :mod:`~morphogen.structures.verification`: the analysis checked on benchmarks of
  published reference values (NAFEMS LE1, LE10, LE11, FV32, T1, T3 and T4, Cook's membrane, the
  thick sphere under a radial flow of heat; ``morphogen verify``) and the convergence of
  its meshes (Richardson's extrapolation).

Typical use::

    from morphogen.io.cad import mesh_cad
    from morphogen.structures import analyze, effective_material, fixed, force

    gyroid = effective_material({"type": "tpms", "surface": "gyroid", "variant": "sheet",
                                 "cell_size": 5.0}, "stainless_316l",
                                units="MPa mm t/mm^3", volume_fraction=0.3)
    mesh = mesh_cad("bracket.step", size=3.0, order=2)
    result = analyze(mesh, gyroid, [fixed({"faces": [4]}),
                                    force({"plane": {"x": "max"}}, [0, 0, -500])])
    result.write_vtu("bracket.vtu")
"""

from morphogen.structures.buckling import Buckling, buckling_factors
from morphogen.structures.conditions import (
    Condition,
    Selection,
    centrifugal,
    displacement,
    fixed,
    force,
    gravity,
    mass,
    pressure,
    traction,
)
from morphogen.structures.connections import Connection, connect
from morphogen.structures.domains import Domains, run_on_ranks
from morphogen.structures.exports import (
    CalculixCheck,
    CalculixModes,
    buckling_with_calculix,
    modes_with_calculix,
    solve_with_calculix,
)
from morphogen.structures.grains import (
    GrainStresses,
    LargestGrain,
    PartGrains,
    graded_size,
    grain_stresses,
    largest_grain,
    neighbour_scatter,
    part_grains,
)
from morphogen.structures.material import (
    CellFields,
    EffectiveMaterial,
    effective_material,
    rotation_matrix,
    von_mises,
)
from morphogen.structures.problem import StructuralProblem, StructuralResult, analyze
from morphogen.structures.resolved import GrainProblem, analyze_grains, resolved_stresses
from morphogen.structures.thermal import (
    ThermalCondition,
    ThermalProblem,
    ThermalResult,
    conduct,
    convection,
    heat_flux,
    heat_source,
    temperature,
)
from morphogen.structures.vibration import Modes, natural_modes

__all__ = [
    "Buckling",
    "CalculixCheck",
    "CalculixModes",
    "CellFields",
    "Condition",
    "Connection",
    "Domains",
    "EffectiveMaterial",
    "GrainProblem",
    "GrainStresses",
    "LargestGrain",
    "Modes",
    "PartGrains",
    "Selection",
    "StructuralProblem",
    "StructuralResult",
    "ThermalCondition",
    "ThermalProblem",
    "ThermalResult",
    "analyze",
    "analyze_grains",
    "buckling_factors",
    "buckling_with_calculix",
    "centrifugal",
    "conduct",
    "connect",
    "convection",
    "displacement",
    "effective_material",
    "fixed",
    "force",
    "graded_size",
    "grain_stresses",
    "gravity",
    "heat_flux",
    "heat_source",
    "largest_grain",
    "mass",
    "modes_with_calculix",
    "natural_modes",
    "neighbour_scatter",
    "part_grains",
    "pressure",
    "resolved_stresses",
    "rotation_matrix",
    "run_on_ranks",
    "solve_with_calculix",
    "temperature",
    "traction",
    "von_mises",
]
