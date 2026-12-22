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
* :mod:`~morphogen.structures.exports`: the fields for ParaView (VTU, XDMF), and the
  inputs of Abaqus, CalculiX and Code_Aster with the homogenized anisotropic material; the
  analysis solved by CalculiX, its results for ParaView with the script that shows them,
  and its fields compared with those of morphoGen (:func:`solve_with_calculix`);
* :mod:`~morphogen.structures.run`: the configuration files (``morphogen structure``) and
  the part filled with the architecture;
* :mod:`~morphogen.structures.verification`: the analysis checked on benchmarks of
  published reference values (NAFEMS LE1, LE10, LE11, T1, T3 and T4, Cook's membrane, the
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

from morphogen import _lazy
from morphogen.structures.conditions import (
    Condition,
    Selection,
    displacement,
    fixed,
    force,
    gravity,
    pressure,
    traction,
)
from morphogen.structures.exports import CalculixCheck, solve_with_calculix
from morphogen.structures.material import (
    CellFields,
    EffectiveMaterial,
    effective_material,
    rotation_matrix,
    von_mises,
)
from morphogen.structures.problem import StructuralProblem, StructuralResult, analyze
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

__all__ = [
    "CalculixCheck",
    "CellFields",
    "Condition",
    "EffectiveMaterial",
    "Selection",
    "StructuralProblem",
    "StructuralResult",
    "ThermalCondition",
    "ThermalProblem",
    "ThermalResult",
    "analyze",
    "conduct",
    "convection",
    "displacement",
    "effective_material",
    "fixed",
    "force",
    "gravity",
    "heat_flux",
    "heat_source",
    "pressure",
    "rotation_matrix",
    "solve_with_calculix",
    "temperature",
    "traction",
    "von_mises",
]

__getattr__, __dir__ = _lazy.attributes(__name__)
