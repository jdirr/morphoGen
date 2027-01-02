"""Topology optimization of solid parts: where to put the material of a part, for its stiffness, its
strength, its natural frequencies or its mass, from the voxels of a box to a CAD body whose own
stresses are checked.

* :mod:`~morphogen.optimization.solid_parts.part`: the part to design, its voxels, its zones, its
  supports, its loads and the masses that it carries; :mod:`~morphogen.optimization.solid_parts.
  bolts`, a part held and loaded by bolts;
* :mod:`~morphogen.optimization.solid_parts.optimizer`: the optimization, solid and void, and the
  proved bound of every design of its grid; :mod:`~morphogen.optimization.solid_parts.stress`, the
  limits on its stresses;
* :mod:`~morphogen.optimization.solid_parts.architecture`: the same part made of walls or struts
  turned along what they bear; :mod:`~morphogen.optimization.solid_parts.drawing`, the walls and
  the struts themselves, drawn with a least thickness on finer voxels;
* :mod:`~morphogen.optimization.solid_parts.graded`: the same part made of the cells of a family,
  each of its own density, drawn and solved again;
* :mod:`~morphogen.optimization.solid_parts.body`: the smooth body of a design, meshed and solved
  again; :mod:`~morphogen.optimization.solid_parts.cad`, its CAD body;
  :mod:`~morphogen.optimization.solid_parts.shape`, this body corrected from its own stresses;
* :mod:`~morphogen.optimization.solid_parts.run`: configuration files (``morphogen optimize``, a
  section ``solid_part_design``).
"""

from morphogen.optimization.solid_parts.architecture import (
    ArchitectedDesign,
    ArchitectedOptimization,
    Architecture,
)
from morphogen.optimization.solid_parts.body import DesignBody
from morphogen.optimization.solid_parts.bolts import (
    Component,
    Fastener,
    bolt_forces,
    bolted_part,
    find_bore,
)
from morphogen.optimization.solid_parts.cad import write_design
from morphogen.optimization.solid_parts.drawing import draw
from morphogen.optimization.solid_parts.graded import GradedPartDesign, GradedPartOptimization
from morphogen.optimization.solid_parts.optimizer import (
    SolidPartBound,
    SolidPartDesign,
    SolidPartOptimization,
)
from morphogen.optimization.solid_parts.part import SolidPart, SolidPartState, Zone
from morphogen.optimization.solid_parts.run import load_solid_part_config, run_solid_part_design
from morphogen.optimization.solid_parts.shape import shape_design
from morphogen.optimization.solid_parts.stress import StressLimits

__all__ = [
    "ArchitectedDesign",
    "ArchitectedOptimization",
    "Architecture",
    "Component",
    "DesignBody",
    "Fastener",
    "GradedPartDesign",
    "GradedPartOptimization",
    "SolidPart",
    "SolidPartBound",
    "SolidPartDesign",
    "SolidPartOptimization",
    "SolidPartState",
    "StressLimits",
    "Zone",
    "bolt_forces",
    "bolted_part",
    "draw",
    "find_bore",
    "load_solid_part_config",
    "run_solid_part_design",
    "shape_design",
    "write_design",
]
