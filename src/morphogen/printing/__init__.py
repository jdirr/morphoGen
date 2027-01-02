"""Additive manufacturing of the microstructures: the processes and their limits, and the
toolpaths of parts; with them, the checks of printability and the fixes of
:mod:`morphogen.analysis.printability` and the parts written by
:mod:`morphogen.io.printing`, gathered here.

* :mod:`~morphogen.printing.processes`: the processes and their limits (thinnest wall
  and strut, narrowest hole, drain opening, self-supporting angle, bridge, layer, beam
  or nozzle), each with its references, and their values for a machine of one's own;
* :mod:`~morphogen.printing.literature`: what the peer-reviewed literature reports on
  those limits (:func:`evidence`: the values built, failed and recommended, with their
  materials and sources), each limit of a process against it (:func:`compare_literature`),
  and its laws: the roughness of the steps of the layers (:func:`stair_step_roughness`,
  :func:`surface_roughness`), the tracks of a deposited wall (:func:`deposited_wall`);
* :mod:`~morphogen.printing.deposited_walls`: walls of directed energy deposition as built
  (:class:`DepositedWall`), the relief of their faces identified in a scan, drawn with the
  same statistics, and what it does to their stiffness (:func:`section_moduli`);
* :mod:`~morphogen.printing.lined_walls`: walls lined with continuous fibres, strips of filament
  that follow the walls of a sheet (:class:`Lining`, :class:`LinedWalls`): their stiffness point
  by point, their moduli in stretching and in bending, and the compression that kinks them;
* :func:`printability`: what a process cannot build in a part, on its voxels and exactly
  for the struts of lattices (a :class:`~morphogen.analysis.printability.Printability`,
  its findings and the map of the voxels at fault); :func:`build_directions` ranks the
  axes to build along, :func:`make_printable` removes the faults;
* :func:`write_part`: the part written for printing, its surface as STL or 3MF or its
  struts as a 3MF beam lattice, checked and fixed on the way (what
  :func:`morphogen.export` calls for ``.stl`` and ``.3mf``);
* :mod:`~morphogen.printing.toolpaths`: the toolpaths of a part, layer by layer (the
  contours and hatches of a beam, the perimeters and infill of beads), written with the
  Toolpath extension of 3MF, as G-code or as the commands of a laser point by point
  (:func:`toolpath`, a :class:`Toolpath`), the infill of beads in the patterns of
  :mod:`morphogen.models.infills`;
* :mod:`~morphogen.printing.beads`: the solid that the beads of a toolpath or of a file of
  G-code leave, with the gaps between them (:func:`printed_solid`), whose porosity and
  stiffness are then those of any microstructure;
* :mod:`~morphogen.printing.asbuilt`: parts of any shape as powder bed fusion builds them,
  their surfaces moved by their slope (:func:`as_built_part`), and the sections of channels
  as built (:func:`as_built_channel`) or to draw for a round one
  (:func:`compensated_channel`);
* :mod:`~morphogen.printing.footprint`: the environmental impact of a printed part, of its
  materials and of the electricity of its print (:class:`Footprint`), and what its performance
  costs beside other parts (:func:`compare_footprints`).

::

    import morphogen as mg

    micro = mg.models.StrutLattice(cell="bcc", cell_size=2.0, strut_radius=0.15).generate(
        mg.Domain(size=10.0, periodic=False, unit="mm"))
    report = mg.printing.printability(micro, "pbf_lb_m")
    print(report)                         # the findings, check by check
    report.write("lattice_printability.json")
    image = mg.printing.make_printable(micro, "pbf_lb_m", fixes=["islands", "trapped"])
    mg.printing.toolpath(micro, "pbf_lb_m").write("lattice_toolpath.3mf")
"""

from morphogen.analysis.printability import (
    CHECKS,
    FIXES,
    LABELS,
    Finding,
    Printability,
    build_directions,
    make_printable,
    printability,
    self_supported,
)
from morphogen.io.printing import part_surface, write_part
from morphogen.printing import literature
from morphogen.printing.asbuilt import (
    Channel,
    as_built_channel,
    as_built_part,
    compensated_channel,
)
from morphogen.printing.beads import printed_solid
from morphogen.printing.deposited_walls import DepositedWall, FaceRelief, section_moduli
from morphogen.printing.footprint import (
    Footprint,
    FootprintComparison,
    ImpactFactors,
    compare_footprints,
    impact_factors,
)
from morphogen.printing.lined_walls import LinedWalls, Lining
from morphogen.printing.literature import (
    Comparison,
    Evidence,
    deposited_wall,
    evidence,
    stair_step_roughness,
    surface_roughness,
)
from morphogen.printing.literature import compare as compare_literature
from morphogen.printing.processes import (
    Process,
    get_process,
    length_unit,
    list_processes,
    load_processes,
    resolve_process,
    sources,
)
from morphogen.printing.toolpaths import Toolpath, ToolpathLayer, process_kind, toolpath

__all__ = [
    "CHECKS",
    "FIXES",
    "LABELS",
    "Channel",
    "Comparison",
    "DepositedWall",
    "Evidence",
    "FaceRelief",
    "Finding",
    "Footprint",
    "FootprintComparison",
    "ImpactFactors",
    "LinedWalls",
    "Lining",
    "Printability",
    "Process",
    "Toolpath",
    "ToolpathLayer",
    "as_built_channel",
    "as_built_part",
    "build_directions",
    "compare_footprints",
    "compare_literature",
    "compensated_channel",
    "deposited_wall",
    "evidence",
    "get_process",
    "impact_factors",
    "length_unit",
    "list_processes",
    "literature",
    "load_processes",
    "make_printable",
    "part_surface",
    "printability",
    "printed_solid",
    "process_kind",
    "resolve_process",
    "section_moduli",
    "self_supported",
    "sources",
    "stair_step_roughness",
    "surface_roughness",
    "toolpath",
    "write_part",
]
