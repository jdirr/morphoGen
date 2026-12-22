"""Kirigami: sheets cut by a pattern written in one line, the line notation of kirigami
(KiriSMILES, Hanakata 2026, arXiv:2612.00034), from the string to the mechanics of the
cut sheet.

The chain of a study:

* :mod:`morphogen.kirigami.notation`: the notation, parsed (:func:`parse`, a
  :class:`Design`, its faults located in the string, :class:`NotationError`) and expanded
  on a sheet (a :class:`Pattern` of cuts, holes and solids): slits, polyline cuts and
  cracks, holes and solids (polygons, ellipses, strips along Bezier curves), kerfs,
  mirrors, inversions and translated copies, and lattices of a motif; the canonical form
  of a string (:func:`canonical`) and the key of its geometry (:func:`geometry_key`), the
  same for every string of the same cuts;
* :mod:`morphogen.kirigami.checks`: whether a pattern can be cut and clamped
  (:func:`check`): pieces that reach the clamped ends or leave the sheet, cuts that cross,
  ligaments narrower than a width, the sheet cut in two or a piece cut loose, each fault
  located;
* :mod:`morphogen.kirigami.corpus`: twenty designs of the literature, written in the
  notation, with their sheets and sources;
* :mod:`morphogen.kirigami.mesh`: the triangles of a cut sheet (:func:`mesh_sheet`), the
  nodes along the cuts duplicated so that the cuts open, the size of the triangles graded
  from the tips of the cuts; the exact area of the material (:func:`material_area`);
* :mod:`morphogen.kirigami.plate`: the mechanics of the sheet pulled at its ends, a thin
  plate (Foppl-von Karman: its stiffness, the threshold and modes of its buckling out of
  its plane, the expansion of Koiter and its post-buckling path) or the geometrically
  exact membrane of the sheet held flat (St Venant-Kirchhoff or neo-Hookean, for the
  in-plane mechanisms of rotating units): :func:`simulate`;
* :mod:`morphogen.kirigami.shell`: the geometrically exact Kirchhoff-Love shell of the
  sheet (:class:`Shell`), for the rotations of tens of degrees of multi-cut actuators: its
  quadratic elements, the kinks across their edges penalized (the C0 interior penalty
  method), its path past the threshold, and probes of the tilt and the rotation of parts
  of the sheet;
* :mod:`morphogen.kirigami.files`: the meshes for other codes (gmsh, Abaqus, Nastran,
  VTK, XDMF), the cut files of a laser cutter (SVG, DXF), written and read back as a
  string, and the sheet as a solid to print (STL);
* :mod:`morphogen.kirigami.geometry`: the plane geometry behind the checks (distances
  between segments, the pixels of the material);
* :mod:`morphogen.kirigami.archimedean`: the sheets of the eleven Archimedean tilings
  (Avanzini & Mizzi 2026), cut by slits turned about their vertices
  (:class:`ArchimedeanSheet`, :func:`archimedean_tiling`): their geometry in closed form,
  the conditions of the paper, finite sheets as patterns, their moduli by finite elements.

The model ``kirigami`` (:class:`morphogen.models.Kirigami`) makes the cut sheet a
microstructure of morphoGen, a prism of its material; the command ``morphogen kirigami``
checks, keys, meshes, exports, imports and simulates a string.

The names of the notation are imported with the package; those of the other modules
when first used.
"""

from morphogen import _lazy
from morphogen.kirigami.notation import (
    Cut,
    Design,
    Hole,
    NotationError,
    Pattern,
    Solid,
    canonical,
    expand,
    geometry_key,
    parse,
    same_design,
)

#: The names of the package from its other modules, imported on first use
_LAZY = {
    "ArchimedeanSheet": "morphogen.kirigami.archimedean",
    "archimedean_tiling": "morphogen.kirigami.archimedean",
    "check": "morphogen.kirigami.checks",
    "CheckReport": "morphogen.kirigami.checks",
    "Issue": "morphogen.kirigami.checks",
    "mesh_sheet": "morphogen.kirigami.mesh",
    "material_area": "morphogen.kirigami.mesh",
    "SheetMesh": "morphogen.kirigami.mesh",
    "MeshError": "morphogen.kirigami.mesh",
    "Material": "morphogen.kirigami.plate",
    "PET": "morphogen.kirigami.plate",
    "Plate": "morphogen.kirigami.plate",
    "Membrane": "morphogen.kirigami.plate",
    "Shell": "morphogen.kirigami.shell",
    "simulate": "morphogen.kirigami.plate",
    "read_cut_file": "morphogen.kirigami.files",
    "write_svg": "morphogen.kirigami.files",
    "write_dxf": "morphogen.kirigami.files",
    "write_stl": "morphogen.kirigami.files",
    "write_mesh": "morphogen.kirigami.files",
}

__all__ = [
    "PET",
    "ArchimedeanSheet",
    "CheckReport",
    "Cut",
    "Design",
    "Hole",
    "Issue",
    "Material",
    "Membrane",
    "MeshError",
    "NotationError",
    "Pattern",
    "Plate",
    "SheetMesh",
    "Shell",
    "Solid",
    "archimedean_tiling",
    "canonical",
    "check",
    "expand",
    "geometry_key",
    "material_area",
    "mesh_sheet",
    "parse",
    "read_cut_file",
    "same_design",
    "simulate",
    "write_dxf",
    "write_mesh",
    "write_stl",
    "write_svg",
]

__getattr__, __dir__ = _lazy.attributes(__name__, _LAZY)
