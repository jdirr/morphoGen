"""CAD files as the envelope of a part: the solids of STEP, IGES and BREP files read by
the OpenCascade kernel of gmsh (the extra ``cad``), the closed triangle surfaces of the
other formats, the files of proprietary CAD programs converted to STEP by these programs;
the envelope triangulated with its volume, area and box, its faces numbered for the
boundary conditions, and the tetrahedral mesh of its solids.

**Reading** (:func:`read_cad`). STEP files (``.step``, ``.stp``) and IGES files
(``.iges``, ``.igs``) declare their unit of length (:func:`step_length_unit`,
:func:`iges_length_unit`), and the reader converts their coordinates to ``unit``, by
default the unit of the file; BREP files (``.brep``, ``.brp``) have none, their
coordinates are in ``file_unit`` (millimetres by default). ``file_unit`` also overrides
the unit that a file declares, when it is wrong. The solids keep the names of the file
(the products of a STEP file). The trimmed surfaces of an IGES file that bound no solid
are sewn: each group of surfaces whose boxes touch becomes the solid of its closed shell.
Solids that touch are cut along their contact (the fragments of their union), so that
they share the faces between them and their mesh is conforming.

Triangle meshes (STL, OBJ, PLY, OFF by :func:`morphogen.mesh.distance.read_surface`, 3MF,
3DM) are read in ``file_unit``: each closed shell bounds a solid, the shells inside
another being its cavities; the faces of a mesh are the pieces of its surface between its
sharp edges, those whose dihedral angle exceeds ``angle``.

**Faces.** Every face of the boundary has a number, the tag of the face of the CAD
kernel, the same at each reading of the file with the same options (:class:`CadFace`:
the kind of its surface, its area, centroid and mean outward normal, the solid it bounds).
The boundary conditions of a structure name faces by these numbers, or select them by
their geometry (:mod:`morphogen.structures.conditions`).

**The envelope** (:class:`CadBody`) is the closed triangulation of the boundary of the
solids, its triangles oriented outwards and labelled by their face; its volume and area
are those of the kernel (exact for the solids of a STEP file), its box that of the
triangulation.

**Meshes** (:func:`mesh_cad`). The solids are meshed by gmsh with tetrahedra of 4 or 10
nodes, of size ``size`` at most, refined where the faces curve (``curvature`` elements per
turn); the middle nodes of 10-node elements lie on the curved faces of the CAD geometry.
Every face of an element on the boundary is labelled by its CAD face (:class:`CadMesh`),
the phase of an element is the index of its solid.

**Proprietary formats.** No open library reads the files of CATIA (``.CATPart``,
``.CATProduct``), SolidWorks (``.sldprt``, ``.sldasm``), Inventor (``.ipt``, ``.iam``), NX
and Creo (``.prt``), Parasolid (``.x_t``, ``.x_b``) or Solid Edge (``.par``, ``.asm``):
:func:`convert_to_step` drives CATIA V5 or SolidWorks on Windows, when they are installed,
by their automation interface (the package ``pywin32``) to export the part as STEP, and
:func:`read_cad` does so for their files; for the others, the error says to export STEP
from the CAD program.
"""

from __future__ import annotations

import contextlib
import math
import os
import re
import sys
import tempfile
import threading
import warnings
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen.mesh.surface import SurfaceMesh
from morphogen.mesh.tetra import TET_FACES, TetMesh

#: The units of length of the parts, and the millimetres of each
UNITS = {
    "micron": 1e-3,
    "millimeter": 1.0,
    "centimeter": 10.0,
    "meter": 1000.0,
    "inch": 25.4,
    "foot": 304.8,
}
#: Other names of the units
UNIT_ALIASES = {
    "um": "micron", "µm": "micron", "micrometer": "micron", "micrometre": "micron",
    "mm": "millimeter", "millimetre": "millimeter", "cm": "centimeter",
    "centimetre": "centimeter", "m": "meter", "metre": "meter", "in": "inch",
    "inches": "inch", "ft": "foot", "feet": "foot",
}  # fmt: skip
#: The codes of the units for the target unit of the OpenCascade reader
_OCC = {"micron": "UM", "millimeter": "MM", "centimeter": "CM", "meter": "M", "inch": "INCH",
        "foot": "FT"}  # fmt: skip
#: The other units that files declare, their code for the reader
_OCC_OTHERS = {"kilometer": "KM", "mil": "MIL", "mile": "MI", "microinch": "UIN"}
#: The suffixes of the files read by the OpenCascade kernel
STEP_SUFFIXES = (".step", ".stp")
IGES_SUFFIXES = (".iges", ".igs")
BREP_SUFFIXES = (".brep", ".brp")
CAD_SUFFIXES = STEP_SUFFIXES + IGES_SUFFIXES + BREP_SUFFIXES
#: The suffixes of the triangle meshes
MESH_SUFFIXES = (".stl", ".obj", ".ply", ".off", ".3mf", ".3dm")
#: The proprietary formats, and the program that writes each suffix
NATIVE = {
    ".catpart": "CATIA V5",
    ".catproduct": "CATIA V5",
    ".sldprt": "SolidWorks",
    ".sldasm": "SolidWorks",
    ".ipt": "Autodesk Inventor",
    ".iam": "Autodesk Inventor",
    ".prt": "Siemens NX or PTC Creo",
    ".x_t": "Parasolid",
    ".x_b": "Parasolid",
    ".par": "Solid Edge",
    ".psm": "Solid Edge",
    ".asm": "Solid Edge or PTC Creo",
    ".3dxml": "the 3DEXPERIENCE platform",
}
#: The programs that :func:`convert_to_step` drives, their automation names (ProgID) and
#: the suffixes of their files
PROGRAMS = {
    "catia": ("CATIA.Application", (".catpart", ".catproduct")),
    "solidworks": ("SldWorks.Application", (".sldprt", ".sldasm")),
}
#: The names of the units of STEP files: the SI prefixes of the metre and the names of
#: the units based on it
_STEP_PREFIXES = {"$": "meter", ".MILLI.": "millimeter", ".CENTI.": "centimeter",
                  ".MICRO.": "micron", ".DECI.": "decimeter", ".KILO.": "kilometer"}  # fmt: skip
_STEP_NAMES = {"INCH": "inch", "FOOT": "foot", "MILLIMETRE": "millimeter",
               "MILLIMETER": "millimeter", "METRE": "meter", "METER": "meter",
               "CENTIMETRE": "centimeter", "CENTIMETER": "centimeter", "MICRON": "micron",
               "MIL": "mil", "YARD": "yard", "MILE": "mile"}  # fmt: skip
#: The units of IGES files by their flag (global parameter 14)
_IGES_UNITS = {1: "inch", 2: "millimeter", 4: "foot", 5: "mile", 6: "meter", 7: "kilometer",
               8: "mil", 9: "micron", 10: "centimeter", 11: "microinch"}  # fmt: skip
#: The size of the triangles of the envelope, the diagonal of the box over this number
ENVELOPE_DIVISIONS = 30
#: The elements along a turn of a curved face, by default
CURVATURE = 12
#: The growth of the elements with the distance to the faces of a size of their own
GROWTH = 0.4

_LOCK = threading.RLock()


def unit_name(unit) -> str:
    """The name of a unit of length of :data:`UNITS` (or one of its aliases)."""
    key = str(unit).strip().lower()
    key = UNIT_ALIASES.get(key, key)
    if key not in UNITS:
        raise ValueError(f"unit: one of {', '.join(UNITS)}, got {unit!r}")
    return key


def _suffix(path: Path) -> str:
    """The suffix that names the format of a file (``.prt`` of the versions ``.prt.3`` of
    Creo)."""
    name = path.name.lower()
    match = re.search(r"\.(prt|asm)\.\d+$", name)
    return "." + match.group(1) if match else path.suffix.lower()


# -- the units of the files ---------------------------------------------------------------


def step_length_unit(path) -> str | None:
    """The unit of length that a STEP file declares (that of its global units, as a name of
    :data:`UNITS` when it is one: ``millimeter``, ``inch``...), or None."""
    text = Path(path).read_text(encoding="latin-1", errors="replace")
    entities = {}
    for m in re.finditer(r"#(\d+)\s*=\s*([^;]*?UNIT[^;]*);", text, re.S):
        entities[int(m.group(1))] = re.sub(r"\s+", "", m.group(2))
    candidates = []
    for body in entities.values():
        if "GLOBAL_UNIT_ASSIGNED_CONTEXT" in body:
            refs = re.search(r"GLOBAL_UNIT_ASSIGNED_CONTEXT\(\(([^)]*)\)", body)
            if refs:
                candidates += [int(r) for r in re.findall(r"#(\d+)", refs.group(1))]
    candidates += [k for k, body in entities.items() if "LENGTH_UNIT()" in body]
    for k in candidates:
        body = entities.get(k, "")
        if "LENGTH_UNIT()" not in body:
            continue
        si = re.search(r"SI_UNIT\(([^,]*),\.METRE\.\)", body)
        if si:
            return _STEP_PREFIXES.get(si.group(1), si.group(1).strip(".").lower() + "meter")
        named = re.search(r"CONVERSION_BASED_UNIT\('([^']*)'", body)
        if named:
            name = named.group(1).strip().upper()
            return _STEP_NAMES.get(name, name.lower())
    return None


def _iges_fields(text: str) -> list[str]:
    """The parameters of the global section of an IGES file (its delimiters read from its
    first two parameters, the strings of Hollerith read as they are)."""
    out: list[str] = []
    delimiter, end = ",", ";"
    i, n = 0, len(text)
    hollerith = re.compile(r"\s*(\d+)H")
    while i < n:
        m = hollerith.match(text, i)
        if m:
            k = int(m.group(1))
            out.append(text[m.end() : m.end() + k])
            i = m.end() + k
        else:
            j = i
            while j < n and text[j] not in (delimiter, end):
                j += 1
            out.append(text[i:j].strip())
            i = j
        if len(out) == 1 and out[0] and m:
            delimiter = out[0]
        elif len(out) == 2 and out[1] and m:
            end = out[1]
        if i >= n or text[i] == end:
            break
        i += 1
    return out


def iges_length_unit(path) -> str | None:
    """The unit of length that an IGES file declares (its units flag, the 14th parameter
    of its global section), or None."""
    lines = Path(path).read_text(encoding="latin-1", errors="replace").splitlines()
    text = "".join(line[:72] for line in lines if len(line) >= 73 and line[72] == "G")
    fields = _iges_fields(text)
    if len(fields) < 14:
        return None
    try:
        flag = int(float(fields[13]))
    except ValueError:
        return None
    if flag == 3 and len(fields) > 14:  # the name of the unit
        name = fields[14].strip().upper()
        return {"MM": "millimeter", "CM": "centimeter", "M": "meter", "IN": "inch",
                "INCH": "inch", "FT": "foot", "UM": "micron"}.get(name, name.lower())  # fmt: skip
    return _IGES_UNITS.get(flag)


# -- the proprietary formats ----------------------------------------------------------------


def _native_error(path: Path, suffix: str) -> ValueError:
    program = NATIVE[suffix]
    return ValueError(
        f"{path.name}: a file of {program}, which no open library reads: export the part "
        f"from {program} as STEP (AP214 or AP242), then read the .step file"
    )


def convert_to_step(path, target=None, *, program: str | None = None, dispatch=None) -> Path:
    """The STEP file of a part in the format of a proprietary CAD program, exported by
    that program: CATIA V5 (``.CATPart``, ``.CATProduct``: the document opened,
    ``ExportData(target, "stp")``) or SolidWorks (``.sldprt``, ``.sldasm``: the document
    opened, saved as STEP), driven on Windows by their automation interface (the package
    ``pywin32``); ``target``: the STEP file (by default beside the part, ``.step``);
    ``program``: ``catia`` or ``solidworks`` (by default that of the suffix);
    ``dispatch``: the function that returns the application of a ProgID (by default
    ``win32com.client.Dispatch``). The other formats, or CATIA and SolidWorks absent,
    raise an error that says to export STEP from the CAD program."""
    path = Path(path).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no such file")
    suffix = _suffix(path)
    if program is None:
        program = next((p for p, (_, s) in PROGRAMS.items() if suffix in s), None)
    if program is None:
        if suffix in NATIVE:
            raise _native_error(path, suffix)
        raise ValueError(f"{path.name}: not the file of a CAD program morphoGen drives "
                         f"({', '.join(sorted(PROGRAMS))})")  # fmt: skip
    if program not in PROGRAMS:
        raise ValueError(f"program: one of {', '.join(sorted(PROGRAMS))}, got {program!r}")
    name = "CATIA V5" if program == "catia" else "SolidWorks"
    target = Path(target).resolve() if target is not None else path.with_suffix(".step")
    if dispatch is None:
        if sys.platform != "win32":
            raise RuntimeError(
                f"{path.name}: morphoGen converts the files of {name} by driving it on "
                f"Windows; export the part as STEP from {name}, then read the .step file"
            )
        try:
            from win32com.client import Dispatch as dispatch
        except ImportError:
            raise ImportError(
                f"{path.name}: driving {name} needs the package pywin32 (python -m pip "
                f"install pywin32); or export the part as STEP from {name}"
            ) from None
    try:
        app = dispatch(PROGRAMS[program][0])
    except Exception as exc:  # the errors of COM: the program absent or not registered
        raise RuntimeError(
            f"{name} does not answer its automation interface ({exc}): is it installed? "
            f"Export the part as STEP from your CAD program, then read the .step file"
        ) from None
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        target.unlink()
    if program == "catia":
        _export_catia(app, path, target)
    else:
        _export_solidworks(app, path, target, suffix)
    if not target.is_file() or target.stat().st_size == 0:
        raise RuntimeError(f"{name} did not write {target}")
    return target


def _export_catia(app, path: Path, target: Path) -> None:
    """A CATIA V5 document exported as STEP (``ExportData`` writes the suffix ``.stp``)."""
    written = target.with_suffix(".stp")
    with contextlib.suppress(Exception):  # an older CATIA without the property
        app.DisplayFileAlerts = False
    document = app.Documents.Open(str(path))
    try:
        document.ExportData(str(written), "stp")
    finally:
        document.Close()
    if written != target and written.is_file():
        written.replace(target)


def _export_solidworks(app, path: Path, target: Path, suffix: str) -> None:
    """A SolidWorks document saved as STEP (``OpenDoc``, then ``SaveAs3`` of a copy, its
    format that of the suffix of the target)."""
    kind = 2 if suffix == ".sldasm" else 1  # swDocASSEMBLY, swDocPART
    with contextlib.suppress(Exception):
        app.Visible = False
    model = app.OpenDoc(str(path), kind)
    if model is None:
        raise RuntimeError(f"SolidWorks could not open {path}")
    try:
        status = model.SaveAs3(str(target), 0, 3)  # current version; silent, a copy
        if status:
            raise RuntimeError(f"SolidWorks did not save {target} (error {status})")
    finally:
        app.CloseDoc(model.GetTitle())


# -- gmsh -------------------------------------------------------------------------------------


def _gmsh():
    try:
        import gmsh
    except ImportError:  # pragma: no cover - depends on the environment
        raise ImportError(
            "reading STEP, IGES and BREP files and meshing parts needs gmsh: "
            "python -m pip install 'morphogen[cad]'"
        ) from None
    return gmsh


@contextlib.contextmanager
def _silenced():
    """The standard output of the compiled libraries (the messages of OpenCascade) sent to
    the null device for the time of a block (where the process has one)."""
    try:
        fd = sys.__stdout__.fileno()
    except (AttributeError, OSError, ValueError):  # no file descriptor
        yield
        return
    with contextlib.suppress(Exception):
        sys.stdout.flush()
    saved = os.dup(fd)
    null = os.open(os.devnull, os.O_WRONLY)
    try:
        os.dup2(null, fd)
        yield
    finally:
        os.dup2(saved, fd)
        os.close(null)
        os.close(saved)


class _Session:
    """A model of gmsh for the time of a block (:func:`_session`): its options set, and
    restored at the end when gmsh was already running."""

    def __init__(self, gmsh):
        self.gmsh = gmsh
        self._saved: dict = {}

    def number(self, name: str, value: float, *, optional: bool = False) -> None:
        """The option ``name`` set to ``value``; ``optional``: left alone when this version
        of gmsh does not have it (an option of a later version)."""
        if name not in self._saved:
            try:
                self._saved[name] = ("n", self.gmsh.option.getNumber(name))
            except Exception:  # gmsh raises a bare Exception for an unknown option
                if optional:
                    return
                raise
        self.gmsh.option.setNumber(name, float(value))

    def string(self, name: str, value: str) -> None:
        if name not in self._saved:
            self._saved[name] = ("s", self.gmsh.option.getString(name))
        self.gmsh.option.setString(name, str(value))

    def restore(self) -> None:
        for name, (kind, value) in self._saved.items():
            with contextlib.suppress(Exception):
                setter = self.gmsh.option.setNumber if kind == "n" else self.gmsh.option.setString
                setter(name, value)


@contextlib.contextmanager
def _session(name: str = "morphogen_part"):
    """A model of gmsh of its own (gmsh started and finalized here unless it was running)."""
    gmsh = _gmsh()
    with _LOCK:
        started = not gmsh.isInitialized()
        if started:
            gmsh.initialize(readConfigFiles=False, interruptible=False)
        previous = None if started else gmsh.model.getCurrent()
        session = _Session(gmsh)
        session.number("General.Terminal", 0)
        session.number("General.Verbosity", 0)
        gmsh.model.add(name)
        try:
            yield session
        finally:
            with contextlib.suppress(Exception):
                gmsh.model.remove()
            session.restore()
            if started:
                gmsh.finalize()
            elif previous:
                with contextlib.suppress(Exception):
                    gmsh.model.setCurrent(previous)


def _step_controller(session: _Session) -> None:
    """OpenCascade in millimetres, as it starts, and its STEP reader initialized (it defines the
    target unit that the IGES reader takes): a small STEP file of morphoGen read once."""
    from morphogen.io.printing import write_step

    gmsh = session.gmsh
    current = gmsh.model.getCurrent()
    with tempfile.TemporaryDirectory(prefix="morphogen_cad_") as folder:
        path = Path(folder) / "warm.step"
        v = np.array([[0.0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]])
        f = np.array([[0, 2, 1], [0, 1, 3], [1, 2, 3], [0, 3, 2]])
        write_step(path, [("warm", SurfaceMesh(v, f))])
        gmsh.model.add("morphogen_warm")
        try:
            gmsh.option.setString("Geometry.OCCTargetUnit", "MM")
            with _silenced():
                gmsh.model.occ.importShapes(str(path))
        finally:
            gmsh.model.remove()
            gmsh.model.setCurrent(current)


def _import(session: _Session, path: Path, code: str) -> list:
    """The entities of a file read by OpenCascade, its coordinates converted to the unit
    of ``code`` (the target unit of the reader; empty for BREP files)."""
    gmsh = session.gmsh
    suffix = path.suffix.lower()

    def attempt():
        session.string("Geometry.OCCTargetUnit", code)
        with _silenced():
            return gmsh.model.occ.importShapes(str(path), highestDimOnly=True)

    try:
        return attempt()
    except Exception as exc:
        if "target unit" in str(exc) and suffix in IGES_SUFFIXES:
            _step_controller(session)
            try:
                return attempt()
            except Exception as again:
                exc = again
        raise ValueError(f"{path.name}: the CAD kernel cannot read it ({exc})") from None
    finally:
        if code not in ("", "MM"):  # a unit that it would keep for the files of others too
            _step_controller(session)


# -- the solids of a file -----------------------------------------------------------------------


def _leaf(name: str) -> str:
    """The last part of a name of an entity (``Shapes/assembly/1/bracket``: ``bracket``)."""
    return name.rsplit("/", 1)[-1].strip()


def _box_groups(boxes: dict[int, tuple], tolerance: float) -> list[list[int]]:
    """The groups of entities whose boxes touch (connected components)."""
    keys = list(boxes)
    parent = {k: k for k in keys}

    def root(k):
        while parent[k] != k:
            parent[k] = parent[parent[k]]
            k = parent[k]
        return k

    for i, a in enumerate(keys):
        for b in keys[i + 1 :]:
            p, q = boxes[a], boxes[b]
            if all(p[d] <= q[d + 3] + tolerance and q[d] <= p[d + 3] + tolerance for d in range(3)):
                parent[root(a)] = root(b)
    groups: dict[int, list[int]] = {}
    for k in keys:
        groups.setdefault(root(k), []).append(k)
    return list(groups.values())


def _sewn_solids(gmsh) -> None:
    """The solids of the closed shells of free surfaces (IGES files of trimmed surfaces):
    the surfaces sewn group by group (the groups of the surfaces whose boxes touch), each
    group the shell of a volume; the free surfaces then removed."""
    surfaces = [t for _, t in gmsh.model.getEntities(2)]
    if not surfaces:
        return
    boxes = {s: gmsh.model.getBoundingBox(2, s) for s in surfaces}
    span = max(max(b[3:]) - min(b[:3]) for b in boxes.values())
    for group in _box_groups(boxes, 1e-6 * max(span, 1e-300)):
        try:
            loop = gmsh.model.occ.addSurfaceLoop(group, sewing=True)
            gmsh.model.occ.addVolume([loop])
        except Exception:  # an open shell: no solid from it
            continue
    gmsh.model.occ.synchronize()
    gmsh.model.occ.remove([(2, s) for s in surfaces], recursive=True)
    gmsh.model.occ.synchronize()


def _open_cad(session: _Session, path: Path, unit: str, file_unit: str | None,
              apart: bool = False) -> dict:  # fmt: skip
    """The solids of a STEP, IGES or BREP file in the current model: fragmented when there
    are several (unless they are to stay ``apart``), named; their unit, names and ``scale``,
    the length in ``unit`` of a unit of the coordinates of the model (1 where the reader
    converts them; the coordinates of a BREP file, or those of a file whose ``file_unit``
    overrides the declared unit, are kept as written and scaled in the results: a scaling of
    the shapes themselves would turn their surfaces into splines)."""
    gmsh = session.gmsh
    suffix = path.suffix.lower()
    declared = None
    if suffix in STEP_SUFFIXES:
        declared = step_length_unit(path)
    elif suffix in IGES_SUFFIXES:
        declared = iges_length_unit(path)
    scale = 1.0
    if suffix in BREP_SUFFIXES:  # no unit: the coordinates as written, in file_unit
        code = ""
        scale = UNITS[file_unit or "millimeter"] / UNITS[unit]
    elif file_unit is not None:  # the coordinates as written (read in their declared unit)
        written = declared if declared in _OCC or declared in _OCC_OTHERS else "millimeter"
        code = _OCC.get(written) or _OCC_OTHERS[written]
        scale = UNITS[file_unit] / UNITS[unit]
    else:  # converted by the reader
        code = _OCC[unit]
    session.number("Geometry.OCCImportLabels", 1)
    _import(session, path, code)
    gmsh.model.occ.synchronize()
    if not gmsh.model.getEntities(3):
        _sewn_solids(gmsh)
    volumes = [t for _, t in gmsh.model.getEntities(3)]
    if not volumes:
        raise ValueError(
            f"{path.name}: no solid in the file (open surfaces): export the part as a "
            "closed solid from the CAD program"
        )
    names = {v: _leaf(gmsh.model.getEntityName(3, v)) for v in volumes}
    if len(volumes) > 1 and not apart:  # the solids cut along their contacts: shared faces
        _, mapping = gmsh.model.occ.fragment([(3, v) for v in volumes], [])
        gmsh.model.occ.synchronize()
        renamed = {}
        for v, pieces in zip(volumes, mapping, strict=True):
            for _, t in pieces:
                renamed.setdefault(t, names[v])
        names = renamed
    file_unit_name = file_unit or declared
    if suffix in BREP_SUFFIXES and file_unit is None:
        file_unit_name = "millimeter"
    return {"declared": declared, "file_unit": file_unit_name, "names": names, "scale": scale}


def _consistent(triangles: np.ndarray, labels: np.ndarray) -> np.ndarray:
    """The triangles of closed surfaces oriented consistently: the labelled pieces (each
    consistent already: the faces of the CAD kernel, or single triangles) flipped as their
    shared edges ask (an edge runs once in each direction)."""
    tri = triangles.copy()
    m = len(tri)
    if m == 0:
        return tri
    pieces, piece = np.unique(labels, return_inverse=True)
    n = len(pieces)
    directed = np.concatenate([tri[:, [0, 1]], tri[:, [1, 2]], tri[:, [2, 0]]])
    owner = np.tile(np.arange(m), 3)
    key = np.sort(directed, axis=1)
    order = np.lexsort((key[:, 1], key[:, 0]))
    key, directed, owner = key[order], directed[order], owner[order]
    first = np.flatnonzero(np.all(key[1:] == key[:-1], axis=1))
    # the same direction in both triangles: their pieces have opposite orientations
    flipped = np.all(directed[first] == directed[first + 1], axis=1)
    pa, pb = piece[owner[first]], piece[owner[first + 1]]
    cross = pa != pb
    pa, pb, flipped = pa[cross], pb[cross], flipped[cross]
    if not np.any(flipped):
        return tri
    relation: dict[tuple[int, int], int] = {}
    neighbours: list[list[int]] = [[] for _ in range(n)]
    for x, y, f in zip(pa.tolist(), pb.tolist(), flipped.tolist(), strict=True):
        if (x, y) not in relation:
            relation[(x, y)] = relation[(y, x)] = int(f)
            neighbours[x].append(y)
            neighbours[y].append(x)
    flip = np.full(n, -1, dtype=np.int64)
    for start in range(n):
        if flip[start] >= 0:
            continue
        flip[start] = 0
        stack = [start]
        while stack:
            k = stack.pop()
            for j in neighbours[k]:
                if flip[j] < 0:
                    flip[j] = flip[k] ^ relation[(k, j)]
                    stack.append(j)
    swap = flip[piece].astype(bool)
    tri[swap] = tri[swap][:, [0, 2, 1]]
    return tri


def _shell_labels(tri: np.ndarray, n_vertices: int) -> np.ndarray:
    """The connected shell of each triangle (triangles joined by their vertices)."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    m = len(tri)
    rows = np.repeat(np.arange(m), 3)
    incidence = coo_matrix((np.ones(3 * m), (rows, tri.ravel())), shape=(m, n_vertices)).tocsr()
    return connected_components((incidence @ incidence.T).tocsr(), directed=False)[1]


def _crossings(lines, tri, corners, low, high) -> tuple[np.ndarray, np.ndarray]:
    """Where lines along the third axis, given by their two other coordinates, cross the
    triangles of a closed shell, which go from ``low`` to ``high`` along the first axis: the
    line and the height of each crossing (one for an edge, not one for each of its two
    triangles)."""
    order = np.argsort(lines[:, 0])
    x = lines[order, 0]
    some = np.flatnonzero((low <= x[-1]) & (high >= x[0]))
    first = np.searchsorted(x, low[some])
    count = np.searchsorted(x, high[some], side="right") - first
    line = order[np.arange(count.sum()) + np.repeat(first - np.cumsum(count) + count, count)]
    t = np.repeat(some, count)
    x, y = (corners[t, :, i] - lines[line, i, None] for i in (0, 1))
    after = [1, 2, 0]
    turn = x * y[:, after] - x[:, after] * y
    left = (turn > 0) | ((turn == 0) & (tri[t] < tri[t][:, after]))
    hit = (left.all(axis=1) | ~left.any(axis=1)) & (turn.sum(axis=1) != 0)
    weights = turn[hit][:, after]
    return line[hit], (weights * corners[t[hit], :, 2]).sum(axis=1) / weights.sum(axis=1)


def _share(one, two) -> float:
    """How much of the length of lines in a closed shell is in another one too, from the
    crossings of these lines with each."""
    line, height = (np.concatenate(pair) for pair in zip(one, two, strict=True))
    other = np.arange(len(line)) >= len(one[0])
    odd = np.bincount(line, ~other) % 2 + np.bincount(line, other) % 2 > 0  # through a corner
    order = np.lexsort((height, line))
    order = order[~odd[line[order]]]
    within = np.cumsum([~other[order], other[order]], axis=1) % 2
    step = np.diff(height[order], append=0.0)
    return float((within[0] * within[1]) @ step / max(within[0] @ step, 1e-300))


def _nesting(vertices, tri, shell, volume) -> tuple[np.ndarray, dict[int, int]]:
    """The depth of each shell (the shells around it) and the shell just around each one
    of odd depth (the cavities of the solid of that shell), from their signed volumes (times
    6). Lines through a shell tell how much of its volume is in a larger one: the facets of
    round bodies that touch, or hardly miss one another, cross.

    A body is in the hollow of another one when more than half of it is, be its ends in the
    walls or through them; a cavity is in a solid, and a shell in one written the same way
    round, when it is wholly in it, or nearly: two bodies overlap if not. What is in a cavity
    or is a cavity is in all that is around the shell just around it. Of two shells that fill
    nearly the same space, such as a ball and its cavity, the one around the other is that with
    clearly more of its corners outside it, or else with the farthest ones, since facets cut
    round faces short but not their corners."""
    ends = np.cumsum(np.bincount(shell))
    own = [slice(a, b) for a, b in zip([0, *ends[:-1]], ends, strict=True)]
    tri = tri[np.argsort(shell, kind="stable")]  # shell by shell
    lo, hi = (np.array([end(vertices[tri[o]], axis=(0, 1)) for o in own])
              for end in (np.min, np.max))  # fmt: skip
    size = np.abs(volume)
    # the lines follow the last axis of this frame, oblique to all those of the part
    frame = np.array([[20, 9, 12], [-15, 12, 16], [0, -20, 15]]) / 25
    corners = ((vertices - vertices.mean(axis=0)) @ frame)[tri]
    low, high = corners[:, :, 0].min(axis=1), corners[:, :, 0].max(axis=1)

    def through(lines, j):
        return _crossings(lines, tri[own[j]], corners[own[j]], low[own[j]], high[own[j]])

    def spread(k):
        """64 triangles of a shell spread evenly over its shadow along the lines."""
        part = np.cumsum(shadow[own[k]])
        return own[k].start + np.minimum(np.searchsorted(part, step * part[-1]), len(part) - 1)

    def beyond(j, k):
        """How many of the corners of a shell are outside another, and how far they reach."""
        points = corners[spread(j), 0]
        line, height = through(points, k)
        above = np.bincount(line[height > points[line, 2]], minlength=len(points))
        centre = (np.minimum(lo[j], lo[k]) + np.maximum(hi[j], hi[k])) / 2
        reach = np.linalg.norm(vertices[tri[own[j]]] - centre, axis=2).max()
        return np.mean(above % 2 == 0), reach

    # they go through points spread evenly over the shadow of a shell along them, whatever the
    # size of its triangles: as many for a long side as for a fillet of the same width
    along = corners[:, 1:] - corners[:, :1]
    shadow = np.abs(along[:, 0, 0] * along[:, 1, 1] - along[:, 0, 1] * along[:, 1, 0])
    step = (np.arange(64) + 0.5) / 64
    at = np.outer(np.arange(64), [0.7548776662466927, 0.5698402909980532]) % 1  # (Roberts' R2)
    at = np.where(at.sum(axis=1, keepdims=True) > 1, 1 - at, at)
    around: list[set[int]] = [set() for _ in own]
    depth, order = np.zeros(len(own), dtype=np.int64), np.argsort(-size, kind="stable")
    for i, k in enumerate(order.tolist()):
        larger = order[:i]
        against = volume[larger] * volume[k] < 0
        least = np.where(against, np.where(depth[larger] % 2, 0.5, 0.9), 0.95)
        # (no more of a shell is in another than what their boxes have in common)
        room = np.clip(np.minimum(hi[larger], hi[k]) - np.maximum(lo[larger], lo[k]), 0, None)
        near = np.flatnonzero(6 * np.prod(room, axis=1) > least * size[k])[::-1]
        if not len(near):
            continue
        t = spread(k)
        lines = corners[t, 0] + np.einsum("ij,ijk->ik", at, along[t])
        itself, inside, held = through(lines, k), [], set()
        for j, limit in zip(larger[near].tolist(), least[near].tolist(), strict=True):
            share = _share(itself, through(lines, j))
            if share <= limit:
                continue
            first, part = False, share * size[k] / size[j]
            if part > 0.5:
                (one, far), (two, farther) = beyond(j, k), beyond(k, j)
                clear = abs(two - one) > 0.25
                first = two > one if clear else part > 0.8 and farther > far * (1 + 1e-6)
            held.add(j) if first else inside.append(j)
        # the nearest one is that with the most of them around it
        just = max(inside, key=depth.__getitem__, default=k)
        around[k] = {just, *around[just]} if volume[k] * volume[just] < 0 else set(inside)
        deeper = [m for m in larger.tolist() if m in held or held & around[m]] if held else []
        for m in deeper:
            around[m] |= {k, *around[k]}
        for j in held:
            if volume[k] * volume[j] < 0:  # (not in what crosses the one around it)
                around[j] = {m for m in around[j] if m in {k, *around[k]} or k in around[m]}
        for m in (k, *deeper):
            depth[m] = len(around[m])
    parent = {}
    for k in np.flatnonzero(depth % 2).tolist():
        just = [j for j in around[k] if depth[j] == depth[k] - 1]
        if not just:
            raise ValueError("closed surfaces that cross each other: join these bodies first")
        parent[k] = just[0]
    return depth, parent


def _outwards(vertices: np.ndarray, triangles: np.ndarray, labels: np.ndarray) -> tuple:
    """The triangles of closed shells oriented consistently (:func:`_consistent`), each
    shell outwards of the solid it bounds (the cavities, inside another shell, turned
    inwards of themselves); the shell of each triangle, the depth of each shell and the
    shell around each cavity."""
    tri = _consistent(triangles, labels)
    if len(tri) == 0:
        return tri, np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64), {}
    shell = _shell_labels(tri, len(vertices))
    v = vertices[tri]  # (from a corner of each shell: far from the origin too)
    v = v - v[np.unique(shell, return_index=True)[1], 0][shell][:, None]
    six = np.einsum("ij,ij->i", v[:, 0], np.cross(v[:, 1], v[:, 2]))
    volume = np.bincount(shell, weights=six)
    depth, parent = _nesting(vertices, tri, shell, volume)
    wanted = np.where(depth % 2 == 0, 1.0, -1.0)
    turn = (volume * wanted < 0)[shell]
    tri[turn] = tri[turn][:, [0, 2, 1]]
    return tri, shell, depth, parent


# -- the description of a part ------------------------------------------------------------------


@dataclass
class CadFace:
    """A face of the boundary of a part: its number (the face of the CAD kernel), the kind
    of its surface (``Plane``, ``Cylinder``, ``Cone``, ``Sphere``, ``Torus``, ``BSpline
    surface``... as the kernel names it; ``Discrete`` for the faces of a triangle mesh),
    its area, centroid and mean outward normal (the normal of a plane face), the solid it
    bounds and its name in the file (empty when it has none)."""

    id: int
    kind: str
    area: float
    centroid: np.ndarray
    normal: np.ndarray
    solid: int
    name: str = ""

    @property
    def planar(self) -> bool:
        return self.kind == "Plane"

    def to_dict(self) -> dict:
        return {
            "id": self.id,
            "kind": self.kind,
            "area": self.area,
            "centroid": np.asarray(self.centroid).tolist(),
            "normal": np.asarray(self.normal).tolist(),
            "solid": self.solid,
            "name": self.name,
        }


@dataclass
class CadSolid:
    """A solid of a part: its number, its name in the file, its volume and area, and its
    faces."""

    id: int
    name: str
    volume: float
    area: float
    faces: tuple[int, ...]

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "volume": self.volume, "area": self.area,
                "faces": list(self.faces)}  # fmt: skip


@dataclass
class CadBody:
    """The envelope of a part (:func:`read_cad`): its solids, the faces of its boundary,
    the closed triangulation of that boundary (``surface``, outward triangles; the face of
    each, ``face_ids``), the unit of its coordinates and the unit of its file.

    ``path`` is the file read (the STEP file of a converted part, whose file is
    ``source``); ``options`` the arguments that read it, with which :func:`mesh_cad` reads
    it again (the same numbers of the faces)."""

    path: Path
    unit: str
    file_unit: str | None
    solids: list[CadSolid]
    faces: dict[int, CadFace]
    surface: SurfaceMesh
    face_ids: np.ndarray
    kind: str = "brep"
    source: Path | None = None
    options: dict = field(default_factory=dict)

    @property
    def volume(self) -> float:
        """The volume of the solids (of the CAD kernel; of the triangles of a mesh)."""
        return float(sum(s.volume for s in self.solids))

    @property
    def area(self) -> float:
        """The area of the boundary (the faces that bound one solid only)."""
        return float(sum(self.faces[k].area for k in self.boundary_faces))

    @property
    def boundary_faces(self) -> list[int]:
        """The faces of the envelope: those that bound one solid only (not the faces
        between two solids)."""
        return sorted(set(np.unique(self.face_ids).tolist()))

    @property
    def bounds(self) -> np.ndarray:
        """The box of the part: its lower and upper corners (2 x 3)."""
        v = np.asarray(self.surface.vertices)
        return np.stack([v.min(axis=0), v.max(axis=0)])

    @property
    def size(self) -> np.ndarray:
        return self.bounds[1] - self.bounds[0]

    def face_named(self, name: str) -> list[int]:
        """The faces of a name in the file, or of the solids of that name."""
        out = [k for k, f in self.faces.items() if f.name == name]
        solids = [s for s in self.solids if s.name == name]
        out += [k for s in solids for k in s.faces if k in self.boundary_faces]
        if not out:
            raise ValueError(f"no face or solid named {name!r} in {self.path.name}")
        return sorted(set(out))

    def summary(self) -> dict:
        lower, upper = self.bounds
        return {
            "file": str(self.source or self.path),
            "kind": self.kind,
            "unit": self.unit,
            "file_unit": self.file_unit,
            "volume": self.volume,
            "area": self.area,
            "lower": lower.tolist(),
            "upper": upper.tolist(),
            "solids": [s.to_dict() for s in self.solids],
            "faces": [self.faces[k].to_dict() for k in sorted(self.faces)],
            "triangles": len(self.surface.faces),
        }


def _faces_of_triangles(vertices, tri, labels, solid_of, kinds, names) -> dict[int, CadFace]:
    """The faces of a labelled outward triangulation: area, centroid, mean normal."""
    v = vertices[tri]
    cross = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    area = 0.5 * np.linalg.norm(cross, axis=1)
    moment = v.mean(axis=1) * area[:, None]
    ids, which = np.unique(labels, return_inverse=True)
    areas = np.bincount(which, area, minlength=len(ids))
    normals = np.stack([np.bincount(which, cross[:, i], minlength=len(ids))
                        for i in range(3)], axis=1)  # fmt: skip
    moments = np.stack([np.bincount(which, moment[:, i], minlength=len(ids))
                        for i in range(3)], axis=1)  # fmt: skip
    out = {}
    for k, a, normal, first in zip(ids, areas.tolist(), normals, moments, strict=True):
        normal = normal / max(2.0 * a, 1e-300)  # the mean unit normal
        # a face that turns around (a whole cylinder) has no mean direction: zero
        size = float(np.linalg.norm(normal))
        normal = normal / size if size >= 0.5 else np.zeros(3)
        centroid = first / max(a, 1e-300)
        out[int(k)] = CadFace(int(k), kinds.get(int(k), "Discrete"), a, centroid, normal,
                              int(solid_of.get(int(k), 0)), names.get(int(k), ""))  # fmt: skip
    return out


def _mesh_nodes(gmsh) -> tuple[np.ndarray, np.ndarray]:
    """The nodes of the mesh of the model: coordinates (n x 3) and the index of each tag."""
    tags, coords, _ = gmsh.model.mesh.getNodes()
    tags = np.asarray(tags, dtype=np.int64)
    index = np.full(int(tags.max()) + 1 if len(tags) else 1, -1, dtype=np.int64)
    index[tags] = np.arange(len(tags))
    return np.asarray(coords, dtype=float).reshape(-1, 3), index


def _cad_envelope(session: _Session, size: float | None, scale: float = 1.0) -> dict:
    """The triangulation of the faces of the solids of the model (a mesh of dimension 2),
    and the description of the solids and faces, in the unit of ``scale`` (the length of a
    unit of the model)."""
    gmsh = session.gmsh
    volumes = [t for _, t in gmsh.model.getEntities(3)]
    lo = np.full(3, np.inf)
    hi = np.full(3, -np.inf)
    for v in volumes:
        box = gmsh.model.getBoundingBox(3, v)
        lo, hi = np.minimum(lo, box[:3]), np.maximum(hi, box[3:])
    diagonal = float(np.linalg.norm(hi - lo))
    largest = size / scale if size else diagonal / ENVELOPE_DIVISIONS
    session.number("Mesh.MeshSizeMax", largest)
    session.number("Mesh.MeshSizeMin", 0.0)
    session.number("Mesh.MeshSizeFromCurvature", 2 * CURVATURE)
    session.number("Mesh.ElementOrder", 1)
    gmsh.model.mesh.generate(2)
    nodes, index = _mesh_nodes(gmsh)
    nodes = nodes * scale
    bounding: dict[int, list[int]] = {}
    for v in volumes:
        for s in gmsh.model.getAdjacencies(3, v)[1]:
            bounding.setdefault(int(s), []).append(v)
    tri_parts, labels = [], []
    for s, owners in bounding.items():
        if len(owners) != 1:  # a face between two solids: inside the envelope
            continue
        types, _, conn = gmsh.model.mesh.getElements(2, s)
        types = list(types)
        if 2 not in types:
            continue
        t = index[np.asarray(conn[types.index(2)], dtype=np.int64).reshape(-1, 3)]
        tri_parts.append(t)
        labels.append(np.full(len(t), s))
    tri = np.concatenate(tri_parts) if tri_parts else np.zeros((0, 3), dtype=np.int64)
    labels = np.concatenate(labels) if labels else np.zeros(0, dtype=np.int64)
    used, inverse = np.unique(tri, return_inverse=True)
    vertices = nodes[used]
    tri = _outwards(vertices, inverse.reshape(-1, 3), labels)[0]
    # getEntityType from gmsh 4.14 on; getType, its earlier name, deprecated since
    kind_of = getattr(gmsh.model, "getEntityType", None) or gmsh.model.getType
    kinds = {s: kind_of(2, s) for s in bounding}
    names = {s: _leaf(gmsh.model.getEntityName(2, s)) for s in bounding}
    solid_of = {s: owners[0] for s, owners in bounding.items()}
    faces = _faces_of_triangles(vertices, tri, labels, solid_of, kinds, names)
    for s in faces:  # the exact areas of the kernel
        faces[s].area = float(gmsh.model.occ.getMass(2, s)) * scale**2
    for s, owners in bounding.items():  # the faces between solids, described too
        if s not in faces:
            c = np.asarray(gmsh.model.occ.getCenterOfMass(2, s), dtype=float) * scale
            faces[s] = CadFace(s, kinds[s], float(gmsh.model.occ.getMass(2, s)) * scale**2,
                               c, np.zeros(3), owners[0], names[s])  # fmt: skip
    return {"vertices": vertices, "triangles": tri, "labels": labels, "faces": faces,
            "bounding": bounding}  # fmt: skip


def _solids(gmsh, names: dict, bounding: dict, faces: dict, scale: float = 1.0) -> list:
    """The solids of the model (:class:`CadSolid`), their volumes those of the kernel."""
    out = []
    for v in sorted(names):
        own = tuple(sorted(s for s, owners in bounding.items() if v in owners))
        area = float(sum(faces[s].area for s in own if len(bounding[s]) == 1))
        volume = float(gmsh.model.occ.getMass(3, v)) * scale**3
        out.append(CadSolid(int(v), names[v] or f"solid {v}", volume, area, own))
    return out


def _solid_surfaces(path, unit: str = "millimeter") -> list[SurfaceMesh]:
    """The closed triangles of each solid of a file, by itself: the envelope of
    :func:`read_cad` is that of their union, cut along their contacts, and lacks faces where
    solids overlap that nearly coincide."""
    path = Path(path)
    suffix = _suffix(path)
    if suffix not in CAD_SUFFIXES:  # a mesh, or the file of another program
        body = read_cad(path, unit=unit)
        return [body.surface] if body.kind == "mesh" else _solid_surfaces(body.path, unit)
    with _session("morphogen_solids") as session:
        gmsh = session.gmsh
        scale = _open_cad(session, path, unit_name(unit), None, apart=True)["scale"]
        low, high = np.array(gmsh.model.getBoundingBox(-1, -1)).reshape(2, 3)
        session.number("Mesh.MeshSizeMax", np.linalg.norm(high - low) / ENVELOPE_DIVISIONS)
        session.number("Mesh.MeshSizeMin", 0.0)
        session.number("Mesh.MeshSizeFromCurvature", 2 * CURVATURE)
        session.number("Mesh.ElementOrder", 1)
        gmsh.model.mesh.generate(2)
        nodes, index = _mesh_nodes(gmsh)
        out = []
        for _, solid in gmsh.model.getEntities(3):
            parts, labels = [], []
            for face in gmsh.model.getAdjacencies(3, solid)[1]:
                types, _, conn = gmsh.model.mesh.getElements(2, face)
                for kind, corners in zip(types, conn, strict=True):
                    if kind == 2:
                        parts.append(index[np.asarray(corners, dtype=np.int64)].reshape(-1, 3))
                        labels.append(np.full(len(parts[-1]), face))
            used, inverse = np.unique(np.concatenate(parts), return_inverse=True)
            vertices = nodes[used] * scale
            faces = _outwards(vertices, inverse.reshape(-1, 3), np.concatenate(labels))[0]
            out.append(SurfaceMesh(vertices, faces))
    return out


# -- triangle meshes -----------------------------------------------------------------------------


def _read_triangles(path: Path) -> SurfaceMesh:
    """The triangles of a mesh file (3MF: all its objects)."""
    from morphogen.mesh.distance import merged, read_surface

    if path.suffix.lower() == ".3mf":
        from morphogen.io.printing import read_3mf_bodies

        bodies = read_3mf_bodies(path)
        if not bodies:
            raise ValueError(f"{path.name}: no mesh in the package")
        vertices, faces, offset = [], [], 0
        for _, surface, _ in bodies:
            vertices.append(np.asarray(surface.vertices, dtype=float))
            faces.append(np.asarray(surface.faces, dtype=np.int64) + offset)
            offset += len(surface.vertices)
        return merged(SurfaceMesh(np.concatenate(vertices), np.concatenate(faces)))
    return read_surface(path)


def _open_mesh(session: _Session, path: Path, unit: str, file_unit: str | None, angle: float,
               remesh: bool) -> dict:  # fmt: skip
    """The solids of the closed shells of a triangle mesh in the current model: a discrete
    surface classified into faces by the dihedral angle ``angle`` (parametrized, its faces
    remeshed when ``remesh``), a volume per outer shell with its cavities."""
    from morphogen.mesh.distance import is_closed

    gmsh = session.gmsh
    surface = _read_triangles(path)
    # the reader of 3DM files converts to millimetres
    stored = "millimeter" if path.suffix.lower() == ".3dm" else (file_unit or "millimeter")
    vertices = np.asarray(surface.vertices, dtype=float) * (UNITS[stored] / UNITS[unit])
    faces = np.asarray(surface.faces, dtype=np.int64)
    if len(faces) == 0 or not is_closed(SurfaceMesh(vertices, faces)):
        raise ValueError(f"{path.name}: the mesh is not closed (a solid needs a watertight "
                         "surface)")  # fmt: skip
    faces, shell, depth, parent = _outwards(vertices, faces, np.arange(len(faces)))
    tag = gmsh.model.addDiscreteEntity(2)
    gmsh.model.mesh.addNodes(2, tag, np.arange(1, len(vertices) + 1), vertices.ravel())
    gmsh.model.mesh.addElementsByType(tag, 2, [], (faces + 1).ravel())
    gmsh.model.mesh.classifySurfaces(math.radians(angle), True, True, math.pi)
    surfaces = [t for _, t in gmsh.model.getEntities(2)]
    vertex_shell = np.full(len(vertices), -1, dtype=np.int64)
    vertex_shell[faces.ravel()] = np.repeat(shell, 3)
    surface_shell = {}
    for s in surfaces:  # the shell of the first node of each face (the nodes as given)
        types, _, conn = gmsh.model.mesh.getElements(2, s)
        if len(types):
            surface_shell[s] = int(vertex_shell[int(np.asarray(conn[0])[0]) - 1])
    if remesh:
        gmsh.model.mesh.createGeometry()
    names = {}
    for k in np.flatnonzero(depth % 2 == 0):
        loops = [gmsh.model.geo.addSurfaceLoop(
            [s for s, sh in surface_shell.items() if sh == k])]  # fmt: skip
        for h in sorted(c for c, p in parent.items() if p == k):
            loops.append(gmsh.model.geo.addSurfaceLoop(
                [s for s, sh in surface_shell.items() if sh == h]))  # fmt: skip
        names[gmsh.model.geo.addVolume(loops)] = f"shell {int(k) + 1}"
    gmsh.model.geo.synchronize()
    return {"declared": None, "file_unit": stored, "names": names, "vertices": vertices,
            "triangles": faces, "shell": shell, "depth": depth}  # fmt: skip


def _mesh_envelope(session: _Session, opened: dict) -> dict:
    """The faces of a triangle mesh (its classified surfaces) and its envelope: the
    triangles as given, labelled by their face."""
    gmsh = session.gmsh
    volumes = [t for _, t in gmsh.model.getEntities(3)]
    bounding: dict[int, list[int]] = {}
    for v in volumes:
        for s in gmsh.model.getAdjacencies(3, v)[1]:
            bounding.setdefault(int(s), []).append(v)
    vertices, tri = opened["vertices"], opened["triangles"]
    key_of = {}
    for s in bounding:
        types, _, conn = gmsh.model.mesh.getElements(2, s)
        types = list(types)
        if 2 in types:
            t = np.asarray(conn[types.index(2)], dtype=np.int64).reshape(-1, 3) - 1
            for row in np.sort(t, axis=1).tolist():
                key_of[tuple(row)] = s
    labels = np.array([key_of.get(tuple(row), -1) for row in np.sort(tri, axis=1).tolist()],
                      dtype=np.int64)  # fmt: skip
    if np.any(labels < 0):
        raise RuntimeError("triangles of the mesh on no face after their classification")
    kinds = {s: "Discrete" for s in bounding}
    solid_of = {s: owners[0] for s, owners in bounding.items()}
    faces = _faces_of_triangles(vertices, tri, labels, solid_of, kinds, {})
    return {"vertices": vertices, "triangles": tri, "labels": labels, "faces": faces,
            "bounding": bounding}  # fmt: skip


# -- reading -------------------------------------------------------------------------------------


def _converted(path: Path, program: str | None, dispatch) -> Path:
    """The STEP file of a part in a proprietary format (converted in a folder of its
    own)."""
    folder = Path(tempfile.mkdtemp(prefix="morphogen_cad_"))
    return convert_to_step(path, folder / (path.stem + ".step"), program=program,
                           dispatch=dispatch)  # fmt: skip


def read_cad(path, *, unit=None, file_unit=None, angle: float = 40.0, size: float | None = None,
             program: str | None = None, dispatch=None) -> CadBody:  # fmt: skip
    """The envelope of a part (:class:`CadBody`; see the module) from a STEP, IGES or BREP
    file, a triangle mesh (STL, OBJ, PLY, OFF, 3MF, 3DM) or the file of CATIA V5 or
    SolidWorks (converted to STEP by :func:`convert_to_step`, ``program`` and
    ``dispatch`` passed to it). ``unit``: the unit of the coordinates (:data:`UNITS`; by
    default that of the file, millimetres for those without one); ``file_unit``: the unit
    of the coordinates written in the file (for BREP files and meshes, which declare
    none; for a STEP or IGES file, it overrides the declared one); ``angle``: the dihedral
    angle (degrees) above which an edge of a mesh separates two faces; ``size``: the
    largest triangle of the envelope (by default a thirtieth of the diagonal of the
    box, finer where the faces curve)."""
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no such file")
    source = path
    suffix = _suffix(path)
    if suffix in NATIVE:
        path = _converted(path, program, dispatch)
        suffix = ".step"
    if suffix not in CAD_SUFFIXES + MESH_SUFFIXES:
        known = ", ".join(s.lstrip(".") for s in CAD_SUFFIXES + MESH_SUFFIXES)
        raise ValueError(f"{path.name}: not a CAD file or a mesh ({known})")
    file_unit = None if file_unit is None else unit_name(file_unit)
    if unit is None:
        declared = None
        if suffix in STEP_SUFFIXES:
            declared = step_length_unit(path)
        elif suffix in IGES_SUFFIXES:
            declared = iges_length_unit(path)
        unit = file_unit or (declared if declared in UNITS else "millimeter")
    unit = unit_name(unit)
    options = {"unit": unit, "file_unit": file_unit, "angle": float(angle)}
    with _session("morphogen_envelope") as session:
        if suffix in CAD_SUFFIXES:
            opened = _open_cad(session, path, unit, file_unit)
            env = _cad_envelope(session, size, opened["scale"])
            solids = _solids(
                session.gmsh, opened["names"], env["bounding"], env["faces"], opened["scale"]
            )
            kind = "brep"
        else:
            opened = _open_mesh(session, path, unit, file_unit, angle, remesh=False)
            env = _mesh_envelope(session, opened)
            solids = []
            for v, name in sorted(opened["names"].items()):
                own = tuple(sorted(s for s, o in env["bounding"].items() if v in o))
                sel = np.isin(env["labels"], own)
                part = SurfaceMesh(env["vertices"], env["triangles"][sel])
                solids.append(CadSolid(int(v), name, float(part.volume()), float(part.area()),
                                       own))  # fmt: skip
            kind = "mesh"
    surface = SurfaceMesh(env["vertices"], env["triangles"])
    return CadBody(path=path, unit=unit, file_unit=opened["file_unit"], solids=solids,
                   faces=env["faces"], surface=surface, face_ids=env["labels"], kind=kind,
                   source=source, options=options)  # fmt: skip


# -- meshing -----------------------------------------------------------------------------------

#: gmsh's numbers of the nodes of a 10-node tetrahedron in morphoGen's (VTK's) order
_GMSH_TET10 = np.array([0, 1, 2, 3, 4, 5, 6, 7, 9, 8])
#: The nodes of a 10-node tetrahedron with its corners 1 and 2 swapped (its mirror image)
_MIRROR_TET10 = np.array([0, 2, 1, 3, 6, 5, 4, 7, 9, 8])


@dataclass
class CadMesh:
    """The tetrahedral mesh of a part (:func:`mesh_cad`): the mesh (``phase``: the index
    of the solid of each element in ``body.solids``), the faces of its elements on the
    boundary of the part (``faces``: k x 3 corners, or k x 6 with the middle nodes of
    their edges 0-1, 1-2, 2-0; oriented outwards), the CAD face of each (``face_ids``),
    the element and the local face (``TET_FACES`` order) of each, and the envelope it
    meshes."""

    mesh: TetMesh
    faces: np.ndarray
    face_ids: np.ndarray
    elements: np.ndarray
    sides: np.ndarray
    body: CadBody

    @property
    def order(self) -> int:
        return self.mesh.order

    def triangles(self, ids) -> np.ndarray:
        """The mask of the boundary faces of the CAD faces ``ids``."""
        return np.isin(self.face_ids, np.atleast_1d(np.asarray(ids, dtype=np.int64)))

    def nodes_of(self, mask) -> np.ndarray:
        """The nodes of the boundary faces of a mask (their middle nodes too)."""
        return np.unique(self.faces[np.asarray(mask)])

    def summary(self) -> dict:
        q = self.mesh.quality()
        return {
            "nodes": self.mesh.n_nodes,
            "elements": self.mesh.n_elements,
            "order": self.mesh.order,
            "boundary_faces": len(self.faces),
            "volume": float(np.abs(self.mesh.volumes()).sum()),
            "quality_min": float(q.min()) if q.size else float("nan"),
            "quality_mean": float(q.mean()) if q.size else float("nan"),
        }


def _fill(session: _Session, order: int, optimize: bool) -> None:
    """The solids of the model filled with tetrahedra of ``order``, improved when ``optimize``: the
    curved ones in a step of their own, which goes on where some stay folded (gmsh tells them by
    an error, that would stop the program when one of its threads raises it)."""
    gmsh = session.gmsh
    session.number("Mesh.ElementOrder", order)
    session.number("Mesh.SecondOrderLinear", 0)
    session.number("Mesh.Optimize", 1 if optimize else 0)
    session.number("Mesh.OptimizeNetgen", 1 if optimize else 0)
    session.number("Mesh.HighOrderOptimize", 0)
    with _silenced():
        gmsh.model.mesh.generate(3)
        if order == 2 and optimize:
            raised = gmsh.option.getNumber("General.AbortOnError")
            gmsh.option.setNumber("General.AbortOnError", 0)
            try:
                gmsh.model.mesh.optimize("HighOrder")
            finally:
                gmsh.option.setNumber("General.AbortOnError", raised)


def _volume_mesh(gmsh, volumes: list[int], order: int) -> tuple:
    """The nodes, tetrahedra (morphoGen's order, positive) and phase of each element."""
    nodes, index = _mesh_nodes(gmsh)
    kind = 4 if order == 1 else 11
    width = 4 if order == 1 else 10
    elements, phase = [], []
    for k, v in enumerate(volumes):
        types, _, conn = gmsh.model.mesh.getElements(3, v)
        types = list(types)
        if kind not in types:
            continue
        el = index[np.asarray(conn[types.index(kind)], dtype=np.int64).reshape(-1, width)]
        if order == 2:
            el = el[:, _GMSH_TET10]
        elements.append(el)
        phase.append(np.full(len(el), k, dtype=np.int64))
    if not elements:
        raise RuntimeError("gmsh made no tetrahedron of the solids")
    el = np.concatenate(elements)
    phase = np.concatenate(phase)
    p = nodes[el[:, :4]]
    six = np.einsum("ij,ij->i", p[:, 1] - p[:, 0], np.cross(p[:, 2] - p[:, 0], p[:, 3] - p[:, 0]))
    negative = six < 0
    if np.any(negative):
        el[negative] = el[negative][:, _MIRROR_TET10[:width] if order == 2 else [0, 2, 1, 3]]
    used, inverse = np.unique(el, return_inverse=True)
    return nodes[used], inverse.reshape(el.shape), phase, used


def _labelled_faces(gmsh, mesh: TetMesh, used: np.ndarray, faces: dict) -> tuple:
    """The free faces of the elements (outward), the CAD face of each, their elements and
    local faces."""
    _, index = _mesh_nodes(gmsh)
    numbers = np.full(len(index), -1, dtype=np.int64)  # gmsh's indices -> the mesh's
    numbers[used] = np.arange(len(used))
    key_of = {}
    for s in faces:
        types, _, conn = gmsh.model.mesh.getElements(2, s)
        for t, c in zip(list(types), conn, strict=True):
            width = {2: 3, 9: 6}.get(int(t))
            if width is None:
                continue
            tri = numbers[index[np.asarray(c, dtype=np.int64).reshape(-1, width)[:, :3]]]
            for row in np.sort(tri, axis=1):
                key_of[tuple(row.tolist())] = s
    el = mesh.elements
    mask = mesh._free_mask()
    elem, local = np.nonzero(mask)
    corners = el[elem[:, None], TET_FACES[local]]
    keys = np.sort(corners, axis=1)
    ids = np.array([key_of.get(tuple(row), -1) for row in keys.tolist()], dtype=np.int64)
    if np.any(ids < 0):
        raise RuntimeError("faces of the mesh on no CAD face: the mesh does not follow the part")
    return mesh._faces(mask), ids, elem, local


def _local_sizes(gmsh, body: CadBody, sizes, largest: float, scale: float) -> None:
    """The size of the elements at some faces, growing with the distance to them (fields of
    gmsh, whose smallest value holds)."""
    field = gmsh.model.mesh.field
    made = []
    for faces, size in sizes:
        faces, size = [int(k) for k in np.atleast_1d(faces)], float(size)
        if not size > 0:
            raise ValueError("sizes: positive")
        if missing := sorted(set(faces) - set(body.faces)):
            raise ValueError(f"sizes: no face {missing} in the part")
        # (the distance is that to points of the surfaces: closer together than the elements)
        span = max(np.ptp(np.asarray(body.surface.vertices)[
            np.asarray(body.surface.faces)[body.face_ids == k]].reshape(-1, 3), axis=0).max()
            for k in faces)  # fmt: skip
        distance = field.add("Distance")
        field.setNumbers(distance, "SurfacesList", faces)
        field.setNumber(distance, "Sampling", int(np.clip(2.0 * span / size, 20, 200)))
        made.append(field.add("Threshold"))
        reach = max(largest - size, 0.0) / GROWTH
        bounds = {"SizeMin": size, "SizeMax": max(largest, size), "DistMin": 0.5 * size,
                  "DistMax": 0.5 * size + reach}  # fmt: skip
        field.setNumber(made[-1], "InField", distance)
        for name, value in bounds.items():
            field.setNumber(made[-1], name, value / scale)
    smallest = field.add("Min")
    field.setNumbers(smallest, "FieldsList", made)
    field.setAsBackgroundMesh(smallest)


def mesh_cad(source, *, size: float | None = None, order: int = 1, min_size: float = 0.0,
             curvature: int = CURVATURE, unit=None, file_unit=None, angle: float = 40.0,
             optimize: bool = True, threads: int | None = None, sizes=()) -> CadMesh:  # fmt: skip
    """The tetrahedral mesh of the solids of a part (:class:`CadMesh`): ``source`` a file
    (read as :func:`read_cad` reads it, with ``unit``, ``file_unit`` and ``angle``) or the
    :class:`CadBody` of one (read again with its options); ``size``: the largest element
    (by default a twentieth of the diagonal of the box), ``min_size`` the smallest,
    ``curvature`` the elements along a turn of a curved face (0: none); ``order``: 4-node
    (1) or 10-node (2) tetrahedra, the middle nodes of the latter on the curved faces;
    ``optimize``: the elements improved (their shape, and that of the curved 10-node ones;
    those that stay folded are made straight, with a warning where the mesh then loses or gains
    one per cent of the volume of the part); ``threads``: the threads of gmsh's mesher;
    ``sizes``: smaller elements at some faces, pairs of their numbers and of the size of the
    elements on them, which grows by :data:`GROWTH` of the distance to them. A triangle mesh is
    remeshed at ``size`` when one is given (its faces reparametrized), its triangles kept as
    the boundary otherwise."""
    if order not in (1, 2):
        raise ValueError("order: 1 (4-node tetrahedra) or 2 (10-node tetrahedra)")
    body = source if isinstance(source, CadBody) else read_cad(source, unit=unit,
                                                                 file_unit=file_unit,
                                                                 angle=angle)  # fmt: skip
    path = body.path
    suffix = path.suffix.lower()
    with _session("morphogen_mesh") as session:
        gmsh = session.gmsh
        opts = body.options
        if body.kind == "brep":
            scale = _open_cad(session, path, opts["unit"], opts["file_unit"])["scale"]
        else:
            _open_mesh(session, path, opts["unit"], opts["file_unit"], opts["angle"],
                       remesh=size is not None)  # fmt: skip
            scale = 1.0
        volumes = sorted(t for _, t in gmsh.model.getEntities(3))
        lower, upper = body.bounds
        diagonal = float(np.linalg.norm(upper - lower))
        h = float(size) if size else diagonal / 20.0
        if not h > 0:
            raise ValueError("size: positive")
        session.number("Mesh.MeshSizeMax", h / scale)
        session.number("Mesh.MeshSizeMin", float(min_size) / scale)
        session.number("Mesh.MeshSizeFromCurvature", int(curvature) if suffix in CAD_SUFFIXES
                       else 0)  # fmt: skip
        if threads:
            session.number("General.NumThreads", int(threads))
        if len(sizes):
            _local_sizes(gmsh, body, sizes, h, scale)
        _fill(session, order, optimize)
        nodes, elements, phase, used = _volume_mesh(gmsh, volumes, order)
        nodes = nodes * scale
        mesh = TetMesh(nodes=nodes, elements=elements, phase=phase, lower=nodes.min(axis=0),
                       upper=nodes.max(axis=0), periodic=False,
                       metadata={"source": str(body.source or path), "unit": body.unit,
                                 "solids": [s.name for s in body.solids]})  # fmt: skip
        if order == 2:
            curved, mesh = mesh, mesh._unfolded()
            share = float(mesh.volumes().sum()) / body.volume
            if mesh is not curved and abs(share - 1.0) > 0.01:
                warnings.warn(
                    f"the mesh has {100.0 * share:.3g} % of the volume of the part: folded at this "
                    "size, its curved elements were made straight (give a smaller size, or more "
                    "elements along a turn: curvature)",
                    stacklevel=2,
                )
        faces, ids, elem, local = _labelled_faces(gmsh, mesh, used, body.faces)
    return CadMesh(mesh=mesh, faces=faces, face_ids=ids, elements=elem, sides=local, body=body)


# -- simple parts ----------------------------------------------------------------------------------

#: The shapes of :func:`shape_step`
SHAPES = ("box", "cylinder", "tube", "sphere")


def shape_step(path, spec: dict, *, unit: str = "millimeter") -> Path:
    """A STEP file of a simple part: a ``box`` (``size``, ``origin``), a ``cylinder``
    (``radius``, ``length``, ``axis``, ``origin``: the centre of its lower face), a
    ``tube`` (the same and ``inner_radius``) or a ``sphere`` (``radius``, ``center``),
    each a mapping under its name, with ``holes``: cylinders through it, each a mapping of
    its ``center`` (three coordinates, or the two across its axis), ``radius`` and
    ``axis`` (x, y or z). Its lengths are in ``unit`` (written in millimetres for the
    units without an SI prefix of the metre, inch and foot)."""
    from morphogen.io.printing import UNITS_STEP

    unit = unit_name(unit)
    written = unit if unit in UNITS_STEP else "millimeter"
    f = UNITS[unit] / UNITS[written]  # the lengths given in the unit written
    spec = dict(spec)
    holes = list(spec.pop("holes", None) or [])
    shapes = [k for k in spec if k in SHAPES]
    unknown = sorted(set(spec) - set(SHAPES))
    if unknown or len(shapes) != 1:
        raise ValueError(f"part: one shape of {', '.join(SHAPES)} (and holes), got "
                         f"{sorted(spec)}")  # fmt: skip
    kind = shapes[0]
    params = spec[kind] if isinstance(spec[kind], dict) else {"size": spec[kind]}
    path = Path(path)
    with _session("morphogen_shape") as session:
        occ = session.gmsh.model.occ
        if kind == "box":
            size = np.broadcast_to(np.asarray(params.get("size"), dtype=float), (3,)) * f
            origin = np.asarray(params.get("origin", (0.0, 0.0, 0.0)), dtype=float) * f
            if np.any(size <= 0):
                raise ValueError("part.box.size: three positive lengths")
            tag = occ.addBox(*origin, *size)
        elif kind in ("cylinder", "tube"):
            axis = "xyz".index(str(params.get("axis", "z")))
            direction = np.eye(3)[axis] * float(params["length"]) * f
            origin = np.asarray(params.get("origin", (0.0, 0.0, 0.0)), dtype=float) * f
            tag = occ.addCylinder(*origin, *direction, float(params["radius"]) * f)
            if kind == "tube":
                inner = occ.addCylinder(*origin, *direction, float(params["inner_radius"]) * f)
                (tag,) = [t for _, t in occ.cut([(3, tag)], [(3, inner)])[0]]
        else:
            centre = np.asarray(params.get("center", (0.0, 0.0, 0.0)), dtype=float) * f
            tag = occ.addSphere(*centre, float(params["radius"]) * f)
        occ.synchronize()
        box = np.asarray(session.gmsh.model.getBoundingBox(3, tag))
        for k, hole in enumerate(holes):
            axis = "xyz".index(str(hole.get("axis", "z")))
            centre = np.asarray(hole["center"], dtype=float) * f
            if centre.shape == (2,):  # the two coordinates across the axis
                centre = np.insert(centre, axis, 0.0)
            start = centre.copy()
            start[axis] = box[axis] - 1.0 * (box[axis + 3] - box[axis])
            direction = np.eye(3)[axis] * 3.0 * (box[axis + 3] - box[axis])
            cutter = occ.addCylinder(*start, *direction, float(hole["radius"]) * f)
            out = occ.cut([(3, tag)], [(3, cutter)])[0]
            if len(out) != 1:
                raise ValueError(f"part.holes[{k}]: the hole splits the part")
            tag = out[0][1]
        _write_shapes(session, path)
    _finish_step(path, written, path.stem)
    return path


def _write_shapes(session: _Session, path: Path, only=None) -> None:
    """The shapes of the model, or ``only`` some solids of it, written by OpenCascade in
    the format of the suffix of ``path`` (STEP, IGES or BREP), their coordinates as they
    are. A STEP file holds a product for each solid, as gmsh 4 writes it: gmsh 5 writes the
    solids that share faces as one non-manifold product
    (``Geometry.OCCWriteSTEPNonManifold``, on by default), whose solids come back without
    their names when read."""
    session.gmsh.model.occ.synchronize()
    session.string("Geometry.OCCTargetUnit", "MM")  # the numbers written as they are
    session.number("Geometry.OCCWriteSTEPNonManifold", 0, optional=True)  # gmsh 5 and later
    if only is not None:
        session.number("Geometry.OCCExportOnlyVisible", 1)
        session.gmsh.model.setVisibility(session.gmsh.model.getEntities(), 0)
        session.gmsh.model.setVisibility(only, 1, recursive=True)
    with _silenced():
        session.gmsh.write(str(path))


def _finish_step(path: Path, unit: str, name: str) -> None:
    """The length unit of a STEP file written by OpenCascade made ``unit`` (it writes the
    unit of its session), and its products named ``name``."""
    from morphogen.io.printing import UNITS_STEP

    text = path.read_text(encoding="latin-1")
    if unit in UNITS_STEP:
        new = f"SI_UNIT({UNITS_STEP[unit]},.METRE.)"  # the unit of each product of the file
        text = re.sub(r"SI_UNIT\(\s*[^,]*,\s*\.METRE\.\s*\)", new, text)
    label = name.replace("'", "")
    text = re.sub(r"PRODUCT\('[^']*',\s*'[^']*'", f"PRODUCT('{label}','{label}'", text)
    path.write_text(text, encoding="latin-1")


__all__ = [
    "CAD_SUFFIXES",
    "MESH_SUFFIXES",
    "NATIVE",
    "PROGRAMS",
    "SHAPES",
    "UNITS",
    "CadBody",
    "CadFace",
    "CadMesh",
    "CadSolid",
    "convert_to_step",
    "iges_length_unit",
    "mesh_cad",
    "read_cad",
    "shape_step",
    "step_length_unit",
    "unit_name",
]
