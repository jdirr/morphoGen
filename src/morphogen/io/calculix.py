"""Runs of CalculiX and their results for ParaView: the open-source chain of a structural
analysis, from the geometry and the mesh of Gmsh to the deformed part coloured by its
stresses.

**The chain.** A part is drawn and meshed by Gmsh (:func:`morphogen.io.cad.shape_step`,
:func:`~morphogen.io.cad.read_cad`, :func:`~morphogen.io.cad.mesh_cad`), its analysis
written as the input deck of CalculiX (``<job>.inp``: :func:`morphogen.structures.
exports.write_calculix`), solved by ``ccx``, the solver of CalculiX (G. Dhondt,
http://www.calculix.de, GPL; :func:`run_calculix`), whose results file (``<job>.frd``)
:func:`read_frd` reads; :func:`frd_to_vtu` turns it into the files of ParaView (a ``.vtu``
per output increment, a ``.pvd`` collection of them), with the von Mises and principal
stresses, and :func:`write_paraview_script` writes the Python script of ParaView that
shows the deformed part coloured by a stress in bands of equal values (its contours) and
animates the deformation. :func:`morphogen.structures.exports.solve_with_calculix` runs
the analysis of a structure through the chain and compares the fields of CalculiX with
those of morphoGen on the same mesh.

**The program.** ``ccx`` is the program that ``MORPHOGEN_CCX`` names (its path, or the
words of a command), else ``ccx`` on the PATH, or a name of the distributions:
``ccx_<version>``, ``ccx_static``, ``ccx_MT`` (conda-forge's package ``calculix`` on
Linux, macOS and Windows; ``calculix-ccx`` of Debian and Ubuntu; the Windows builds of
the CalculiX launchers). ``ccx -i <job>``, run in the folder of ``<job>.inp``, writes
``<job>.frd`` (the fields), ``<job>.dat`` (the tables of ``*NODE PRINT`` and ``*EL
PRINT``: :func:`read_dat`), ``<job>.sta`` and ``<job>.cvg`` (the increments and their
convergence); its output goes to ``<job>.log``, and a run fails on its ``*ERROR``
messages. ``threads`` sets ``OMP_NUM_THREADS`` and the ``CCX_NPROC_*`` variables of its
assembly and solvers. Some builds give wrong results on several threads without a message:
compare with a run on one.

**The results file** (:class:`FrdResults`) is in the format of CGX, the post-processor of
CalculiX, ASCII or binary: its header (``1U`` records: the program, its version, the
date), the nodes (``2C``: number and coordinates), the elements (``3C``: number, CGX type,
group, material and nodes) and blocks of nodal results (``100C``), each of one field
(``DISP``, ``STRESS``, ``TOSTRAIN``, ``FORC``, ``NDTEMP``, ``PE``, ``ERROR``...) for one
output (:class:`FrdFrame`): its step, increment, time (static and transient analyses) or
the frequency of a mode (modal ones), the parameters before it (``1P`` records: ``STEP``,
``MODE``...). The components of a field are listed by ``-5`` records, those computed by
CGX (the ``ALL`` of a vector) having no values. The numbers stand in fixed columns, 12
characters a value (six significant digits; two negative numbers touch), the node and
element numbers in 10 (long format) or 5 (short format). In a binary file the records that
open the blocks stay in text, their last number the format of what follows: 32-bit
integers, and values in single (2) or double precision (3), one record after the other
with no ``-3`` record to close them (CalculiX writes the coordinates in double precision
and the fields in single). Each block is read by its own format. Stresses and strains are
symmetric tensors in the order XX, YY, ZZ, XY, YZ, ZX, the strains with tensor shear
components; CalculiX extrapolates the stresses and strains of the integration points of
each element to its nodes and averages them over the elements of each node.

**For ParaView** (:func:`frd_to_vtu`): ``<name>.vtu`` (one output) or ``<name>.<k>.vtu``
(the outputs ``k = 1, 2...``), with the fields at the nodes under their names in the file
(NaN at the nodes a block leaves out), for each stress field (components ``SXX``...) its
von Mises stress ``<field>_von_Mises`` and its principal stresses ``<field>_principal``
(the largest first), for each strain field (``EXX``...) its principal strains; the numbers
of the nodes (``node``) and of the elements (``element``), the material of each element;
the step, increment, time or frequency and mode of the output as field data. ParaView
reads six components as a symmetric tensor in its order XX, YY, ZZ, XY, YZ, XZ: that of
the file. The CGX types become VTK cells: 4- and 10-node tetrahedra, 8- and 20-node
hexahedra (CGX lists the middle nodes of the vertical edges of a 20-node brick before
those of its upper face, VTK after them), 6- and 15-node wedges (the same), 3- and 6-node
triangles, 4- and 8-node quadrangles, 2- and 3-node lines. ``<name>.pvd`` lists the files
with their time when the times of the outputs increase (static and transient steps), with
their numbers otherwise (modes): ParaView animates them.

**ParaView** (:func:`write_paraview_script`): a script of ParaView's Python
(``pvpython <script>``, ``pvbatch`` without a window, or in ParaView's Python shell) that
opens the collection, shows the undeformed part as its edges and the part deformed by the
displacements (``WarpByVector``, magnified so that the largest displacement is a part of
the size of the part) coloured by a field in bands, the isolines of the field, saves a
picture and animates the deformation from zero to its magnified value (one output), or
the outputs one after the other, saving the frames (``.png``) or a film (``.avi``,
``.ogv``). :func:`run_paraview` runs it with the program that ``MORPHOGEN_PARAVIEW``
names, else ``pvbatch`` or ``pvpython`` on the PATH, under a virtual display
(``xvfb-run``) on a Linux machine without one: ParaView draws nothing without a display
unless it was built to draw off screen (EGL, OSMesa).
"""

from __future__ import annotations

import itertools
import os
import re
import shlex
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

#: The environment variable that names the program ``ccx`` (its path, or a command)
CCX = "MORPHOGEN_CCX"
#: The environment variable that names ParaView's Python (``pvbatch`` or ``pvpython``)
PARAVIEW = "MORPHOGEN_PARAVIEW"
#: The names of ``ccx`` in the distributions of CalculiX
_CCX_NAME = re.compile(r"ccx(?:_[0-9][0-9.]*|_static|_mt|_i8)?(?:\.exe)?", re.IGNORECASE)
#: The CGX element types of the results files: name, number of nodes, VTK cell type, and
#: the positions in the file of the nodes of the VTK cell (None: the same order)
FRD_ELEMENTS = {
    1: ("he8", 8, 12, None),
    2: ("pe6", 6, 13, None),
    3: ("te4", 4, 10, None),
    4: ("he20", 20, 25, (*range(12), 16, 17, 18, 19, 12, 13, 14, 15)),
    5: ("pe15", 15, 26, (*range(9), 12, 13, 14, 9, 10, 11)),
    6: ("te10", 10, 24, None),
    7: ("tr3", 3, 5, None),
    8: ("tr6", 6, 22, None),
    9: ("qu4", 4, 9, None),
    10: ("qu8", 8, 23, None),
    11: ("be2", 2, 3, None),
    12: ("be3", 3, 21, (0, 2, 1)),
}
#: The kinds of the outputs (the analysis types of the ``100C`` records)
FRD_KINDS = {0: "static", 1: "time", 2: "frequency", 3: "load", 4: "user"}
#: The components of the stress and strain tensors of the results files
STRESS_COMPONENTS = ("SXX", "SYY", "SZZ", "SXY", "SYZ", "SZX")
STRAIN_COMPONENTS = ("EXX", "EYY", "EZZ", "EXY", "EYZ", "EZX")
#: The positions of morphoGen's Voigt order (11, 22, 33, 23, 31, 12) in the tensors of
#: the results files (XX, YY, ZZ, XY, YZ, ZX)
FRD_TO_VOIGT = (0, 1, 2, 4, 5, 3)
#: The width of a value of the results files
_WIDTH = 12
#: The keys of the header records (``1U``) of the results files; the others are the
#: heading of the analysis and the materials (``MAT``: number and name)
_FRD_HEADER = ("USER", "DATE", "TIME", "HOST", "PGM", "VERSION", "COMPILETIME", "DIR", "DBN")
_FRD_MATERIAL = re.compile(r"MAT\s+(?P<number>\d+)\s*(?P<name>.*)")


# -- the program -----------------------------------------------------------------------------------


def ccx_executable() -> str | None:
    """The program ``ccx``: ``MORPHOGEN_CCX``, or ``ccx`` on the PATH, or a name of the
    distributions of CalculiX (``ccx_2.22``, ``ccx_static``...; the highest version
    first); None if none."""
    named = os.environ.get(CCX)
    if named:
        return named
    found = shutil.which("ccx")
    if found:
        return found
    for folder in os.environ.get("PATH", "").split(os.pathsep):
        try:
            names = sorted(os.listdir(folder), key=_version_key, reverse=True)
        except OSError:
            continue
        for name in names:
            path = os.path.join(folder, name)
            if _CCX_NAME.fullmatch(name) and os.path.isfile(path) and os.access(path, os.X_OK):
                return path
    return None


def _version_key(name: str) -> tuple:
    """The numbers in a name, compared as numbers (ccx_2.9 before ccx_2.22), then the name."""
    return tuple(int(n) for n in re.findall(r"[0-9]+", name)), name


def _command(program) -> list[str]:
    """The words of a command: a program (a path that exists, spaces and all) or a
    command line."""
    if isinstance(program, (list, tuple)):
        return [str(p) for p in program]
    text = str(program)
    if os.path.exists(text) or not text.strip():
        return [text]
    return shlex.split(text, posix=os.name != "nt")


@dataclass
class CalculixRun:
    """A run of ``ccx``: its folder and job, its results (``frd``, the tables of the
    ``dat`` file), its output (``log``), its warnings and its time."""

    directory: Path
    job: str
    frd: FrdResults | None = field(default=None, repr=False)
    dat: list = field(default_factory=list, repr=False)
    log: Path | None = None
    warnings: list = field(default_factory=list)
    time_s: float = 0.0

    @property
    def files(self) -> dict[str, Path]:
        """The files of the run that exist, by suffix."""
        out = {}
        for suffix in ("inp", "frd", "dat", "sta", "cvg", "log"):
            path = self.directory / f"{self.job}.{suffix}"
            if path.exists():
                out[suffix] = path
        return out


def run_calculix(inp, *, ccx=None, threads: int | None = None, timeout: float | None = None,
                 read: bool = True) -> CalculixRun:  # fmt: skip
    """Run CalculiX on an input deck: ``ccx -i <job>`` in the folder of ``<job>.inp``
    (``ccx``: the program, or the words of a command, by default :func:`ccx_executable`;
    ``threads``: its threads), its output in ``<job>.log``; the results of an earlier run
    are removed first. Returns the run with its results (``read``: the ``.frd`` and
    ``.dat`` files read). Raises RuntimeError with the first ``*ERROR`` messages when the
    run fails, and when CalculiX is not found."""
    path = Path(inp)
    if path.suffix.lower() != ".inp":
        path = path.with_name(path.name + ".inp")
    if not path.is_file():
        raise FileNotFoundError(f"{path}: no input deck of CalculiX")
    directory, job = path.parent.resolve(), path.stem
    program = ccx or ccx_executable()
    if program is None:
        raise RuntimeError(
            "CalculiX not found: ccx on the PATH or MORPHOGEN_CCX (for instance from "
            "conda-forge, conda install -c conda-forge calculix; or the package calculix-ccx "
            f"of Debian and Ubuntu); or run it by hand in {directory}: ccx -i {job}"
        )
    env = dict(os.environ)
    if threads:
        n = str(max(1, int(threads)))
        for name in ("OMP_NUM_THREADS", "CCX_NPROC_STIFFNESS", "CCX_NPROC_EQUATION_SOLVER",
                     "CCX_NPROC_RESULTS"):  # fmt: skip
            env[name] = n
    for suffix in ("frd", "dat", "sta", "cvg"):
        (directory / f"{job}.{suffix}").unlink(missing_ok=True)
    log = directory / f"{job}.log"
    t0 = time.perf_counter()
    with open(log, "w", encoding="utf-8") as out:
        code = subprocess.run(
            [*_command(program), "-i", job],
            cwd=directory,
            stdout=out,
            stderr=subprocess.STDOUT,
            env=env,
            timeout=timeout,
            check=False,
        ).returncode
    elapsed = time.perf_counter() - t0
    text = log.read_text(encoding="utf-8", errors="replace")
    lines = [line.strip() for line in text.splitlines()]
    errors = [line for line in lines if "*ERROR" in line.upper()]
    frd = directory / f"{job}.frd"
    if code != 0 or errors or not frd.exists():
        raise RuntimeError(
            f"CalculiX failed (exit {code}) on {path.name}; its output: {log}"
            + ("\n" + "\n".join(errors[:5]) if errors else "")
        )
    run = CalculixRun(directory=directory, job=job, log=log,
                      warnings=[line for line in lines if "*WARNING" in line.upper()][:20],
                      time_s=round(elapsed, 3))  # fmt: skip
    if read:
        run.frd = read_frd(frd)
        dat = directory / f"{job}.dat"
        run.dat = read_dat(dat) if dat.exists() else []
    return run


# -- the results file ------------------------------------------------------------------------------


@dataclass
class FrdBlock:
    """A block of nodal results: the field ``name`` (``DISP``, ``STRESS``...), its
    ``components`` with values, their ``values`` (k x components) at the ``nodes`` (their
    numbers in the file), and the components that CGX would compute (``ALL``...)."""

    name: str
    components: tuple[str, ...]
    nodes: np.ndarray = field(repr=False)
    values: np.ndarray = field(repr=False)
    computed: tuple[str, ...] = ()


@dataclass
class FrdFrame:
    """An output of a results file: its ``step``, ``increment``, ``kind`` (static, time,
    frequency, load, user), ``value`` (the time, or the frequency of a mode), ``mode``,
    the other parameters (``1P`` records) and its blocks by field name."""

    step: int
    increment: int
    kind: str
    value: float
    mode: int | None = None
    parameters: dict = field(default_factory=dict)
    blocks: dict = field(default_factory=dict, repr=False)

    @property
    def label(self) -> str:
        if self.mode is not None:
            return f"step {self.step}, mode {self.mode} ({self.value:.6g} Hz)"
        return f"step {self.step}, increment {self.increment}, time {self.value:.6g}"


@dataclass
class FrdResults:
    """A results file of CalculiX (see the module): the numbers (``node_ids``) and the
    coordinates (``points``) of its nodes, the numbers, CGX types, groups, materials and
    nodes (numbers of the file, in its order) of its elements, its outputs (``frames``)
    and its header (``1U`` records: ``PGM``, ``VERSION``, ``DATE``... as text, the heading
    of the analysis as ``HEADING``, the materials by number as ``MAT``)."""

    path: Path | None
    node_ids: np.ndarray = field(repr=False)
    points: np.ndarray = field(repr=False)
    element_ids: np.ndarray = field(repr=False)
    element_types: np.ndarray = field(repr=False)
    groups: np.ndarray = field(repr=False)
    materials: np.ndarray = field(repr=False)
    connectivity: list = field(repr=False)
    frames: list = field(default_factory=list)
    header: dict = field(default_factory=dict)

    @property
    def n_nodes(self) -> int:
        return len(self.node_ids)

    @property
    def n_elements(self) -> int:
        return len(self.element_ids)

    def rows(self, numbers) -> np.ndarray:
        """The rows of ``points`` of nodes given by their numbers (-1 for a number that is
        not a node)."""
        numbers = np.asarray(numbers, dtype=np.int64)
        if not len(self.node_ids):
            return np.full(numbers.shape, -1, dtype=np.int64)
        order = np.argsort(self.node_ids, kind="stable")
        ranked = self.node_ids[order]
        at = np.clip(np.searchsorted(ranked, numbers), 0, len(ranked) - 1)
        return np.where(ranked[at] == numbers, order[at], -1).astype(np.int64)

    def names(self, frame: int = -1) -> list[str]:
        """The fields of an output."""
        return list(self.frames[frame].blocks) if self.frames else []

    def field(self, name: str, frame: int = -1) -> np.ndarray:
        """The values of a field of an output at every node (``n_nodes`` x components with
        values; NaN at the nodes that its block leaves out)."""
        if not self.frames:
            raise KeyError(f"{self.path}: no results")
        blocks = self.frames[frame].blocks
        if name not in blocks:
            raise KeyError(f"{name}: not among the fields {sorted(blocks)} of "
                           f"{self.frames[frame].label}")  # fmt: skip
        block = blocks[name]
        out = np.full((self.n_nodes, len(block.components)), np.nan)
        rows = self.rows(block.nodes)
        keep = rows >= 0
        out[rows[keep]] = block.values[keep]
        return out

    def summary(self) -> dict:
        program = " ".join(str(self.header[k]) for k in ("PGM", "VERSION") if self.header.get(k))
        kinds = np.unique(self.element_types)
        types = sorted({FRD_ELEMENTS.get(int(t), (f"type {int(t)}",))[0] for t in kinds})
        return {
            "file": None if self.path is None else str(self.path),
            "program": program,
            "heading": self.header.get("HEADING", ""),
            "nodes": self.n_nodes,
            "elements": self.n_elements,
            "element_types": types,
            "outputs": [{"label": f.label, "fields": list(f.blocks)} for f in self.frames],
        }


def _format(line: str) -> int:
    """The format of a block of nodes, elements or results: 0 short, 1 long, 2 binary
    (single precision), 3 binary (double precision)."""
    tail = line[36:].split()
    return int(tail[-1]) if tail and tail[-1].lstrip("-").isdigit() else 1


class _FrdFile:
    """The bytes of a results file, read forward: a line, the lines of a block of text up to
    its ``-3`` record, or the records of a binary block."""

    def __init__(self, path: Path):
        self.path, self.data, self.at = path, path.read_bytes(), 0

    def __bool__(self) -> bool:
        return self.at < len(self.data)

    def line(self) -> str:
        end = self.data.find(b"\n", self.at)
        end = len(self.data) if end < 0 else end
        text = self.data[self.at : end].decode("latin-1").rstrip("\r")
        self.at = end + 1
        return text

    def peek(self) -> str:
        at = self.at
        text = self.line()
        self.at = at
        return text

    def block(self) -> list[str]:
        if self.data.startswith(b" -3", self.at):
            self.line()
            return []
        end = self.data.find(b"\n -3", self.at)
        end = len(self.data) if end < 0 else end
        lines = self.data[self.at : end].decode("latin-1").splitlines()
        self.at = end + 1
        if self:
            self.line()
        return lines

    def records(self, dtype, count: int) -> np.ndarray:
        """``count`` binary records of ``dtype`` (little-endian: the machines of CalculiX)."""
        dtype = np.dtype(dtype)
        if self.at + count * dtype.itemsize > len(self.data):
            raise ValueError(f"{self.path}: a binary block cut short (the file is truncated)")
        out = np.frombuffer(self.data, dtype, count, self.at)
        self.at += count * dtype.itemsize
        return out

    def values(self, fmt: int, count: int, width: int) -> tuple[np.ndarray, np.ndarray]:
        """The numbers of ``count`` nodes and their ``width`` values."""
        real = {2: "<f4", 3: "<f8"}.get(fmt)
        if real is None:
            raise ValueError(f"{self.path}: a block of an unknown format, {fmt} (0 to 3)")
        rows = self.records([("node", "<i4"), ("values", real, (width,))], count)
        return rows["node"].astype(np.int64), rows["values"].astype(np.float64)


def _numbers(text: str, width: int) -> list[int]:
    """The integers of fixed width of a record."""
    return [int(text[k : k + width]) for k in range(0, len(text.rstrip()), width)
            if text[k : k + width].strip()]  # fmt: skip


def _values(texts: list[str], count: int) -> np.ndarray:
    """The values of fixed width (12 characters) of the records of a block, ``count`` a
    record."""
    cells = [t[k * _WIDTH : (k + 1) * _WIDTH] for t in texts for k in range(count)]
    try:
        out = np.array(cells, dtype=np.float64)
    except ValueError:  # an empty or unreadable value (NaN, Inf written by C)
        out = np.array([_number(c) for c in cells], dtype=np.float64)
    return out.reshape(len(texts), count)


def _number(text: str) -> float:
    try:
        return float(text)
    except ValueError:
        return float("nan")


def _count(line: str) -> int:
    """The number of nodes or elements of a ``2C`` or ``3C`` record."""
    words = line[6:].split()
    return int(words[0]) if words and words[0].isdigit() else 0


def _binary_elements(file: _FrdFile, count: int, elements: dict) -> None:
    """The records of a binary block of elements: number, type, group, material, nodes."""
    for _ in range(count):
        number, etype, group, material = file.records("<i4", 4).tolist()
        if etype not in FRD_ELEMENTS:
            raise ValueError(f"{file.path}: the element {number} of an unknown type, {etype}")
        elements["ids"].append(number)
        elements["types"].append(etype)
        elements["groups"].append(group)
        elements["materials"].append(material)
        elements["nodes"].append(file.records("<i4", FRD_ELEMENTS[etype][1]).tolist())


def read_frd(path) -> FrdResults:
    """Read a results file of CalculiX (``.frd``, ASCII or binary; see the module)."""
    path = Path(path)
    file = _FrdFile(path)
    header: dict = {}
    node_ids = np.zeros(0, dtype=np.int64)
    points = np.zeros((0, 3))
    elements: dict = {"ids": [], "types": [], "groups": [], "materials": [], "nodes": []}
    frames: list[FrdFrame] = []
    keys: dict = {}
    parameters: dict = {}
    while file:
        line = file.line()
        code, kind = line[:5].strip(), line[5:6]
        if code == "9999":
            break
        if code == "1" and kind == "U":
            text = line[6:].strip()
            words = text.split(None, 1)
            material = _FRD_MATERIAL.fullmatch(text)
            if material:
                header.setdefault("MAT", {})[int(material["number"])] = material["name"]
            elif words and words[0] in _FRD_HEADER:
                header[words[0]] = words[1].strip() if len(words) > 1 else ""
            elif text:  # the heading of the analysis (the first line after *HEADING)
                header.setdefault("HEADING", text)
        elif code == "1" and kind == "C":
            header.setdefault("MODEL", line[6:].strip())
        elif code == "1" and kind == "P":
            words = line[6:].split()
            if words:
                parameters[words[0]] = words[1:]
        elif code == "2" and kind == "C":
            fmt = _format(line)
            if fmt > 1:
                node_ids, points = file.values(fmt, _count(line), 3)
                continue
            width = 10 if fmt == 1 else 5
            ids, texts = [], []
            for record in file.block():
                if record.startswith(" -1"):
                    ids.append(int(record[3 : 3 + width]))
                    texts.append(record[3 + width :])
            node_ids = np.asarray(ids, dtype=np.int64)
            points = _values(texts, 3) if texts else np.zeros((0, 3))
        elif code == "3" and kind == "C":
            fmt = _format(line)
            if fmt > 1:
                _binary_elements(file, _count(line), elements)
                continue
            width = 10 if fmt == 1 else 5
            for record in file.block():
                if record.startswith(" -1"):
                    head = record[3:]
                    number = int(head[:width])
                    etype, group, material = [*_numbers(head[width:], 5), 0, 0, 0][:3]
                    elements["ids"].append(number)
                    elements["types"].append(etype)
                    elements["groups"].append(group)
                    elements["materials"].append(material)
                    elements["nodes"].append([])
                elif record.startswith(" -2") and elements["nodes"]:
                    elements["nodes"][-1].extend(_numbers(record[3:], width))
        elif code == "100" and kind == "C":
            setname = line[6:12].strip()
            value = _number(line[12:24])
            ictype = int(line[56:58]) if line[56:58].strip() else 0
            fmt = int(line[73:75]) if line[73:75].strip() else 1
            width = 10 if fmt == 1 else 5
            step_words = parameters.get("STEP", [])
            step = int(step_words[2]) if len(step_words) > 2 else 1
            increment = int(step_words[1]) if len(step_words) > 1 else 1
            mode = int(parameters["MODE"][0]) if "MODE" in parameters else None
            key = (setname, step, increment, mode, value)
            if key not in keys:
                extra = {k: (v[0] if len(v) == 1 else v) for k, v in parameters.items()
                         if k not in ("STEP", "MODE")}  # fmt: skip
                keys[key] = len(frames)
                frames.append(FrdFrame(step=step, increment=increment,
                                       kind=FRD_KINDS.get(ictype, f"type {ictype}"),
                                       value=value, mode=mode, parameters=extra))  # fmt: skip
            frame = frames[keys[key]]
            name, components, computed = "", [], []
            while file and file.peek()[:3] in (" -4", " -5"):
                record = file.line()
                if record[:3] == " -4":
                    name = record[5:13].strip()
                else:
                    label = record[5:13].strip()
                    exist = int(record[33:38]) if record[33:38].strip() else 0
                    (computed if exist == 1 else components).append(label)
            count = len(components)
            if fmt > 1:
                nodes = int(line[24:36]) if line[24:36].strip() else len(node_ids)
                ids, values = file.values(fmt, nodes, count)
            else:
                ids, texts = [], []
                for record in file.block():
                    tag = record[:3]
                    if tag == " -1":
                        ids.append(int(record[3 : 3 + width]))
                        texts.append(record[3 + width :])
                    elif tag == " -2" and texts:  # the values that follow, from a full width
                        padded = _WIDTH * -(-len(texts[-1]) // _WIDTH)
                        texts[-1] = texts[-1].ljust(padded) + record[3 + width :]
                values = _values(texts, count) if texts and count else np.zeros((len(ids), count))
            frame.blocks[name] = FrdBlock(name=name, components=tuple(components),
                                          nodes=np.asarray(ids, dtype=np.int64), values=values,
                                          computed=tuple(computed))  # fmt: skip
            parameters = {}
    return FrdResults(
        path=path,
        node_ids=node_ids,
        points=points,
        element_ids=np.asarray(elements["ids"], dtype=np.int64),
        element_types=np.asarray(elements["types"], dtype=np.int64),
        groups=np.asarray(elements["groups"], dtype=np.int64),
        materials=np.asarray(elements["materials"], dtype=np.int64),
        connectivity=[np.asarray(c, dtype=np.int64) for c in elements["nodes"]],
        frames=frames,
        header=header,
    )


# -- the tables of the .dat file -------------------------------------------------------------------

_DAT_TITLE = re.compile(r"^\s*(?P<name>[^(]+?)\s*\((?P<components>[^)]*)\)\s+for set\s+"
                        r"(?P<set>\S+)\s+and time\s+(?P<time>\S+)", re.IGNORECASE)  # fmt: skip


@dataclass
class DatTable:
    """A table of a ``.dat`` file of CalculiX: its quantity (``name``: ``displacements``,
    ``total force``, ``stresses``...), its ``components``, the ``set`` and the ``time``,
    the numbers of its rows (``ids``: nodes, or elements and integration points; none for
    the totals) and their ``values``."""

    name: str
    components: tuple[str, ...]
    set: str
    time: float
    ids: np.ndarray = field(repr=False)
    values: np.ndarray = field(repr=False)


def read_dat(path) -> list[DatTable]:
    """The tables of a ``.dat`` file of CalculiX (``*NODE PRINT``, ``*EL PRINT``, their
    totals): each a title ``<quantity> (<components>) for set <set> and time <t>`` followed
    by rows of numbers."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    tables, i = [], 0
    while i < len(lines):
        match = _DAT_TITLE.match(lines[i])
        if not match:
            i += 1
            continue
        components = tuple(c.strip() for c in match["components"].split(",") if c.strip())
        rows = []
        i += 1
        while i < len(lines):
            words = lines[i].split()
            if not words:
                if rows:
                    break
                i += 1
                continue
            try:
                rows.append([float(w) for w in words])
            except ValueError:
                break
            i += 1
        width = max((len(r) for r in rows), default=0)
        filled = [r + [np.nan] * (width - len(r)) for r in rows]
        data = np.array(filled) if rows else np.zeros((0, 0))
        n_ids = max(0, width - len(components)) if rows else 0
        tables.append(DatTable(name=match["name"].strip(), components=components,
                               set=match["set"], time=_number(match["time"]),
                               ids=data[:, :n_ids].astype(np.int64),
                               values=data[:, n_ids:]))  # fmt: skip
    return tables


def read_frequencies(path) -> np.ndarray:
    """The natural frequencies (cycles per unit of time, lowest first) of the table of the
    eigenvalues that a step ``*FREQUENCY`` of CalculiX writes in its ``.dat`` file (zero for
    the rigid motions, whose eigenvalues are zero to the round-off)."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    titles = [i for i, line in enumerate(lines) if "E I G E N V A L U E" in line]
    if not titles:
        raise ValueError(f"{path}: no table of eigenvalues")
    out = []
    for line in lines[titles[0] + 1 :]:
        words = line.split()
        if len(words) == 5 and words[0].isdigit():
            out.append(float(words[3]))
        elif out:
            break
    return np.array(out)


def read_buckling_factors(path) -> np.ndarray:
    """The factors of the table that a step ``*BUCKLE`` of CalculiX writes in its ``.dat``
    file, in its order."""
    lines = Path(path).read_text(encoding="latin-1").splitlines()
    titles = [i for i, line in enumerate(lines) if "B U C K L I N G" in line]
    if not titles:
        raise ValueError(f"{path}: no table of buckling factors")
    out = []
    for line in lines[titles[0] + 1 :]:
        words = line.split()
        if len(words) == 2 and words[0].isdigit():
            out.append(float(words[1]))
        elif out:
            break
    return np.array(out)


# -- the files of ParaView -------------------------------------------------------------------------


def principal_values(tensors) -> np.ndarray:
    """The eigenvalues (largest first) of symmetric tensors of six components in the order
    of the results files (XX, YY, ZZ, XY, YZ, ZX; n x 6 -> n x 3; NaN rows kept)."""
    t = np.asarray(tensors, dtype=float)
    m = np.empty((*t.shape[:-1], 3, 3))
    m[..., 0, 0], m[..., 1, 1], m[..., 2, 2] = t[..., 0], t[..., 1], t[..., 2]
    m[..., 0, 1] = m[..., 1, 0] = t[..., 3]
    m[..., 1, 2] = m[..., 2, 1] = t[..., 4]
    m[..., 0, 2] = m[..., 2, 0] = t[..., 5]
    bad = ~np.all(np.isfinite(t), axis=-1)
    m[bad] = 0.0
    out = np.linalg.eigvalsh(m)[..., ::-1]
    out[bad] = np.nan
    return out


def frd_von_mises(stress) -> np.ndarray:
    """The von Mises stress of stresses in the order of the results files."""
    s = np.asarray(stress, dtype=float)
    d = (s[..., 0] - s[..., 1]) ** 2 + (s[..., 1] - s[..., 2]) ** 2 + (s[..., 2] - s[..., 0]) ** 2
    return np.sqrt(0.5 * d + 3.0 * (s[..., 3] ** 2 + s[..., 4] ** 2 + s[..., 5] ** 2))


def frd_cells(frd: FrdResults) -> tuple[list, np.ndarray, np.ndarray]:
    """The VTK cells of the elements of a results file: the rows of the points of each
    (VTK's order), their VTK types and the indices of the elements kept (those of known
    CGX types whose nodes are all in the file)."""
    cells, types, kept = [], [], []
    for k, (etype, nodes) in enumerate(zip(frd.element_types, frd.connectivity, strict=True)):
        spec = FRD_ELEMENTS.get(int(etype))
        if spec is None or len(nodes) != spec[1]:
            continue
        rows = frd.rows(nodes)
        if np.any(rows < 0):
            continue
        if spec[3] is not None:
            rows = rows[list(spec[3])]
        cells.append(rows)
        types.append(spec[2])
        kept.append(k)
    return cells, np.asarray(types, dtype=np.uint8), np.asarray(kept, dtype=np.int64)


def _point_fields(frd: FrdResults, frame: int) -> dict[str, np.ndarray]:
    """The fields of an output at every node, with the von Mises and principal stresses
    and the principal strains."""
    out = {}
    for name, block in frd.frames[frame].blocks.items():
        values = frd.field(name, frame)
        out[name] = values[:, 0] if values.shape[1] == 1 else values
        if block.components == STRESS_COMPONENTS:
            out[f"{name}_von_Mises"] = frd_von_mises(values)
            out[f"{name}_principal"] = principal_values(values)
        elif block.components == STRAIN_COMPONENTS:
            out[f"{name}_principal"] = principal_values(values)
    return out


def frd_to_vtu(source, directory=None, *, name: str | None = None) -> list[Path]:
    """The files of ParaView of a results file (``source``: its path or
    :class:`FrdResults`; see the module): a ``.vtu`` per output, written in ``directory``
    (by default the folder of the file) under ``name`` (by default its job), and the
    ``.pvd`` collection of them. Returns the paths, the collection last."""
    from morphogen.io.vtk import write_pvd, write_vtu

    frd = source if isinstance(source, FrdResults) else read_frd(source)
    base = frd.path if frd.path is not None else Path("results.frd")
    directory = Path(directory) if directory is not None else base.parent
    directory.mkdir(parents=True, exist_ok=True)
    name = name or base.stem
    cells, types, kept = frd_cells(frd)
    if not cells:
        raise ValueError(f"{base}: no element of a type that ParaView reads")
    cell_data = {
        "element": frd.element_ids[kept].astype(np.int64),
        "material": frd.materials[kept].astype(np.int32),
    }
    frames = frd.frames or [None]
    width = len(str(len(frames)))
    files = []
    for k, frame in enumerate(frames):
        target = directory / (f"{name}.vtu" if len(frames) == 1 else
                              f"{name}.{k + 1:0{width}d}.vtu")  # fmt: skip
        point = {"node": frd.node_ids.astype(np.int64)}
        fields = {}
        if frame is not None:
            point.update(_point_fields(frd, k))
            fields = {"step": np.array([frame.step]), "increment": np.array([frame.increment])}
            fields["time" if frame.mode is None else "frequency"] = np.array([frame.value])
            if frame.mode is not None:
                fields["mode"] = np.array([frame.mode])
        write_vtu(target, frd.points, cells, types, cell_data, point_data=point,
                  field_data=fields)  # fmt: skip
        files.append(target)
    values = [f.value for f in frd.frames]
    rising = bool(values) and all(f.mode is None for f in frd.frames)
    rising = rising and all(b > a for a, b in itertools.pairwise(values))
    times = values if rising else list(range(1, len(files) + 1))
    files.append(write_pvd(directory / f"{name}.pvd", [f.name for f in files], times))
    return files


# -- ParaView --------------------------------------------------------------------------------------

#: The script of ParaView (see write_paraview_script); its fields filled by str.format
_PARAVIEW = '''\
"""ParaView script written by morphoGen {version}: {title}.

Run it with ParaView's Python: pvpython {script} (pvbatch for no window, or in ParaView:
View > Python Shell > Run Script). It opens the results, shows the undeformed part as its
edges and the part deformed by {displacement} (magnified {scale:.6g} times) coloured by
{field} in {levels} bands with its isolines, saves a picture and animates {animated}.
"""

import os

from paraview.simple import *  # noqa: F403

DATA = {data!r}
FIELD = {field!r}
DISPLACEMENT = {displacement!r}
SCALE = {scale!r}
LEVELS = {levels!r}
FRAMES = {frames!r}
PICTURE = {picture!r}
ANIMATION = {animation!r}
SIZE = [{width}, {height}]
VIEW = {view!r}
RANGE = [{low!r}, {high!r}]  # of FIELD over every output (its magnitude for a vector)

reader = PVDReader(FileName=DATA)
reader.UpdatePipeline()
view = GetActiveViewOrCreate("RenderView")
view.ViewSize = SIZE
view.OrientationAxesVisibility = 1
view.Background = [1.0, 1.0, 1.0]
try:
    view.UseColorPaletteForBackground = 0
except AttributeError:
    pass

edges = Show(reader, view)
edges.SetRepresentationType("Feature Edges")
edges.ColorArrayName = ["POINTS", ""]
edges.AmbientColor = edges.DiffuseColor = [0.55, 0.55, 0.55]

warp = WarpByVector(Input=reader)
warp.Vectors = ["POINTS", DISPLACEMENT]
warp.ScaleFactor = SCALE
part = Show(warp, view)
ColorBy(part, ("POINTS", FIELD))
lut = GetColorTransferFunction(FIELD)
lut.ApplyPreset("Turbo", True)
lut.Discretize = 1
lut.NumberOfTableValues = LEVELS
low, high = RANGE
lut.AutomaticRescaleRangeMode = "Never"
lut.RescaleTransferFunction(low, high)
part.SetScalarBarVisibility(view, True)
bar = GetScalarBar(lut, view)
bar.Title = FIELD
bar.ComponentTitle = ""
bar.TitleColor = bar.LabelColor = [0.1, 0.1, 0.1]

lines = Contour(Input=ExtractSurface(Input=warp))
lines.ContourBy = ["POINTS", FIELD]
lines.Isosurfaces = [low + (high - low) * (k + 1) / LEVELS for k in range(LEVELS - 1)]
isolines = Show(lines, view)
isolines.ColorArrayName = ["POINTS", ""]
isolines.AmbientColor = isolines.DiffuseColor = [0.0, 0.0, 0.0]
isolines.LineWidth = 1.5

getattr(view, VIEW)()
view.ResetCamera()
Render(view)
if PICTURE:
    SaveScreenshot(PICTURE, view, ImageResolution=SIZE)
    if not os.path.exists(PICTURE):  # no display, nor EGL or OSMesa to draw without one
        raise RuntimeError("ParaView drew nothing: run it with a display (xvfb-run on Linux)")

scene = GetAnimationScene()
times = reader.TimestepValues
times = list(times) if hasattr(times, "__len__") else [times]
if len(times) > 1:  # the outputs one after the other
    scene.UpdateAnimationUsingDataTimeSteps()
    scene.PlayMode = "Snap To TimeSteps"
    window = [0, len(times) - 1]
else:  # the deformation from zero to its magnified value
    scene.PlayMode = "Sequence"
    scene.NumberOfFrames = FRAMES
    scene.StartTime, scene.EndTime = 0.0, 1.0
    track = GetAnimationTrack("ScaleFactor", index=0, proxy=warp)
    first, last = CompositeKeyFrame(), CompositeKeyFrame()
    first.KeyTime, first.KeyValues = 0.0, [0.0]
    last.KeyTime, last.KeyValues = 1.0, [SCALE]
    track.KeyFrames = [first, last]
    window = [0, FRAMES - 1]
if ANIMATION:
    SaveAnimation(ANIMATION, view, ImageResolution=SIZE, FrameWindow=window)
'''

#: The directions of the camera of the script, by the axis it looks along
VIEWS = {"+x": "ResetActiveCameraToPositiveX", "-x": "ResetActiveCameraToNegativeX",
         "+y": "ResetActiveCameraToPositiveY", "-y": "ResetActiveCameraToNegativeY",
         "+z": "ResetActiveCameraToPositiveZ", "-z": "ResetActiveCameraToNegativeZ",
         "iso": "ApplyIsometricView"}  # fmt: skip


def write_paraview_script(path, results, *, field: str | None = None,
                          displacement: str = "DISP", scale: float | None = None,
                          magnification: float = 0.05, levels: int = 10, frames: int = 30,
                          picture=None, animation=None, view: str = "iso",
                          size=(1280, 800)) -> Path:  # fmt: skip
    """A script of ParaView's Python that shows the results of a collection (``results``:
    the ``.pvd`` of :func:`frd_to_vtu`, or a ``.vtu``, then listed in a ``.pvd`` beside it,
    such as the fields of morphoGen with ``displacement="displacement"``; see the
    module): the part deformed by the field
    ``displacement`` magnified ``scale`` times (by default so that its largest
    displacement is ``magnification`` times the diagonal of the part), coloured by
    ``field`` (by default the von Mises stress, else the first field) in ``levels`` bands
    with their isolines, seen along ``view`` (``+x``... ``-z``, or ``iso``); it saves
    ``picture`` (a ``.png``) and the animation (``animation``: ``.png`` frames numbered by
    ParaView, or a film ``.avi`` or ``.ogv`` where ParaView writes them) of ``frames``
    frames. The paths are written absolute."""
    from morphogen import __version__
    from morphogen.io.vtk import read_pvd, read_vtu, write_pvd

    results = Path(results)
    if results.suffix.lower() == ".vtu":  # one file: a collection of it beside it
        results = write_pvd(results.with_suffix(".pvd"), [results.name])
    entries = read_pvd(results)
    if not entries:
        raise ValueError(f"{results}: an empty collection")
    if view not in VIEWS:
        raise ValueError(f"view: among {', '.join(VIEWS)}, got {view!r}")
    grid = read_vtu(entries[-1][1])
    data = grid["point_data"]
    if field is None:
        stresses = [k for k in data if k.endswith("_von_Mises")]
        others = [k for k in data if k not in ("node", displacement)]
        if not (stresses or others):
            raise ValueError(f"{results}: no field to show")
        field = (stresses or others)[0]
    if field not in data:
        raise ValueError(f"field: among {sorted(data)}, got {field!r}")
    if displacement not in data:
        raise ValueError(f"displacement: among {sorted(data)}, got {displacement!r}")
    grids = [read_vtu(f)["point_data"] for _, f in entries]
    shown = [np.asarray(g[field], dtype=float) for g in grids]
    shown = [np.linalg.norm(v, axis=1) if v.ndim == 2 else v for v in shown]
    low = float(min(np.nanmin(v) for v in shown))
    high = float(max(np.nanmax(v) for v in shown))
    if not high > low:
        high = low + max(abs(low), 1.0) * 1e-9
    if scale is None:
        largest = max(float(np.nanmax(np.linalg.norm(g[displacement], axis=1))) for g in grids)
        points = grid["points"]
        diagonal = float(np.linalg.norm(points.max(axis=0) - points.min(axis=0)))
        scale = magnification * diagonal / largest if largest > 0 else 1.0
    path = Path(path)
    single = len(entries) == 1
    text = _PARAVIEW.format(
        version=__version__,
        title=f"{field} on the part deformed by {displacement}",
        script=path.name,
        displacement=displacement,
        field=field,
        scale=float(scale),
        levels=int(levels),
        frames=int(frames),
        animated="the deformation from zero" if single else "the outputs one after the other",
        data=str(results.resolve()),
        picture=None if picture is None else str(Path(picture).resolve()),
        animation=None if animation is None else str(Path(animation).resolve()),
        width=int(size[0]),
        height=int(size[1]),
        view=VIEWS[view],
        low=low,
        high=high,
    )
    path.write_text(text, encoding="utf-8")
    return path


def paraview_executable() -> str | None:
    """ParaView's Python: ``MORPHOGEN_PARAVIEW``, else ``pvbatch`` or ``pvpython`` on the
    PATH; None if none."""
    return os.environ.get(PARAVIEW) or shutil.which("pvbatch") or shutil.which("pvpython")


def run_paraview(script, *, paraview=None, timeout: float | None = None) -> Path:
    """Run a script of ParaView's Python (:func:`write_paraview_script`) with ``paraview``
    (the program, or the words of a command; by default :func:`paraview_executable`), in
    the folder of the script, under a virtual display (``xvfb-run -a``) on Linux without
    one; its output in ``<script>.log``, which is returned. Raises RuntimeError when
    ParaView is not found or the script fails."""
    script = Path(script).resolve()
    program = paraview or paraview_executable()
    if program is None:
        raise RuntimeError(
            "ParaView not found: pvbatch or pvpython on the PATH, or MORPHOGEN_PARAVIEW (for "
            f"instance from conda-forge, conda install -c conda-forge paraview); or run "
            f"pvpython {script.name} in {script.parent}"
        )
    command = [*_command(program), str(script)]
    linux = sys.platform.startswith("linux")
    if linux and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
        if shutil.which("xvfb-run"):
            command = ["xvfb-run", "-a", *command]
    log = script.with_suffix(".log")
    with open(log, "w", encoding="utf-8") as out:
        code = subprocess.run(command, cwd=script.parent, stdout=out, stderr=subprocess.STDOUT,
                              timeout=timeout, check=False).returncode  # fmt: skip
    if code != 0:
        lines = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()
        raise RuntimeError(f"ParaView failed (exit {code}) on {script.name}; its output: {log}"
                           + ("\n" + lines[-1] if lines else ""))  # fmt: skip
    return log


__all__ = [
    "CCX",
    "FRD_ELEMENTS",
    "FRD_KINDS",
    "FRD_TO_VOIGT",
    "PARAVIEW",
    "STRAIN_COMPONENTS",
    "STRESS_COMPONENTS",
    "VIEWS",
    "CalculixRun",
    "DatTable",
    "FrdBlock",
    "FrdFrame",
    "FrdResults",
    "ccx_executable",
    "frd_cells",
    "frd_to_vtu",
    "frd_von_mises",
    "paraview_executable",
    "principal_values",
    "read_buckling_factors",
    "read_dat",
    "read_frd",
    "read_frequencies",
    "run_calculix",
    "run_paraview",
    "write_paraview_script",
]
