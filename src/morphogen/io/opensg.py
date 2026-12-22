"""OpenSG (https://github.com/wenbinyugroup/OpenSG, Apache-2.0; the group of W. Yu, Purdue
University): its structure genomes written from morphoGen's meshes and read back, its runs,
and its results.

OpenSG computes the constitutive law of a beam, a plate or a three-dimensional solid from a
*structure genome* (SG) by the Mechanics of Structure Genome: a finite element mesh with its
materials in one YAML file, ``msg: solid`` (solid elements), ``n_model`` the macro model
(1 beam, 2 plate, 3 solid) and ``refined`` its refinement (the Timoshenko beam, the plate of
Reissner and Mindlin).

**The axes.** OpenSG solves in the axes ``(y1, y2, y3)`` of its macro model: ``y1`` the axis
of a beam, ``y3`` the normal of a plate. A 1-D SG lies along ``y3`` (the layers of a
laminate), a 2-D SG in the plane ``(y2, y3)`` (the cross-section of a beam, the section of a
plate invariant along ``y1``, the section of a solid invariant along ``y1``), a 3-D SG fills
``(y1, y2, y3)``, except a 3-D beam SG, whose files give ``(y2, y3, y1)`` (the beam along the
third column). morphoGen's meshes take the coordinates of the files as they are: a 3-D SG is
a :class:`~morphogen.mesh.tetra.TetMesh` in its columns, a 2-D SG a
:class:`~morphogen.mesh.triangles.TriMesh` of the plane ``(x, y) = (y2, y3)``, ``z = y1``
across it. So morphoGen's ``(x, y, z)`` are OpenSG's ``(y1, y2, y3)`` for the 3-D plates and
solids (:data:`IDENTITY`) and ``(y2, y3, y1)`` otherwise (:data:`CYCLIC`). The element frames
of the files (``orientation``, nine numbers: the three axes of the material of the element)
give each axis by its components along ``(y2, y3, y1)`` (OpenSG turns them into its solver's
order), and a material's ``angle`` turns it about ``y3`` first (a ply, its fibres at
``+angle`` from ``y1`` towards ``y2``).

**Reading** (:func:`read_opensg`, :class:`StructureGenome`). The meshes (``nodes``, ``cells``
0-based or ``elements`` 1-based, in Gmsh's order of the nodes; ``mat_id`` or the element
``sets`` of the materials; the frames), the materials (``type`` 0: ``E``, ``nu``; 1:
``engineering``, the nine constants ``E1 E2 E3 G12 G13 G23 nu12 nu13 nu23``, or ``elastic``
of the list form; 2: ``C``, the 6 x 6 stiffness in the order ``11 22 33 23 13 12``; their
``density``, their expansion ``cte`` (1, 3 or 6 values, ``2 alpha23 2 alpha13 2 alpha12`` the
last three), their ``conductivity`` (1, 3 or 6 values, ``k11 k22 k33 k23 k13 k12``)), and the
1-D layups (``sections`` of plies, each its material, thickness and angle, from the bottom;
``sg: reference_fraction``, the height of the reference plane). The mesh blocks are read
row by row without the YAML parser (the files of large SGs hold millions of numbers).

**morphoGen's problems** (:meth:`StructureGenome.to_morphogen`): the mesh and the materials
of the SG, one phase per material and orientation (each material turned into morphoGen's
axes by the frames and angles of its elements: a phase is the material of the file where
one orientation serves all its elements). Triangles and tetrahedra are kept as they are
(the 10-node tetrahedra renumbered from Gmsh's order to morphoGen's, the last two mid-edge
nodes swapped); the line elements of a 1-D SG become a strip of triangles one element wide,
periodic across it, whose periodic problems are those of the line (the fields of the
strip do not vary across it); the quadrilaterals and hexahedra of a regular grid become a
voxel image (one voxel across a 2-D SG), whose trilinear elements, fully integrated, are
OpenSG's bilinear and trilinear ones; other quadrilaterals and hexahedra are cut into
triangles and tetrahedra with ``split=True``, which changes the discretization.
:meth:`StructureGenome.plate_cell` makes the cell of a plate of a 2-D SG (its triangles
extruded along ``y1`` by one layer of prisms, periodic: the problems of OpenSG's 2-D SG on
its 3-node triangles, exactly), and :meth:`StructureGenome.laminate` the laminate of a 1-D
SG (:class:`~morphogen.laminates.Laminate`).

**Writing** (:func:`write_opensg`): a tetrahedral mesh (4 or 10 nodes) or a triangular mesh
of the plane (3 or 6 nodes) with the materials of its phases, as the SG of a solid, a plate
or a beam: the nodes, the cells (0-based, Gmsh's order), ``mat_id``, one material per phase
(isotropic: ``type: 0``; a crystal: ``type: 2`` and its stiffness in its axes; the density,
the expansion and the conductivity when the material has them), and the frames of the
elements when a material is oriented (the axes of their crystals, :attr:`TetMesh.orientations`
by grain, in morphoGen's axes otherwise). Voids are left out of the mesh (OpenSG has no void
material); a solid's law is then divided by the measure of the box (``omega``), as
morphoGen's apparent properties are. OpenSG ties the opposite faces of the SG that match
(its periodic directions): those of the box of a plate (``x``, ``y``) and of a solid; a beam
SG is periodic along its axis unless ``aperiodic``. The reference plane of a plate (the
middle of the box by default, ``z`` for a tetrahedral mesh, ``y`` for a mesh of the plane)
and the reference axis of a beam (the centre of its section by default) are moved to the
origin, OpenSG's reference.

**Runs and results.** :func:`run_opensg` runs ``opensg <sg>.yaml`` (``opensg`` on the PATH,
or the program that ``MORPHOGEN_OPENSG`` names) and reads its results; :func:`read_opensg_output`
reads ``<sg>.out``: the stiffness and compliance of the law (beam 4 x 4 or 6 x 6, plate
6 x 6 or 8 x 8, solid 6 x 6, the orders of :data:`LAWS`), the engineering constants, the
expansion of a solid, the thermal resultants and strains of a beam or a plate per unit
change of temperature, the conductivity, the mass matrix, the density and the mass
properties.
"""

from __future__ import annotations

import itertools
import os
import re
import shlex
import shutil
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._utils import write_yaml
from morphogen._version import __version__
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.triangles import TriMesh

#: The variable of the environment that names the program ``opensg``
OPENSG = "MORPHOGEN_OPENSG"
#: The macro models of OpenSG and their ``n_model``
MODELS = {"beam": 1, "plate": 2, "solid": 3}
#: The laws of OpenSG, by model and refinement, with their name in the results and their
#: generalized strains in order (engineering shears)
LAWS = {
    ("beam", False): ("Euler-Bernoulli Beam", ("eps11", "kappa1", "kappa2", "kappa3")),
    ("beam", True): ("Timoshenko Beam",
                     ("eps11", "gamma12", "gamma13", "kappa1", "kappa2", "kappa3")),
    ("plate", False): ("Classical Plate",
                       ("eps11", "eps22", "2eps12", "kappa11", "kappa22", "2kappa12")),
    ("plate", True): ("Reissner-Mindlin", ("eps11", "eps22", "2eps12", "kappa11", "kappa22",
                                           "2kappa12", "gamma13", "gamma23")),
    ("solid", False): ("Cauchy Continuum",
                       ("eps11", "eps22", "eps33", "2eps23", "2eps13", "2eps12")),
}  # fmt: skip
#: The element types of a ``msg: solid`` SG: (dimension, nodes) -> name
ELEMENTS = {(1, 2): "line2", (1, 3): "line3", (1, 4): "line4", (1, 5): "line5",
            (2, 3): "tri3", (2, 6): "tri6", (2, 4): "quad4", (2, 8): "quad8", (2, 9): "quad9",
            (3, 4): "tet4", (3, 10): "tet10", (3, 8): "hex8"}  # fmt: skip
#: morphoGen's axes of OpenSG's ``(y1, y2, y3)``: the same for the 3-D plates and solids,
#: ``(z, x, y)`` for the beams and the 1-D and 2-D SGs (``y1`` across the plane)
IDENTITY, CYCLIC = (0, 1, 2), (2, 0, 1)
#: The nodes of a 10-node tetrahedron of OpenSG (Gmsh's order) in morphoGen's order (VTK's:
#: the mid-edge nodes of the edges 1-3 and 2-3 swapped); the permutation is its own inverse
GMSH_TET10 = (0, 1, 2, 3, 4, 5, 6, 7, 9, 8)
#: The keys of the mesh blocks, read without the YAML parser
_MESH_KEYS = ("nodes", "cells", "elements", "mat_id", "orientation", "elementOrientations")
#: The keys of the header of an SG
_HEADER = ("msg", "n_model", "refined", "aperiodic", "omega", "reference", "dim", "solver",
           "analysis")  # fmt: skip
#: Voigt pairs of OpenSG and morphoGen (11, 22, 33, 23, 13, 12)
_PAIRS = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
#: Relative tolerance of the isotropy of a material read, and of a regular grid
_ISOTROPIC, _GRID = 1e-10, 1e-9


# -- tensors -----------------------------------------------------------------------------------


def voigt_rotation(r) -> np.ndarray:
    """The 6 x 6 matrix ``K`` that turns the stresses (Voigt order ``11 22 33 23 13 12``)
    from the axes of a material to the axes in which the columns of ``r`` are its axes:
    ``C' = K C K^T`` for a stiffness of engineering shears (OpenSG's and morphoGen's)."""
    r = np.asarray(r, dtype=float)
    k = np.empty((6, 6))
    for a, (i, j) in enumerate(_PAIRS):
        for b, (p, q) in enumerate(_PAIRS):
            k[a, b] = r[i, p] * r[j, q] + (r[i, q] * r[j, p] if p != q else 0.0)
    return k


def _about_y3(angle: float) -> np.ndarray:
    """The axes of a ply turned by ``angle`` degrees about ``y3`` (columns)."""
    t = np.radians(float(angle))
    c, s = np.cos(t), np.sin(t)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def _engineering_stiffness(constants) -> np.ndarray:
    """The stiffness of the nine constants ``E1 E2 E3 G12 G13 G23 nu12 nu13 nu23`` (the
    inverse of their compliance, as OpenSG builds it)."""
    e1, e2, e3, g12, g13, g23, nu12, nu13, nu23 = (float(v) for v in constants)
    s = np.zeros((6, 6))
    s[0, 0], s[1, 1], s[2, 2] = 1.0 / e1, 1.0 / e2, 1.0 / e3
    s[3, 3], s[4, 4], s[5, 5] = 1.0 / g23, 1.0 / g13, 1.0 / g12
    s[0, 1] = s[1, 0] = -nu12 / e1
    s[0, 2] = s[2, 0] = -nu13 / e1
    s[1, 2] = s[2, 1] = -nu23 / e2
    return np.linalg.inv(s)


def _isotropic_stiffness(young: float, poisson: float) -> np.ndarray:
    g = young / (2.0 * (1.0 + poisson))
    return _engineering_stiffness([young] * 3 + [g] * 3 + [poisson] * 3)


def _strain_tensor(v) -> np.ndarray:
    """The tensor of a strain of engineering shears (``11 22 33 2*23 2*13 2*12``)."""
    a = np.asarray(v, dtype=float)
    return np.array([[a[0], 0.5 * a[5], 0.5 * a[4]], [0.5 * a[5], a[1], 0.5 * a[3]],
                     [0.5 * a[4], 0.5 * a[3], a[2]]])  # fmt: skip


def _strain_vector(t) -> np.ndarray:
    t = np.asarray(t, dtype=float)
    return np.array([t[0, 0], t[1, 1], t[2, 2], 2 * t[1, 2], 2 * t[0, 2], 2 * t[0, 1]])


def _symmetric(v) -> np.ndarray:
    """The tensor of 1, 3 or 6 values ``a11 a22 a33 a23 a13 a12`` (a conductivity)."""
    a = np.atleast_1d(np.asarray(v, dtype=float)).ravel()
    if a.size == 1:
        a = np.array([a[0]] * 3 + [0.0] * 3)
    elif a.size == 3:
        a = np.concatenate([a, np.zeros(3)])
    elif a.size != 6:
        raise ValueError(f"1, 3 or 6 values, got {a.size}")
    return np.array([[a[0], a[5], a[4]], [a[5], a[1], a[3]], [a[4], a[3], a[2]]])


def _isotropic(c: np.ndarray | None) -> bool:
    """Whether a stiffness is isotropic (to :data:`_ISOTROPIC`), or is None."""
    if c is None:
        return True
    c = np.asarray(c, dtype=float)
    scale = float(np.abs(c).max()) or 1.0
    lam = c[0, 1]
    mu = 0.5 * (c[0, 0] - c[0, 1])
    iso = np.zeros((6, 6))
    iso[:3, :3] = lam
    iso[np.arange(3), np.arange(3)] = lam + 2 * mu
    iso[np.arange(3, 6), np.arange(3, 6)] = mu
    return bool(np.abs(c - iso).max() <= _ISOTROPIC * scale)


def _scalar(t: np.ndarray | None) -> bool:
    """Whether a second-order tensor is a multiple of the identity (or None)."""
    if t is None:
        return True
    t = np.asarray(t, dtype=float)
    scale = float(np.abs(t).max()) or 1.0
    return bool(np.abs(t - t[0, 0] * np.eye(3)).max() <= _ISOTROPIC * scale)


# -- the materials -----------------------------------------------------------------------------


@dataclass
class SGMaterial:
    """A material of a structure genome: its ``name``, its ``stiffness`` (6 x 6, Voigt order
    ``11 22 33 23 13 12``, engineering shears, in its own axes; None for a material that only
    conducts), its ``density`` (0 when not given), its ``expansion`` (the six components
    ``a11 a22 a33 2 a23 2 a13 2 a12`` per unit change of temperature, or None), its
    ``conductivity`` (3 x 3, or None), its ``angle`` (degrees about ``y3``), and the constants
    it was given by: ``isotropic`` (Young's modulus and Poisson's ratio) or ``engineering``
    (the nine constants)."""

    name: str
    stiffness: np.ndarray | None = None
    density: float = 0.0
    expansion: np.ndarray | None = None
    conductivity: np.ndarray | None = None
    angle: float = 0.0
    isotropic: tuple[float, float] | None = None
    engineering: tuple[float, ...] | None = None

    @property
    def elastic(self) -> bool:
        return self.stiffness is not None

    def oriented(self) -> bool:
        """Whether its properties depend on its orientation."""
        expansion = None if self.expansion is None else _strain_tensor(self.expansion)
        return not (_isotropic(self.stiffness) and _scalar(expansion)
                    and _scalar(self.conductivity))  # fmt: skip

    def turned(self, r) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None]:
        """Its stiffness, expansion tensor (3 x 3) and conductivity in the axes in which the
        columns of ``r`` are its own axes."""
        r = np.asarray(r, dtype=float)
        c = None
        if self.stiffness is not None:
            k = voigt_rotation(r)
            c = k @ self.stiffness @ k.T
            c = 0.5 * (c + c.T)
        a = None if self.expansion is None else r @ _strain_tensor(self.expansion) @ r.T
        q = None if self.conductivity is None else r @ self.conductivity @ r.T
        return c, a, q


def _numbers(value) -> list[float]:
    """The numbers of a value of a material: a number, a list, nested lists, or words."""
    if isinstance(value, str):
        return [float(t) for t in value.replace(",", " ").split()]
    if isinstance(value, (list, tuple)):
        return [x for v in value for x in _numbers(v)]
    return [float(value)]


def _three(value) -> list[float]:
    v = _numbers(value)
    if len(v) == 1:
        return v * 3
    if len(v) != 3:
        raise ValueError(f"one or three values, got {len(v)}")
    return v


def _material(block: dict, name: str) -> SGMaterial:
    """A material of an SG from its block (see the module)."""
    if not isinstance(block, dict):
        raise ValueError(f"material {name}: a mapping of its properties")
    out = SGMaterial(name=str(block.get("name", name)))
    kind = block.get("type")
    elastic = block.get("elastic")
    if block.get("C") is not None:
        c = np.array(_numbers(block["C"]), dtype=float)
        if c.size != 36:
            raise ValueError(f"material {out.name}: C holds 36 values, got {c.size}")
        out.stiffness = 0.5 * (c.reshape(6, 6) + c.reshape(6, 6).T)
    elif block.get("engineering") is not None:
        out.engineering = tuple(_numbers(block["engineering"]))
        if len(out.engineering) != 9:
            raise ValueError(f"material {out.name}: engineering holds nine constants")
        out.stiffness = _engineering_stiffness(out.engineering)
    elif isinstance(elastic, dict) or (kind != 0 and block.get("G") is not None):
        source = elastic if isinstance(elastic, dict) else block
        if not all(k in source for k in ("E", "G", "nu")):
            raise ValueError(f"material {out.name}: E, G and nu")
        out.engineering = tuple(_three(source["E"]) + _three(source["G"])
                                + _three(source["nu"]))  # fmt: skip
        out.stiffness = _engineering_stiffness(out.engineering)
    elif block.get("E") is not None:
        young, poisson = _numbers(block["E"])[0], _numbers(block["nu"])[0]
        out.isotropic = (young, poisson)
        out.stiffness = _isotropic_stiffness(young, poisson)
    elif kind is not None and int(kind) in (0, 1, 2):
        raise ValueError(f"material {out.name}: type {kind} without its constants")
    density = block.get("density", block.get("rho"))
    out.density = 0.0 if density is None else float(density)
    if block.get("angle") is not None:
        out.angle = float(block["angle"])
    if block.get("cte") is not None:
        a = _numbers(block["cte"])
        if len(a) == 1:
            a = [a[0]] * 3 + [0.0] * 3
        elif len(a) == 3:
            a = a + [0.0] * 3
        elif len(a) != 6:
            raise ValueError(f"material {out.name}: cte holds 1, 3 or 6 values")
        out.expansion = np.array(a, dtype=float)
    if block.get("conductivity") is not None:
        out.conductivity = _symmetric(_numbers(block["conductivity"]))
    if out.stiffness is None and out.conductivity is None:
        raise ValueError(f"material {out.name}: elastic constants or a conductivity")
    return out


# -- the files ---------------------------------------------------------------------------------

_TOP = re.compile(r"^([A-Za-z_][\w]*)\s*:(.*)$")
_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eEdD][-+]?\d+)?")


def _blocks(text: str) -> tuple[dict[str, list[str]], list[str]]:
    """The lines of the mesh blocks of an SG file by key, and the other lines (for the
    YAML parser)."""
    mesh: dict[str, list[str]] = {}
    rest: list[str] = []
    current = None
    for line in text.splitlines():
        match = _TOP.match(line)
        if match:
            key = match.group(1)
            current = key if key in _MESH_KEYS else None
            if current is not None:
                mesh[current] = [match.group(2)]
                continue
        if current is not None:
            mesh[current].append(line)
        else:
            rest.append(line)
    return mesh, rest


def _rows(lines: list[str]) -> list[list[float]]:
    """The rows of a mesh block: one per entry ``- [...]`` (or ``- a b c``), or one row of
    all the numbers of a flow list on the line of the key."""
    head = lines[0].split("#", 1)[0].strip()
    if head:
        text = " ".join(line.split("#", 1)[0] for line in lines)
        return [[float(t.replace("d", "e").replace("D", "E")) for t in _NUMBER.findall(text)]]
    rows: list[list[float]] = []
    for line in lines[1:]:
        content = line.split("#", 1)[0].strip()
        if not content:
            continue
        values = content
        if content.startswith("-") and (len(content) == 1 or content[1] in " \t["):
            values = content[1:].strip()
            if values.startswith("- "):
                raise ValueError("nested block sequences in a mesh block")
            rows.append([])
        elif not rows:
            raise ValueError(f"a mesh block that does not start with an entry: {content!r}")
        words = values.replace("[", " ").replace("]", " ").replace(",", " ").split()
        rows[-1].extend(float(w.replace("d", "e").replace("D", "E")) for w in words)
    return rows


def _padded(rows: list[list[float]], fill: float) -> np.ndarray:
    width = max((len(r) for r in rows), default=0)
    out = np.full((len(rows), width), fill, dtype=float)
    for i, r in enumerate(rows):
        out[i, : len(r)] = r
    return out


def _yaml(lines: list[str]) -> dict:
    import yaml

    loader = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
    data = yaml.load("\n".join(lines), Loader=loader)
    return data if isinstance(data, dict) else {}


def _labels(value, n: int) -> np.ndarray:
    """The 0-based elements of the labels of a set (1-based numbers, or ``all``)."""
    if isinstance(value, str) and value.strip().lower() == "all":
        return np.arange(n)
    labels = np.asarray(_numbers(value), dtype=np.int64) - 1
    if labels.size and (labels.min() < 0 or labels.max() >= n):
        raise ValueError("an element set names an element that does not exist")
    return labels


@dataclass
class StructureGenome:
    """A structure genome of OpenSG (``msg: solid``; see the module): its macro ``model``
    (``"beam"``, ``"plate"`` or ``"solid"``) and ``refined``, its dimension ``dim``, its
    ``nodes`` (n x dim, the columns of the file), its ``cells`` (0-based, Gmsh's order, a row
    per element padded with -1 where the elements have fewer nodes), the ``material`` of
    each element (the keys of ``materials``), the ``materials``
    (:class:`SGMaterial`), the ``frames`` of the elements (e x 3 x 3, the columns the axes of
    their materials in OpenSG's axes ``(y1, y2, y3)``; None without), the ``angles`` of
    the plies of a layup (degrees, per element; None otherwise), ``omega`` (the measure the
    law of a solid is divided by, None for that of the SG), ``aperiodic`` and the other keys
    of the ``header``, and the ``path`` it was read from."""

    model: str
    refined: bool
    dim: int
    nodes: np.ndarray
    cells: np.ndarray
    material: np.ndarray
    materials: dict[int, SGMaterial]
    frames: np.ndarray | None = None
    angles: np.ndarray | None = None
    omega: float | None = None
    aperiodic: bool = False
    header: dict = field(default_factory=dict)
    path: Path | None = None

    # -- the elements --------------------------------------------------------------------------

    @property
    def n_elements(self) -> int:
        return len(self.cells)

    @property
    def nodes_per_element(self) -> np.ndarray:
        return (self.cells >= 0).sum(axis=1)

    def element_types(self) -> list[str]:
        """The names of the types of its elements (:data:`ELEMENTS`), in their order."""
        out = []
        for n in self.nodes_per_element:
            name = ELEMENTS.get((self.dim, int(n)))
            if name is None:
                raise ValueError(f"{self.dim}-D elements of {n} nodes are not OpenSG's")
            if name not in out:
                out.append(name)
        return out

    @property
    def axes(self) -> tuple[int, int, int]:
        """morphoGen's axes of OpenSG's ``(y1, y2, y3)`` (:data:`IDENTITY` or
        :data:`CYCLIC`)."""
        return IDENTITY if self.dim == 3 and self.model != "beam" else CYCLIC

    def solver_nodes(self) -> np.ndarray:
        """The nodes in OpenSG's axes ``(y1, y2, y3)`` (n x 3)."""
        out = np.zeros((len(self.nodes), 3))
        if self.dim == 3 and self.model == "beam":
            out[:] = self.nodes[:, [2, 0, 1]]
        else:
            out[:, 3 - self.dim :] = self.nodes[:, : self.dim]
        return out

    def rotations(self) -> np.ndarray:
        """The axes of the material of each element in OpenSG's axes (e x 3 x 3, columns):
        the element's frame times the turn of its material's (or its ply's) angle about
        ``y3``."""
        out = np.repeat(np.eye(3)[None], self.n_elements, axis=0)
        if self.frames is not None:
            out[:] = self.frames
        angle = np.array([self.materials[int(m)].angle for m in self.material])
        if self.angles is not None:
            angle = np.asarray(self.angles, dtype=float)
        turned = angle != 0.0
        for e in np.flatnonzero(turned):
            out[e] = out[e] @ _about_y3(angle[e])
        return out

    # -- morphoGen's phases --------------------------------------------------------------------

    def phases(self, axes=None) -> tuple[np.ndarray, dict[int, object]]:
        """The phase of each element and morphoGen's materials of the phases
        (:class:`~morphogen.homogenization.materials.Material`) in morphoGen's ``axes``
        (by default :attr:`axes`): one phase per material and orientation, the number of
        the material where one orientation serves all its elements (and for isotropic
        materials), new numbers after the largest for the others."""
        from morphogen.homogenization.materials import Material

        m = self.axes if axes is None else tuple(axes)
        p = np.zeros((3, 3))
        p[list(m), [0, 1, 2]] = 1.0  # morphoGen's coordinates of OpenSG's axes
        rotations = self.rotations()
        keys: dict[int, dict[tuple, list[int]]] = {}
        for e, mid in enumerate(self.material):
            mat = self.materials[int(mid)]
            r = p @ rotations[e]
            key = tuple(np.round(r, 12).ravel()) if mat.oriented() else ()
            keys.setdefault(int(mid), {}).setdefault(key, []).append(e)
        phase = np.zeros(self.n_elements, dtype=np.int64)
        out: dict[int, Material] = {}
        free = max(self.materials) + 1
        for mid, groups in sorted(keys.items()):
            mat = self.materials[mid]
            for k, (key, members) in enumerate(groups.items()):
                number = mid if k == 0 else free
                free += 0 if k == 0 else 1
                phase[members] = number
                r = p @ rotations[members[0]] if key else np.eye(3)
                out[number] = _morphogen_material(mat, r)
        return phase, out

    # -- morphoGen's meshes --------------------------------------------------------------------

    def _grid(self):
        """The regular grid of the quadrilaterals or hexahedra of the SG, or None: the
        index of each element along each axis, the numbers of cells and their sizes, the
        lower corner."""
        corners = self.nodes[np.where(self.cells[:, :8] >= 0, self.cells[:, :8], 0)]
        n = 4 if self.dim == 2 else 8
        corners = corners[:, :n, : self.dim]
        lo, hi = corners.min(axis=1), corners.max(axis=1)
        size = hi - lo
        if np.any(size <= 0):
            return None
        h = np.median(size, axis=0)
        if np.abs(size - h).max() > _GRID * float(h.max()):
            return None
        lower = lo.min(axis=0)
        index = np.rint((lo - lower) / h).astype(np.int64)
        if np.abs(lower + index * h - lo).max() > _GRID * float(h.max()):
            return None
        shape = index.max(axis=0) + 1
        flat = np.ravel_multi_index(index.T, shape)
        if len(np.unique(flat)) != len(flat):
            return None
        # every corner of an element at a corner of its cell (no distorted elements)
        span = corners - lo[:, None, :]
        if np.any(np.minimum(np.abs(span), np.abs(span - size[:, None, :])) > _GRID * h.max()):
            return None
        return index, shape, h, lower

    def regular(self) -> bool:
        """Whether its quadrilaterals or hexahedra (4 or 8 nodes) make a regular grid."""
        types = set(self.element_types())
        if not types <= {"quad4", "hex8"}:
            return False
        return self._grid() is not None

    def to_morphogen(self, *, split: bool = False, axes=None, voxels: bool = True):
        """morphoGen's sample and materials of the SG (see the module): a
        :class:`~morphogen.mesh.tetra.TetMesh` (tetrahedra), a
        :class:`~morphogen.mesh.triangles.TriMesh` (triangles; a strip for the line
        elements of a 1-D SG), or a :class:`~morphogen.image.VoxelImage` (the
        quadrilaterals and hexahedra of a regular grid, unless ``voxels`` is false; with
        ``split``, the other quadrilaterals and hexahedra cut into triangles or
        tetrahedra), and the materials of its phases (:meth:`phases`, in morphoGen's
        ``axes`` of OpenSG's, by default :attr:`axes`). Periodic: OpenSG ties the faces of
        an SG that match."""
        phase, materials = self.phases(axes)
        types = set(self.element_types())
        if self.dim == 1:
            return self._strip(phase), materials
        if voxels and types <= {"quad4", "hex8"} and self.regular():
            return self._voxels(phase, materials)
        if self.dim == 2:
            return self._triangles(phase, split), materials
        return self._tetrahedra(phase, split), materials

    def _strip(self, phase: np.ndarray) -> TriMesh:
        """A strip of triangles over the line elements, one element wide along ``x``
        (``y = y3``): its periodic problems are those of the line."""
        ends = self.cells[:, :2]
        z = self.nodes[:, 0]
        width = float(np.mean(np.abs(z[ends[:, 1]] - z[ends[:, 0]]))) or 1.0
        n = len(z)
        nodes = np.concatenate([np.column_stack([np.zeros(n), z]),
                                np.column_stack([np.full(n, width), z])])  # fmt: skip
        a, b = ends[:, 0], ends[:, 1]
        tris = np.concatenate([np.column_stack([a, a + n, b + n]),
                               np.column_stack([a, b + n, b])])  # fmt: skip
        used = np.unique(ends)
        keep = np.zeros(2 * n, dtype=bool)
        keep[used], keep[used + n] = True, True
        number = np.cumsum(keep) - 1
        lo, hi = z[used].min(), z[used].max()
        return TriMesh(nodes[keep], number[tris], np.concatenate([phase, phase]),
                       (0.0, lo), (width, hi), periodic=True,
                       metadata={"opensg": "strip of a 1-D SG", "width": width})  # fmt: skip

    def _triangles(self, phase: np.ndarray, split: bool) -> TriMesh:
        cells, phases = [], []
        for n in np.unique(self.nodes_per_element):
            rows = np.flatnonzero(self.nodes_per_element == n)
            c = self.cells[rows, :n]
            if n in (3, 6):
                cells.append(c)
                phases.append(phase[rows])
            elif split and n == 4:  # two 3-node triangles about the diagonal 0-2
                cells += [c[:, [0, 1, 2]], c[:, [0, 2, 3]]]
                phases += [phase[rows]] * 2
            elif split and n == 9:  # two 6-node triangles about the diagonal 0-2 (node 8)
                cells += [c[:, [0, 1, 2, 4, 5, 8]], c[:, [0, 2, 3, 8, 6, 7]]]
                phases += [phase[rows]] * 2
            else:
                raise ValueError(f"{ELEMENTS[(2, int(n))]} elements: a TriMesh of triangles "
                                 "(split=True cuts quadrilaterals of 4 and 9 nodes)")  # fmt: skip
        if len({c.shape[1] for c in cells}) > 1:
            raise ValueError("a TriMesh of one kind of triangles (3 or 6 nodes)")
        elements = np.concatenate(cells)
        used = np.unique(elements)
        xy = self.nodes[:, :2]
        lower, upper = xy[used].min(axis=0), xy[used].max(axis=0)
        return TriMesh(xy, elements, np.concatenate(phases), lower, upper, periodic=True,
                       metadata={"opensg": "2-D SG"})  # fmt: skip

    def _tetrahedra(self, phase: np.ndarray, split: bool) -> TetMesh:
        cells, phases = [], []
        for n in np.unique(self.nodes_per_element):
            rows = np.flatnonzero(self.nodes_per_element == n)
            c = self.cells[rows, :n]
            if n == 4:
                cells.append(c)
            elif n == 10:
                cells.append(c[:, list(GMSH_TET10)])
            elif split and n == 8:
                # six tetrahedra about the diagonal 0-6 of each hexahedron (Gmsh's corners)
                six = ((0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6),
                       (0, 5, 1, 6))  # fmt: skip
                cells += [c[:, list(t)] for t in six]
                phases += [phase[rows]] * 5
            else:
                raise ValueError(f"{ELEMENTS[(3, int(n))]} elements: a TetMesh of tetrahedra "
                                 "(split=True cuts the hexahedra)")  # fmt: skip
            phases.append(phase[rows])
        if len({c.shape[1] for c in cells}) > 1:
            raise ValueError("a TetMesh of one kind of tetrahedra (4 or 10 nodes)")
        elements = np.concatenate(cells)
        used = np.unique(elements)
        lower, upper = self.nodes[used].min(axis=0), self.nodes[used].max(axis=0)
        mesh = TetMesh(self.nodes, elements, np.concatenate(phases), lower, upper,
                       periodic=True, metadata={"opensg": "3-D SG"})  # fmt: skip
        volume = mesh.volumes()
        flip = volume < 0
        if flip.any():  # (positive volumes: the second and third corners swapped)
            order = [0, 2, 1, 3] if mesh.order == 1 else [0, 2, 1, 3, 6, 5, 4, 7, 9, 8]
            mesh.elements[flip] = mesh.elements[flip][:, order]
        return mesh

    def _voxels(self, phase: np.ndarray, materials: dict):
        """A voxel image of the regular grid: its phases, the void ones where the grid has
        no element (a void phase added), one voxel across a 2-D SG (along ``z``)."""
        from morphogen.homogenization.materials import VOID
        from morphogen.image import VoxelImage

        index, shape, h, lower = self._grid()
        if self.dim == 2:
            index = np.column_stack([index, np.zeros(len(index), dtype=np.int64)])
            shape = np.array([*shape, 1])
            h = np.array([*h, float(h.max())])
            lower = np.array([*lower, -0.5 * h[2]])
        void = 0 if 0 not in materials else max(materials) + 1
        data = np.full(tuple(int(s) for s in shape), void, dtype=np.int32)
        data[tuple(index.T)] = phase
        if np.any(data == void):
            materials = {**materials, void: VOID}
        image = VoxelImage(data, spacing=tuple(float(v) for v in h),
                           origin=tuple(float(v) for v in lower), periodic=True,
                           metadata={"opensg": f"{self.dim}-D SG"})  # fmt: skip
        return image, materials

    def plate_cell(self, *, split: bool = False):
        """The cell of a plate of a 2-D SG of triangles (``(y2, y3)``, the thickness along
        ``y3``) and the materials of its phases: the triangles extruded along ``y1`` by one
        layer of prisms (three tetrahedra each) of the thickness of their mean edge,
        periodic, in OpenSG's axes ``(x, y, z) = (y1, y2, y3)`` (the cell of
        :func:`~morphogen.homogenization.plates.plate_stiffness`, normal to ``z``, its
        reference plane ``z = 0`` that of OpenSG). Solved with the nodes of each line along
        ``x`` tied (``PlateProblem(..., prismatic=0)``), the strains of the plate at the
        points of integration, its tetrahedra give the problems of the triangles exactly
        (the fields do not vary across the layer, whatever its thickness): 4-node over
        3-node triangles, 10-node over 6-node ones; ``split`` cuts the quadrilaterals into
        triangles first (another discretization)."""
        if self.dim != 2:
            raise ValueError("plate_cell: a 2-D SG (its 1-D SGs are laminates, its 3-D SGs "
                             "cells already)")  # fmt: skip
        phase, materials = self.phases(IDENTITY)
        plane = self._triangles(phase, split=split)
        layer = plane.layer()
        nodes = layer.nodes[:, [2, 0, 1]]
        mesh = TetMesh(nodes, layer.elements, layer.phase, layer.lower[[2, 0, 1]],
                       layer.upper[[2, 0, 1]], periodic=True,
                       metadata={"opensg": "plate cell of a 2-D SG",
                                 "order": int(plane.order)})  # fmt: skip
        return mesh, materials

    def layers(self) -> list[tuple[float, float, int, float]]:
        """The layers of a 1-D SG from the bottom: ``(z0, z1, material, angle)`` (the angle
        of the ply about ``y3``, degrees), the gaps between elements left out."""
        if self.dim != 1:
            raise ValueError("layers: a 1-D SG")
        z = self.nodes[:, 0]
        ends = np.sort(z[self.cells[:, :2]], axis=1)
        order = np.argsort(ends[:, 0])
        angle = np.array([self.materials[int(m)].angle for m in self.material])
        if self.angles is not None:
            angle = np.asarray(self.angles, dtype=float)
        if self.frames is not None and np.abs(self.frames - np.eye(3)).max() > 1e-12:
            raise ValueError("layers: the element frames of a 1-D SG are not turns about y3")
        out: list[tuple[float, float, int, float]] = []
        for e in order:
            z0, z1 = float(ends[e, 0]), float(ends[e, 1])
            m, a = int(self.material[e]), float(angle[e])
            if out and out[-1][2] == m and out[-1][3] == a and abs(out[-1][1] - z0) <= 1e-12 * (
                    abs(z1) + abs(z0)):  # fmt: skip
                out[-1] = (out[-1][0], z1, m, a)
            else:
                out.append((z0, z1, m, a))
        return out

    def laminate(self):
        """The laminate of a 1-D SG (:class:`~morphogen.laminates.Laminate`, its plies from
        the bottom) and the height of its middle above OpenSG's reference plane ``y3 = 0``:
        the stiffness ``(A, B, D)`` of OpenSG's plate is the laminate's moved to that plane,
        ``B - d A`` and ``D - 2 d B + d^2 A`` (:func:`moved_stiffness`). Its materials need
        their nine engineering constants (or Young's modulus and Poisson's ratio)."""
        from morphogen.laminates import Laminate, Layer, Ply

        layers = self.layers()
        for (_, z1, _, _), (z0, _, _, _) in itertools.pairwise(layers):
            if z0 > z1 + 1e-12 * max(abs(z0), abs(z1), 1.0):
                raise ValueError("laminate: a 1-D SG without gaps between its plies")
        out = []
        for z0, z1, m, angle in layers:
            mat = self.materials[m]
            if mat.engineering is not None:
                e1, e2, _, g12, g13, g23, nu12, _, _ = mat.engineering
            elif mat.isotropic is not None:
                e1 = e2 = mat.isotropic[0]
                nu12 = mat.isotropic[1]
                g12 = g13 = g23 = e1 / (2.0 * (1.0 + nu12))
            else:
                raise ValueError(f"laminate: material {mat.name} without engineering constants")
            alpha = (0.0, 0.0) if mat.expansion is None else tuple(mat.expansion[:2])
            if mat.expansion is not None and np.any(mat.expansion[3:]):
                raise ValueError(f"laminate: the expansion of {mat.name} has shears")
            ply = Ply(mat.name, "ud", z1 - z0, e1, e2, g12, nu12, g13, g23, mat.density,
                      alpha[0], alpha[1])  # fmt: skip
            out.append(Layer(ply, angle))
        laminate = Laminate(out)
        middle = 0.5 * (layers[0][0] + layers[-1][1])
        return laminate, middle


def moved_stiffness(abd, d: float, thermal=None):
    """The stiffness ``[[A, B], [B^T, D]]`` of a plate about a plane at the height ``-d``
    below the plane it is given about (``d``: the height of that plane above the new one):
    ``A``, ``B + d A``, ``D + 2 d B + d^2 A`` (and the thermal moments ``M^T + d N^T``)."""
    abd = np.asarray(abd, dtype=float)
    a, b, dd = abd[:3, :3], abd[:3, 3:], abd[3:, 3:]
    b2 = b + d * a
    d2 = dd + d * (b + b.T) + d * d * a
    out = np.block([[a, b2], [b2.T, d2]])
    if thermal is None:
        return out
    t = np.asarray(thermal, dtype=float)
    return out, np.concatenate([t[:3], t[3:] + d * t[:3]])


def _morphogen_material(mat: SGMaterial, r: np.ndarray):
    """morphoGen's material of an SG's material turned by ``r`` (columns: its axes)."""
    from morphogen.homogenization.materials import Material

    c, a, q = mat.turned(r)
    density = mat.density if mat.density > 0 else None
    if not mat.oriented():
        conductivity = None if q is None else float(q[0, 0])
        expansion = None if a is None else float(a[0, 0])
        if c is None:
            return Material(conductivity=conductivity, density=density)
        if mat.isotropic is not None:
            young, poisson = mat.isotropic
        else:
            c11, c12 = c[0, 0], c[0, 1]
            young = (c11 - c12) * (c11 + 2.0 * c12) / (c11 + c12)
            poisson = c12 / (c11 + c12)
        return Material(young=young, poisson=poisson, conductivity=conductivity,
                        expansion=expansion, density=density)  # fmt: skip
    if c is None:
        return Material(conductivities=q, density=density)
    return Material(stiffness=c, conductivities=q, expansion=a, density=density)


def read_opensg(path) -> StructureGenome:
    """A structure genome of OpenSG (``msg: solid``) from its YAML file (see the module)."""
    path = Path(path)
    mesh, rest = _blocks(path.read_text(encoding="utf-8", errors="replace"))
    raw = _yaml(rest)
    msg = str(raw.get("msg", "solid")).strip().lower()
    if msg != "solid":
        raise ValueError(f"{path}: msg {msg}; morphoGen reads the SGs of solid elements")
    header = {k: raw[k] for k in _HEADER if k in raw}
    n_model = int(raw.get("n_model", 3))
    model = {v: k for k, v in MODELS.items()}.get(n_model)
    if model is None:
        raise ValueError(f"{path}: n_model {n_model}, not 1, 2 or 3")
    refined = bool(int(raw.get("refined", 0))) and model != "solid"
    if "nodes" not in mesh:
        raise ValueError(f"{path}: no nodes")
    nodes = _padded(_rows(mesh["nodes"]), 0.0)
    if "cells" in mesh:
        cells = _padded(_rows(mesh["cells"]), -1.0).astype(np.int64)
    elif "elements" in mesh:
        cells = _padded(_rows(mesh["elements"]), 0.0).astype(np.int64) - 1
    else:
        raise ValueError(f"{path}: no cells or elements")
    if "cells" not in mesh:
        nodes = nodes[:, :3]
    # the materials, by number
    blocks = raw.get("materials")
    if isinstance(blocks, dict):
        materials = {int(k): _material(v, str(k)) for k, v in blocks.items()}
    elif isinstance(blocks, list):
        materials = {k + 1: _material(v, str(k + 1)) for k, v in enumerate(blocks)}
    else:
        raise ValueError(f"{path}: no materials")
    n = len(cells)
    angles = None
    layup = "sections" in raw and "cells" not in mesh and "orientation" not in mesh
    if layup:
        nodes, cells, material, angles = _layup(raw, nodes, cells, materials)
        n = len(cells)
    elif "mat_id" in mesh:
        material = np.asarray(_padded(_rows(mesh["mat_id"]), 0.0).ravel(), dtype=np.int64)
    elif (raw.get("sets") or {}).get("element"):
        material = _set_materials(raw["sets"]["element"], n, materials)
    elif len(materials) == 1:
        material = np.full(n, min(materials), dtype=np.int64)
    else:
        raise ValueError(f"{path}: no mat_id and no element sets")
    if material.shape != (n,):
        raise ValueError(f"{path}: one material per element ({n}), got {material.size}")
    missing = set(np.unique(material).tolist()) - set(materials)
    if missing:
        raise ValueError(f"{path}: elements of materials {sorted(missing)} that are not given")
    frames = None
    key = "orientation" if "orientation" in mesh else "elementOrientations"
    if key in mesh and not layup:
        values = _padded(_rows(mesh[key]), 0.0)
        if values.size != 9 * n:
            raise ValueError(f"{path}: nine numbers per element in {key}")
        vectors = values.reshape(n, 3, 3)[:, :, [2, 0, 1]]  # (y2, y3, y1) -> (y1, y2, y3)
        frames = np.transpose(vectors, (0, 2, 1))  # columns: the axes
    dim = raw.get("dim")
    if dim is None:
        span = nodes.max(axis=0) - nodes.min(axis=0) if len(nodes) else np.zeros(1)
        used = span > 1e-9 * max(float(span.max()), 1.0)
        dim = int(np.flatnonzero(used).max() + 1) if used.any() else 1
    dim = int(dim)
    omega = raw.get("omega")
    return StructureGenome(
        model=model, refined=refined, dim=dim, nodes=np.ascontiguousarray(nodes[:, :dim]),
        cells=cells, material=material, materials=materials, frames=frames, angles=angles,
        omega=None if omega is None else float(omega),
        aperiodic=bool(int(raw.get("aperiodic", 0))), header=header, path=path,
    )  # fmt: skip


def _set_materials(sets, n: int, materials: dict[int, SGMaterial]) -> np.ndarray:
    """The material of each element from the element sets: by the names of the
    materials, else by their positions."""
    if len(sets) != len(materials):
        raise ValueError(f"{len(sets)} element sets but {len(materials)} materials")
    names = [str(s.get("name", "")) for s in sets]
    by_name = {m.name: k for k, m in materials.items()}
    named = all(name in by_name for name in names) and len(set(names)) == len(names)
    out = np.zeros(n, dtype=np.int64)
    numbers = sorted(materials)
    for k, s in enumerate(sets):
        out[_labels(s.get("labels", []), n)] = by_name[names[k]] if named else numbers[k]
    if np.any(out == 0):
        raise ValueError("elements in no element set")
    return out


def _layup(raw: dict, nodes, cells, materials):
    """The plies of a 1-D layup SG (``sections``): one line element per ply from the bottom,
    its material and its angle, the reference plane at ``y3 = 0`` (as OpenSG places them)."""
    by_name = {m.name: k for k, m in materials.items()}
    sets = {str(s["name"]): _labels(s["labels"], len(cells)) for s in raw["sets"]["element"]}
    plies = []
    for section in raw["sections"]:
        rows = sets[str(section["elementSet"])]
        if len(rows) != 1:
            raise ValueError("a 1-D layup SG has one element per ply")
        ends = nodes[cells[rows[0]][[0, -1]], 0]
        span = float(abs(ends[1] - ends[0]))
        thickness = float(section.get("thickness", span))
        plies.append((by_name[str(section["material"])], thickness,
                      float(section.get("angle", 0.0))))  # fmt: skip
    t = np.array([p[1] for p in plies])
    head = raw.get("sg") or {}
    h = float(t.sum())
    if "reference_fraction" in head:
        fraction = float(head["reference_fraction"])
    else:
        fraction = float(-nodes[cells[0, 0], 0] / h) if h > 0 else 0.0
    z = np.concatenate([[0.0], np.cumsum(t)]) - fraction * h
    new_nodes = z[:, None]
    new_cells = np.column_stack([np.arange(len(plies)), np.arange(1, len(plies) + 1)])
    material = np.array([p[0] for p in plies], dtype=np.int64)
    angles = np.array([p[2] for p in plies])
    return new_nodes, new_cells, material, angles


# -- writing -----------------------------------------------------------------------------------


def _number(v: float) -> str:
    return repr(float(v))


def _flow(values) -> str:
    return "[" + ", ".join(_number(v) for v in values) + "]"


def _material_block(mat, name: str) -> dict:
    """The block of a morphoGen material in an SG file (see the module)."""
    block: dict = {"name": name}
    if mat.stiffness is not None:
        block["type"] = 2
        block["C"] = [[float(v) for v in row] for row in np.asarray(mat.stiffness)]
    elif mat.young is not None:
        block["type"] = 0
        block["E"] = float(mat.young)
        block["nu"] = float(mat.poisson)
    if mat.density is not None:
        block["density"] = float(mat.density)
    if mat.expansion is not None:
        if "type" not in block:
            raise ValueError("OpenSG: an expansion without elastic constants")
        a = mat.expansion
        if isinstance(a, tuple):
            block["cte"] = [float(v) for v in _strain_vector(np.array(a))]
        else:
            block["cte"] = float(a)
    if mat.conductivities is not None:
        k = np.asarray(mat.conductivities, dtype=float)
        block["conductivity"] = [float(k[0, 0]), float(k[1, 1]), float(k[2, 2]),
                                 float(k[1, 2]), float(k[0, 2]), float(k[0, 1])]  # fmt: skip
    elif mat.conductivity is not None:
        block["conductivity"] = float(mat.conductivity)
    return block


def _oriented(mat) -> bool:
    return bool(mat.oriented("elastic") or mat.oriented("thermal"))


def write_opensg(path, mesh, materials: dict, *, model: str = "solid", refined: bool = False,
                 axis: int = 2, reference: float | None = None, origin=None,
                 aperiodic: bool = False) -> Path:  # fmt: skip
    """The structure genome of OpenSG (YAML, ``msg: solid``) of a mesh and the materials of
    its phases (see the module): a :class:`~morphogen.mesh.tetra.TetMesh` (4 or 10 nodes; a
    mesh of the box, not of whole periodic cells) or a
    :class:`~morphogen.mesh.triangles.TriMesh` of the plane (3 or 6 nodes); ``model``:
    ``"solid"``, ``"plate"`` (normal to ``z``, or to ``y`` for a mesh of the plane) or
    ``"beam"`` (along the axis ``axis`` of a tetrahedral mesh, across the plane of a mesh of
    the plane); ``refined``: the Reissner-Mindlin plate or the Timoshenko beam;
    ``reference``: the height of the reference plane of a plate (the middle of the box by
    default); ``origin``: the point of the reference axis of a beam in its section (two
    coordinates; the centre of the box by default); ``aperiodic``: a beam SG solved with its
    end sections as boundaries rather than periodic. Returns the path."""
    if model not in MODELS:
        raise ValueError(f"model: one of {', '.join(MODELS)}, got {model!r}")
    if model == "solid" and refined:
        raise ValueError("refined: the plates and the beams")
    if isinstance(mesh, TetMesh):
        if mesh.whole:
            raise ValueError("OpenSG ties the faces of an SG: a mesh of the box (cells='box'), "
                             "not of whole periodic cells")  # fmt: skip
        dim = 3
        order = 4 if mesh.order == 1 else 10
    elif isinstance(mesh, TriMesh):
        dim = 2
        order = mesh.elements.shape[1]
    else:
        raise TypeError("write_opensg: a TetMesh or a TriMesh")
    phases = [int(p) for p in np.unique(mesh.phase)]
    missing = [p for p in phases if p not in materials]
    if missing:
        raise ValueError(f"no materials for the phases {missing}")
    solid = [p for p in phases if not materials[p].void]
    if not solid:
        raise ValueError("OpenSG: an SG of void phases only")
    elastic = [materials[p].elastic for p in solid]
    if any(elastic) and not all(elastic):
        raise ValueError("OpenSG: elastic constants for every material, or for none")
    if not any(elastic) and model != "solid":
        raise ValueError("OpenSG: the conduction alone is that of a solid (model='solid')")
    keep = np.isin(mesh.phase, solid)
    elements = mesh.elements[keep]
    used = np.unique(elements)
    number = np.full(len(mesh.nodes), -1, dtype=np.int64)
    number[used] = np.arange(len(used))
    cells = number[elements]
    if dim == 3:
        cells = cells[:, list(GMSH_TET10)] if order == 10 else cells
    nodes = np.array(mesh.nodes[used], dtype=float)
    lower, upper = np.asarray(mesh.lower, dtype=float), np.asarray(mesh.upper, dtype=float)
    # the coordinates of the file and the axes of the solver (``m``: morphoGen's axis of
    # each of OpenSG's y1, y2, y3)
    if dim == 3 and model == "beam":
        if axis not in (0, 1, 2):
            raise ValueError("axis: 0, 1 or 2")
        columns = [(axis + 1) % 3, (axis + 2) % 3, axis]
        m = (axis, (axis + 1) % 3, (axis + 2) % 3)
    elif dim == 3:
        columns, m = [0, 1, 2], IDENTITY
    else:
        columns, m = [0, 1], CYCLIC
    nodes = nodes[:, columns]
    lo, hi = lower[columns], upper[columns]
    shift = np.zeros(dim)
    if model == "plate":
        t = dim - 1  # the thickness: z of a TetMesh, y of a TriMesh
        shift[t] = 0.5 * (lo[t] + hi[t]) if reference is None else float(reference)
    elif model == "beam":
        across = [0, 1]
        if origin is None:
            shift[across] = 0.5 * (lo[across] + hi[across])
        else:
            o = np.asarray(origin, dtype=float).reshape(-1)
            if o.size != 2:
                raise ValueError("origin: the two coordinates of the reference axis")
            shift[across] = o
    nodes = nodes - shift
    # the materials, numbered from 1 in the order of the phases
    numbers = {p: k + 1 for k, p in enumerate(solid)}
    mat_id = np.array([numbers[int(p)] for p in mesh.phase[keep]], dtype=np.int64)
    blocks = {numbers[p]: _material_block(materials[p], f"phase_{p}") for p in solid}
    oriented = any(_oriented(materials[p]) for p in solid)
    lines = [f"# OpenSG structure genome written by morphoGen {__version__}",
             "msg: solid", f"n_model: {MODELS[model]}", f"refined: {int(bool(refined))}",
             f"dim: {dim}"]  # fmt: skip
    if model == "solid":
        size = upper - lower
        lines.append(f"omega: {_number(np.prod(size[:dim]))}")
    if model == "beam" and aperiodic:
        lines.append("aperiodic: 1")
    lines.append("nodes:")
    lines += [f"- {_flow(row)}" for row in nodes]
    lines.append("cells:")
    lines += ["- [" + ", ".join(str(int(v)) for v in row) + "]" for row in cells]
    lines.append("mat_id: [" + ", ".join(str(int(v)) for v in mat_id) + "]")
    if oriented:
        g = np.repeat(np.eye(3)[None], len(mesh.phase), axis=0)
        if mesh.cell is not None and mesh.orientations is not None:
            from morphogen.orientations import euler_to_matrix

            g = euler_to_matrix(mesh.orientations)[mesh.cell]
        g = g[keep]
        # the axes of the crystals (rows of g) by their components along (y2, y3, y1)
        order_m = [m[1], m[2], m[0]]
        frames = g[:, :, order_m].reshape(len(g), 9)
        lines.append("orientation:")
        lines += [f"- {_flow(row)}" for row in frames]
    lines.append(write_yaml({"materials": blocks}, width=120).rstrip())
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# -- the results -------------------------------------------------------------------------------

_LABELLED = re.compile(
    r"^(?P<label>.*?)\s*[:=]?\s*(?P<value>[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?)\s*(?:sec)?$"
)


def _is_number(word: str) -> bool:
    return bool(_NUMBER.fullmatch(word))


def read_blocks(text: str) -> tuple[dict[str, object], dict[str, float], list[str]]:
    """The blocks of a file of results of the kind OpenSG writes: each title (a line
    followed by a line of dashes) with its matrix (rows of numbers) or its values
    (``name = value`` lines); the values of the lines ``label value`` (or ``label = value``,
    ``label: value``); and the other lines."""
    lines = text.splitlines()
    blocks: dict[str, object] = {}
    values: dict[str, float] = {}
    notes: list[str] = []
    i = 0
    while i < len(lines):
        s = lines[i].strip()
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if not s:
            i += 1
            continue
        if nxt and set(nxt) <= set("-="):
            title = s.rstrip(" =")
            rows, named = [], {}
            i += 2
            while i < len(lines) and lines[i].strip():
                t = lines[i].strip()
                words = t.split()
                if all(_is_number(w) for w in words):
                    rows.append([float(w) for w in words])
                elif "=" in t and _is_number(t.rpartition("=")[2].strip()):
                    name, _, value = t.rpartition("=")
                    named[name.strip()] = float(value)
                else:
                    notes.append(t)
                i += 1
            blocks.setdefault(title, np.array(rows) if rows else named)
            continue
        match = None if s.startswith(("Date:", "Solver:")) else _LABELLED.match(s)
        if match and match.group("label"):
            values.setdefault(match.group("label").strip(), float(match.group("value")))
        else:
            notes.append(s)
        i += 1
    return blocks, values, notes


@dataclass
class OpenSGOutput:
    """The results of a run of OpenSG (``<sg>.out``, :func:`read_opensg_output`): its
    ``model`` (``"beam"``, ``"plate"``, ``"solid"``), the ``law`` (its name, :data:`LAWS`),
    its ``stiffness`` and ``compliance``, the ``engineering`` constants of a solid, the
    ``expansion`` of a solid (``a11 a22 a33 2 a23 2 a13 2 a12``), the ``conductivity``, the
    ``thermal_resultants`` and ``thermal_strains`` of a beam or a plate (per unit change of
    temperature, in the order of the law), the ``mass`` matrix, the ``density`` of a solid,
    the other ``values`` (the mass per unit length or area, the centres...), all the
    ``blocks`` by title, the ``seconds`` of the run and the ``path``."""

    model: str | None
    law: str | None
    stiffness: np.ndarray | None = None
    compliance: np.ndarray | None = None
    engineering: dict = field(default_factory=dict)
    expansion: np.ndarray | None = None
    conductivity: np.ndarray | None = None
    thermal_resultants: np.ndarray | None = None
    thermal_strains: np.ndarray | None = None
    mass: np.ndarray | None = None
    density: float | None = None
    values: dict = field(default_factory=dict)
    blocks: dict = field(default_factory=dict)
    seconds: float | None = None
    path: Path | None = None


def read_opensg_output(path) -> OpenSGOutput:
    """The results of a run of OpenSG, its ``<sg>.out`` (see :class:`OpenSGOutput`)."""
    path = Path(path)
    text = path.read_text(encoding="utf-8", errors="replace")
    blocks, values, notes = read_blocks(text)
    model = None
    for note in notes:
        banner = re.search(r"OpenSG msg-\w+ (beam|plate|3D solid) model", note)
        if banner:
            model = {"3D solid": "solid"}.get(banner.group(1), banner.group(1))
            break
    out = OpenSGOutput(model=model, law=None, blocks=blocks, path=path)
    for title, block in blocks.items():
        law = re.fullmatch(r"The Effective (.+) (Stiffness|Compliance) Matrix", title)
        if law and isinstance(block, np.ndarray) and "Thermal" not in title:
            out.law = law.group(1)
            if law.group(2) == "Stiffness":
                out.stiffness = block
            else:
                out.compliance = block
    for title, block in blocks.items():
        if title.startswith("The Engineering Constants") and isinstance(block, dict):
            out.engineering = dict(block)
        elif title == "The Effective Coefficients of Thermal Expansion":
            out.expansion = np.array(list(block.values()))
        elif title == "The Effective Thermal Conductivity":
            out.conductivity = np.asarray(block)
        elif title.startswith("The Effective Thermal Stress Resultants"):
            out.thermal_resultants = np.array(list(block.values()))
        elif title.startswith("The Effective Thermal Strains"):
            out.thermal_strains = np.array(list(block.values()))
        elif title == "Effective Mass Matrix" and isinstance(block, np.ndarray):
            out.mass = block
    out.density = values.get("Effective Density")
    out.seconds = values.get("Time taken")
    out.values = {k: v for k, v in values.items() if k not in ("Effective Density", "Time taken")}
    return out


# -- the runs ----------------------------------------------------------------------------------


def opensg_version(opensg=None) -> str:
    """The version of the OpenSG that a program runs (``opensg``, by default
    :func:`opensg_executable`): that of the package ``opensg`` of the Python of its script
    (OpenSG prints none); empty when it is not known."""
    program = opensg or opensg_executable()
    if program is None:
        return ""
    try:
        first = Path(_command(program)[0])
        if not first.is_file():
            first = Path(shutil.which(str(first)) or first)
        line = first.read_text(encoding="utf-8", errors="replace").splitlines()[0]
        if not line.startswith("#!"):
            return ""
        python = shlex.split(line[2:].strip())[0]
        run = subprocess.run(
            [python, "-c", "import importlib.metadata as m; print(m.version('opensg'))"],
            capture_output=True, text=True, timeout=60, check=False, stdin=subprocess.DEVNULL,
        )  # fmt: skip
    except (OSError, IndexError, ValueError, UnicodeDecodeError, subprocess.SubprocessError):
        return ""
    version = run.stdout.strip()
    return version if re.fullmatch(r"[0-9][\w.+-]*", version) else ""


def opensg_executable() -> str | None:
    """The program ``opensg``: what ``MORPHOGEN_OPENSG`` names (a program, or the words of a
    command), or ``opensg`` on the PATH (None if neither)."""
    return os.environ.get(OPENSG) or shutil.which("opensg")


def _command(program) -> list[str]:
    if isinstance(program, (list, tuple)):
        return [str(w) for w in program]
    program = str(program)
    return [program] if os.path.exists(program) else shlex.split(program, posix=os.name != "nt")


def run_opensg(path, *, opensg=None, timeout: float | None = None) -> OpenSGOutput:
    """Run OpenSG on a structure genome (``opensg <sg>.yaml`` in its directory; ``opensg``:
    the program, or the words of a command, by default :func:`opensg_executable`), its
    output in ``<sg>.log``, and read its results (:func:`read_opensg_output`). Raises
    RuntimeError with the end of its output when it fails."""
    path = Path(path).resolve()
    program = opensg or opensg_executable()
    if program is None:
        raise RuntimeError(
            "OpenSG not found: opensg on the PATH or MORPHOGEN_OPENSG (pip install opensg, "
            f"Python 3.11 or newer, in an environment of its own); or run it by hand in "
            f"{path.parent}: opensg {path.name}"
        )
    log = path.with_suffix(".log")
    out = path.with_suffix(".out")
    if out.exists():
        out.unlink()
    with open(log, "w", encoding="utf-8") as handle:
        code = subprocess.run(
            [*_command(program), path.name],
            cwd=path.parent,
            stdout=handle,
            stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL,
            timeout=timeout,
            check=False,
        ).returncode
    if code != 0 or not out.is_file():
        tail = log.read_text(encoding="utf-8", errors="replace").strip().splitlines()[-8:]
        raise RuntimeError(f"OpenSG failed (exit {code}); its output: {log}\n" + "\n".join(tail))
    return read_opensg_output(out)


__all__ = [
    "CYCLIC",
    "ELEMENTS",
    "IDENTITY",
    "LAWS",
    "MODELS",
    "OPENSG",
    "OpenSGOutput",
    "SGMaterial",
    "StructureGenome",
    "moved_stiffness",
    "opensg_executable",
    "opensg_version",
    "read_blocks",
    "read_opensg",
    "read_opensg_output",
    "run_opensg",
    "voigt_rotation",
    "write_opensg",
]
