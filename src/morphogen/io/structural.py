"""Meshes for the explicit and implicit codes of structures: LS-DYNA keyword files and
ANSYS Mechanical APDL inputs, of voxel meshes (8-node bricks) and tetrahedral meshes (4-
or 10-node tetrahedra), a part per phase with its material.

LS-DYNA (``.k``): ``*NODE`` and ``*ELEMENT_SOLID`` in the fixed fields of the keyword
format (I8 numbers, E16 coordinates); a ``*PART`` per phase with its ``*SECTION_SOLID``
(ELFORM 1, one-point bricks; 10, one-point tetrahedra) and, for an isotropic elastic
material, its ``*MAT_ELASTIC`` (density, Young's modulus, Poisson's ratio), these cards in
the free format of commas; the nodes of the faces of the box as ``*SET_NODE_LIST_TITLE``.
Tetrahedra of four nodes repeat their fourth node as LS-DYNA asks (``n1 n2 n3 n4 n4 n4 n4
n4``); linear elements only (bricks and 4-node tetrahedra).

ANSYS (``.ans``, read by ``/INPUT``): commands of /PREP7, ``ET`` (SOLID185 bricks,
SOLID285 or SOLID187 tetrahedra), ``MP`` (EX, PRXY, DENS) per phase, ``N`` and ``E``
(``EMORE`` for the nodes beyond eight), ``TYPE`` and ``MAT`` before the elements of each
phase, and the components of the faces of the box (``CM``). ANSYS Workbench reads the
Abaqus inputs of morphoGen as external models too (:func:`morphogen.io.write_inp`).

The node orders of the three codes are those of morphoGen's meshes (Abaqus's: the four
nodes of the lower face of a brick counter-clockwise, then those of the upper face; the
middles of the edges of a 10-node tetrahedron in the order 1-2, 2-3, 3-1, 1-4, 2-4, 3-4).
Units: those of the mesh and of the materials, as given (no conversion).
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from morphogen import __version__
from morphogen.mesh.tetra import TetMesh
from morphogen.mesh.voxel import VoxelMesh

FACE_NAMES = ("x0", "x1", "y0", "y1", "z0", "z1")


def _elastic(material) -> tuple[float, float, float] | None:
    """(density, Young's modulus, Poisson's ratio) of an isotropic elastic material, or
    None (a material of another kind, or none)."""
    if material is None or getattr(material, "void", False):
        return None
    young, poisson = getattr(material, "young", None), getattr(material, "poisson", None)
    if young is None or poisson is None or not getattr(material, "isotropic", True):
        return None
    density = getattr(material, "density", None)
    return (1.0 if density is None else float(density)), float(young), float(poisson)


def _kind(mesh) -> tuple[str, np.ndarray]:
    if isinstance(mesh, VoxelMesh):
        return "brick", np.asarray(mesh.elements, dtype=np.int64)
    if isinstance(mesh, TetMesh):
        return ("tet4" if mesh.order == 1 else "tet10"), np.asarray(mesh.elements, np.int64)
    raise TypeError("a VoxelMesh or a TetMesh")


def _face_sets(mesh) -> dict[str, np.ndarray]:
    sets = getattr(mesh, "node_sets", None)
    if sets:
        return {k: np.asarray(v, dtype=np.int64) for k, v in sets.items() if len(v)}
    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    tol = 1e-9 * float(np.max(upper - lower))
    out = {}
    for a in range(3):
        out[FACE_NAMES[2 * a]] = np.flatnonzero(np.abs(mesh.nodes[:, a] - lower[a]) <= tol)
        out[FACE_NAMES[2 * a + 1]] = np.flatnonzero(np.abs(mesh.nodes[:, a] - upper[a]) <= tol)
    return out


def write_lsdyna(path, mesh, *, materials: dict | None = None, title: str = "morphoGen") -> Path:
    """An LS-DYNA keyword file (``.k``) of a voxel mesh or a mesh of 4-node tetrahedra:
    its nodes, its solid elements by part (a part per phase, ``pid = phase + 1``), their
    sections and the isotropic elastic materials of ``materials`` (phase -> material), the
    node sets of the faces of the box (see the module)."""
    kind, elements = _kind(mesh)
    if kind == "tet10":
        raise ValueError("LS-DYNA: linear elements (bricks, 4-node tetrahedra), not 10-node")
    phases = np.unique(mesh.phase)
    lines = ["*KEYWORD", "*TITLE", f"{title} {__version__}: {kind} mesh, {len(elements)} elements"]
    lines.append("*NODE")
    lines.extend(f"{i:8d}{x:16.9e}{y:16.9e}{z:16.9e}"
                 for i, (x, y, z) in enumerate(mesh.nodes, start=1))  # fmt: skip
    lines.append("*ELEMENT_SOLID")
    for e, (p, nodes) in enumerate(zip(mesh.phase, elements + 1, strict=True), start=1):
        n = list(nodes) if kind == "brick" else [*nodes, nodes[3], nodes[3], nodes[3], nodes[3]]
        lines.append(f"{e:8d}{int(p) + 1:8d}" + "".join(f"{k:8d}" for k in n))
    elform = 1 if kind == "brick" else 10
    for p in phases:
        pid = int(p) + 1
        elastic = _elastic((materials or {}).get(int(p)))
        lines += ["*PART", f"phase {int(p)}", f"{pid},{pid},{pid}"]
        lines += ["*SECTION_SOLID", f"{pid},{elform}"]
        if elastic is not None:
            rho, young, nu = elastic
            lines += ["*MAT_ELASTIC", f"{pid},{rho:.9g},{young:.9g},{nu:.9g}"]
        else:
            lines.append(f"$ the material {pid} of the phase {int(p)}: to be defined")
    for k, (name, nodes) in enumerate(_face_sets(mesh).items(), start=1):
        lines += ["*SET_NODE_LIST_TITLE", name.upper(), f"{k}"]
        ids = nodes + 1
        for start in range(0, len(ids), 8):
            lines.append(",".join(str(n) for n in ids[start : start + 8]))
    lines.append("*END")
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return path


def write_ansys(path, mesh, *, materials: dict | None = None) -> Path:
    """An ANSYS Mechanical APDL input (``.ans``, read by ``/INPUT``) of a voxel or
    tetrahedral mesh: element types, the isotropic elastic materials of ``materials``
    (phase -> material; ``MAT = phase + 1``), nodes, elements by phase and the components
    of the faces of the box (see the module)."""
    kind, elements = _kind(mesh)
    etype = {"brick": "SOLID185", "tet4": "SOLID285", "tet10": "SOLID187"}[kind]
    phases = np.unique(mesh.phase)
    lines = [f"! morphoGen {__version__}: {kind} mesh, {len(elements)} elements",
             "/PREP7", f"ET,1,{etype}"]  # fmt: skip
    for p in phases:
        elastic = _elastic((materials or {}).get(int(p)))
        if elastic is not None:
            rho, young, nu = elastic
            m = int(p) + 1
            lines += [f"MP,EX,{m},{young:.9g}", f"MP,PRXY,{m},{nu:.9g}", f"MP,DENS,{m},{rho:.9g}"]
    lines.append("! nodes")
    lines.extend(f"N,{i},{x:.12g},{y:.12g},{z:.12g}"
                 for i, (x, y, z) in enumerate(mesh.nodes, start=1))  # fmt: skip
    lines.append("TYPE,1")
    eid = 1
    for p in phases:
        lines += [f"! phase {int(p)}", f"MAT,{int(p) + 1}"]
        for nodes in elements[mesh.phase == p] + 1:
            lines.append(f"EN,{eid}," + ",".join(str(n) for n in nodes[:8]))
            if len(nodes) > 8:
                lines.append("EMORE," + ",".join(str(n) for n in nodes[8:]))
            eid += 1
    lower, upper = mesh.nodes.min(axis=0), mesh.nodes.max(axis=0)
    for a, axis in enumerate("XYZ"):
        for name, value in ((f"{axis}0", lower[a]), (f"{axis}1", upper[a])):
            lines += [f"NSEL,S,LOC,{axis},{value:.12g}", f"CM,{name},NODE"]
    lines.append("ALLSEL,ALL")
    lines.append("FINISH")
    path = Path(path)
    path.write_text("\n".join(lines) + "\n", encoding="ascii", newline="\n")
    return path


def read_lsdyna(path) -> dict:
    """The nodes, the solid elements and their parts of an LS-DYNA keyword file written
    by :func:`write_lsdyna` (a check of the files, not a general reader)."""
    nodes, elements, parts = [], [], []
    block = None
    for line in Path(path).read_text(encoding="ascii").splitlines():
        if line.startswith("*"):
            block = line.strip()
            continue
        if line.startswith("$") or not line.strip():
            continue
        if block == "*NODE":
            nodes.append([float(line[8:24]), float(line[24:40]), float(line[40:56])])
        elif block == "*ELEMENT_SOLID":
            fields = [int(line[k : k + 8]) for k in range(0, len(line.rstrip()), 8)]
            elements.append(fields[2:])
            parts.append(fields[1])
    return {"nodes": np.array(nodes), "elements": np.array(elements), "parts": np.array(parts)}
