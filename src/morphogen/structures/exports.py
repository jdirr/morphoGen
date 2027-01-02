"""The results of a structure for ParaView, and its analysis for other codes.

**Fields** (:func:`write_fields`): the mesh and its fields as a VTK unstructured grid
(``.vtu``) or as XDMF (``.xdmf``, its arrays in raw binary files beside it): the
displacement of the nodes (point data) and, in each element, the macroscopic strain
(tensor components) and stress in morphoGen's Voigt order (11, 22, 33, 23, 31, 12), the
von Mises stress, the strain energy density and the solid (cell data), and the stresses at
the nodes as CalculiX and Abaqus give them, with their von Mises stress (point data
``nodal_stress`` and ``nodal_von_mises``: :meth:`~morphogen.structures.problem.
StructuralResult.nodal_stresses`), and the temperature of the nodes when it strains the
part (point data ``temperature``); XDMF writes the components of the strain and stress as
scalars of their own (``stress_11``...).

**Abaqus and CalculiX** (:func:`write_abaqus`, :func:`write_calculix`): an input file of
the whole analysis: the nodes, the elements (``C3D4`` or ``C3D10``, the element sets
``SOLID_<k>`` of the solids), the material of each solid (``*ELASTIC``: Young's modulus
and Poisson's ratio of an isotropic stiffness, else ``TYPE=ANISOTROPIC`` and the 21
constants of its stiffness in the axes of the part,
:func:`morphogen.io.meshes.abaqus_anisotropic`; ``*DENSITY``), the node sets and
surfaces of the conditions, the step (``*STATIC``), the prescribed displacements
(``*BOUNDARY``, a node set per condition and component) and the loads as the nodal forces
that morphoGen computed (``*CLOAD``: the same consistent loads of the pressures, tractions,
forces and gravity, their round-off zeros left out; the element-based surfaces
``<NAME>_SURF`` of the faces of the loads are defined to replace them by distributed
loads), and the outputs (displacements, reactions, stresses and strains; the sums of the
reactions of each held set, ``*NODE PRINT, TOTALS=ONLY``, in the ``.dat`` file of
CalculiX). A temperature of the part is written as the thermal expansion of each material
(``*EXPANSION``, ``ZERO`` the reference temperature; ``TYPE=ANISO`` and the components
α11, α22, α33, α12, α13, α23 of an anisotropic one in the axes of the part), the reference
temperature of all the nodes (``*INITIAL CONDITIONS, TYPE=TEMPERATURE``) and the
temperature of each node in the step (``*TEMPERATURE``). Abaqus and CalculiX read a number
in 20 characters at most: the numbers are written with 13 significant digits (``%.13g``),
which fit in them.

**Natural frequencies** (``modes`` of :func:`write_abaqus`): the same file with the step
``*FREQUENCY`` of so many modes, its supports held, without the loads. A mass that the part
carries is a node of its own at its point, with an element ``MASS``, tied by the equations
(``*EQUATION``) of its connection (:mod:`morphogen.structures.connections`) to two nodes
that hold the mean translation and the mean rotation of its faces, themselves tied to the
nodes of the faces: the same connection as here to the round-off, where ``*COUPLING,
*DISTRIBUTING`` would take the weights of the code. (In the static file
the weight of the carried masses is among the nodal forces.) :func:`modes_with_calculix`
runs it by CalculiX and compares the frequencies.

**Buckling** (``buckling`` of :func:`write_abaqus`): the static file with the step ``*BUCKLE``
of so many factors, its loads those that grow (:mod:`morphogen.structures.buckling`). The
forces at points are nodal forces in it, which do not turn with the faces:
:func:`buckling_with_calculix`, which runs it, compares factors without this turning.

**Runs of CalculiX** (:func:`solve_with_calculix`): the input file written, run by
``ccx`` (:func:`morphogen.io.calculix.run_calculix`), its results turned into the files of
ParaView with the script that shows the deformed part coloured by its von Mises stress
(:mod:`morphogen.io.calculix`), and its fields compared with those of morphoGen on the
same mesh (:class:`CalculixCheck`): the displacements agree to the six digits of the
results file, the stresses at the nodes to those of :meth:`~morphogen.structures.problem.
StructuralResult.nodal_stresses`, and the reactions of the held sets are read from the
``.dat`` file.

**Code_Aster** (:func:`write_code_aster`): the mesh (``.mail``, with the groups of the
solids, of the faces of the loads and of the nodes of the conditions), the command file
(``.comm``: ``ELAS`` of an isotropic stiffness, or ``ELAS_ORTH`` of the nine engineering
constants of an orthotropic one in the axes of the cell, which ``AFFE_CARA_ELEM``
(``MASSIF``, ``ANGL_EULER``: the Bunge angles of the cell) turns in the part; ``DDL_IMPO``,
``PRES_REP``, ``FORCE_FACE``, ``FORCE_NODALE`` and ``PESANTEUR``; ``MECA_STATIQUE``, the
stresses and their von Mises values at the nodes, the reactions summed over each held
group in a table, the fields in MED) and the export file of ``run_aster``. The elasticity
of Code_Aster's 3D elements is orthotropic at most: a cell whose stiffness couples normal
and shear components in its axes is refused (Abaqus and CalculiX take it), and so is a
temperature of the part (Abaqus and CalculiX take it).
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._version import __version__
from morphogen.structures.conditions import NO_LOADS

#: The formats of the fields
FIELD_FORMATS = ("vtu", "xdmf")
#: The codes of the inputs written
SOLVERS = ("abaqus", "calculix", "code_aster")
#: The tolerance of the couplings of a stiffness counted as orthotropic (relative to its
#: largest term), and of one counted as isotropic
ORTHOTROPIC = 1e-6
ISOTROPIC = 1e-6
#: The names of the sets that the files make for themselves
OWN_SETS = re.compile(r"ALL_NODES|ALL_ELEMENTS|SOLID_\d+|GRAIN_\d+_\d+")
#: What they add at the end of the name of a condition: a component held, a side of its faces
ENDS = ("_X", "_Y", "_Z", "_S1", "_S2", "_S3", "_S4")


def _problem(source):
    """The problem of a result, or the problem itself."""
    return getattr(source, "problem", source)


def _name(text: str, width: int = 24) -> str:
    """A name of a set or group: capitals, digits and underscores, a letter first."""
    out = re.sub(r"[^A-Za-z0-9_]", "_", str(text)).upper().strip("_") or "SET"
    if not out[0].isalpha():
        out = "C_" + out
    return out[:width]


def _arrays(result) -> tuple[dict, dict]:
    """The point and cell data of a result."""
    mesh = result.problem.mesh
    point = {
        "displacement": np.asarray(result.displacement, dtype=np.float64),
        "nodal_stress": np.asarray(result.nodal_stresses(), dtype=np.float64),
        "nodal_von_mises": np.asarray(result.nodal_von_mises(), dtype=np.float64),
    }
    if getattr(result.problem, "temperature", None) is not None:
        point["temperature"] = np.asarray(result.problem.temperature, dtype=np.float64)
    cell = {
        "strain": np.asarray(result.strain, dtype=np.float64),
        "stress": np.asarray(result.stress, dtype=np.float64),
        "von_mises": np.asarray(result.von_mises, dtype=np.float64),
        "energy": np.asarray(result.energy, dtype=np.float64),
        "solid": mesh.phase.astype(np.int32),
    }
    if result.problem.jumps:
        cell["grain"] = mesh.cell.astype(np.int32)
    return point, cell


def write_fields(path, result) -> Path:
    """The mesh and the fields of a :class:`~morphogen.structures.problem.StructuralResult`
    (see the module): ``.vtu`` or ``.xdmf`` by the suffix of ``path``."""
    from morphogen.io.meshes import write_vtu_tet

    path = Path(path)
    point, cell = _arrays(result)
    suffix = path.suffix.lower().lstrip(".")
    if suffix == "vtu":
        cell.pop("solid")
        return write_vtu_tet(path, result.problem.mesh, cell_data=cell, point_data=point)
    if suffix == "xdmf":
        return _write_xdmf(path, result.problem.mesh, point, cell)
    raise ValueError(f"fields: {', '.join(FIELD_FORMATS)}, not {path.suffix!r}")


def _write_xdmf(path: Path, mesh, point: dict, cell: dict) -> Path:
    """An XDMF file of a tetrahedral mesh and its fields, the arrays in raw little-endian
    binary files ``<stem>_<name>.raw`` beside it."""
    names = ("11", "22", "33", "23", "31", "12")
    items = []

    def raw(name: str, values: np.ndarray) -> str:
        target = path.parent / f"{path.stem}_{name}.raw"
        values = np.ascontiguousarray(values)
        target.write_bytes(values.astype(values.dtype.newbyteorder("<"), copy=False).tobytes())
        return target.name

    def item(values: np.ndarray, file: str) -> str:
        kind = "Float" if values.dtype.kind == "f" else "Int"
        dims = " ".join(str(d) for d in values.shape)
        return (f'<DataItem Dimensions="{dims}" NumberType="{kind}" '
                f'Precision="{values.dtype.itemsize}" Format="Binary" '
                f'Endian="Little">{file}</DataItem>')  # fmt: skip

    def attribute(name: str, values: np.ndarray, centre: str) -> None:
        kind = "Scalar" if values.ndim == 1 else "Vector"
        items.append(f'      <Attribute Name="{name}" AttributeType="{kind}" Center="{centre}">\n'
                     f"        {item(values, raw(name, values))}\n      </Attribute>")  # fmt: skip

    for name, values in point.items():
        if values.ndim == 2 and values.shape[1] == 6:
            for k, label in enumerate(names):
                attribute(f"{name}_{label}", np.ascontiguousarray(values[:, k]), "Node")
        else:
            attribute(name, values, "Node")
    for name, values in cell.items():
        if values.ndim == 2 and values.shape[1] == 6:
            for k, label in enumerate(names):
                attribute(f"{name}_{label}", np.ascontiguousarray(values[:, k]), "Cell")
        else:
            attribute(name, values, "Cell")
    topology = "Tetrahedron" if mesh.order == 1 else "Tetrahedron_10"
    elements = np.ascontiguousarray(mesh.elements, dtype=np.int64)
    nodes = np.ascontiguousarray(mesh.nodes, dtype=np.float64)
    text = (
        '<?xml version="1.0" ?>\n'
        '<Xdmf Version="3.0">\n'
        "  <Domain>\n"
        '    <Grid Name="structure" GridType="Uniform">\n'
        f'      <Topology TopologyType="{topology}" NumberOfElements="{len(elements)}">\n'
        f"        {item(elements, raw('topology', elements))}\n"
        "      </Topology>\n"
        '      <Geometry GeometryType="XYZ">\n'
        f"        {item(nodes, raw('geometry', nodes))}\n"
        "      </Geometry>\n" + "\n".join(items) + "\n"
        "    </Grid>\n"
        "  </Domain>\n"
        "</Xdmf>\n"
    )
    path.write_text(text, encoding="ascii")
    return path


# -- the sets of the conditions -------------------------------------------------------------------


def _names(problem, width: int = 24) -> dict[str, str]:
    """The name of the set of each condition by its label (:func:`_name`), with a number at its
    end, that of the condition or the next one free, where it is that of a set of the file, of
    another condition, or one that the file makes of it (:data:`ENDS`)."""
    names = {c.label: _name(c.label, width) for c in problem.conditions}

    def taken(name: str, others) -> bool:
        ends = {name + end for end in ENDS}
        return OWN_SETS.fullmatch(name) is not None or any(
            name == other or other in ends or name in {other + end for end in ENDS}
            for other in others
        )

    out: dict = {}
    for k, (label, name) in enumerate(names.items(), start=1):
        others = [*out.values(), *(other for key, other in names.items() if key != label)]
        full = name
        while taken(name, others):
            name, k = f"{full[: width - 1 - len(str(k))]}_{k}", k + 1
        out[label] = name
    return out


def _held(problem, width: int = 24) -> list[tuple[str, str, int, float, np.ndarray]]:
    """The prescribed displacements as (label, name of the set, component, value, nodes): per
    condition and component, the nodes whose degree of freedom it holds last. ``width``: the
    length of the names, without their ``_X``."""
    names = _names(problem, width)
    values, held_by = problem.prescribed()
    owner = np.full(problem.n_dofs, -1, dtype=np.int64)
    labels = list(held_by)
    for k, label in enumerate(labels):
        owner[held_by[label]] = k
    out = []
    for k, label in enumerate(labels):
        dofs = held_by[label][owner[held_by[label]] == k]
        for c in range(3):
            own = np.unique(dofs[dofs % 3 == c])
            if len(own):
                out.append(
                    (label, f"{names[label]}_{'XYZ'[c]}", c, float(values[own[0]]), own // 3)
                )
    return out


def _surfaces(problem) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """The faces of the conditions that act on faces: (elements, local faces) by name."""
    out = {}
    for c in problem.conditions:
        if c.kind in ("pressure", "traction", "force") and c.where.point is None:
            mask = c.where.triangles(problem.cad)
            out[c.label] = (problem.cad.elements[mask], problem.cad.sides[mask])
    return out


# -- Abaqus and CalculiX ---------------------------------------------------------------------------


def _lines(values, per_line: int = 16) -> str:
    values = [str(int(v)) for v in values]
    return "".join(", ".join(values[k : k + per_line]) + "\n"
                   for k in range(0, len(values), per_line))  # fmt: skip


def _equation(terms) -> str:
    """A linear equation ``Σ coefficient u = 0`` of its terms (node, component,
    coefficient), its first one the degree of freedom that it eliminates."""
    words = [f"{node}, {c + 1}, {value:.13g}" for node, c, value in terms]
    lines = [", ".join(words[k : k + 4]) + "\n" for k in range(0, len(words), 4)]
    return f"*EQUATION\n{len(words)}\n" + "".join(lines)


def _mass_elements(out, problem) -> None:
    """The masses that a part carries (see the module): a node each with an element
    ``MASS``, the nodes of the mean motions of the faces, and the equations between them."""
    from scipy.linalg import qr

    carried = problem.carried()
    if not carried:
        return
    mesh, node, names = problem.mesh, problem.mesh.n_nodes, _names(problem)
    sets, motion = [], {}  # the faces that bear the masses, and the nodes of their motions
    for c, link in carried:
        out.write(f"** {c.label}: a mass carried, joined to its faces without stiffness\n")
        same = [k for k, other in enumerate(sets) if np.array_equal(other.nodes, link.nodes)
                and np.allclose(other.translation, link.translation)]  # fmt: skip
        if not same:
            same = [len(sets)]
            sets.append(link)
            motion[same[0]] = (node + 1, node + 2)  # its translation, its rotation
            node += 2
            for own in motion[same[0]]:
                out.write("*NODE\n" + f"{own}, "
                          + ", ".join(f"{v:.13g}" for v in link.centre) + "\n")  # fmt: skip
        node, name = node + 1, names[c.label]
        out.write(f"*NODE\n{node}, " + ", ".join(f"{v:.13g}" for v in link.point) + "\n")
        out.write(f"*ELEMENT, TYPE=MASS, ELSET={name}\n{mesh.n_elements + node}, {node}\n")
        out.write(f"*MASS, ELSET={name}\n{c.value:.13g}\n")
        moved, turned = motion[same[0]]
        x, y, z = link.point - link.centre
        arm = ((0.0, z, -y), (-z, 0.0, x), (y, -x, 0.0))  # θ × (p - c)
        for i in range(3):
            terms = [(node, i, -1.0), (moved, i, 1.0)]
            out.write(_equation(terms + [(turned, j, arm[i][j]) for j in range(3)
                                         if arm[i][j] != 0.0]))  # fmt: skip
    # the motions m = G u of the faces, solved for as many displacements of their nodes
    nodes = np.unique(np.concatenate([link.nodes for link in sets]))
    g = np.zeros((6 * len(sets), 3 * len(nodes)))
    size = np.sqrt(np.array([link.area for link in sets]))
    for k, link in enumerate(sets):
        at = 3 * np.searchsorted(nodes, link.nodes)[:, None] + np.arange(3)
        for i in range(3):
            g[6 * k + i, at[:, i]] = link.translation
            g[6 * k + 3 + i, at] = size[k] * link.rotation[:, i]
    values, _ = problem.prescribed()
    free = np.isnan(values.reshape(-1, 3)[nodes]).ravel()
    _, r, order = qr(g * free, mode="economic", pivoting=True)
    pivots = np.abs(np.diag(r))
    if len(pivots) < len(g) or pivots[-1] <= 1e-9 * pivots[0]:
        raise ValueError("modes: the masses carried by faces that overlap are not written")
    chosen = order[: len(g)]
    inverse = np.linalg.inv(g[:, chosen])
    rest = -inverse @ g
    rest[:, chosen] = 0.0
    largest = np.abs(rest).max()
    out.write("** the mean motions of the faces that bear the masses\n")
    for row, dof in enumerate(chosen):
        terms = [(nodes[dof // 3] + 1, dof % 3, -1.0)]
        for k in range(len(sets)):
            for i in range(6):
                scale = 1.0 if i < 3 else size[k]
                if abs(inverse[row, 6 * k + i]) > 1e-13 * np.abs(inverse[row]).max():
                    terms.append((motion[k][i // 3], i % 3, scale * inverse[row, 6 * k + i]))
        kept = np.flatnonzero(np.abs(rest[row]) > 1e-13 * largest)
        terms += [(nodes[j // 3] + 1, j % 3, rest[row, j]) for j in kept]
        out.write(_equation(terms))


def _held_lines(held) -> str:
    """The prescribed displacements (:func:`_held`) as ``*BOUNDARY``."""
    lines = [f"{name}, {c + 1}, {c + 1}, {value:.13g}\n" for _, name, c, value, _ in held]
    return "*BOUNDARY\n" + "".join(lines) if lines else ""


def write_abaqus(path, source, *, flavour: str = "abaqus", modes: int | None = None,
                 buckling: int | None = None) -> Path:  # fmt: skip
    """The input file of the analysis of a structure for Abaqus (``flavour="abaqus"``) or
    CalculiX (``"calculix"``; see the module): ``source`` a
    :class:`~morphogen.structures.problem.StructuralProblem` or its result; ``modes``: that
    of so many natural frequencies instead of the static analysis, ``buckling``: that of so
    many buckling factors of its loads."""
    from morphogen.io.meshes import abaqus_anisotropic

    if flavour not in ("abaqus", "calculix"):
        raise ValueError("flavour: abaqus or calculix")
    problem = _problem(source)
    mesh = problem.mesh
    path = Path(path)
    etype = "C3D4" if mesh.order == 1 else "C3D10"
    temperature = getattr(problem, "temperature", None) if modes is None else None
    if buckling is not None:
        if modes is not None:
            raise ValueError("modes or buckling, not both")
        moved = [c for c in problem.conditions if c.kind == "displacement" and np.any(c.value)]
        if temperature is not None or moved:
            raise ValueError("buckling: written for loads, without a temperature or prescribed "
                             "displacements other than zero")  # fmt: skip
    sections = problem.sections()
    if modes is not None:
        problem.densities("modes")  # (an error where one is not known)
    with open(path, "w", encoding="ascii", errors="replace", newline="\n") as out:
        out.write("*HEADING\n")
        out.write(f"morphoGen {__version__}: {Path(problem.cad.body.source or '').name}, "
                  f"{mesh.n_elements} {etype} elements\n")  # fmt: skip
        out.write(f"** lengths in {problem.cad.body.unit}; stresses in the units of the "
                  "material, forces in their product\n")  # fmt: skip
        out.write("*NODE, NSET=ALL_NODES\n")
        ids = np.arange(1, mesh.n_nodes + 1)
        # 13 significant digits: Abaqus and CalculiX read a number in 20 characters at most
        np.savetxt(out, np.column_stack([ids, mesh.nodes]), fmt=["%d"] + ["%.13g"] * 3,
                   delimiter=", ")  # fmt: skip
        out.write(f"*ELEMENT, TYPE={etype}, ELSET=ALL_ELEMENTS\n")
        rows = np.column_stack([np.arange(1, mesh.n_elements + 1), mesh.elements + 1])
        if rows.shape[1] <= 16:
            np.savetxt(out, rows, fmt="%d", delimiter=", ")
        for group, _, own, _ in sections:
            if len(own):
                out.write(f"*ELSET, ELSET={group}\n")
                out.write(_lines(own + 1))
        for _, name, _, _, nodes in _held(problem):
            out.write(f"*NSET, NSET={name}\n")
            out.write(_lines(nodes + 1))
        names = _names(problem, 70)
        for label, (elements, sides) in _surfaces(problem).items():
            name = names[label]
            for side in range(4):
                own = elements[sides == side]
                if len(own):
                    out.write(f"*ELSET, ELSET={name}_S{side + 1}\n")
                    out.write(_lines(np.unique(own) + 1))
            out.write(f"*SURFACE, NAME={name}_SURF, TYPE=ELEMENT\n")
            for side in range(4):
                if np.any(sides == side):
                    out.write(f"{name}_S{side + 1}, S{side + 1}\n")
        for k, (group, title, _, material) in enumerate(sections):
            out.write(f"** {title}; {material.name}\n")
            out.write(f"*MATERIAL, NAME=MATERIAL_{k + 1}\n")
            isotropic = _isotropic(material.part_stiffness)
            if isotropic is not None:
                out.write(f"*ELASTIC\n{isotropic[0]:.12g}, {isotropic[1]:.12g}\n")
            else:
                out.write("*ELASTIC, TYPE=ANISOTROPIC\n")
                constants = [f"{v:.12g}" for v in abaqus_anisotropic(material.part_stiffness)]
                for start in range(0, 21, 8):
                    out.write(", ".join(constants[start : start + 8]) + "\n")
            if material.density is not None:
                out.write(f"*DENSITY\n{float(material.density):.12g}\n")
            if temperature is not None:
                out.write(_expansion(material, problem.reference))
            out.write(f"*SOLID SECTION, ELSET={group}, MATERIAL=MATERIAL_{k + 1}\n")
        if temperature is not None:
            out.write("*INITIAL CONDITIONS, TYPE=TEMPERATURE\n"
                      f"ALL_NODES, {problem.reference:.13g}\n")  # fmt: skip
        if modes is not None:
            _mass_elements(out, problem)
            held = [(label, name, c, 0.0, nodes) for label, name, c, _, nodes in _held(problem)]
            out.write(f"*STEP\n*FREQUENCY\n{int(modes)}\n{_held_lines(held)}")
            out.write("*OUTPUT, FIELD\n*NODE OUTPUT\nU\n*END STEP\n" if flavour == "abaqus"
                      else "*NODE FILE\nU\n*END STEP\n")  # fmt: skip
            return path
        if buckling is None:
            out.write("*STEP\n*STATIC\n")
        else:  # (CalculiX: the relative error of the factors)
            out.write(f"*STEP\n*BUCKLE\n{int(buckling)}"
                      + (", 1e-5\n" if flavour == "calculix" else "\n"))  # fmt: skip
        if temperature is not None:
            out.write("** the temperature of the part, from the reference at which it is free "
                      "of stress\n*TEMPERATURE\n")  # fmt: skip
            np.savetxt(out, np.column_stack([np.arange(1, mesh.n_nodes + 1), temperature]),
                       fmt=["%d", "%.13g"], delimiter=", ")  # fmt: skip
        held = _held(problem)
        out.write(_held_lines(held))
        for cond in problem.conditions:
            if cond.kind in NO_LOADS:
                continue
            part = problem.condition_loads(cond).reshape(-1, 3).copy()
            part[np.abs(part) <= 1e-13 * np.abs(part).max(initial=0.0)] = 0.0  # round-off
            nodes = np.flatnonzero(np.any(part != 0.0, axis=1))
            if not len(nodes):
                continue
            out.write(f"** {cond.label}: {cond.kind} {cond.value}, its consistent nodal loads\n")
            out.write("*CLOAD\n")
            for node in nodes:
                for c in range(3):
                    if part[node, c] != 0.0:
                        out.write(f"{node + 1}, {c + 1}, {part[node, c]:.13g}\n")
        if buckling is not None:
            out.write("*OUTPUT, FIELD\n*NODE OUTPUT\nU\n*END STEP\n" if flavour == "abaqus"
                      else "*NODE FILE\nU\n*END STEP\n")  # fmt: skip
            return path
        if flavour == "abaqus":
            out.write("*OUTPUT, FIELD\n*NODE OUTPUT\nU, RF\n*ELEMENT OUTPUT\nS, E\n")
        else:
            out.write("*NODE FILE\nU, RF\n*EL FILE\nS, E\n")
        for _, name, _, _, _ in held:  # the reactions of each held set, summed
            out.write(f"*NODE PRINT, NSET={name}, TOTALS=ONLY\nRF\n")
        out.write("*END STEP\n")
    return path


def _expansion(material, reference: float) -> str:
    """The ``*EXPANSION`` of a material in the axes of the part (none: zero)."""
    a = material.part_expansion
    if a is None:
        a = np.zeros((3, 3))
    if np.allclose(a, a[0, 0] * np.eye(3), rtol=0.0, atol=1e-12 * max(np.abs(a).max(), 1e-300)):
        return f"*EXPANSION, ZERO={reference:.13g}\n{a[0, 0]:.13g}\n"
    values = (a[0, 0], a[1, 1], a[2, 2], a[0, 1], a[0, 2], a[1, 2])
    return (f"*EXPANSION, TYPE=ANISO, ZERO={reference:.13g}\n"
            + ", ".join(f"{v:.13g}" for v in values) + "\n")  # fmt: skip


def _isotropic(stiffness) -> tuple[float, float] | None:
    """Young's modulus and Poisson's ratio of an isotropic stiffness (Voigt order), or
    None."""
    from morphogen.homogenization.materials import isotropic_matrix, lame

    c = np.asarray(stiffness, dtype=float)
    s = np.linalg.inv(c)
    young, poisson = 1.0 / s[0, 0], -s[0, 1] / s[0, 0]
    if not (young > 0 and -1.0 < poisson < 0.5):
        return None
    iso = isotropic_matrix(*lame(young, poisson))
    if np.abs(c - iso).max() > ISOTROPIC * float(np.abs(c).max()):
        return None
    return float(young), float(poisson)


def write_calculix(path, source, *, modes: int | None = None,
                   buckling: int | None = None) -> Path:  # fmt: skip
    """The input file of the analysis of a structure for CalculiX (:func:`write_abaqus`)."""
    return write_abaqus(path, source, flavour="calculix", modes=modes, buckling=buckling)


# -- runs of CalculiX ------------------------------------------------------------------------------


@dataclass
class CalculixCheck:
    """The analysis of a structure run by CalculiX (:func:`solve_with_calculix`): the run,
    the files of ParaView, the fields of CalculiX at the nodes of the mesh (its
    ``displacement``, n x 3, and its ``stress``, n x 6 in morphoGen's Voigt order) and the
    reactions of its conditions (the sums of the ``.dat`` file, each component over the
    nodes whose degree of freedom the condition holds), against those of morphoGen on the
    same mesh: the largest displacement and nodal von Mises stress of each, the largest
    difference of the displacements (relative to the largest displacement of morphoGen)
    and of the nodal stresses (relative to its largest nodal von Mises stress)."""

    run: object = field(repr=False)
    files: dict = field(default_factory=dict)
    displacement: np.ndarray | None = field(default=None, repr=False)
    stress: np.ndarray | None = field(default=None, repr=False)
    max_displacement: float = float("nan")
    max_von_mises: float = float("nan")
    morphogen_max_displacement: float = float("nan")
    morphogen_max_von_mises: float = float("nan")
    displacement_difference: float = float("nan")
    stress_difference: float = float("nan")
    reactions: dict = field(default_factory=dict)
    morphogen_reactions: dict = field(default_factory=dict)

    def summary(self) -> dict:
        frd = self.run.frd
        program = " ".join(str(frd.header[k]) for k in ("PGM", "VERSION")
                           if frd is not None and frd.header.get(k))  # fmt: skip
        ours = {k: np.asarray(v).tolist() for k, v in self.morphogen_reactions.items()}
        return {
            "program": program,
            "time_s": self.run.time_s,
            "max_displacement": self.max_displacement,
            "max_von_mises": self.max_von_mises,
            "morphogen_max_displacement": self.morphogen_max_displacement,
            "morphogen_max_von_mises": self.morphogen_max_von_mises,
            "displacement_difference": self.displacement_difference,
            "stress_difference": self.stress_difference,
            "reactions": {k: np.asarray(v).tolist() for k, v in self.reactions.items()},
            "morphogen_reactions": ours,
            "warnings": list(self.run.warnings),
            "files": {k: str(v) for k, v in self.files.items()},
        }


def solve_with_calculix(source, directory, *, name: str = "structure", ccx=None,
                        threads: int | None = None, timeout: float | None = None,
                        paraview=True) -> CalculixCheck:  # fmt: skip
    """The analysis of a structure solved by CalculiX: its input deck written
    (:func:`write_calculix`, ``<name>.inp`` in ``directory``), run by ``ccx``
    (:func:`morphogen.io.calculix.run_calculix`), its results converted for ParaView
    (``<name>.vtu`` and ``<name>.pvd``) with the script that shows them
    (``<name>_paraview.py``, unless ``paraview`` is false; a mapping gives the options of
    :func:`~morphogen.io.calculix.write_paraview_script`: ``view``, ``field``...; the
    picture ``<name>.png`` and the frames ``<name>_animation.<k>.png`` by default), and,
    when ``source`` is a :class:`~morphogen.structures.problem.StructuralResult`,
    compared with it: the nodes of the deck are those of the mesh, so that the
    displacements agree to the six digits of the results file, and the stresses at the
    nodes to those of :meth:`~morphogen.structures.problem.StructuralResult.
    nodal_stresses`, extrapolated and averaged as CalculiX does."""
    from morphogen.io.calculix import (
        FRD_TO_VOIGT,
        frd_to_vtu,
        run_calculix,
        write_paraview_script,
    )

    problem = _problem(source)
    result = source if source is not problem else None
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    inp = write_calculix(directory / f"{name}.inp", problem)
    run = run_calculix(inp, ccx=ccx, threads=threads, timeout=timeout)
    files = dict(run.files)
    written = frd_to_vtu(run.frd, directory, name=name)
    files["vtu"], files["pvd"] = written[0], written[-1]
    if paraview:
        options = dict(paraview) if isinstance(paraview, dict) else {}
        options.setdefault("picture", directory / f"{name}.png")
        options.setdefault("animation", directory / f"{name}_animation.png")
        files["paraview"] = write_paraview_script(directory / f"{name}_paraview.py",
                                                  written[-1], **options)  # fmt: skip
    check = CalculixCheck(run=run, files=files)
    frd = run.frd
    n = problem.mesh.n_nodes
    rows = frd.rows(np.arange(1, n + 1))
    if np.any(rows < 0):
        raise RuntimeError(f"{files['frd']}: the nodes of the mesh are not all in the results")
    if "DISP" in frd.names():
        check.displacement = frd.field("DISP")[rows]
        check.max_displacement = float(np.nanmax(np.linalg.norm(check.displacement, axis=1)))
    if "STRESS" in frd.names():
        from morphogen.structures.material import von_mises

        check.stress = frd.field("STRESS")[rows][:, list(FRD_TO_VOIGT)]
        check.max_von_mises = float(np.nanmax(von_mises(check.stress)))
    sets = {name: (label, c) for label, name, c, _, _ in _held(problem)}
    for table in run.dat:
        held = sets.get(table.set.upper())
        if held and table.name.lower().startswith("total force") and table.values.size:
            label, c = held
            check.reactions.setdefault(label, np.zeros(3))[c] = table.values[-1, c]
    if result is not None:
        check.morphogen_max_displacement = result.max_displacement
        check.morphogen_max_von_mises = float(result.nodal_von_mises().max())
        check.morphogen_reactions = {k: np.asarray(v, dtype=float)
                                     for k, v in result.reactions.items()}  # fmt: skip
        if check.displacement is not None and result.max_displacement > 0:
            gap = np.abs(check.displacement - result.displacement).max()
            check.displacement_difference = float(gap / result.max_displacement)
        if check.stress is not None and check.morphogen_max_von_mises > 0:
            gap = np.abs(check.stress - result.nodal_stresses()).max()
            check.stress_difference = float(gap / check.morphogen_max_von_mises)
    return check


@dataclass
class CalculixModes:
    """The natural frequencies of a part computed by CalculiX (:func:`modes_with_calculix`):
    the run, the ``frequencies`` of CalculiX and those of morphoGen on the same mesh
    (``morphogen_frequencies``), and the largest of their relative differences."""

    run: object = field(repr=False)
    frequencies: np.ndarray
    morphogen_frequencies: np.ndarray

    @property
    def difference(self) -> float:
        gap = self.frequencies / self.morphogen_frequencies - 1.0
        return float(np.abs(gap).max())

    def summary(self) -> dict:
        return {
            "frequencies": self.frequencies.tolist(),
            "morphogen_frequencies": self.morphogen_frequencies.tolist(),
            "difference": self.difference,
            "time_s": self.run.time_s,
            "files": {k: str(v) for k, v in self.run.files.items()},
        }


def modes_with_calculix(modes, directory, *, name: str = "structure_modes", ccx=None,
                        threads: int | None = None,
                        timeout: float | None = None) -> CalculixModes:  # fmt: skip
    """The natural frequencies of a part solved by CalculiX too: ``modes`` a
    :class:`~morphogen.structures.vibration.Modes`, whose input deck (:func:`write_calculix`,
    ``<name>.inp`` in ``directory``) is run by ``ccx``, and its frequencies above those of the
    rigid motions compared with them."""
    from morphogen.io.calculix import read_frequencies, run_calculix

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    count = len(modes.frequencies)
    inp = write_calculix(directory / f"{name}.inp", modes.problem, modes=modes.rigid + count)
    run = run_calculix(inp, ccx=ccx, threads=threads, timeout=timeout)
    theirs = read_frequencies(run.files["dat"])[modes.rigid :]
    if len(theirs) < count:
        raise RuntimeError(f"{run.files['dat']}: {len(theirs)} frequencies of {count}")
    return CalculixModes(run=run, frequencies=theirs[:count],
                         morphogen_frequencies=np.asarray(modes.frequencies))  # fmt: skip


@dataclass
class CalculixBuckling:
    """The buckling factors of a part computed by CalculiX (:func:`buckling_with_calculix`):
    the run, the positive ``factors`` of CalculiX, lowest first, and those of morphoGen on the
    same mesh, without the turning of the forces at points (``morphogen_factors``), and the
    relative ``difference`` of the lowest."""

    run: object = field(repr=False)
    factors: np.ndarray
    morphogen_factors: np.ndarray

    @property
    def difference(self) -> float:
        return float(abs(self.factors[0] / self.morphogen_factors[0] - 1.0))

    def summary(self) -> dict:
        return {
            "factors": self.factors.tolist(),
            "morphogen_factors": self.morphogen_factors.tolist(),
            "difference": self.difference,
            "time_s": self.run.time_s,
            "files": {k: str(v) for k, v in self.run.files.items()},
        }


def buckling_with_calculix(buckling, directory, *, name: str = "structure_buckling", ccx=None,
                           timeout: float | None = None) -> CalculixBuckling:  # fmt: skip
    """The buckling factors of a part solved by CalculiX too: ``buckling`` a
    :class:`~morphogen.structures.buckling.Buckling` of the loads of its problem, with a positive
    factor among its own, whose input deck (:func:`write_calculix`, ``<name>.inp`` in
    ``directory``) is run by ``ccx`` on one thread (with several, CalculiX 2.21 gives wrong
    stresses in this step). The factors of morphoGen are computed again without the turning of
    the forces at points, which the nodal forces of the deck do not have, where there are any."""
    from morphogen.io.calculix import read_buckling_factors, run_calculix
    from morphogen.structures.buckling import _turnings, buckling_factors

    problem, directory = buckling.problem, Path(directory)
    if buckling.critical is None:
        raise ValueError("buckling: a positive factor to compare (more of them, or the loads "
                         "reversed)")  # fmt: skip
    directory.mkdir(parents=True, exist_ok=True)
    if buckling.turning and _turnings(problem, buckling.loads):
        buckling = buckling_factors(problem, len(buckling.factors), turning=False)
    own = np.sort(buckling.factors[buckling.factors > 0.0])
    inp = write_calculix(directory / f"{name}.inp", problem, buckling=len(own))
    run = run_calculix(inp, ccx=ccx, threads=1, timeout=timeout)
    theirs = read_buckling_factors(run.files["dat"])
    theirs = np.sort(theirs[theirs > 0.0])
    if not len(theirs):
        raise RuntimeError(f"{run.files['dat']}: no positive buckling factor")
    return CalculixBuckling(run=run, factors=theirs, morphogen_factors=own)


# -- Code_Aster ------------------------------------------------------------------------------------


def _aster_elasticity(material, k: int) -> tuple[str, bool]:
    """The keyword of ``DEFI_MATERIAU`` of a material, and whether it needs the axes of
    its cell (orthotropic)."""
    from morphogen.io.code_aster import _number

    c = np.asarray(material.stiffness, dtype=float)
    scale = float(np.abs(c).max())
    rho = "" if material.density is None else f", RHO={_number(material.density)}"
    s = np.linalg.inv(c)
    young, poisson = 1.0 / s[0, 0], -s[0, 1] / s[0, 0]
    from morphogen.homogenization.materials import isotropic_matrix, lame

    iso = isotropic_matrix(*lame(young, poisson)) if -1.0 < poisson < 0.5 else None
    if iso is not None and np.abs(c - iso).max() <= ISOTROPIC * scale:
        return f"ELAS=_F(E={_number(young)}, NU={_number(poisson)}{rho})", False
    coupling = np.concatenate([c[:3, 3:].ravel(), c[3:, 3:][~np.eye(3, dtype=bool)]])
    if np.abs(coupling).max() > ORTHOTROPIC * scale:
        raise ValueError(
            f"solid {k + 1}: Code_Aster's elasticity of 3D elements is orthotropic at most "
            "(ELAS_ORTH), and the stiffness of this cell couples normal and shear components "
            "in its axes: write the analysis for Abaqus or CalculiX (TYPE=ANISOTROPIC)"
        )
    e1, e2, e3 = 1 / s[0, 0], 1 / s[1, 1], 1 / s[2, 2]
    values = {"E_L": e1, "E_T": e2, "E_N": e3, "NU_LT": -s[1, 0] * e1, "NU_LN": -s[2, 0] * e1,
              "NU_TN": -s[2, 1] * e2, "G_LT": 1 / s[5, 5], "G_LN": 1 / s[4, 4],
              "G_TN": 1 / s[3, 3]}  # fmt: skip
    text = ", ".join(f"{key}={_number(v)}" for key, v in values.items())
    return f"ELAS_ORTH=_F({text}{rho})", True


def write_code_aster(directory, source, *, name: str = "structure", memory: float = 4096.0,
                     time_limit: float = 3600.0, threads: int = 1) -> list[Path]:  # fmt: skip
    """The files of the analysis of a structure for Code_Aster (see the module) in
    ``directory``: ``<name>.mail``, ``<name>.comm`` and ``<name>.export`` (``run_aster
    <name>.export``), with the parameters of the run (``memory`` in MB, ``time_limit`` in
    seconds, ``threads``); the files written."""
    from morphogen.io.code_aster import (
        AsterGroups,
        _call,
        _factors,
        _number,
        _tuple,
        write_aster_mesh,
    )
    from morphogen.orientations import matrix_to_euler

    if not re.fullmatch(r"[A-Za-z0-9_.-]+", name):
        raise ValueError(f"name: letters, digits, '_', '-' or '.', got {name!r}")
    problem = _problem(source)
    if getattr(problem, "temperature", None) is not None:
        raise ValueError("code_aster: the temperature of a part is not written (Abaqus and "
                         "CalculiX write it)")  # fmt: skip
    away = [c.label for c in problem.conditions if c.at is not None]
    if away:
        raise ValueError(f"code_aster: {', '.join(away)}: a mass carried or a force away from "
                         "its faces is not written (Abaqus and CalculiX write it)")  # fmt: skip
    mesh = problem.mesh
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    sections = problem.sections()
    keywords = [_aster_elasticity(m, k) for k, (_, _, _, m) in enumerate(sections)]
    solids = [group for group, _, _, _ in sections]
    faces, elements, nodes = {}, {}, {}
    for k, group in enumerate(solids):
        elements[group] = sections[k][2]
    start = mesh.n_elements
    names, surfaces = _names(problem, 22), {}
    for c in problem.conditions:
        if c.kind in ("pressure", "traction", "force") and c.where.point is None:
            mask = c.where.triangles(problem.cad)
            group = names[c.label]
            faces[group] = problem.cad.faces[mask]
            elements[group] = start + np.arange(int(mask.sum()))
            start += int(mask.sum())
            surfaces[c.label] = (group, mask)
    held = _held(problem, 22)
    for _, group, _, _, own in held:
        nodes[group] = own
    points = {}
    for c in problem.conditions:
        if c.kind == "force" and c.where.point is not None:
            group = names[c.label]
            nodes[group] = c.where.nodes(problem.cad)
            points[c.label] = group
    groups = AsterGroups(faces=faces, elements=elements, nodes=nodes)
    mesh_file = write_aster_mesh(directory / f"{name}.mail", mesh, groups=groups)
    comm = [
        f"# morphoGen {__version__}: the static analysis of a structure by Code_Aster",
        f"# lengths in {problem.cad.body.unit}; stresses in the units of the material",
        "DEBUT()",
        "",
    ]
    comm += _call("LIRE_MAILLAGE", "MESH", ['FORMAT="ASTER"', "UNITE=20"])
    comm += _call("AFFE_MODELE", "MODEL", [
        "MAILLAGE=MESH",
        f'AFFE=_F(GROUP_MA={_tuple(solids)}, PHENOMENE="MECANIQUE", MODELISATION="3D")',
    ])  # fmt: skip
    for k, (keyword, _) in enumerate(keywords):
        comm += _call("DEFI_MATERIAU", f"MAT_{k + 1}", [keyword])
    assign = [f'_F(GROUP_MA="{g}", MATER=MAT_{k + 1})' for k, g in enumerate(solids)]
    comm += _call("AFFE_MATERIAU", "MATS", ["MAILLAGE=MESH", f"AFFE={_factors(assign)}"])
    oriented = [k for k, (_, axes) in enumerate(keywords) if axes]
    if oriented:
        massif = []
        for k in oriented:
            euler = matrix_to_euler(sections[k][3].rotation)[0]
            massif.append(f'_F(GROUP_MA="{solids[k]}", ANGL_EULER={_tuple(euler)})')
        comm += _call("AFFE_CARA_ELEM", "CARA", ["MODELE=MODEL", f"MASSIF={_factors(massif)}"])
    comm.append("")
    loads = []
    if held:
        impo = []
        for _, group, comp, value, _ in held:
            impo.append(f'_F(GROUP_NO="{group}", D{"XYZ"[comp]}={_number(value)})')
        comm += _call("AFFE_CHAR_MECA", "HELD", ["MODELE=MODEL", f"DDL_IMPO={_factors(impo)}"])
        loads.append("HELD")
    for k, c in enumerate(problem.conditions):
        load = f"LOAD_{k + 1}"
        if c.kind == "pressure":
            group = surfaces[c.label][0]
            args = [f'PRES_REP=_F(GROUP_MA="{group}", PRES={_number(c.value)})']
        elif c.kind in ("traction", "force") and c.label in surfaces:
            group, mask = surfaces[c.label]
            t = np.asarray(c.value, dtype=float)
            if c.kind == "force":
                t = t / problem._area_of(mask)
            args = [f'FORCE_FACE=_F(GROUP_MA="{group}", FX={_number(t[0])}, '
                    f"FY={_number(t[1])}, FZ={_number(t[2])})"]  # fmt: skip
        elif c.kind == "force":
            group = points[c.label]
            v = np.asarray(c.value, dtype=float)
            args = [f'FORCE_NODALE=_F(GROUP_NO="{group}", FX={_number(v[0])}, '
                    f"FY={_number(v[1])}, FZ={_number(v[2])})"]  # fmt: skip
        elif c.kind == "gravity":
            g = np.asarray(c.value, dtype=float)
            size = float(np.linalg.norm(g))
            args = [f"PESANTEUR=_F(GRAVITE={_number(size)}, "
                    f"DIRECTION={_tuple(g / max(size, 1e-300))})"]  # fmt: skip
        elif c.kind == "centrifugal":
            args = [f"ROTATION=_F(VITESSE={_number(c.value['speed'])}, "
                    f"AXE={_tuple(c.value['axis'])}, "
                    f"CENTRE={_tuple(c.value['center'])})"]  # fmt: skip
        else:
            continue
        comm += [f"# {c.label}: {c.kind} {c.value}"]
        comm += _call("AFFE_CHAR_MECA", load, ["MODELE=MODEL", *args])
        loads.append(load)
    comm.append("")
    args = ["MODELE=MODEL", "CHAM_MATER=MATS"]
    if oriented:
        args.append("CARA_ELEM=CARA")
    args.append(f"EXCIT={_factors([f'_F(CHARGE={load})' for load in loads])}")
    comm += _call("MECA_STATIQUE", "RESU", args)
    comm += _call("CALC_CHAMP", "RESU", [
        "reuse=RESU", "RESULTAT=RESU", 'CONTRAINTE=("SIGM_ELNO", "SIGM_NOEU")',
        'CRITERES=("SIEQ_ELNO", "SIEQ_NOEU")', 'FORCE=("REAC_NODA",)',
    ])  # fmt: skip
    tables = {}
    unit = 81
    for _, group, _, _, _ in held:
        table = f"REAC_{len(tables) + 1}"
        comm += _call("POST_RELEVE_T", table, [
            f'ACTION=_F(INTITULE="{group}", GROUP_NO="{group}", RESULTAT=RESU, '
            'NOM_CHAM="REAC_NODA", RESULTANTE=("DX", "DY", "DZ"), OPERATION="EXTRACTION")',
        ])  # fmt: skip
        comm += _call("IMPR_TABLE", None, [f"TABLE={table}", f"UNITE={unit}",
                                           'FORMAT="TABLEAU"', 'FORMAT_R="E20.13"'])  # fmt: skip
        tables[group] = {"file": f"{name}_{group}.table", "unit": unit}
        unit += 1
    comm += _call("IMPR_RESU", None, [
        'FORMAT="MED"', "UNITE=80",
        'RESU=_F(RESULTAT=RESU, NOM_CHAM=("DEPL", "SIGM_NOEU", "SIEQ_NOEU", "REAC_NODA"))',
    ])  # fmt: skip
    comm.append("FIN()")
    comm_file = directory / f"{name}.comm"
    comm_file.write_text("\n".join(comm) + "\n", encoding="ascii", errors="replace")
    export = [
        f"P time_limit {time_limit:g}",
        f"P memory_limit {memory:g}",
        f"P ncpus {int(threads)}",
        "P mpi_nbcpu 1",
        f"F comm {comm_file.name} D 1",
        f"F mail {mesh_file.name} D 20",
        f"F mess {name}.mess R 6",
        f"F resu {name}.resu R 8",
        f"F rmed {name}.rmed R 80",
        *[f"F libr {t['file']} R {t['unit']}" for t in tables.values()],
    ]
    export_file = directory / f"{name}.export"
    export_file.write_text("\n".join(export) + "\n", encoding="ascii")
    manifest = {"morphogen": __version__, "name": name, "mesh": mesh_file.name,
                "conditions": [c.to_dict() for c in problem.conditions],
                "tables": tables}  # fmt: skip
    info = directory / f"{name}_aster.json"
    info.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return [mesh_file, comm_file, export_file, info]


__all__ = [
    "FIELD_FORMATS",
    "SOLVERS",
    "CalculixBuckling",
    "CalculixCheck",
    "CalculixModes",
    "buckling_with_calculix",
    "modes_with_calculix",
    "solve_with_calculix",
    "write_abaqus",
    "write_calculix",
    "write_code_aster",
    "write_fields",
]
