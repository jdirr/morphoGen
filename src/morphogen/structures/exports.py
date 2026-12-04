"""The results of a structure for ParaView, and its analysis for other codes.

**Fields** (:func:`write_fields`): the mesh and its fields as a VTK unstructured grid
(``.vtu``) or as XDMF (``.xdmf``, its arrays in raw binary files beside it): the
displacement of the nodes (point data) and, in each element, the macroscopic strain
(tensor components) and stress in morphoGen's Voigt order (11, 22, 33, 23, 31, 12), the
von Mises stress, the strain energy density and the solid (cell data); XDMF writes the
components of the strain and stress as scalars of their own (``stress_11``...).

**Abaqus and CalculiX** (:func:`write_abaqus`, :func:`write_calculix`): an input file of
the whole analysis: the nodes, the elements (``C3D4`` or ``C3D10``, the element sets
``SOLID_<k>`` of the solids), the material of each solid (``*ELASTIC,
TYPE=ANISOTROPIC``: the 21 constants of its stiffness in the axes of the part,
:func:`morphogen.io.meshes.abaqus_anisotropic`; ``*DENSITY``), the node sets and
surfaces of the conditions, the step (``*STATIC``), the prescribed displacements
(``*BOUNDARY``, a node set per condition and component) and the loads as the nodal forces
that morphoGen computed (``*CLOAD``: the same consistent loads of the pressures, tractions,
forces and gravity; the element-based surfaces ``<NAME>_SURF`` of the faces of the loads
are defined to replace them by distributed loads), and the outputs (displacements,
reactions, stresses and strains).

**Code_Aster** (:func:`write_code_aster`): the mesh (``.mail``, with the groups of the
solids, of the faces of the loads and of the nodes of the conditions), the command file
(``.comm``: ``ELAS`` of an isotropic stiffness, or ``ELAS_ORTH`` of the nine engineering
constants of an orthotropic one in the axes of the cell, which ``AFFE_CARA_ELEM``
(``MASSIF``, ``ANGL_EULER``: the Bunge angles of the cell) turns in the part; ``DDL_IMPO``,
``PRES_REP``, ``FORCE_FACE``, ``FORCE_NODALE`` and ``PESANTEUR``; ``MECA_STATIQUE``, the
stresses and their von Mises values at the nodes, the reactions summed over each held
group in a table, the fields in MED) and the export file of ``run_aster``. The elasticity
of Code_Aster's 3D elements is orthotropic at most: a cell whose stiffness couples normal
and shear components in its axes is refused (Abaqus and CalculiX take it).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import numpy as np

from morphogen._version import __version__

#: The formats of the fields
FIELD_FORMATS = ("vtu", "xdmf")
#: The codes of the inputs written
SOLVERS = ("abaqus", "calculix", "code_aster")
#: The tolerance of the couplings of a stiffness counted as orthotropic (relative to its
#: largest term), and of one counted as isotropic
ORTHOTROPIC = 1e-6
ISOTROPIC = 1e-6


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
    point = {"displacement": np.asarray(result.displacement, dtype=np.float64)}
    cell = {
        "strain": np.asarray(result.strain, dtype=np.float64),
        "stress": np.asarray(result.stress, dtype=np.float64),
        "von_mises": np.asarray(result.von_mises, dtype=np.float64),
        "energy": np.asarray(result.energy, dtype=np.float64),
        "solid": mesh.phase.astype(np.int32),
    }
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


def _held(problem) -> list[tuple[str, int, float, np.ndarray]]:
    """The prescribed displacements as (name, component, value, nodes): per condition and
    component, the nodes whose degree of freedom it holds last."""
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
                out.append((label, c, float(values[own[0]]), own // 3))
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


def write_abaqus(path, source, *, flavour: str = "abaqus") -> Path:
    """The input file of the analysis of a structure for Abaqus (``flavour="abaqus"``) or
    CalculiX (``"calculix"``; see the module): ``source`` a
    :class:`~morphogen.structures.problem.StructuralProblem` or its result."""
    from morphogen.io.meshes import abaqus_anisotropic

    if flavour not in ("abaqus", "calculix"):
        raise ValueError("flavour: abaqus or calculix")
    problem = _problem(source)
    mesh = problem.mesh
    path = Path(path)
    etype = "C3D4" if mesh.order == 1 else "C3D10"
    solids = problem.cad.body.solids
    with open(path, "w", encoding="ascii", errors="replace", newline="\n") as out:
        out.write("*HEADING\n")
        out.write(f"morphoGen {__version__}: {Path(problem.cad.body.source or '').name}, "
                  f"{mesh.n_elements} {etype} elements\n")  # fmt: skip
        out.write(f"** lengths in {problem.cad.body.unit}; stresses in the units of the "
                  "material, forces in their product\n")  # fmt: skip
        out.write("*NODE, NSET=ALL_NODES\n")
        ids = np.arange(1, mesh.n_nodes + 1)
        np.savetxt(out, np.column_stack([ids, mesh.nodes]), fmt=["%d"] + ["%.15g"] * 3,
                   delimiter=", ")  # fmt: skip
        out.write(f"*ELEMENT, TYPE={etype}, ELSET=ALL_ELEMENTS\n")
        rows = np.column_stack([np.arange(1, mesh.n_elements + 1), mesh.elements + 1])
        if rows.shape[1] <= 16:
            np.savetxt(out, rows, fmt="%d", delimiter=", ")
        for k in range(len(solids)):
            own = np.flatnonzero(mesh.phase == k)
            if len(own):
                out.write(f"*ELSET, ELSET=SOLID_{k + 1}\n")
                out.write(_lines(own + 1))
        for label, c, _, nodes in _held(problem):
            out.write(f"*NSET, NSET={_name(label)}_{'XYZ'[c]}\n")
            out.write(_lines(nodes + 1))
        for label, (elements, sides) in _surfaces(problem).items():
            name = _name(label, 70)
            for side in range(4):
                own = elements[sides == side]
                if len(own):
                    out.write(f"*ELSET, ELSET={name}_S{side + 1}\n")
                    out.write(_lines(np.unique(own) + 1))
            out.write(f"*SURFACE, NAME={name}_SURF, TYPE=ELEMENT\n")
            for side in range(4):
                if np.any(sides == side):
                    out.write(f"{name}_S{side + 1}, S{side + 1}\n")
        for k, (solid, material) in enumerate(zip(solids, problem.materials, strict=True)):
            out.write(f"** solid {k + 1}: {solid.name}; {material.name}\n")
            out.write(f"*MATERIAL, NAME=MATERIAL_{k + 1}\n")
            out.write("*ELASTIC, TYPE=ANISOTROPIC\n")
            constants = [f"{v:.12g}" for v in abaqus_anisotropic(material.part_stiffness)]
            for start in range(0, 21, 8):
                out.write(", ".join(constants[start : start + 8]) + "\n")
            if material.density is not None:
                out.write(f"*DENSITY\n{float(material.density):.12g}\n")
            out.write(f"*SOLID SECTION, ELSET=SOLID_{k + 1}, MATERIAL=MATERIAL_{k + 1}\n")
        out.write("*STEP\n*STATIC\n")
        held = _held(problem)
        if held:
            out.write("*BOUNDARY\n")
            for label, c, value, _ in held:
                out.write(f"{_name(label)}_{'XYZ'[c]}, {c + 1}, {c + 1}, {value:.15g}\n")
        for cond in problem.conditions:
            if cond.kind in ("fixed", "displacement"):
                continue
            part = problem.condition_loads(cond).reshape(-1, 3)
            nodes = np.flatnonzero(np.any(part != 0.0, axis=1))
            if not len(nodes):
                continue
            out.write(f"** {cond.label}: {cond.kind} {cond.value}, its consistent nodal loads\n")
            out.write("*CLOAD\n")
            for node in nodes:
                for c in range(3):
                    if part[node, c] != 0.0:
                        out.write(f"{node + 1}, {c + 1}, {part[node, c]:.15g}\n")
        if flavour == "abaqus":
            out.write("*OUTPUT, FIELD\n*NODE OUTPUT\nU, RF\n*ELEMENT OUTPUT\nS, E\n")
        else:
            out.write("*NODE FILE\nU, RF\n*EL FILE\nS, E\n")
        out.write("*END STEP\n")
    return path


def write_calculix(path, source) -> Path:
    """The input file of the analysis of a structure for CalculiX (:func:`write_abaqus`)."""
    return write_abaqus(path, source, flavour="calculix")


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
    mesh = problem.mesh
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    keywords = [_aster_elasticity(m, k) for k, m in enumerate(problem.materials)]
    solids = [f"SOLID_{k + 1}" for k in range(len(problem.materials))]
    faces, elements, nodes = {}, {}, {}
    for k, group in enumerate(solids):
        elements[group] = np.flatnonzero(mesh.phase == k)
    start = mesh.n_elements
    surfaces = {}
    for c in problem.conditions:
        if c.kind in ("pressure", "traction", "force") and c.where.point is None:
            mask = c.where.triangles(problem.cad)
            group = _name(c.label)
            faces[group] = problem.cad.faces[mask]
            elements[group] = start + np.arange(int(mask.sum()))
            start += int(mask.sum())
            surfaces[c.label] = (group, mask)
    held = _held(problem)
    for label, comp, _, own in held:
        nodes[f"{_name(label, 22)}_{'XYZ'[comp]}"] = own
    points = {}
    for c in problem.conditions:
        if c.kind == "force" and c.where.point is not None:
            group = _name(c.label)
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
            euler = matrix_to_euler(problem.materials[k].rotation)[0]
            massif.append(f'_F(GROUP_MA="{solids[k]}", ANGL_EULER={_tuple(euler)})')
        comm += _call("AFFE_CARA_ELEM", "CARA", ["MODELE=MODEL", f"MASSIF={_factors(massif)}"])
    comm.append("")
    loads = []
    if held:
        impo = []
        for label, comp, value, _ in held:
            group = f"{_name(label, 22)}_{'XYZ'[comp]}"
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
    for label, comp, _, _ in held:
        group = f"{_name(label, 22)}_{'XYZ'[comp]}"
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
    comm_file.write_text("\n".join(comm) + "\n", encoding="ascii")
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
    "write_abaqus",
    "write_calculix",
    "write_code_aster",
    "write_fields",
]
