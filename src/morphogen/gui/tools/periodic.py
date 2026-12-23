"""The periodic element in the interface: the mesh of one cell of a morphology of the
workspace (its box, the whole grains of a periodic tessellation, or the whole cells of its
germs repeated by an oblique lattice), its nodes linked to their translates by the periods
of its lattice, its effective law and its response to a loading with some components in
strain and the others in stress."""

from __future__ import annotations

import numpy as np

from morphogen.gui.tools import Field, elastic_tables, given, tool
from morphogen.gui.tools._mechanics import BEHAVIOURS_FIELD, CRYSTALS, _elastic, _extra


@tool(
    "periodic_element",
    "mechanics",
    "Periodic element",
    "The periodic element of the mesh of one cell of a morphology: each node of its "
    "boundary tied to its translates by the periods of the lattice (the multi-point "
    "constraints u(x + n a) - u(x) = E n a), the macroscopic strains or their dual "
    "stresses the degrees of freedom of the element. The cell is the box of the morphology, "
    "or the whole grains of a periodic tessellation (a raspberry, whose boundary follows "
    "the grain boundaries), its germs repeated by its box or by an oblique lattice, in "
    "space or in its plane (plane strain, plane stress, generalized plane strain); "
    "crystals turned by the orientations of the grains. The "
    "effective stiffness (exactly condensed) and thermal expansion, the response to a "
    "loading with some components in strain and the others in stress (the others free), "
    "and the links of the nodes written for other codes (CSV, the equations of Abaqus and "
    "CalculiX).",
    [
        Field("source", "item", label="morphology", required=True),
        Field(
            "materials",
            "materials",
            of="source",
            doc="isotropic elastic constants of the phases, or voids",
        ),
        Field(
            "expansions",
            "floats",
            label="thermal expansions of the phases",
            doc="one per phase, in the order of the materials (blank: none)",
        ),
        Field("crystal", "choice", "none", label="crystals", choices=CRYSTALS),
        Field(
            "constants",
            "floats",
            [1.684, 1.214, 0.754],
            label="elastic constants of the crystal",
            unit="stress",
            when={"crystal": ["cubic", "hexagonal"]},
            doc="in its axes, its grains turned by their orientations (the default: copper, "
            "in units of 100 GPa)",
        ),
        Field(
            "crystal_phase",
            "int",
            label="phase of the crystals",
            when={"crystal": ["cubic", "hexagonal"]},
            doc="blank: the first phase of the mesh that is not a void",
        ),
        BEHAVIOURS_FIELD,
        Field(
            "cell",
            "choice",
            "whole",
            choices=(
                ("whole", "the whole grains of a periodic tessellation (otherwise its box)"),
                ("box", "the box of the morphology"),
            ),
        ),
        Field(
            "periods",
            "str",
            "",
            label="periods of an oblique lattice",
            when={"cell": ["whole"]},
            doc="the germs of the tessellation repeated by another lattice than its box: its "
            "periods, rows separated by ';' (three in space, '1,0,0; 0.5,0.866,0; 0,0,1'; two "
            "in its plane, '1,0; 0.5,0.866'); blank: the sides of the box",
        ),
        Field(
            "space",
            "choice",
            "volume",
            label="elements",
            choices=(
                ("volume", "tetrahedra of its volume"),
                ("strain", "triangles of its plane: plane strain"),
                ("stress", "triangles of its plane: plane stress"),
                ("generalized", "triangles of its plane: generalized plane strain"),
            ),
        ),
        Field(
            "element_size",
            "float",
            unit="length",
            doc="largest edge of the elements (blank: 1/8 of the edge of the domain, 1/16 "
            "in the plane)",
        ),
        Field(
            "order",
            "choice",
            "2",
            choices=(("2", "quadratic (curved along the interfaces)"), ("1", "linear")),
        ),
        Field(
            "loading",
            "str",
            "S11=0.01",
            doc="components of the strain (E11, E22, E33, E23, E31, E12) or of the stress "
            "(S11...), the others free of stress; dT the change of temperature "
            "('E11=0.001 S22=0', 'S12=0.01', 'dT=100')",
        ),
    ],
    order=6.2,
    menu="Linear elasticity",
)
def periodic_element(p: dict, ctx) -> dict:
    from morphogen import io
    from morphogen.config import MeshSpec
    from morphogen.homogenization.materials import materials_from_config
    from morphogen.homogenization.periodic_element import PeriodicElement
    from morphogen.models.tessellation import Tessellation
    from morphogen.viz.figures import mesh_figure

    source = p["source"]
    micro = source["micro"]
    elastic = _elastic(source, p.get("materials"))
    expansions = p.get("expansions") or []
    if expansions and len(expansions) != len(elastic):
        raise ValueError(f"thermal expansions of the phases: one per phase ({len(elastic)})")
    crystal = p["crystal"]
    if crystal != "none":
        constants = [float(c) for c in p.get("constants") or []]
        if len(constants) != (3 if crystal == "cubic" else 5):
            raise ValueError("elastic constants of the crystal: C11, C12, C44 (cubic) or C11, "
                             "C12, C13, C33, C44 (hexagonal)")  # fmt: skip
    extra = _extra(p)
    voids = {k for k, m in {**elastic, **extra}.items() if m == "void"}
    plane = None if p["space"] == "volume" else p["space"]
    whole = (p["cell"] == "whole" and isinstance(micro, Tessellation)
             and bool(micro.domain.periodic))  # fmt: skip
    if p["cell"] == "whole" and not whole:
        ctx.progress(0.02, "not a periodic tessellation: the box of the morphology")
    periods = _periods(p.get("periods"), 3 if plane is None else 2) if whole else None
    ctx.progress(0.05, "mesh of the cell")
    order = int(p["order"])
    if plane is None:
        from morphogen.mesh.conforming import conforming_mesh
        from morphogen.mesh.periodic import whole_cell_mesh

        edge = float(np.max(micro.domain.lengths))
        size = given(p, "element_size", edge / 8)
        if not edge / 200 <= size <= edge:
            raise ValueError(f"element size: between {edge / 200:g} and {edge:g}")
        if periods is not None:  # the whole cells of the germs repeated by the lattice
            mesh = whole_cell_mesh(micro, periods, size=size, order=order)
        else:
            spec = MeshSpec(size=size, order=order, cells="whole" if whole else "box")
            mesh = conforming_mesh(micro, **spec.kwargs(voids, micro))
    else:
        from morphogen.mesh.periodic import whole_cell_mesh
        from morphogen.mesh.triangles import planar_tessellation, plane_mesh

        edge = float(np.max(micro.domain.lengths[:2]))
        size = given(p, "element_size", edge / 16)
        if not edge / 400 <= size <= edge:
            raise ValueError(f"element size: between {edge / 400:g} and {edge:g}")
        if whole and planar_tessellation(micro):
            mesh = whole_cell_mesh(micro, periods, size=size, order=order)
        elif periods is not None:
            raise ValueError("periods of an oblique lattice: a tessellation of coplanar germs "
                             "in its plane")  # fmt: skip
        else:
            spec = MeshSpec(size=size, order=order)
            mesh = plane_mesh(micro, **spec.plane_kwargs(voids, micro))
    # the materials; the crystal: the first phase of the mesh that is not a void
    present = [int(k) for k in np.unique(mesh.phase)]
    phase = p.get("crystal_phase")
    if crystal != "none" and phase is None:
        phase = next((k for k in present if k not in voids), None)
    if phase is not None and elastic.get(phase, "void") == "void":
        raise ValueError(f"phase of the crystals: phase {phase} is a void or no phase")
    configs: dict = {}
    for index, (k, m) in enumerate(elastic.items()):
        if m == "void":
            configs[k] = "void"
            continue
        spec = {crystal: constants} if crystal != "none" and k == phase else dict(m)
        if expansions:
            spec["expansion"] = float(expansions[index])
        configs[k] = spec
    configs.update(extra)
    materials = materials_from_config(configs)
    ctx.progress(0.4, "the effective law")
    el = PeriodicElement(mesh, materials, plane=plane)
    law = el.effective()
    elastic_tables(ctx, law.matrix, "(periodic element)")
    tensors = law.tensors()
    if np.any(law.eigen) and "thermal_expansion" in tensors:
        ctx.table([{"component": n, "thermal expansion": float(v)}
                   for n, v in zip(law.names, tensors["thermal_expansion"], strict=True)],
                  "thermal_expansion", "effective thermal expansion (per degree)")  # fmt: skip
    ctx.progress(0.7, "the loading")
    sol = el.solve(p["loading"])
    names = list(sol.names)
    rows = []
    for i, name in enumerate(names):
        row = {"component": name[1:], "strain": float(sol.gradient[i]),
               "stress": float(sol.flux[i])}  # fmt: skip
        for k, v in sol.phases.items():
            row[f"stress of phase {k}"] = float(v["flux"][i])
        rows.append(row)
    ctx.table(rows, "response", f"the response to {p['loading']} (the cell and its phases)")
    try:  # the multi-point constraints for other codes
        io.write_periodic_pairs(ctx.path("links.csv"), el.mesh)
        io.write_periodic_equations(ctx.path("equations.inp"), el.mesh)
    except (ValueError, TypeError) as exc:
        ctx.progress(0.9, f"links not written: {exc}")
    io.save_mesh(el.mesh, ctx.path("cell.vtu"))
    what = "box" if not whole else "whole grains" if periods is None else "whole cells"
    title = f"the mesh of the cell ({what}, {len(el.links)} links)"
    ctx.figure(mesh_figure(el.mesh, title=title), "cell", title)
    values = {
        "elements": int(el.mesh.n_elements),
        "nodes": int(el.mesh.n_nodes),
        "links": len(el.links),
        "link classes": el.links.classes(),
    }
    values.update({k: float(v) for k, v in sol.components().items()})
    return {"values": values}


def _periods(text, dim: int):
    """The periods of the field (rows separated by ';'), ``dim`` of them; None if blank."""
    if not text or not str(text).strip():
        return None
    try:
        rows = [[float(v) for v in row.split(",")] for row in str(text).split(";") if row.strip()]
    except ValueError:
        raise ValueError(f"periods of an oblique lattice: rows of numbers, not {text!r}") from None
    if len(rows) != dim or any(len(row) != dim for row in rows):
        where = "in space" if dim == 3 else "in its plane"
        raise ValueError(f"periods of an oblique lattice: {dim} rows of {dim} numbers {where}")
    return rows
