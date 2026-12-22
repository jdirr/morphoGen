"""``morphogen periodic``: the periodic element of a cell of any shape."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morphogen.cli.samples import homogenization_sample, library_arguments, material_spec
from morphogen.cli.text import matrix_text


def _periodic_sample(args, materials):
    """The mesh of one cell for the periodic element: a mesh (.vtu, .mesh), or a geometry
    (.json) meshed whole: the whole cells of a tessellation of coplanar germs in the
    plane (``--cells whole``), those of its germs repeated by the lattice of three
    ``--periods`` in space, the whole grains of a periodic tessellation in space, or the
    conforming mesh of its box."""
    from morphogen import io
    from morphogen.mesh.periodic import whole_cell_mesh
    from morphogen.mesh.triangles import planar_tessellation
    from morphogen.models.tessellation import Tessellation

    if Path(args.sample).suffix.lower() == ".json" and args.cells == "whole":
        micro = io.load_microstructure(args.sample)
        periods = _periods_option(args.periods)
        lattice = periods is not None and len(periods) == 3
        if (
            isinstance(micro, Tessellation)
            and micro.domain.periodic
            and (planar_tessellation(micro) or lattice)
        ):
            from morphogen.config import default_mesh

            size = args.size if args.size is not None else default_mesh(micro.domain).size
            return whole_cell_mesh(micro, periods, size=size, order=args.order,
                                   min_feature=args.min_feature)  # fmt: skip
    sample, _ = homogenization_sample(args, materials, plane=True)
    if not hasattr(sample, "elements"):
        raise ValueError("the periodic element needs a mesh (.vtu, .mesh) or a geometry (.json)")
    return sample


def _periods_option(text):
    """``--periods 'a11,a12;a21,a22'``: the periods of the lattice (rows)."""
    if text is None:
        return None
    try:
        return [[float(v) for v in row.split(",")] for row in text.split(";") if row.strip()]
    except ValueError:
        raise ValueError(f"--periods {text!r}: rows of numbers, e.g. '1,0;0.35,0.8'") from None


def periodic_options(p) -> None:
    p.add_argument(
        "sample",
        help="mesh (.vtu, .mesh: tetrahedra, or triangles of the plane) or geometry (.json: "
        "the whole grains of a periodic tessellation, the whole cells of coplanar germs in the "
        "plane, those of its germs repeated by an oblique lattice of space (--periods with "
        "three rows), or the conforming mesh of its box)",
    )
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    library_arguments(p)
    p.add_argument(
        "--physics",
        default="elastic",
        help="elastic (default), a transport phenomenon (thermal, electrical, dielectric, "
        "magnetic, diffusion) or a coupling (piezoelectric, piezomagnetic, "
        "magnetoelectroelastic, magnetoelectric, thermoelectric)",
    )
    p.add_argument(
        "--plane",
        choices=("strain", "stress", "generalized"),
        help="a mesh of the plane: plane strain (default), plane stress (the stresses across "
        "the plane vanish at each point) or generalized plane strain",
    )
    p.add_argument(
        "--periods",
        help="the periods of the lattice, rows separated by ';' ('1,0;0.35,0.8'); default: "
        "those recorded by the mesher, or the sides of the box of a periodic mesh. A periodic "
        "tessellation (.json) is meshed by the whole cells of its germs repeated by them "
        "(three rows in space: '1,0,0;0.5,0.87,0;0,0,1')",
    )
    p.add_argument(
        "--loading",
        nargs="+",
        help="loadings, each component a gradient (E11, G3...) or a flux (S11, D3...), the "
        "others free of flux, with the change of temperature dT ('tension: S11=100 dT=10')",
    )
    p.add_argument(
        "--bordered",
        action="store_true",
        help="solve the loadings with the bordered system (the macroscopic unknowns with the "
        "fluctuations) rather than with the condensed law",
    )
    p.add_argument(
        "--path",
        nargs="+",
        help="loading paths in small strains ('cycle: t=0,1,2 n=10 E11=0,0.01,0'), the "
        "materials of any behaviour (plasticity, crystals, MFront, bricks...)",
    )
    p.add_argument("--curves", default=".", help="folder of the curves of the paths (CSV)")
    p.add_argument("--temperature", type=float, default=300.0,
                   help="the mean temperature of a thermoelectric law (K)")  # fmt: skip
    p.add_argument("--solver", choices=("auto", "direct", "amg", "cg"), default="auto")
    p.add_argument("--tol", type=float, default=1e-8, help="tolerance of the iterative solvers")
    p.add_argument("--size", type=float, help="element size of the mesh of a geometry")
    p.add_argument("--order", type=int, choices=(1, 2), default=2,
                   help="elements of the mesh of a geometry: 2 (default) or 1")  # fmt: skip
    p.add_argument("--cells", choices=("whole", "box"), default="whole",
                   help="periodic tessellations: their whole grains (default), or the "
                   "grains cut by the faces of the box")  # fmt: skip
    p.add_argument("--min-feature", type=float,
                   help="tessellations: the edges of the cells shorter than this collapsed "
                   "(default size / 4; 0 keeps the exact cells)")  # fmt: skip
    p.add_argument("--hausdorff", type=float, help="Hausdorff distance of the interface mesh")
    p.add_argument("--mesh-method", choices=("auto", "exact", "grid"), default="auto")
    p.add_argument("--mesh-phases", choices=("auto", "all", "solid", "matrix"), default="auto",
                   help="the phases meshed: all but the voids (auto, default), all of them, "
                   "phase 1 alone (solid) or phase 0 alone (matrix)")  # fmt: skip
    p.add_argument("--periodic", action="store_true",
                   help="a periodic mesh of a box (.vtu, .mesh)")  # fmt: skip
    p.add_argument("--save-mesh", help="write the mesh of the cell (.vtu, .mesh, .inp...)")
    p.add_argument("--links", help="write the links of the nodes, the MPC (CSV)")
    p.add_argument("--equations", help="write the periodic equations of Abaqus/CalculiX (.inp)")
    p.add_argument("-o", "--output", help="write the results to this JSON file")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_periodic, voxels=None, array=None, z=None)


def cmd_periodic(args) -> int:
    from morphogen import io, pipeline
    from morphogen.homogenization import materials_from_config
    from morphogen.homogenization.periodic_element import PeriodicElement

    materials = materials_from_config(material_spec(args))
    mesh = _periodic_sample(args, materials)
    if args.save_mesh:
        io.save_mesh(mesh, args.save_mesh)
    el = PeriodicElement(mesh, materials, args.physics, plane=args.plane,
                         periods=_periods_option(args.periods), temperature=args.temperature,
                         solver=args.solver, tol=args.tol)  # fmt: skip
    law = el.effective()
    kind = "tetrahedra" if mesh.nodes.shape[1] == 3 else "triangles of the plane"
    out = {"file": str(args.sample), "elements": int(mesh.n_elements), "nodes": int(mesh.n_nodes),
           "order": int(mesh.order), "periods": el.periods.tolist(), "volume": el.volume,
           "links": len(el.links), "link_classes": el.links.classes(), "law": law.to_dict(),
           "loadings": {}, "paths": {}}  # fmt: skip
    periods = " ".join("(" + ", ".join(f"{v:.6g}" for v in row) + ")" for row in el.periods)
    lines = [
        f"{args.sample}: {mesh.n_elements} {kind} ({mesh.elements.shape[1]}-node), "
        f"{mesh.n_nodes} nodes; {len(el.links)} links in {el.links.classes()} classes",
        f"periods: {periods}, cell measure {el.volume:.6g}",
        f"effective law of the {law.physics} problem"
        + (f" (plane {law.plane})" if law.plane else "")
        + f", {' '.join(law.names)} -> {' '.join(law.duals)}:",
        matrix_text(law.matrix),
    ]
    expansion = law.tensors().get("thermal_expansion") if np.any(law.eigen) else None
    if expansion is not None:
        pairs = zip(law.names, expansion, strict=True)
        lines.append("thermal expansion: " + "  ".join(f"{n} {v:.6g}" for n, v in pairs))
    for k, text in enumerate(args.loading or []):
        name, sep, rest = text.partition(":")
        name, rest = (name.strip(), rest) if sep else (f"loading{k + 1}", text)
        sol = el.solve(rest, bordered=args.bordered)
        out["loadings"][name] = sol.to_dict()
        values = sol.components()
        lines.append(f"{name}: " + "  ".join(f"{n}={values[n]:.6g}" for n in values))
    for k, text in enumerate(args.path or []):
        name, sep, rest = text.partition(":")
        name, rest = (name.strip(), rest) if sep else (f"path{k + 1}", text)
        res = el.path(rest, name=name)
        folder = Path(args.curves)
        folder.mkdir(parents=True, exist_ok=True)
        target = folder / f"{Path(args.sample).stem}_{name}.csv"
        pipeline.write_rows(target, res.rows())
        out["paths"][name] = {**res.components(), "steps": res.n_steps, "curve": str(target)}
        newton = int(res.info["newton"])
        lines.append(f"{name}: {res.n_steps} steps, {newton} Newton iteration"
                     f"{'' if newton == 1 else 's'} -> {target}")  # fmt: skip
    if args.periods and (args.links or args.equations):  # the links by the periods given
        import dataclasses

        mesh = dataclasses.replace(mesh, metadata={**mesh.metadata, "periods": out["periods"]})
    if args.links:
        io.write_periodic_pairs(args.links, mesh)
        lines.append(f"links of the nodes -> {args.links}")
    if args.equations:
        io.write_periodic_equations(args.equations, mesh)
        lines.append(f"equations of Abaqus/CalculiX -> {args.equations}")
    if args.output:
        Path(args.output).write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(json.dumps(out, indent=2) if args.json else "\n".join(lines))
    return 0
