"""Rigid tools pressed on a sample: ``compress`` and ``indent``."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.cli.samples import homogenization_sample, library_arguments, material_spec


def _contact_sample(args, materials):
    """The mesh of a test of contact (``morphogen compress``, ``morphogen indent``): a
    geometry (.json) meshed conformingly, or a tetrahedral mesh (.vtu, .mesh); its solid
    alone when phases are voids. The surfaces that touch are the faces of a mesh."""
    from morphogen.mesh.tetra import TetMesh

    if Path(args.sample).suffix.lower() not in (".json", ".vtu", ".mesh"):
        raise ValueError(
            "a geometry (.json, meshed with --size) or a tetrahedral mesh (.vtu, .mesh): the "
            "surfaces that touch are the faces of a mesh (morphogen mesh makes one of an image)"
        )
    mesh, _ = homogenization_sample(args, materials)
    if not isinstance(mesh, TetMesh):  # pragma: no cover - the suffixes above
        raise ValueError("a tetrahedral mesh")
    voids = {int(k) for k, m in materials.items() if m.void}
    phases = {int(k) for k in np.unique(mesh.phase)}
    if phases & voids:
        mesh = mesh.subset(sorted(phases - voids))
    missing = sorted(phases - voids - {int(k) for k in materials})
    if missing:
        raise ValueError(f"no material for the phases {missing} of the mesh")
    return mesh


def _contact_report(args, mesh, values: dict, rows: list, curve: str, lines: list) -> int:
    """The results of a test of contact: its curve (.csv), its report (``-o``, ``--json``)
    or its lines on the terminal."""
    from morphogen import pipeline

    target = Path(args.curve or curve)
    target.parent.mkdir(parents=True, exist_ok=True)
    pipeline.write_rows(target, rows)
    out = {
        "file": str(args.sample),
        "elements": mesh.n_elements,
        "nodes": mesh.n_nodes,
        "order": mesh.order,
        **values,
        "curve": str(target),
    }
    if args.output:
        Path(args.output).write_text(json.dumps(to_jsonable(out), indent=2) + "\n", "utf-8")
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(
        f"{args.sample}: {mesh.n_elements} tetrahedra ({mesh.order * 6 - 2}-node), "
        f"{mesh.n_nodes} nodes"
    )
    for line in lines:
        print(line)
    print(f"curve {target}")
    return 0


def _contact_options(p) -> None:
    """The options that the tests of contact share: the sample, the loading, the files."""
    p.add_argument(
        "sample",
        help="geometry (.json, meshed with --size) or tetrahedral mesh (.vtu, .mesh) of the "
        "sample; with void phases, its solid alone",
    )
    p.add_argument("--size", type=float, help="element size of the conforming mesh (.json)")
    p.add_argument("--hausdorff", type=float, help="Hausdorff distance of the interface mesh")
    p.add_argument(
        "--order", type=int, choices=(1, 2), default=2,
        help="elements of the conforming mesh: 10-node tetrahedra (2, default) or 4-node "
        "ones (1)",
    )  # fmt: skip
    p.add_argument(
        "--mesh-phases", choices=("auto", "all", "solid", "matrix"), default="auto",
        help="the phases meshed: all but the voids (auto, default), all of them, phase 1 "
        "alone (solid) or phase 0 alone (matrix)",
    )  # fmt: skip
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    library_arguments(p)
    p.add_argument("--axis", type=int, choices=(0, 1, 2), default=2,
                   help="the axis of the test (default 2: z)")  # fmt: skip
    p.add_argument("--friction", type=float, default=0.0,
                   help="Coulomb's coefficient of friction (default 0)")  # fmt: skip
    p.add_argument("--steps", type=int, default=20, help="steps of the loading (default 20)")
    p.add_argument("--small", action="store_true",
                   help="small strains (default: finite strains)")  # fmt: skip
    p.add_argument("--curve", help="file of the curve (.csv; default: <sample>_<test>.csv)")
    p.add_argument("--fields", help="write the deformed sample and the contact pressure "
                   "at the end of the loading to this file (.vtu)")  # fmt: skip
    p.add_argument("-o", "--output", help="write the results to this JSON file")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(voxels=None, periodic=False, cells="box", min_feature=None, array=None)


def compress_options(p) -> None:
    _contact_options(p)
    p.add_argument("--strain", type=float, required=True,
                   help="nominal strain at the end, negative: the approach of the platens over "
                   "the height of the sample (-0.2: compressed by 20 %%)")  # fmt: skip
    p.add_argument("--no-self-contact", action="store_true",
                   help="the surface of the sample does not press on itself (its walls go "
                   "through each other)")  # fmt: skip
    p.add_argument("--points", choices=("gauss", "nodes"), default="gauss",
                   help="the contact points of the faces of the sample: inside them (gauss, the "
                   "default), or at their nodes (nodes: a sample whose corners and edges meet "
                   "the platens, or its own walls, first)")  # fmt: skip
    p.set_defaults(func=cmd_compress)


def cmd_compress(args) -> int:
    from morphogen.contact import compression
    from morphogen.homogenization import materials_from_config

    materials = materials_from_config(material_spec(args))
    mesh = _contact_sample(args, materials)
    res = compression(
        mesh,
        materials,
        args.strain,
        axis=args.axis,
        friction=args.friction,
        self_contact=not args.no_self_contact,
        points=args.points,
        steps=args.steps,
        kinematics="small" if args.small else "finite",
    )
    fields = None
    if args.fields:
        fields = str(res.problem.write(args.fields, res.result))
    tangent = res.tangent()
    values = {
        "height": res.height,
        "section": res.section,
        "strain": float(res.strain[-1]),
        "stress": float(res.stress[-1]),
        "force": float(res.force[-1]),
        "modulus": res.modulus,
        "tangent_modulus": float(tangent[-1]),
        "area_fixed": float(res.area[-1, 0]),
        "area_moving": float(res.area[-1, 1]),
        "self_area": float(res.self_area[-1]),
        "friction": float(res.friction[-1]),
        "steps": len(res.strain) - 1,
        "iterations": int(np.sum(res.result.iterations)),
        "fields": fields,
    }
    lines = [
        f"compressed by {-100 * res.strain[-1]:.4g} % between two platens "
        f"(friction {args.friction:g}): nominal stress {res.stress[-1]:.6g}",
        f"apparent modulus {res.modulus:.6g} at the first step, {tangent[-1]:.6g} at the last",
        f"in contact: {res.area[-1, 0]:.6g} and {res.area[-1, 1]:.6g} with the platens, "
        f"{res.self_area[-1]:.6g} of the sample with itself",
    ]
    stem = Path(args.sample).stem
    return _contact_report(args, mesh, values, res.rows(), f"{stem}_compression.csv", lines)


def indent_options(p) -> None:
    _contact_options(p)
    p.add_argument("--depth", type=float, required=True, help="depth of the indentation")
    p.add_argument("--indenter", choices=("sphere", "cone"), default="sphere")
    p.add_argument("--radius", type=float, help="radius of the sphere")
    p.add_argument("--half-angle", type=float, default=70.3,
                   help="half-angle of the cone, degrees from its axis (default 70.3: the cone "
                   "of the area of the pyramids of Berkovich and Vickers)")  # fmt: skip
    p.add_argument("--point", type=float, nargs=2, metavar=("U", "V"),
                   help="where on the face (its two coordinates; default: its middle)")  # fmt: skip
    p.add_argument("--unload", action="store_true",
                   help="then withdraw the indenter in as many steps (the slope of the "
                   "unloading: Oliver and Pharr)")  # fmt: skip
    p.add_argument("--base", choices=("fixed", "smooth"), default="fixed",
                   help="the lower face of the sample: glued (default) or sliding")  # fmt: skip
    p.add_argument("--poisson", type=float,
                   help="Poisson's ratio of the sample, to read the modulus of a sphere with "
                   "the rigid base under the sample (a layer of finite thickness)")  # fmt: skip
    p.set_defaults(func=cmd_indent, steps=10)


def cmd_indent(args) -> int:
    from morphogen.contact import indentation
    from morphogen.homogenization import materials_from_config

    materials = materials_from_config(material_spec(args))
    mesh = _contact_sample(args, materials)
    res = indentation(
        mesh,
        materials,
        args.depth,
        indenter=args.indenter,
        radius=args.radius,
        half_angle=args.half_angle,
        point=args.point,
        axis=args.axis,
        friction=args.friction,
        steps=args.steps,
        unload=args.unload,
        base=args.base,
        kinematics="small" if args.small else "finite",
    )
    fields = None
    if args.fields:
        fields = str(res.problem.write(args.fields, res.result, step=len(res.depth) - 1))
    peak = int(np.argmax(res.depth))
    values = {
        "indenter": res.indenter,
        "depth": float(res.depth[peak]),
        "force": float(res.force[peak]),
        "area": float(res.area[peak]),
        "radius": float(res.radius[peak]),
        "pressure": float(res.pressure[peak]),
        "hardness": float(res.hardness[peak]),
        "modulus": float(res.modulus[peak]),
        "stiffness": res.stiffness,
        "unloading_modulus": res.unloading_modulus,
        "steps": len(res.depth) - 1,
        "iterations": int(np.sum(res.result.iterations)),
        "fields": fields,
    }
    lines = [
        f"{res.indenter} pressed to {res.depth[peak]:.6g}: force {res.force[peak]:.6g}, "
        f"contact of radius {res.radius[peak]:.6g}, mean pressure {res.hardness[peak]:.6g}",
        f"reduced modulus read from the force: {res.modulus[peak]:.6g} (a half-space)",
    ]
    if args.poisson is not None and res.indenter == "sphere":
        values["layer_modulus"] = float(res.layer_modulus(args.poisson)[peak])
        lines.append(
            f"with the base of the sample (a layer of thickness {res.thickness:.6g}): "
            f"{values['layer_modulus']:.6g}"
        )
    if res.unloading_modulus is not None:
        lines.append(f"from the slope of the unloading: {res.unloading_modulus:.6g}")
    stem = Path(args.sample).stem
    return _contact_report(args, mesh, values, res.rows(), f"{stem}_indentation.csv", lines)
