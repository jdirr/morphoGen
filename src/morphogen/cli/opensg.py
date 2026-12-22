"""``morphogen opensg``: structure genomes of OpenSG."""

from __future__ import annotations

import json
from pathlib import Path

from morphogen._utils import to_jsonable
from morphogen.cli.samples import (
    homogenization_sample,
    material_arguments,
    material_spec,
    sample_arguments,
)
from morphogen.cli.text import matrix_text


def opensg_options(p) -> None:
    p.add_argument(
        "action",
        choices=("export", "run", "read"),
        help="write the structure genome, run it with OpenSG, or read its results",
    )
    p.add_argument(
        "sample",
        help="export: a geometry (.json, meshed with --size) or a mesh (.vtu, .mesh) of "
        "tetrahedra or of triangles of the plane; run: the structure genome (.yaml); read: its "
        "results (.out, or the .yaml beside them)",
    )
    material_arguments(p)
    sample_arguments(
        p,
        "size",
        "hausdorff",
        "order",
        "mesh_phases",
        "periodic",
        texts={"order": "10-node tetrahedra or 6-node triangles (2, default), or linear (1)"},
        cells="box",
    )
    p.add_argument(
        "--model",
        choices=("solid", "plate", "beam"),
        default="solid",
        help="the macro model: a solid (default), a plate normal to z (to y in the "
        "plane), a beam along --axis (across the plane)",
    )
    p.add_argument(
        "--refined", action="store_true", help="the Reissner-Mindlin plate or the Timoshenko beam"
    )
    p.add_argument(
        "--axis",
        type=int,
        choices=(0, 1, 2),
        default=2,
        help="the axis of a beam of tetrahedra (default 2: z)",
    )
    p.add_argument(
        "--aperiodic",
        action="store_true",
        help="a beam segment solved with its end sections as boundaries",
    )
    p.add_argument("--timeout", type=float, help="run: seconds before OpenSG is stopped")
    p.add_argument("--name", help="export: the name of the file (default: the stem of the sample)")
    p.add_argument("-o", "--output", help="export: the directory of the structure genome")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_opensg)


def cmd_opensg(args) -> int:
    from morphogen.homogenization import materials_from_config
    from morphogen.io.opensg import read_opensg_output, run_opensg, write_opensg
    from morphogen.mesh.tetra import TetMesh
    from morphogen.mesh.triangles import TriMesh

    path = Path(args.sample)
    if args.action == "export":
        materials = materials_from_config(material_spec(args))
        if path.suffix.lower() not in (".json", ".vtu", ".mesh"):
            raise ValueError(
                "a geometry (.json, meshed with --size) or a mesh (.vtu, .mesh) of tetrahedra or "
                "of triangles of the plane: OpenSG's structure genomes are meshes"
            )
        mesh, _ = homogenization_sample(args, materials, plane=True)
        if not isinstance(mesh, (TetMesh, TriMesh)):  # pragma: no cover - the suffixes above
            raise ValueError("a mesh of tetrahedra or of triangles")
        target = Path(args.output or ".") / f"{args.name or path.stem}.yaml"
        written = write_opensg(target, mesh, materials, model=args.model, refined=args.refined,
                               axis=args.axis, aperiodic=args.aperiodic)  # fmt: skip
        print(f"OpenSG structure genome of {path.name} ({mesh.n_elements} elements, the "
              f"{args.model} model{', refined' if args.refined else ''}): {written}; run "
              f"opensg {written.name} there")  # fmt: skip
        return 0
    if args.action == "run":
        out = run_opensg(path, timeout=args.timeout)
    else:
        results = path if path.suffix.lower() == ".out" else path.with_suffix(".out")
        out = read_opensg_output(results)
    result = {
        "model": out.model, "law": out.law, "stiffness": out.stiffness,
        "compliance": out.compliance, "engineering": out.engineering,
        "expansion": out.expansion, "conductivity": out.conductivity,
        "thermal_resultants": out.thermal_resultants, "thermal_strains": out.thermal_strains,
        "mass": out.mass, "density": out.density, "values": out.values, "seconds": out.seconds,
    }  # fmt: skip
    if args.json:
        print(json.dumps(to_jsonable({k: v for k, v in result.items() if v is not None}),
                         indent=2))  # fmt: skip
        return 0
    print(f"OpenSG, {out.model} model: {out.law or 'conduction'}")
    for key in ("stiffness", "conductivity", "mass"):
        if result[key] is not None:
            print(f"{key}:")
            print(matrix_text(result[key]))
    for key in ("expansion", "thermal_resultants", "thermal_strains"):
        if result[key] is not None:
            print(f"{key}: " + " ".join(f"{v:.6g}" for v in result[key]))
    for key, value in {**out.engineering, **out.values}.items():
        print(f"{key:>32s}: {value:.6g}")
    return 0
