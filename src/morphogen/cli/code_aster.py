"""``morphogen code-aster``: studies of Code_Aster."""

from __future__ import annotations

import json
from pathlib import Path

from morphogen._utils import to_jsonable
from morphogen.cli.samples import homogenization_sample, library_arguments, material_spec
from morphogen.cli.text import matrix_text, print_elastic, properties_table


def code_aster_options(p) -> None:
    p.add_argument(
        "action",
        choices=("export", "run", "read"),
        help="write the study, run it with Code_Aster, or read its results",
    )
    p.add_argument(
        "sample",
        help="export: a geometry (.json, meshed with --size) or a tetrahedral mesh (.vtu, "
        ".mesh); run, read: the directory of a study",
    )
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    library_arguments(p)
    p.add_argument("--size", type=float, help="element size of the conforming mesh (.json)")
    p.add_argument("--hausdorff", type=float, help="Hausdorff distance of the interface mesh")
    p.add_argument(
        "--order",
        type=int,
        choices=(1, 2),
        default=2,
        help="10-node tetrahedra (2, default) or 4-node ones (1)",
    )
    p.add_argument(
        "--mesh-phases",
        choices=("auto", "all", "solid", "matrix"),
        default="auto",
        help="the phases meshed: all but the voids (auto, default), all of them, phase 1 "
        "alone (solid) or phase 0 alone (matrix)",
    )
    p.add_argument("--periodic", action="store_true", help="a periodic mesh (.vtu, .mesh)")
    p.add_argument(
        "--physics",
        nargs="+",
        choices=("elastic", "thermal"),
        help="the properties (default: those that the materials have)",
    )
    p.add_argument(
        "--conditions",
        choices=("periodic", "kinematic"),
        help="boundary conditions (default: periodic for a periodic mesh)",
    )
    p.add_argument(
        "--format",
        dest="mesh_format",
        choices=("aster", "med"),
        default="aster",
        help="the mesh in Code_Aster's format (.mail) or in MED (needs h5py)",
    )
    p.add_argument("--fields", action="store_true", help="the results in MED as well")
    p.add_argument(
        "--name", help="export: the name of the files (default aster); read: the study to read"
    )
    p.add_argument("-o", "--output", help="export: directory; run, read: CSV table to append to")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(
        func=cmd_code_aster,
        voxels=None,
        cells="box",
        min_feature=None,
        array=None,
        mesh_method="auto",
    )


def cmd_code_aster(args) -> int:
    from morphogen import io
    from morphogen.homogenization import materials_from_config
    from morphogen.homogenization.postprocess import NOTATION, compliance, matrix_entries
    from morphogen.mesh.tetra import TetMesh

    if args.action == "export":
        materials = materials_from_config(material_spec(args))
        path = Path(args.sample)
        if path.suffix.lower() not in (".json", ".vtu", ".mesh"):
            raise ValueError(
                "a geometry (.json, meshed with --size) or a tetrahedral mesh (.vtu, .mesh): "
                "Code_Aster's studies are of conforming meshes"
            )
        mesh, _ = homogenization_sample(args, materials)
        if not isinstance(mesh, TetMesh):  # pragma: no cover - the suffixes above
            raise ValueError("a tetrahedral mesh")
        study = io.write_code_aster(
            args.output or f"{path.stem}_aster",
            mesh,
            materials,
            physics=args.physics,
            conditions=args.conditions,
            name=args.name or "aster",
            mesh_format=args.mesh_format,
            fields=args.fields,
        )
        if args.json:
            info = {"directory": str(study.directory), "name": study.name, "cases": study.cases}
            print(json.dumps(info, indent=2))
        else:
            print(
                f"Code_Aster study of {path.name} ({mesh.n_elements} tetrahedra) in "
                f"{study.directory}: loadings {', '.join(study.cases)}; run "
                f"run_aster {study.name}.export there"
            )
        return 0
    reader = io.run_code_aster if args.action == "run" else io.read_code_aster
    run = reader(args.sample, args.name)
    out = {
        "name": run.manifest["name"],
        "volume": run.manifest["volume"],
        "conditions": run.manifest["conditions"],
        "averages": {k: v.tolist() for k, v in run.averages.items()},
    }
    if run.stiffness is not None:
        out["stiffness"] = run.stiffness.tolist()
        out["compliance"] = compliance(run.stiffness).tolist()
        out["notation"] = NOTATION
    if run.conductivity is not None:
        out["conductivity"] = run.conductivity.tolist()
    out["properties"] = run.properties
    missing = sorted(set(run.manifest["cases"]) - set(run.averages))
    if missing:
        out["missing"] = missing
    if args.output:
        if run.stiffness is None and run.conductivity is None:
            raise ValueError("-o: a table of the apparent properties, which needs their tables")
        row = {"name": out["name"], "volume": out["volume"], **run.properties}
        if run.stiffness is not None:
            row.update(matrix_entries(run.stiffness, "C"))
            row.update(matrix_entries(out["compliance"], "S"))
        properties_table(args.output, row)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    with_results = sorted(run.averages) or "none"
    print(f"{out['name']}: loadings with results {with_results}"
          + (f", without {missing}" if missing else ""))  # fmt: skip
    if run.stiffness is not None:
        print("apparent", end=" ")
        print_elastic(run.stiffness, out["compliance"])
    if run.conductivity is not None:
        print("apparent conductivity:")
        print(matrix_text(run.conductivity))
    for key, value in run.properties.items():
        print(f"{key:>16s}: {value:.6g}")
    return 0
