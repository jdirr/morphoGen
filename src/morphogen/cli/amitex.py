"""``morphogen amitex``: runs of AMITEX_FFTP."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import yaml

from morphogen.cli.samples import library_arguments, material_spec
from morphogen.cli.text import print_elastic


def _amitex_export(args) -> int:
    from morphogen import io
    from morphogen.homogenization import Loading, LoadingPath, materials_from_config
    from morphogen.homogenization.materials import any_oriented

    materials = materials_from_config(material_spec(args))
    path = Path(args.target)
    grains = {}
    if path.suffix.lower() == ".json":
        if args.voxels is None:
            raise ValueError("--voxels N: the voxels of the image of the geometry")
        micro = io.load_microstructure(path)
        image = micro.voxelize(args.voxels)
        orientations = getattr(micro, "orientations", None)
        if orientations is not None and any_oriented(materials):
            grains = {"grains": micro.labels(grid=image.grid()).data,
                      "orientations": orientations}  # fmt: skip
    else:
        image = io.load_image(path, name=args.array)
    loadings = {}
    for k, text in enumerate(args.loading or []):
        name, sep, rest = text.partition(":")
        name, rest = (name.strip(), rest) if sep else (f"loading{k + 1}", text)
        loadings[name] = Loading.parse(rest)
    paths = {}
    if args.paths:
        loaded = yaml.safe_load(Path(args.paths).read_text(encoding="utf-8"))
        loaded = loaded.get("paths", loaded) if isinstance(loaded, dict) else None
        if not isinstance(loaded, dict):
            raise ValueError("--paths: a YAML/JSON file mapping names to loading paths")
        paths.update({str(k): LoadingPath.from_spec(v) for k, v in loaded.items()})
    for k, text in enumerate(args.path or []):
        name, sep, rest = text.partition(":")
        name, rest = (name.strip(), rest) if sep else (f"path{k + 1}", text)
        paths[name] = LoadingPath.parse(rest)
    stiffness = True if args.stiffness else None
    export = io.write_amitex(
        args.output or f"{path.stem}_amitex",
        image,
        materials,
        loadings=loadings,
        paths=paths,
        stiffness=stiffness,
        name=args.name or path.stem,
        fields=args.fields,
        tolerance=args.tol,
        processes=args.processes,
        library=args.library or "",
        elastic_only=args.elastic_only,
        kinematics=args.kinematics,
        **grains,
    )
    if args.json:
        print(json.dumps({"directory": str(export.directory), "name": export.name,
                          "runs": export.runs}, indent=2))  # fmt: skip
    else:
        print(f"AMITEX runs of {path.name} ({image.shape} voxels) in {export.directory}: "
              f"{', '.join(export.runs)}; run {export.name}_run.sh there")  # fmt: skip
    return 0


def _amitex_read(args) -> int:
    from morphogen import io
    from morphogen.homogenization.postprocess import NOTATION, compliance, matrix_entries

    run = io.read_amitex_run(args.target, args.name)
    out = {"name": run.manifest["name"], "volume": run.manifest["volume"], "runs": {}}
    for key, res in run.results.items():
        out["runs"][key] = {
            "times": res.times.tolist(),
            "stress": res.stress.tolist(),
            "strain": res.strain.tolist(),
        }
    if run.stiffness is not None:
        out["stiffness"] = run.stiffness.tolist()
        out["compliance"] = compliance(run.stiffness).tolist()
        out["notation"] = NOTATION
        out["properties"] = run.properties
    missing = sorted(set(run.manifest["runs"]) - set(run.results))
    if missing:
        out["missing"] = missing
    if args.output:
        if run.stiffness is None:
            raise ValueError("-o: a table of the apparent stiffness, which needs its run")
        row = {"name": out["name"], "volume": out["volume"], **run.properties}
        row.update(matrix_entries(run.stiffness, "C"))
        row.update(matrix_entries(out["compliance"], "S"))
        target = Path(args.output)
        new = not target.exists()
        with open(target, "a", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row))
            if new:
                writer.writeheader()
            writer.writerow(row)
    if args.json:
        print(json.dumps(out, indent=2))
        return 0
    print(f"{out['name']}: runs with results {sorted(run.results) or 'none'}"
          + (f", without {missing}" if missing else ""))  # fmt: skip
    if run.stiffness is not None:
        print("apparent", end=" ")
        print_elastic(run.stiffness, out["compliance"])
        for key, value in run.properties.items():
            print(f"{key:>16s}: {value:.6g}")
    return 0


def amitex_options(p) -> None:
    p.add_argument("action", choices=("export", "read"), help="write the inputs, or read results")
    p.add_argument(
        "target", help="export: an image, or a geometry (.json) with --voxels; read: the "
        "directory of an export"
    )  # fmt: skip
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    library_arguments(p)
    p.add_argument("--voxels", type=int, help="voxels along the longest edge of a geometry")
    p.add_argument("--array", help="array of the image file")
    p.add_argument("--loading", nargs="+", help="named macroscopic loadings ('tension: S11=1')")
    p.add_argument("--path", nargs="+", help="loading paths, as for morphogen homogenize")
    p.add_argument("--paths", help="YAML/JSON file of loading paths")
    p.add_argument(
        "--stiffness",
        action="store_true",
        help="also the six unit strains of the stiffness (default without loadings)",
    )
    p.add_argument("--fields", action="store_true", help="stress and strain fields of the runs")
    p.add_argument("--tol", type=float, help="convergence criterion of AMITEX (default 1e-4)")
    p.add_argument("--processes", type=int, default=4, help="MPI processes of the script")
    p.add_argument("--library", help="path of libUmatAmitex.so (default: through AMITEX_PATH)")
    p.add_argument(
        "--elastic-only",
        action="store_true",
        help="export the elasticity of the nonlinear materials (default: their MFront laws)",
    )
    p.add_argument("--kinematics", choices=("small", "finite"), default="small",
                   help="finite: paths in finite strains, every phase an MFront law")  # fmt: skip
    p.add_argument("--name", help="name of the files (default: the stem of the sample)")
    p.add_argument("-o", "--output", help="export: directory; read: CSV table to append to")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_amitex)


def cmd_amitex(args) -> int:
    return _amitex_export(args) if args.action == "export" else _amitex_read(args)
