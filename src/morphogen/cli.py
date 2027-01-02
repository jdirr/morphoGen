"""Command-line interface: ``morphogen <command>`` (see ``morphogen --help``)."""

from __future__ import annotations

import argparse
import csv
import json
import logging
import os
import sys
from importlib import resources
from pathlib import Path

import numpy as np
import yaml

from morphogen import analysis, gpu, io, pipeline, settings
from morphogen._platform import full_speed
from morphogen._utils import to_jsonable
from morphogen._version import __version__
from morphogen.config import ConfigError, RVESpec, _mfront_paths, load_config, read_config_file
from morphogen.models.base import get_model, list_models
from morphogen.rve import report as rve_report

log = logging.getLogger("morphogen")


def _templates() -> dict[str, str]:
    folder = resources.files("morphogen") / "templates"
    return {
        p.name[: -len(".yaml")]: p.read_text(encoding="utf-8")
        for p in folder.iterdir()
        if p.name.endswith(".yaml")
    }


#: Environment variables holding the index of a task of a job array, and their origin.
ARRAY_INDEX = (
    ("SLURM_ARRAY_TASK_ID", 0),
    ("PBS_ARRAY_INDEX", 0),
    ("PBS_ARRAYID", 0),
    ("SGE_TASK_ID", 1),
    ("OAR_ARRAY_INDEX", 1),
    ("LSB_JOBINDEX", 1),
)


def _task_id(value: str) -> int:
    """``--task-id``: an index, or ``auto`` (from the job array of the scheduler)."""
    if value != "auto":
        return int(value)
    for name, origin in ARRAY_INDEX:
        if os.environ.get(name, "").strip().isdigit():
            return int(os.environ[name]) - origin
    raise ValueError("--task-id auto: no job array index in the environment")


def cmd_run(args) -> int:
    cfg = load_config(args.config)
    if args.output is not None:
        cfg.outputs.directory = Path(args.output)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.threads is not None:
        cfg.threads = args.threads
    if args.db is not None:
        cfg.outputs.database = Path(args.db)
    if args.mpi:
        from morphogen import parallel

        outdir = parallel.run_mpi(cfg, jobs=args.jobs, resume=args.resume)
    else:
        outdir = pipeline.run(
            cfg,
            task_id=_task_id(args.task_id),
            n_tasks=args.n_tasks,
            jobs=args.jobs,
            resume=args.resume,
        )
    print(f"results written to {outdir}")
    report = outdir / "rve_report.md"
    if report.exists() and not args.quiet:
        print(report.read_text(encoding="utf-8"))
    return 0


def _amitex_export(args) -> int:
    from morphogen.homogenization import Loading, LoadingPath, materials_from_config
    from morphogen.homogenization.materials import any_oriented

    materials = materials_from_config(_material_spec(args))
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
        _print_elastic(run.stiffness, out["compliance"])
        for key, value in run.properties.items():
            print(f"{key:>16s}: {value:.6g}")
    return 0


def cmd_amitex(args) -> int:
    return _amitex_export(args) if args.action == "export" else _amitex_read(args)


def _properties_table(path, row: dict) -> None:
    """A row appended to a CSV table (its header written with the first)."""
    target = Path(path)
    new = not target.exists()
    with open(target, "a", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(row))
        if new:
            writer.writeheader()
        writer.writerow(row)


def cmd_code_aster(args) -> int:
    from morphogen.homogenization import materials_from_config
    from morphogen.homogenization.postprocess import NOTATION, compliance, matrix_entries
    from morphogen.mesh.tetra import TetMesh

    if args.action == "export":
        materials = materials_from_config(_material_spec(args))
        path = Path(args.sample)
        if path.suffix.lower() not in (".json", ".vtu", ".mesh"):
            raise ValueError(
                "a geometry (.json, meshed with --size) or a tetrahedral mesh (.vtu, .mesh): "
                "Code_Aster's studies are of conforming meshes"
            )
        mesh, _ = _homogenization_sample(args, materials)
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
        _properties_table(args.output, row)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    with_results = sorted(run.averages) or "none"
    print(f"{out['name']}: loadings with results {with_results}"
          + (f", without {missing}" if missing else ""))  # fmt: skip
    if run.stiffness is not None:
        print("apparent", end=" ")
        _print_elastic(run.stiffness, out["compliance"])
    if run.conductivity is not None:
        print("apparent conductivity:")
        print(_matrix_text(run.conductivity))
    for key, value in run.properties.items():
        print(f"{key:>16s}: {value:.6g}")
    return 0


def cmd_opensg(args) -> int:
    from morphogen.homogenization import materials_from_config
    from morphogen.io.opensg import read_opensg_output, run_opensg, write_opensg
    from morphogen.mesh.tetra import TetMesh
    from morphogen.mesh.triangles import TriMesh

    path = Path(args.sample)
    if args.action == "export":
        materials = materials_from_config(_material_spec(args))
        if path.suffix.lower() not in (".json", ".vtu", ".mesh"):
            raise ValueError(
                "a geometry (.json, meshed with --size) or a mesh (.vtu, .mesh) of tetrahedra or "
                "of triangles of the plane: OpenSG's structure genomes are meshes"
            )
        mesh, _ = _homogenization_sample(args, materials, plane=True)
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
            print(_matrix_text(result[key]))
    for key in ("expansion", "thermal_resultants", "thermal_strains"):
        if result[key] is not None:
            print(f"{key}: " + " ".join(f"{v:.6g}" for v in result[key]))
    for key, value in {**out.engineering, **out.values}.items():
        print(f"{key:>32s}: {value:.6g}")
    return 0


def _openfoam_sample(args):
    """The sample of a case of OpenFOAM: an image, a geometry (.json) voxelized
    (``--voxels``) or meshed (``--size``), or a tetrahedral mesh (.vtu, .mesh)."""
    from morphogen.mesh.conforming import conforming_mesh

    path = Path(args.sample)
    ext = path.suffix.lower()
    if ext == ".json":
        micro = io.load_microstructure(path)
        if args.voxels is not None:
            return micro.voxelize(args.voxels)
        if args.size is None:
            raise ValueError("a geometry: --voxels N (an image) or --size h (a conforming mesh)")
        return conforming_mesh(micro, size=args.size, hausdorff=args.hausdorff, cells="box")
    if ext in (".vtu", ".mesh"):
        return io.read_tet_mesh(path, periodic=True if args.periodic else None)
    image = io.load_image(path, name=args.array)
    if args.periodic:
        image.periodic = True
    return image


def _forchheimer_text(result) -> str:
    """The table of the flows of a sweep of Forchheimer and the laws fitted."""

    def num(v, width=13, fmt=".5g"):
        return f"{v:>{width}{fmt}}" if v is not None else f"{'-':>{width}s}"

    lines = [f"{'case':<12s}{'Re':>11s}{'U':>13s}{'G':>13s}{'k_app / k':>11s}{'F':>11s}  converged"]
    for p in result.points:
        ratio = (p["apparent_permeability"] / result.darcy_permeability
                 if p["apparent_permeability"] else None)  # fmt: skip
        state = "yes" if p["converged"] else "no" + (f": {p['error']}" if p.get("error") else "")
        lines.append(
            f"{p['case']:<12s}{num(p['reynolds'], 11, '.4g')}{num(p['velocity'])}"
            f"{num(p['pressure_gradient'])}{num(ratio, 11, '.5f')}"
            f"{num(p['forchheimer_number'], 11, '.4g')}  {state}"
        )
    fit = result.fit
    lines.append(f"Darcy permeability k = {result.darcy_permeability:.6g}")
    if fit["beta"] is not None:
        k_f = f"{fit['permeability']:.6g}" if fit["permeability"] is not None else "-"
        lines.append(
            f"Forchheimer (Re >= {fit['fit_from']:g}): k_F = {k_f}, beta = {fit['beta']:.6g}, "
            f"c_F = beta sqrt(k) = {fit['forchheimer_coefficient']:.4g} "
            f"(largest deviation {fit['forchheimer_residual']:.2%})"
        )
    else:
        lines.append(f"Forchheimer: fewer than two converged flows at Re >= {fit['fit_from']:g}")
    if fit["weak_inertia"] is not None:
        lines.append(
            f"weak inertia (Re < {fit['fit_from']:g}): k / k_app - 1 = {fit['weak_inertia']:.4g} "
            f"Re^2 (largest deviation {fit['weak_inertia_residual']:.2%})"
        )
    shown = [f"{e:.2f}" if e is not None else "-" for e in fit["exponents"]]
    lines.append("exponents of k / k_app - 1 against Re, flow to flow: " + " ".join(shown))
    return "\n".join(lines)


def cmd_openfoam(args) -> int:
    if args.action == "forchheimer":
        sample = _openfoam_sample(args)
        result = io.forchheimer(
            args.output or f"{Path(args.sample).stem}_forchheimer",
            sample,
            reynolds=tuple(args.reynolds) if args.reynolds else io.openfoam.REYNOLDS,
            fit_from=args.fit_from,
            phases=tuple(args.phases),
            axis=args.axis,
            lateral=args.lateral,
            viscosity=args.viscosity,
            convection=args.convection,
            iterations=args.iterations or 10000,
            connected=not args.all_cells,
            dual={"auto": None, "yes": True, "no": False}[args.dual],
        )
        if args.json:
            print(json.dumps(to_jsonable(result.to_dict()), indent=2))
        else:
            print(_forchheimer_text(result))
        return 0
    if args.action == "export":
        sample = _openfoam_sample(args)
        export = io.write_openfoam(
            args.output or f"{Path(args.sample).stem}_openfoam",
            sample,
            kind=args.kind,
            phases=tuple(args.phases),
            axis=args.axis,
            lateral=args.lateral,
            viscosity=args.viscosity,
            pressure_drop=args.pressure_drop,
            diffusivity=args.diffusivity,
            difference=args.difference,
            iterations=args.iterations or 2000,
            connected=not args.all_cells,
            convection=args.convection,
            velocity=args.velocity,
            dual={"auto": None, "yes": True, "no": False}[args.dual],
        )
        if args.json:
            print(json.dumps({"directory": str(export.directory), **export.manifest}, indent=2))
        else:
            print(
                f"OpenFOAM case ({export.kind}) of {Path(args.sample).name} in "
                f"{export.directory}: {export.mesh.n_cells} cells; run ./Allrun there"
            )
        return 0
    run = io.run_openfoam(args.sample) if args.action == "run" else io.read_openfoam(args.sample)
    out = {**run.manifest, "values": run.values, "properties": run.properties}
    if run.mesh_check is not None:
        out["mesh_check"] = run.mesh_check
    if run.flow_rate_from is not None:
        out["flow_rate_from"] = run.flow_rate_from
    if args.output:
        if not run.properties:
            raise ValueError("-o: a table of the results, which needs the outputs of the run")
        _properties_table(args.output, {"case": str(args.sample), **run.properties})
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    if run.mesh_check is not None:
        print(f"{'checkMesh':>22s}: {run.mesh_check}")
    if not run.properties:
        print(f"{args.sample}: no outputs of the function objects (postProcessing/)")
        return 0
    for key, value in run.properties.items():
        print(f"{key:>22s}: {value:.6g}")
    if run.flow_rate_from == "log":
        print(f"{'flow rate':>22s}: from the log of the source (no function objects)")
    elif run.flow_rate_from == "phi":
        print(f"{'flow rate':>22s}: from the flux through the outlet (no function objects)")
    return 0


def cmd_db(args) -> int:
    from morphogen.results import ResultsDatabase, write_records

    with ResultsDatabase(args.db) as db:
        if args.action == "add":
            for directory in args.items:
                n = db.add_run(directory, name=args.name)
                print(f"{directory}: {n} records added to {args.db}")
            return 0
        if args.action == "remove":
            for run in args.items:
                if not db.remove(run):
                    raise ValueError(f"no run {run!r} in {args.db}")
            return 0
        records = db.records(args.where or [])
        if args.action == "export":
            if not args.output:
                raise ValueError("export: give the output file (-o results.csv)")
            write_records(records, args.output)
            print(f"{len(records)} records written to {args.output}")
            return 0
        if args.action == "keys":
            keys = db.keys(args.where or [])
            if args.json:
                print(json.dumps(keys, indent=2))
            else:
                for k, v in keys.items():
                    kind = "number" if v["numeric"] else "text"
                    print(f"{k:60s} {v['count']:7d}  {kind}")
            return 0
        runs = db.runs()
        if args.json:
            print(json.dumps({"runs": runs, "records": len(records)}, indent=2))
            return 0
        for r in runs:
            line = f"{r['id']:4d}  {r['name']:24s} {r['records']:6d} records  {r['added']}"
            print(f"{line}  {r['path']}")
        print(f"{len(records)} records" + (" match the conditions" if args.where else ""))
    return 0


def cmd_ashby(args) -> int:
    from morphogen.results import ResultsDatabase, ashby_chart, ashby_points, write_records

    with ResultsDatabase(args.db) as db:
        records = db.records(args.where or [])
    if not records:
        raise ValueError("no record (add runs with 'morphogen db add', or relax --where)")
    by = None if args.by in ("", "none") else args.by
    path = ashby_chart(
        records,
        args.output,
        args.x,
        args.y,
        by,
        log=not args.linear,
        guides=args.guides,
        groups=args.groups,
        theme=args.theme,
        title=args.title,
    )
    data = ashby_points(records, args.x, args.y, by, log=not args.linear, groups=args.groups)
    if args.table:
        keys = ["run_name", "realization", *([by] if by else []), data["x"], data["y"]]
        write_records(records, args.table, keys)
    shown = sum(len(g["points"]) for g in data["groups"])
    print(f"{path}: {shown} of {len(records)} records, {data['y']} against {data['x']}")
    return 0


def cmd_merge(args) -> int:
    from morphogen import parallel

    outdir = parallel.merge(args.directory, report=not args.no_report)
    print(f"results merged in {outdir}")
    report = Path(outdir) / "rve_report.md"
    if report.exists() and not args.quiet and not args.no_report:
        print(report.read_text(encoding="utf-8"))
    return 0


def cmd_status(args) -> int:
    from morphogen import parallel

    info = parallel.status(args.directory)
    if args.json:
        print(json.dumps(info, indent=2))
        return 0
    print(f"{info['directory']}: {info['done']} of {info['expected']} realizations done")
    if info["done"]:
        print(f"mean time per realization: {info['mean_time_s']:.2f} s")
    if info["missing"]:
        shown = ", ".join(info["missing"][:5]) + (" ..." if len(info["missing"]) > 5 else "")
        print(f"missing: {shown}")
    print("merged" if info["merged"] else "not merged yet (morphogen merge <directory>)")
    return 0 if not info["missing"] else 1


def cmd_submit(args) -> int:
    from morphogen import parallel
    from morphogen.config import read_config_file

    if "structure" in read_config_file(args.config):
        return _submit_structure(args)
    cfg = load_config(args.config)
    outdir = Path(args.output) if args.output else cfg.outputs.directory
    seed = args.seed if args.seed is not None else cfg.seed
    if seed is None:  # one seed for all the tasks
        seed = int(np.random.SeedSequence().entropy)
    opts = parallel.JobOptions(
        tasks=args.tasks,
        jobs=args.jobs,
        threads=args.threads,
        time=args.time,
        memory=args.memory,
        queue=args.queue,
        account=args.account,
        name=args.name or f"morphogen-{cfg.outputs.name}",
        setup=list(args.setup or []),
    )
    array, merging = parallel.job_script(args.scheduler, args.config, outdir, opts, seed=seed)
    outdir.mkdir(parents=True, exist_ok=True)
    paths = [outdir / f"{args.scheduler}_array.sh", outdir / f"{args.scheduler}_merge.sh"]
    for path, text in zip(paths, (array, merging), strict=True):
        path.write_text(text, encoding="utf-8", newline="\n")
        path.chmod(0o755)
    print(f"job array script: {paths[0]}\nmerging script: {paths[1]}")
    if args.submit:
        ids = parallel.submit(args.scheduler, *paths)
        print(f"submitted: job array {ids[0]}, merging job {ids[1]}")
    else:
        print(f"submit the array, then '{paths[1].name}' after it (or use --submit)")
    return 0


def _submit_structure(args) -> int:
    """The MPI job of the analysis of a part: one job of ``--tasks`` ranks."""
    from morphogen import parallel
    from morphogen.structures.run import load_structure_config

    if args.jobs != 1 or args.seed is not None:
        raise ValueError("submit: the analysis of a part is one job of --tasks ranks, "
                         "without --jobs nor --seed")  # fmt: skip
    cfg = load_structure_config(args.config)
    outdir = Path(args.output) if args.output else cfg.directory
    opts = parallel.JobOptions(
        tasks=args.tasks,
        threads=args.threads,
        time=args.time,
        memory=args.memory,
        queue=args.queue,
        account=args.account,
        name=args.name or f"morphogen-{cfg.name}",
        setup=list(args.setup or []),
        launcher=args.launcher,
    )
    text = parallel.mpi_script(args.scheduler, args.config, outdir, opts)
    outdir.mkdir(parents=True, exist_ok=True)
    path = outdir / f"{args.scheduler}_mpi.sh"
    path.write_text(text, encoding="utf-8", newline="\n")
    path.chmod(0o755)
    print(f"job script: {path}")
    if args.submit:
        print(f"submitted: job {parallel.submit_script(args.scheduler, path)}")
    return 0


def cmd_fit(args) -> int:
    rows = pipeline.collect_results(args.results)
    fe_rows = pipeline.collect_homogenization(args.results)
    if args.volume_column != "volume":
        for row in rows + fe_rows:
            if args.volume_column not in row:
                raise ValueError(f"no column {args.volume_column!r} in the results")
            row["volume"] = row[args.volume_column]
    if args.bootstrap < 0:
        raise ValueError("--bootstrap: a non-negative number of replicates")
    spec = RVESpec(
        relative_errors=args.eps,
        n_realizations=args.n,
        gamma=args.gamma,
        min_volume=args.min_volume,
        max_volume=args.max_volume,
        bootstrap=args.bootstrap,
        weights=args.weights,
    )
    report = pipeline.build_report(
        rows, spec, args.property, fe_rows=fe_rows or None, group_by=args.group_by
    )
    if args.output:
        files = rve_report.write(report, Path(args.output))
        print(f"report written to {args.output} ({', '.join(f.name for f in files)})")
    print(rve_report.markdown(report))
    return 0


def _material_spec(args) -> dict:
    """The materials of the phases of ``--materials`` (a file; the sources of MFront
    behaviours and the files of materials relative to it) and ``--material`` (on the
    command line), with the ``--units`` of the values of the library of materials and the
    files of materials of ``--library``."""
    spec = {}
    if args.materials:
        loaded = yaml.safe_load(Path(args.materials).read_text(encoding="utf-8"))
        loaded = loaded.get("materials", loaded) if isinstance(loaded, dict) else {}
        spec.update(_mfront_paths(loaded, Path(args.materials).parent))
    for text in args.material or []:
        phase, value = _parse_material(text)
        spec[phase] = value
    if not [k for k in spec if k not in ("units", "libraries")]:
        raise ValueError("give the materials of the phases (--material or --materials)")
    if getattr(args, "units", None):
        if "units" in spec:
            raise ValueError("--units: the file of --materials gives its units already")
        spec["units"] = args.units
    if getattr(args, "material_library", None):
        given = spec.get("libraries") or []
        spec["libraries"] = [*([given] if isinstance(given, str) else given),
                             *args.material_library]  # fmt: skip
    return spec


def _library_arguments(p) -> None:
    """The options of the library of materials of a command that takes ``--material``."""
    p.add_argument(
        "--units",
        help="the units in which the library of materials gives the values of the materials "
        "named (SI by default; GPa: the moduli in GPa, the rest in SI; 'MPa mm': the stresses "
        "in MPa and the lengths in mm), those of the values given by hand",
    )
    p.add_argument(
        "--material-library",
        action="append",
        help="a file (or folder) of materials of one's own added to the library of materials "
        "(repeatable)",
    )


def cmd_mfront(args) -> int:
    from morphogen.homogenization import materials_from_config
    from morphogen.io.mfront import identifier, write_mfront

    materials = materials_from_config(_material_spec(args))
    stem = identifier(args.name or (Path(args.materials).stem if args.materials else "material"))
    directory = Path(args.output or ".")
    written = []
    for p, m in sorted(materials.items()):
        # the nonlinear materials; in finite strains, the elastic ones too (Hencky)
        if m.void or m.mfront is not None or not (m.nonlinear or args.kinematics == "finite"):
            continue
        target = directory / f"{stem}Phase{p}.mfront"
        written.append(write_mfront(m, target, kinematics=args.kinematics))
        print(f"phase {p}: {target}")
    if not written:
        raise ValueError("no material to write (plasticity, porous_plasticity, "
                         "crystal_plasticity, learned; in finite strains, elasticity)")  # fmt: skip
    names = " ".join(p.name for p in written)
    print(f"compile: cd {directory} && mfront --obuild --interface=INTERFACE {names}")
    print("  (INTERFACE: generic for MGIS and morphoGen, umat for AMITEX_FFTP and Cast3M, "
          "abaqus, aster...)")  # fmt: skip
    return 0


def _apparent_properties() -> tuple[str, ...]:
    """The apparent properties of ``morphogen homogenize --property``."""
    from morphogen.homogenization.apparent import (
        COUPLED,
        FLOW,
        HARMONIC,
        PROPERTIES,
        TENSORS,
        WORST,
    )

    scalars = [p for p in PROPERTIES if p not in ("bulk_modulus", "shear_modulus")]
    return ("bulk_modulus", "shear_modulus", "stiffness", "thermal_expansion", *scalars,
            *(t for t in TENSORS if t not in ("stiffness", "thermal_expansion")),
            *WORST, *COUPLED, *HARMONIC, *FLOW)  # fmt: skip


def _parse_material(text: str):
    """``PHASE=void``, ``PHASE=NAME`` (a material of the library of materials),
    ``PHASE=NAME,key:value,...`` (one with values of its own) or ``PHASE=key:value,...``
    (young, poisson, bulk, shear, conductivity, expansion, density,
    electrical_conductivity, permittivity, permeability, diffusivity; crystals:
    ``cubic:c11/c12/c44``, ``hexagonal:c11/c12/c13/c33/c44``, conductivities
    ``k1/k2/k3``)."""
    phase, sep, spec = text.partition("=")
    if not sep:
        raise ValueError(
            f"--material {text!r}: expected PHASE=void, PHASE=NAME (of the library) or "
            "PHASE=young:...,poisson:..."
        )
    spec = spec.strip()
    if spec.lower() == "void":
        return phase.strip(), "void"
    items = [item for item in spec.split(",") if item.strip()]
    name = None
    if items and ":" not in items[0]:  # a material of the library
        name = items.pop(0).strip()
        if not items:
            return phase.strip(), name
    values = {} if name is None else {"library": name}
    for item in items:
        key, sep, value = item.partition(":")
        if not sep:
            raise ValueError(f"--material {text!r}: items are key:value (after the name)")
        try:
            numbers = [float(v) for v in value.split("/")]
        except ValueError:
            raise ValueError(f"--material {text!r}: {key.strip()}: numbers") from None
        values[key.strip()] = numbers[0] if len(numbers) == 1 else numbers
    return phase.strip(), values


def _homogenization_sample(args, materials, plane: bool = False):
    """Mesh or image to homogenize: a geometry (.json) is meshed conformingly, a
    tetrahedral mesh (.vtu, .mesh) is used as is (finite elements), an image is solved
    by FFT. With ``plane`` (the homogenizations), a geometry is meshed in its plane when
    ``--plane`` asks it or it is a tessellation of coplanar germs (columnar grains), its
    pores with its solid for their flow (``hydraulic_permeability``), and a mesh of the
    plane (.vtu, .mesh of triangles) is read as such."""
    from morphogen.homogenization.materials import any_oriented
    from morphogen.mesh.conforming import conforming_mesh
    from morphogen.mesh.triangles import planar_tessellation, plane_mesh

    path = Path(args.sample)
    ext = path.suffix.lower()
    if ext == ".json":
        micro = io.load_microstructure(path)
        if args.voxels is not None:
            # FFT on the image of the geometry; crystals turned by its grains
            image = micro.voxelize(args.voxels)
            orientations = getattr(micro, "orientations", None)
            if orientations is not None and any_oriented(materials):
                labels = micro.labels(grid=image.grid())
                return image, {"grains": labels, "orientations": orientations}
            return image, {}
        size, hausdorff, light = args.size, args.hausdorff, {}
        if size is None:  # finite elements by default: the voxels are the last resort
            from morphogen.config import default_mesh

            spec = default_mesh(micro.domain)
            size, light = spec.size, {"min_size": spec.min_size}
            hausdorff = spec.hausdorff if hausdorff is None else hausdorff
        phases = args.mesh_phases
        if phases == "auto":
            phases = "solid" if any(m.void for m in materials.values()) else "all"
        periodic = True if args.periodic else None
        if plane and (getattr(args, "plane", None) is not None or planar_tessellation(micro)):
            extra = dict(light)
            flows = "hydraulic_permeability" in (getattr(args, "property", None) or [])
            if args.mesh_phases == "auto" and flows:
                phases = "all"  # the flow through the pores: meshed with the solid
            if getattr(args, "z", None) is not None:
                extra["z"] = args.z
            if args.min_feature is not None:
                extra["min_feature"] = args.min_feature
            mesh = plane_mesh(micro, size=size, hausdorff=hausdorff, order=args.order,
                              phases=phases, periodic=periodic, **extra)  # fmt: skip
            return mesh, {}
        extra = dict(light)
        if args.min_feature is not None:
            extra["min_feature"] = args.min_feature
        mesh = conforming_mesh(
            micro,
            size=size,
            hausdorff=hausdorff,
            order=args.order,
            phases=phases,
            periodic=periodic,
            cells=args.cells,
            method=args.mesh_method,
            **extra,
        )
        return mesh, {}
    if ext in (".vtu", ".mesh"):
        periodic = True if args.periodic else None
        if plane:
            try:
                return io.read_tet_mesh(path, periodic=periodic), {}
            except ValueError:  # triangles of the plane
                return io.read_tri_mesh(path, periodic=periodic), {}
        return io.read_tet_mesh(path, periodic=periodic), {}
    image = io.load_image(path, name=args.array)
    if args.periodic:
        image.periodic = True
    return image, {}


def _matrix_text(matrix) -> str:
    """A matrix as the commands print it (the round-off below 1e-12 of its largest entry
    as zeros)."""
    m = np.asarray(matrix, dtype=float)
    m = np.where(np.abs(m) < 1e-12 * np.abs(m).max(), 0.0, m)
    return np.array2string(m, formatter={"float_kind": "{:11.5g}".format})


def _print_harmonic(res: dict) -> None:
    """The scalar entries of a harmonic property (a row per frequency or wavelength)."""
    axis = "wavelengths" if "wavelengths" in res else "frequencies"
    values = np.asarray(res[axis])
    names = sorted({k.rsplit("_", 1)[0] for k, v in res.items()
                    if isinstance(v, float) and k.rsplit("_", 1)[-1].isdigit()})  # fmt: skip
    print("  " + f"{axis[:-1]:>12s} " + " ".join(f"{n:>16s}" for n in names))
    for i, x in enumerate(values):
        print("  " + f"{x:12.6g} " + " ".join(f"{res[f'{n}_{i + 1}']:16.6g}" for n in names))


def _print_elastic(stiffness, compliance=None, units=("of the moduli", "their inverse")):
    """The stiffness ``C`` and its compliance ``S = C^-1`` as the commands print them, with
    their notation (:func:`morphogen.homogenization.postprocess.notation`) and ``units``
    (those of C, those of S)."""
    from morphogen.homogenization.postprocess import compliance as inverse
    from morphogen.homogenization.postprocess import notation

    c = np.asarray(stiffness, dtype=float)
    s = inverse(c) if compliance is None else np.asarray(compliance, dtype=float)
    print(f"stiffness C ({notation(c)}), units {units[0]}:")
    print(_matrix_text(c))
    print(f"compliance S = C^-1, units {units[1]}:")
    print(_matrix_text(s))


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
    mesh, _ = _homogenization_sample(args, materials)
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


def cmd_compress(args) -> int:
    from morphogen.contact import compression
    from morphogen.homogenization import materials_from_config

    materials = materials_from_config(_material_spec(args))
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
    absorbed = res.absorption()
    if absorbed.densification_strain is not None:
        reached = f"densification at a compression of {absorbed.densification_strain:.4g}"
    else:
        reached = "the densification is not reached"
    if absorbed.plateau_stress is not None:
        reached = f"plateau stress {absorbed.plateau_stress:.6g} (20-40 %), {reached}"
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
        "absorption": absorbed.values(),
        "fields": fields,
    }
    lines = [
        f"compressed by {-100 * res.strain[-1]:.4g} % between two platens "
        f"(friction {args.friction:g}): nominal stress {res.stress[-1]:.6g}",
        f"apparent modulus {res.modulus:.6g} at the first step, {tangent[-1]:.6g} at the last",
        f"in contact: {res.area[-1, 0]:.6g} and {res.area[-1, 1]:.6g} with the platens, "
        f"{res.self_area[-1]:.6g} of the sample with itself",
        f"energy absorbed per unit volume {absorbed.absorbed:.6g}, {reached}",
    ]
    stem = Path(args.sample).stem
    return _contact_report(args, mesh, values, res.rows(), f"{stem}_compression.csv", lines)


def cmd_indent(args) -> int:
    from morphogen.contact import indentation
    from morphogen.homogenization import materials_from_config

    materials = materials_from_config(_material_spec(args))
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


def _interface_options(text: str) -> dict:
    """The law of the interfaces of ``--interfaces``: ``KEY:VALUE`` pairs separated by
    commas (``normal_strength:30,mode_I:0.05,friction:0.3``); ``faces`` is ``phases``,
    ``grains`` or pairs of phases (``faces:0-1+0-2``)."""
    out: dict = {}
    for item in text.split(","):
        key, sep, value = item.partition(":")
        key, value = key.strip(), value.strip()
        if not sep or not key or not value:
            raise ValueError(f"--interfaces {text!r}: KEY:VALUE pairs separated by commas")
        if key == "law":
            out[key] = value
        elif key == "faces":
            if value in ("phases", "grains"):
                out[key] = value
            else:
                try:
                    pairs = [[int(p) for p in pair.split("-")] for pair in value.split("+")]
                except ValueError:
                    pairs = []
                if not pairs or any(len(pair) != 2 for pair in pairs):
                    raise ValueError(
                        f"--interfaces: faces is phases, grains or pairs of phases (0-1+0-2), "
                        f"got {value!r}"
                    )
                out[key] = pairs
        else:
            try:
                out[key] = float(value)
            except ValueError:
                raise ValueError(f"--interfaces: {key} is a number, got {value!r}") from None
    return out


def _nonlinear_options(args) -> dict | None:
    """The options of the loading paths of ``morphogen homogenize``: finite strains
    (``--finite``), the contact of the walls of the pores (``--contact [MU]``) and the
    interfaces of the phases that debond (``--interfaces KEY:VALUE,...``)."""
    out = {}
    if args.finite:
        out["kinematics"] = "finite"
    if args.contact is not None:
        if not args.contact >= 0:
            raise ValueError("--contact: a coefficient of friction of 0 or more")
        out["contact"] = {"friction": args.contact}
    if args.interfaces is not None:
        out["interfaces"] = _interface_options(args.interfaces)
    return out or None


def cmd_homogenize(args) -> int:
    from morphogen.homogenization import (
        Apparent,
        Loading,
        LoadingPath,
        PathResult,
        Response,
        bounds,
        homogenize,
        materials_from_config,
    )
    from morphogen.homogenization.apparent import COUPLED, HARMONIC
    from morphogen.homogenization.coupled import NOTATION as COUPLED_NOTATION
    from morphogen.homogenization.postprocess import notation
    from morphogen.mesh.tetra import TetMesh
    from morphogen.mesh.triangles import TriMesh

    materials = materials_from_config(_material_spec(args))
    sample, grains = _homogenization_sample(args, materials, plane=True)
    if isinstance(sample, (TetMesh, TriMesh)) and args.save_mesh:
        io.save_mesh(sample, args.save_mesh)
    if isinstance(sample, TriMesh):
        grains = {**grains, "plane": args.plane}
    elif args.plane is not None:
        raise ValueError("--plane: the elastic problems of a mesh of the plane")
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
    results = homogenize(
        sample,
        materials,
        bcs=args.bc,
        properties=args.property,
        solver=args.solver,
        tol=args.tol,
        fields=bool(args.fields),
        loadings=loadings,
        paths=paths,
        nonlinear=_nonlinear_options(args),
        integration=args.integration,
        device=args.device,
        frequencies=args.frequencies,
        wavelengths=args.wavelengths,
        fluid_bulk_modulus=args.fluid_bulk_modulus,
        **grains,
    )
    if isinstance(sample, TetMesh):
        fractions = pipeline._mesh_fractions(sample, materials)
        described = (
            f"{sample.n_elements} tetrahedra ({sample.order * 6 - 2}-node), "
            f"{sample.n_nodes} nodes, finite elements"
        )
        size = {"elements": sample.n_elements, "nodes": sample.n_nodes, "order": sample.order}
    elif isinstance(sample, TriMesh):
        fractions = pipeline._mesh_fractions(sample, materials)
        hypothesis = "plane strain" if args.plane == "strain" else "generalized plane strain"
        described = (
            f"{sample.n_elements} triangles ({sample.order * 3}-node) of the plane, "
            f"{sample.n_nodes} nodes, finite elements of the plane ({hypothesis})"
        )
        size = {"elements": sample.n_elements, "nodes": sample.n_nodes, "order": sample.order,
                "plane": args.plane or "generalized"}  # fmt: skip
    else:
        fractions = analysis.phase_fractions(sample)
        described = f"{sample.shape} voxels, FFT solver"
        size = {"shape": list(sample.shape)}
    out = {"file": str(args.sample), **size, "phase_fractions": fractions}
    table = []
    responses = {}
    curves = {}
    for key, res in results.items():
        if isinstance(res, PathResult):
            folder = Path(args.curves)
            folder.mkdir(parents=True, exist_ok=True)
            target = folder / f"{Path(args.sample).stem}_{key.replace('.', '_')}.csv"
            pipeline.write_rows(target, res.rows())
            curves[key] = {**res.components(), "steps": res.n_steps, "curve": str(target)}
            if args.fields and res.fields:
                folder = Path(args.fields)
                folder.mkdir(parents=True, exist_ok=True)
                for k, arrays in enumerate(res.fields[t] for t in sorted(res.fields)):
                    stem = f"{Path(args.sample).stem}_{key.replace('.', '_')}_{k + 1}.vtu"
                    pipeline.write_path_fields(folder / stem, res.support, arrays)
            continue
        if isinstance(res, (Apparent, Response)):
            if isinstance(res, Apparent):
                table.append(res.row())
            else:
                responses[key] = res.components()
            if args.fields:
                folder = Path(args.fields)
                folder.mkdir(parents=True, exist_ok=True)
                stem = f"{Path(args.sample).stem}_{key.replace('.', '_')}"
                pipeline._write_fields(res, folder / stem)
        elif key.partition(".")[0] in COUPLED:  # the tensors of a coupled law
            out[key] = {**res, "notation": COUPLED_NOTATION}
        elif key.partition(".")[0] in HARMONIC:
            out[key] = res
        elif key.partition(".")[0] == "worst_stress":  # and its fields, in a file
            worst = res.pop("field", None)
            if args.fields and worst is not None:
                folder = Path(args.fields)
                folder.mkdir(parents=True, exist_ok=True)
                stem = f"{Path(args.sample).stem}_{key.replace('.', '_')}.vtu"
                pipeline.write_path_fields(folder / stem, worst.support, worst.fields())
            out[key] = res
        elif isinstance(res, dict) and "compliance" in res:  # a stiffness, its compliance
            out[key] = {**res, "notation": notation(res["tensor"])}
        else:
            out[key] = res
    out["results"] = table
    if responses:
        out["loadings"] = responses
    if curves:
        out["paths"] = curves
    try:
        out["bounds"] = bounds(fractions, materials)
    except (ValueError, KeyError):
        out["bounds"] = {}
    if args.output:
        Path(args.output).write_text(json.dumps(to_jsonable(out), indent=2) + "\n", "utf-8")
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(
        f"{args.sample}: {described}; phase fractions "
        + ", ".join(f"{p}: {f:.4f}" for p, f in fractions.items())
    )
    width = max([15] + [len(row["property"]) for row in table])
    print(
        f"{'property':>{width}s} {'bc':>9s} {'value':>12s} {'energy':>12s} {'isotropy':>9s} "
        f"{'dofs':>9s} {'iter':>5s} {'time_s':>7s}"
    )
    for row in table:
        print(
            f"{row['property']:>{width}s} {row['bc']:>9s} {row['value']:12.6g} "
            f"{row['energy_value']:12.6g} {row['isotropy']:9.3g} {row['n_dofs']:9d} "
            f"{row['iterations']:5d} {row['solve_s']:7.2f}"
        )
    for key, res in results.items():
        if isinstance(res, Response):
            print(f"{key}: " + " ".join(f"{n} {v:.6g}" for n, v in res.components().items()))
        elif isinstance(res, PathResult):
            final = " ".join(f"{n} {v:.6g}" for n, v in res.components().items())
            print(f"{key}: {res.n_steps} steps, final {final}; curve {curves[key]['curve']}")
        elif key.partition(".")[0] in HARMONIC:  # its scalar entries at each frequency
            print(f"{key}:")
            _print_harmonic(res)
        elif key.partition(".")[0] in COUPLED:  # its tensors by name, then its constants
            print(f"{key} ({COUPLED_NOTATION}):")
            for name, value in res.items():
                if name != "tensor" and isinstance(value, np.ndarray) and value.ndim == 2:
                    print(f"  {name}:")
                    print(_matrix_text(value))
            constants = {n: v for n, v in res.items() if isinstance(v, float) and n != "residual"}
            print("  constants: " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
        elif key.partition(".")[0] in ("hydraulic_permeability", "acoustic"):
            unit = "the coordinates" if isinstance(sample, TriMesh) else "the voxels"
            print(f"{key} (lengths in the unit of {unit}, permeabilities in its square):")
            tensor = res.get("tensor", res.get("permeability_tensor"))
            print("  permeability tensor k (<v> = -k grad p / viscosity):")
            print(_matrix_text(tensor))
            constants = {n: v for n, v in res.items() if isinstance(v, float) and len(n) > 3}
            print("  " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
        elif key.partition(".")[0] == "poroelastic":  # drained C and S, Biot, Gassmann
            print(f"{key} (Sigma = C E - b p; porosity change = b : E + p / N):")
            _print_elastic(res["tensor"], res["compliance"])
            print("  tensor of Biot b:")
            print(_matrix_text(res["biot"]))
            if "skempton" in res:
                print("  undrained stiffness:")
                print(_matrix_text(res["undrained_stiffness"]))
                print("  tensor of Skempton B (p = -B : Sigma / 3):")
                print(_matrix_text(res["skempton"]))
            constants = {n: v for n, v in res.items() if isinstance(v, float) and len(n) > 3}
            print("  constants: " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
        elif key.partition(".")[0] == "worst_stress":  # over the macroscopic stresses of norm 1
            print(f"{key} (largest von Mises stress per unit norm of the macroscopic stress, "
                  "over all the loadings):")  # fmt: skip
            constants = {n: v for n, v in res.items() if isinstance(v, float)}
            print("  " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
            print(f"  worst loading of the peak (phase {res['phase']}):")
            print(_matrix_text(res["loading"]))
        elif isinstance(res, dict) and "compliance" in res:  # C, S = C^-1, the constants
            print(f"{key}:")
            _print_elastic(res["tensor"], res["compliance"])
            names = [f"E{i}" for i in (1, 2, 3)] + ["G23", "G31", "G12"]
            names += [f"nu{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3) if i != j]
            print("engineering constants: " + ", ".join(f"{n} {res[n]:.6g}" for n in names))
        elif not isinstance(res, Apparent):
            print(f"{key}:")
            print(_matrix_text(res["tensor"]))
    for prop, b in out["bounds"].items():
        print(f"bounds of {prop}: " + ", ".join(f"{k} {v:.6g}" for k, v in b.items()))
    return 0


def _periodic_sample(args, materials):
    """The mesh of one cell for the periodic element: a mesh (.vtu, .mesh), or a geometry
    (.json) meshed whole: the whole cells of a tessellation of coplanar germs in the
    plane (``--cells whole``), those of its germs repeated by the lattice of three
    ``--periods`` in space, the whole grains of a periodic tessellation in space, or the
    conforming mesh of its box."""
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
    sample, _ = _homogenization_sample(args, materials, plane=True)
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


def cmd_periodic(args) -> int:
    from morphogen.homogenization import materials_from_config
    from morphogen.homogenization.periodic_element import PeriodicElement

    materials = materials_from_config(_material_spec(args))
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
        _matrix_text(law.matrix),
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


def cmd_bands(args) -> int:
    """The band structure of the Bloch waves of a periodic cell (an image or a mesh)."""
    from morphogen.homogenization import band_structure, materials_from_config
    from morphogen.homogenization.bloch import POINTS

    materials = materials_from_config(_material_spec(args))
    path = Path(args.sample)
    if path.suffix.lower() in (".vtu", ".mesh"):
        sample = io.read_tet_mesh(path, periodic=True)
    else:
        sample = io.load_image(path, name=args.array)
        sample.periodic = True
    unknown = [c for c in args.path or () if c not in POINTS]
    if unknown or (args.path and len(args.path) < 2):
        raise ValueError(
            f"--path: at least two corners of the Brillouin zone among {', '.join(POINTS)}"
        )
    prestress = {"resultants": getattr(args, "forces", None),
                 "temperature": getattr(args, "temperature", None),
                 "held": getattr(args, "held", None)}  # fmt: skip
    if any(v is not None for v in prestress.values()) and not args.plate:
        raise ValueError("--forces, --temperature, --held: the prestress of a plate (--plate)")
    if getattr(args, "load", None):
        if args.plate or args.waves not in ("elastic", "plane", "shear"):
            raise ValueError("--load: the elastic, plane or shear waves of a cell, not of a plate")
        return _loaded_bands(args, sample, materials)
    if args.plate:
        from morphogen.homogenization.bloch import plate_band_structure

        if args.waves != "elastic":
            raise ValueError("--plate: the elastic waves of a plate (--waves elastic)")
        out_of_plane = [c for c in args.path or () if POINTS[c][2] != 0.0]
        if out_of_plane:
            raise ValueError("--plate: the waves of a plate run along its plane, corners among "
                             "G, X, Y and M")  # fmt: skip
        bands = plate_band_structure(sample, materials, tuple(args.path) if args.path else None,
                                     bands=args.bands, points=args.points, order=args.order,
                                     phases=args.phases, **prestress)  # fmt: skip
    else:
        bands = band_structure(
            sample,
            materials,
            tuple(args.path) if args.path else None,
            bands=args.bands,
            points=args.points,
            order=args.order,
            phases=args.phases,
            waves=args.waves,
            coarsen=args.coarsen,
        )
    names = [f"omega{k + 1}" for k in range(bands.frequencies.shape[1])]
    rows = [
        {"distance": float(d), "kx": float(k[0]), "ky": float(k[1]), "kz": float(k[2]),
         **{n: float(f) for n, f in zip(names, row, strict=True)}}
        for d, k, row in zip(bands.distance, bands.wavevectors, bands.frequencies, strict=True)
    ]  # fmt: skip
    gaps = [{"below": n, "low": low, "high": high} for n, low, high in bands.gaps()]
    if args.output:
        pipeline.write_rows(Path(args.output), rows)
    if args.figure:
        ax = bands.plot(ylabel="angular frequency")
        ax.figure.savefig(args.figure, dpi=150)
    out = {
        "file": str(args.sample),
        "waves": "plate" if args.plate else args.waves,
        "path": [name for _, name in bands.labels],
        "wavevectors": len(rows),
        "bands": bands.frequencies.shape[1],
        "gaps": gaps,
        "highest": float(bands.frequencies.max()),
    }
    if args.json:
        print(json.dumps(to_jsonable({**out, "frequencies": bands.frequencies}), indent=2))
        return 0
    corners = " - ".join(out["path"])
    kind = "elastic waves of the plate" if args.plate else f"{args.waves} waves"
    print(f"{args.sample}: {out['bands']} bands of the {kind} at {len(rows)} wave vectors along "
          f"{corners}")  # fmt: skip
    for (_, name), i in zip(bands.labels, _label_rows(bands), strict=True):
        values = " ".join(f"{f:.6g}" for f in bands.frequencies[i])
        print(f"  {name:>2s}: {values}")
    if gaps:
        for gap in gaps:
            low, high, n = gap["low"], gap["high"], gap["below"]
            width = 200 * (high - low) / (high + low)
            print(f"band gap between the bands {n} and {n + 1}: {low:.6g} to {high:.6g} "
                  f"({width:.1f} % of its middle)")  # fmt: skip
    else:
        print("no band gap along this path")
    for target in (args.output, args.figure):
        if target:
            print(f"written: {target}")
    return 0


def cmd_row(args) -> int:
    """A wave through a finite number of cells: the shares of its power, or the motion of the
    end of the row shaken at its base."""
    from morphogen.homogenization import (
        materials_from_config,
        row_scattering,
        row_transmissibility,
    )

    materials = materials_from_config(_material_spec(args))
    cells = []
    for name in args.sample:
        path = Path(name)
        if path.suffix.lower() in (".vtu", ".mesh"):
            cells.append(io.read_tet_mesh(path, periodic=True))
        else:
            image = io.load_image(path, name=args.array)
            image.periodic = True
            cells.append(image)
    omega, losses = _sweep(args), _losses(args.loss)
    if args.at is not None and not args.load:
        raise ValueError("--at: the time of a state of the path of --load")
    if args.load:
        from morphogen.homogenization import loaded_cell

        if not args.shaken:
            raise ValueError("--load: with --shaken; a wave between two media meets cells in their "
                             "natural state")  # fmt: skip
        cells = [loaded_cell(c, materials, args.load, at=args.at, order=args.order,
                             phases=args.phases) for c in cells]  # fmt: skip
    direction = args.wave[0] if len(args.wave) == 1 else [float(v) for v in args.wave]
    axis = "xyz".index(args.axis)
    options = {"count": args.count, "axis": axis, "free": args.free or (), "order": args.order,
               "loss_factors": losses, "phases": args.phases}  # fmt: skip
    wired = _shunted(args, cells)
    options |= wired
    components = ("ux", "uy", "uz")
    if args.shaken:
        r = row_transmissibility(cells, materials, omega, direction=direction,
                                 end="held" if args.held else "free", **options)  # fmt: skip
        named = {"transmissibility": r.transmissibility[:, -1], "decibels": r.decibels}
        named |= {f"{c}_{part}": getattr(r.motion[:, -1, a], part)
                  for a, c in enumerate(components) for part in ("real", "imag")}  # fmt: skip
        if args.held:
            named = {f"dissipated_{j + 1}": v for j, v in enumerate(r.dissipated.T)}
        if wired:
            named |= {f"harvested_{j + 1}": v for j, v in enumerate(r.harvested.T)}
    else:
        if args.held:
            raise ValueError("--held: the end of a row shaken at its base (--shaken)")
        r = row_scattering(cells, materials, omega, incident=direction, **options)
        named = {"wavenumber": r.wavenumber, "reflected": r.reflected,
                 "transmitted": r.transmitted, "insertion_loss": r.insertion_loss,
                 **{f"dissipated_{j + 1}": v for j, v in enumerate(r.dissipated.T)}}  # fmt: skip
        if wired:
            named |= {f"harvested_{j + 1}": v for j, v in enumerate(r.harvested.T)}
    rows = [{"frequency": float(w), **{k: float(v[i]) for k, v in named.items()}}
            for i, w in enumerate(omega)]  # fmt: skip
    if args.output:
        pipeline.write_rows(Path(args.output), rows)
    if args.figure:
        r.plot().figure.savefig(args.figure, dpi=150)
    out = {"files": list(map(str, args.sample)), "cells": r.n_cells,
           "length": float(r.period.sum()), "rows": rows}  # fmt: skip
    if args.shaken and not args.held:
        out["attenuated"] = r.attenuated(args.decibels)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(f"{r.n_cells} cells along {args.axis} (length {out['length']:.6g}), {len(omega)} angular "
          f"frequencies from {omega.min():.6g} to {omega.max():.6g}")  # fmt: skip
    if args.shaken and not args.held:
        for low, high in out["attenuated"]:
            print(f"  the end moves at least {args.decibels:g} dB less than the base from "
                  f"{low:.6g} to {high:.6g}")  # fmt: skip
        i = int(np.argmin(r.decibels))
        print(f"  least: {r.decibels[i]:.4g} dB at {omega[i]:.6g}")
    elif not args.shaken:
        i, j = int(np.argmin(r.transmitted)), int(np.argmax(r.dissipated.sum(axis=1)))
        print(f"  least transmitted: {r.transmitted[i]:.4g} of the power at {omega[i]:.6g} "
              f"({r.reflected[i]:.4g} reflected)")  # fmt: skip
        print(f"  most dissipated: {r.dissipated[j].sum():.4g} of the power at {omega[j]:.6g}")
        if wired:
            j = int(np.argmax(r.harvested.sum(axis=1)))
            print(f"  most harvested: {r.harvested[j].sum():.4g} of the power at {omega[j]:.6g}")
    for target in (args.output, args.figure):
        if target:
            print(f"written: {target}")
    return 0


def cmd_dynamic_density(args) -> int:
    """The dynamic density of a cell with soft resonators, and its band gaps."""
    from morphogen.homogenization import dynamic_density, materials_from_config

    materials = materials_from_config(_material_spec(args))
    path = Path(args.sample)
    if path.suffix.lower() in (".vtu", ".mesh"):
        sample = io.read_tet_mesh(path, periodic=True)
    else:
        sample = io.load_image(path, name=args.array)
        sample.periodic = True
    omega = None
    if args.frequencies is not None or args.range is not None:
        omega = _sweep(args)
    r = dynamic_density(sample, materials, omega, matrix=args.matrix, modes=args.modes,
                        order=args.order, phases=args.phases,
                        loss_factors=_losses(args.loss))  # fmt: skip
    gaps = {a: r.gaps(np.eye(3)[i]) for i, a in enumerate("xyz")}
    if args.output:
        entries = [(i, j) for i in range(3) for j in range(i, 3)]
        rows = [
            {"frequency": float(w),
             **{f"rho_{'xyz'[i]}{'xyz'[j]}{part}": float(getattr(rho[i, j], name))
                for i, j in entries for part, name in (("", "real"), ("_imag", "imag"))}}
            for w, rho in zip(r.frequencies, r.density, strict=True)
        ]  # fmt: skip
        pipeline.write_rows(Path(args.output), rows)
    if args.figure:
        r.plot(direction=np.eye(3)["xyz".index(args.axis)]).figure.savefig(args.figure, dpi=150)
    moving = np.flatnonzero(r.shares.max(axis=1) > 1e-3)
    if args.json:
        out = {"file": str(args.sample), "mean_density": r.static, "gaps": gaps,
               "resonances": [{"frequency": r.resonances[n], "mass_shares": r.shares[n]}
                              for n in moving],
               "frequencies": r.frequencies, "density": r.density.real,
               "density_imag": np.imag(r.density)}  # fmt: skip
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(f"{args.sample}: mean density {r.static:.6g}; {len(r.resonances)} resonances of the "
          f"inclusions up to {r.resonances[-1]:.6g} rad per unit time")  # fmt: skip
    for n in moving:
        shares = " ".join(f"{a}={v:.3f}" for a, v in zip("xyz", r.shares[n], strict=True))
        print(f"  {r.resonances[n]:.6g}: moves these shares of the mass {shares}")
    for a, found in gaps.items():
        ranges = ", ".join(f"{low:.6g} to {high:.6g}" for low, high in found) or "none"
        print(f"negative density (band gaps) along {a}: {ranges}")
    for target in (args.output, args.figure):
        if target:
            print(f"written: {target}")
    return 0


def _shunted(args, cells) -> dict:
    """The patches and the circuits of ``--live``, ``--ground``, ``--shunt`` and
    ``--dielectric-loss``: the arguments of a row, none without electrodes."""
    from morphogen.homogenization import Electrodes, Shunt

    if not args.live or not args.ground:
        if args.live or args.ground or args.shunt or args.dielectric_loss:
            raise ValueError("--live and --ground: the two electrodes of the patches")
        return {}

    def parts(items, option):
        out = []
        for item in items:
            phase, _, side = item.partition(":")
            if not phase.isdigit() or not side:
                raise ValueError(f"{option}: PHASE:SIDE, such as 1:+z, got {item!r}")
            out.append((int(phase), side))
        return out

    pair = Electrodes(live=parts(args.live, "--live"), ground=parts(args.ground, "--ground"))
    shunt = None
    if args.shunt:
        names = {"R": "resistance", "L": "inductance", "C": "capacitance",
                 "RL": "inductor_resistance"}  # fmt: skip
        circuit: dict = {}
        for item in args.shunt:
            name, _, value = item.partition("=")
            if item in ("series", "parallel"):
                circuit["connection"] = item
                continue
            try:
                circuit[names[name]] = float(value)
            except (KeyError, ValueError):
                raise ValueError("--shunt: R=, L=, C=, RL= (that of the inductor), series or "
                                 f"parallel, got {item!r}") from None  # fmt: skip
        shunt = Shunt(**circuit)
    patched = [phase for phase, _ in pair.live]
    phases = [c.data if hasattr(c, "data") else c.phase for c in cells]
    electrodes = [pair if np.isin(patched, p).any() else None for p in phases]
    if not any(electrodes):
        raise ValueError(f"--live: no cell has the phases {patched}")
    losses = _losses(args.dielectric_loss, "--dielectric-loss") or None
    return {"electrodes": electrodes, "shunts": shunt, "dielectric_losses": losses}


def _sweep(args) -> np.ndarray:
    """The angular frequencies of ``--frequencies`` or ``--range``."""
    if (args.frequencies is None) == (args.range is None):
        raise ValueError("--frequencies or --range: the angular frequencies, one of them")
    if args.range is None:
        return np.asarray(args.frequencies, dtype=float)
    low, high, n = args.range
    if not 0 < low < high or n != int(n) or n < 2:
        raise ValueError("--range: LOW HIGH N, two positive bounds and at least two values")
    return np.linspace(low, high, int(n))


def _losses(items, option: str = "--loss") -> dict[int, float]:
    """The factors ``PHASE=FACTOR`` of ``--loss`` or of another ``option``."""
    losses = {}
    for item in items or ():
        phase, _, value = item.partition("=")
        try:
            losses[int(phase)] = float(value)
        except ValueError:
            raise ValueError(f"{option}: PHASE=FACTOR, got {item!r}") from None
    return losses


def _loaded_bands(args, sample, materials) -> int:
    """``morphogen bands --load``: the Bloch waves of a cell at states of a loading path in
    finite strains."""
    from morphogen.homogenization.loaded_waves import loaded_band_structure

    r = loaded_band_structure(sample, materials, args.load,
                              tuple(args.path) if args.path else None, at=args.at,
                              bands=args.bands, points=args.points, order=args.order,
                              phases=args.phases, waves=args.waves)  # fmt: skip
    components = ("11", "22", "33", "23", "31", "12")
    first = r.instability()
    states = [
        {"time": float(t), "strain": dict(zip(components, map(float, e), strict=True)),
         "stress": dict(zip(components, map(float, s), strict=True)), "stable": bool(ok),
         "gaps": [{k: row[k] for k in ("below", "low", "high")} for row in r.gaps()
                  if row["state"] == i]}
        for i, (t, e, s, ok) in enumerate(zip(r.times, r.strain, r.stress, r.stable, strict=True))
    ]  # fmt: skip
    if args.output:
        rows = [
            {"time": float(t), "distance": float(d),
             **{f"k{'xyz'[a]}": float(k[a]) for a in range(3)},
             **{f"omega{j + 1}": float(np.sign(v) * np.sqrt(abs(v))) for j, v in enumerate(row)}}
            for t, bands, squares in zip(r.times, r.states, r.squares, strict=True)
            for d, k, row in zip(bands.distance, bands.wavevectors, squares, strict=True)
        ]  # fmt: skip
        pipeline.write_rows(Path(args.output), rows)
    if args.figure:
        ax = r.plot(ylabel="angular frequency")
        ax.figure.savefig(args.figure, dpi=150)
    if args.json:
        out = {"file": str(args.sample), "waves": args.waves, "states": states,
               "path": [name for _, name in r[0].labels],
               "instability": None if first is None else {"time": first[0],
                                                          "wavevector": first[1]}}  # fmt: skip
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    corners = " - ".join(name for _, name in r[0].labels)
    print(f"{args.sample}: {args.bands} bands of the {args.waves} waves at "
          f"{len(r[0].wavevectors)} wave vectors along {corners}, at {len(r)} states of the "
          "loading")  # fmt: skip
    for state in states:
        strains = " ".join(f"E{n}={v:.4g}" for n, v in state["strain"].items() if v)
        print(f"t = {state['time']:.6g} ({strains or 'natural state'})"
              f"{'' if state['stable'] else ': unstable'}")  # fmt: skip
        for gap in state["gaps"]:
            low, high, n = gap["low"], gap["high"], gap["below"]
            width = 200 * (high - low) / (high + low)
            print(f"  band gap between the bands {n} and {n + 1}: {low:.6g} to {high:.6g} "
                  f"({width:.1f} % of its middle)")  # fmt: skip
        if not state["gaps"]:
            print("  no band gap along this path")
    if first is not None:
        k = " ".join(f"{v:.4g}" for v in first[1])
        print(f"first instability at t = {first[0]:.6g}, of the wave vector ({k})")
    for target in (args.output, args.figure):
        if target:
            print(f"written: {target}")
    return 0


def _label_rows(bands) -> list[int]:
    """The rows of the wave vectors of the corners of the path of a band structure."""
    return [int(np.argmin(np.abs(bands.distance - position))) for position, _ in bands.labels]


def _indices(text: str) -> tuple[int, ...]:
    """The indices of a family of planes written without spaces: 111, 10-10, 0001."""
    import re

    found = re.findall(r"-?\d", text.replace(" ", "").replace(",", ""))
    if not found or "".join(found) != text.replace(" ", "").replace(",", ""):
        raise argparse.ArgumentTypeError(
            f"expected Miller indices such as 111 or 10-10, got {text!r}"
        )
    return tuple(int(v) for v in found)


def _sample_direction(text: str) -> tuple[float, float, float]:
    """A direction of the sample: x, y, z or three numbers separated by commas."""
    named = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "z": (0.0, 0.0, 1.0)}
    if text.lower() in named:
        return named[text.lower()]
    try:
        values = tuple(float(v) for v in text.split(","))
    except ValueError:
        values = ()
    if len(values) != 3 or not any(values):
        raise argparse.ArgumentTypeError(f"expected x, y, z or three numbers a,b,c, got {text!r}")
    return values


def _fields_texture(args) -> int:
    """``morphogen texture`` on the fields of a loading path: the texture of the lattices
    of its crystals (a .vti or a .vtu file with their orientations)."""
    from morphogen import texture

    euler, weights = pipeline.read_path_texture(args.map)
    family = {"m-3": "cubic", "6/m": "hexagonal"}.get(args.lattice, args.lattice)
    defaults = {"cubic": ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
                "hexagonal": ((0, 0, 0, 1), (1, 0, -1, 0), (1, 0, -1, 1))}  # fmt: skip
    shown = [texture.pole_figure(euler, indices, family, weights=weights,
                                 halfwidth=args.halfwidth)
             for indices in args.poles or defaults[family]]  # fmt: skip
    inverse = texture.inverse_pole_figure(euler, args.direction, family, weights=weights,
                                          halfwidth=args.halfwidth)  # fmt: skip
    names = ["".join(str(int(v)) for v in f.indices) for f in shown]
    summary = {
        "file": str(args.map),
        "crystals": len(euler),
        "lattice": family,
        "pole_figures": {n: f.maximum for n, f in zip(names, shown, strict=True)},
        "inverse_pole_figure": inverse.maximum,
        "files": [],
    }
    if args.output:
        from morphogen.viz import figures
        from morphogen.viz.export import save_figure

        folder = Path(args.output)
        name = {(1.0, 0.0, 0.0): "x", (0.0, 1.0, 0.0): "y", (0.0, 0.0, 1.0): "z"}.get(
            tuple(args.direction), "d"
        )
        written = [
            save_figure(figures.pole_figures_figure(shown), folder / f"pole_figures.{args.format}"),
            save_figure(figures.inverse_pole_figure_figure(inverse),
                        folder / f"inverse_pole_figure_{name}.{args.format}"),
        ]  # fmt: skip
        summary["files"] = [str(p) for p in written]
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"{args.map}: the lattices of {len(euler)} crystals ({family})")
    maxima = ", ".join(f"{{{n}}} {f.maximum:.1f}" for n, f in zip(names, shown, strict=True))
    print(f"  pole figures, largest density in multiples of random: {maxima}")
    print(f"  inverse pole figure of the direction {tuple(args.direction)}: {inverse.maximum:.1f}")
    for path in summary["files"]:
        print(f"written: {path}")
    return 0


def cmd_alloy(args) -> int:
    """The scales of an alloy (morphogen.interop.alloys): their configurations, written
    for ``morphogen run``, and their effective elasticity."""
    from morphogen.interop import alloys

    alloy = alloys.read_alloy(args.alloy)
    scales = alloys.alloy_scales(alloy)
    print(f"{alloy.alloy}: {', '.join(s['name'] for s in scales)}")
    if args.config:
        folder = Path(args.config)
        folder.mkdir(parents=True, exist_ok=True)
        for s in scales:
            cfg = alloys.alloy_configuration(alloy, s["name"], shape=args.shape)
            path = folder / f"alloy_{s['name']}.yaml"
            path.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
            print(f"written {path}")
    if args.homogenize:
        out = alloys.homogenize_alloy(alloy, shape=args.shape, seed=args.seed)
        for name, entry in out["scales"].items():
            shares = ", ".join(f"{k}: {v:.3f}" for k, v in entry["fractions"].items())
            print(f"{name}: E = {entry['young']:.6g}, nu = {entry['poisson']:.4f} ({shares})")
        if "predicted_young" in out:
            gap = 100 * out["departure"]
            print(f"predicted E = {out['predicted_young']:.6g}: departure {gap:+.2f} %")
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1), encoding="utf-8")
    return 0


def cmd_texture(args) -> int:
    """The grains and the texture of an orientation map (an .ang or a .ctf file), or the
    texture of the lattices of the fields of a loading path (.vti, .vtu)."""
    from morphogen.io import ebsd as maps
    from morphogen.viz.png import encode_png, upscale

    if Path(args.map).suffix.lower() in (".vti", ".vtu"):
        return _fields_texture(args)
    measured = maps.read_ebsd(args.map, axes=args.axes, setting=args.setting)
    grains = measured.grains(args.threshold, min_size=args.min_size)
    ny, nx = measured.shape
    summary = {
        "file": str(args.map),
        "points": [nx, ny],
        "step": list(measured.step),
        "size": list(measured.size),
        "indexed": float(measured.indexed.mean()),
        "threshold": args.threshold,
        "min_size": args.min_size,
        **grains.summary(poles=args.poles, halfwidth=args.halfwidth),
    }
    written = []
    if args.output:
        folder = Path(args.output)
        folder.mkdir(parents=True, exist_ok=True)
        written.append(io.write_table(folder / "grains.csv", grains.table()))
        pairs, lengths, angles = grains.boundaries()
        boundaries = {"grain_a": pairs[:, 0], "grain_b": pairs[:, 1], "length": lengths,
                      "disorientation": angles}  # fmt: skip
        written.append(io.write_table(folder / "boundaries.csv", boundaries))
        name = {(1.0, 0.0, 0.0): "x", (0.0, 1.0, 0.0): "y", (0.0, 0.0, 1.0): "z"}.get(
            tuple(args.direction), "d"
        )
        colours = np.rint(255.0 * measured.colours(args.direction)).astype(np.uint8)
        target = folder / f"map_ipf_{name}.png"
        target.write_bytes(encode_png(upscale(colours, max(1, 512 // max(nx, ny)))))
        written.append(target)
        written += _texture_figures(folder, measured, grains, args, name)
    if args.convert:
        cleaned = measured
        if args.clean:  # the map of the grains: their mean orientations at every point
            cleaned = maps.EBSDMap.from_grains(grains.labels, grains.orientations, grains.step,
                                               phase=grains.phase, phases=grains.phases,
                                               unit=grains.unit)  # fmt: skip
        written.append(maps.write_ebsd(args.convert, cleaned, axes=args.axes, setting=args.setting))
    summary["files"] = [str(p) for p in written]
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"{args.map}: {nx} x {ny} points every {measured.step[0]:g} x {measured.step[1]:g} "
          f"{measured.unit}, {100.0 * summary['indexed']:.1f} % indexed")  # fmt: skip
    print(f"grains (neighbouring points less than {args.threshold:g} degrees apart, "
          f"{args.min_size} points at least): {grains.count}")  # fmt: skip
    for entry in summary["phases"]:
        print(f"  {entry['name']} ({entry['lattice']}): {entry['grains']} grains, "
              f"{100.0 * entry['area_fraction']:.1f} % of the area")  # fmt: skip
        print(f"    mean diameter {entry['mean_diameter']:.3g} {measured.unit} "
              f"({entry['mean_diameter_by_area']:.3g} by area), spread inside the grains "
              f"{entry['mean_spread']:.2f} degrees")  # fmt: skip
        if "mean_disorientation" in entry:
            random = " (40.7 for crystals at random)" if entry["lattice"] == "cubic" else ""
            print(f"    {entry['boundaries']} boundaries, mean disorientation "
                  f"{entry['mean_disorientation']:.1f} degrees{random}")  # fmt: skip
        if entry.get("pole_figures"):
            maxima = ", ".join(f"{{{k}}} {v:.1f}" for k, v in entry["pole_figures"].items())
            print(f"    pole figures, largest density in multiples of random: {maxima}")
    for path in written:
        print(f"written: {path}")
    return 0


def _texture_figures(folder: Path, measured, grains, args, name: str) -> list[Path]:
    """The figures of ``morphogen texture`` (matplotlib): the map with its boundaries,
    the pole figures and the inverse pole figure of each cubic or hexagonal phase, the
    disorientations of the boundaries."""
    from morphogen import texture

    try:
        from morphogen.viz import figures
        from morphogen.viz.export import save_figure

        figures._figure()
    except ImportError:
        log.warning("no figures without matplotlib: pip install 'morphogen[plot]'")
        return []
    written = []

    def save(fig, stem: str) -> None:
        written.append(save_figure(fig, folder / f"{stem}.{args.format}"))

    save(figures.ipf_map_figure(measured, args.direction, grains=grains), f"map_ipf_{name}_grains")
    defaults = {"cubic": ((1, 0, 0), (1, 1, 0), (1, 1, 1)),
                "hexagonal": ((0, 0, 0, 1), (1, 0, -1, 0), (1, 0, -1, 1))}  # fmt: skip
    pairs, lengths, angles = grains.boundaries()
    for k, phase in enumerate(grains.phases, start=1):
        of = grains.phase == k
        if not of.any():
            continue
        suffix = f"_phase{k}" if len(grains.phases) > 1 else ""
        lattice = grains.lattice(k)
        family = {"m-3": "cubic", "6/m": "hexagonal"}.get(lattice, lattice)
        if family in defaults:
            ratio = phase.c_over_a if family == "hexagonal" else None
            shown = [texture.pole_figure(grains.orientations[of], indices, family,
                                         weights=grains.areas[of], halfwidth=args.halfwidth,
                                         c_over_a=ratio)
                     for indices in args.poles or defaults[family]]  # fmt: skip
            save(figures.pole_figures_figure(shown, title=phase.name or None),
                 f"pole_figures{suffix}")  # fmt: skip
            inverse = texture.inverse_pole_figure(grains.orientations[of], args.direction, family,
                                                  weights=grains.areas[of],
                                                  halfwidth=args.halfwidth)  # fmt: skip
            points = texture.inverse_poles(grains.orientations[of], args.direction, family)
            save(figures.inverse_pole_figure_figure(inverse, points=points),
                 f"inverse_pole_figure_{name}{suffix}")  # fmt: skip
        between = of[pairs[:, 0]] if len(pairs) else np.zeros(0, dtype=bool)
        if between.any():
            save(figures.disorientation_figure(angles[between], lengths[between], lattice=lattice),
                 f"disorientations{suffix}")  # fmt: skip
    return written


def cmd_analyze(args) -> int:
    from morphogen.morphology.measures import EXACT_MEASURES, measure_exact

    if Path(args.image).suffix.lower() == ".json":  # a geometry: its implicit geometry
        micro = io.load_microstructure(args.image)
        names = args.measure or ["exact_fraction", "exact_surface"]
        voxel = sorted(set(names) - set(EXACT_MEASURES))
        if voxel:
            raise SystemExit(f"--measure {voxel}: measures of an image; of a geometry: "
                             f"{sorted(EXACT_MEASURES)}")  # fmt: skip
        out = {"file": str(args.image), **measure_exact(micro, names, seed=args.seed)}
        model = getattr(micro, "model", None)
        if model is not None:
            try:
                theory = model.theory(micro.domain)
            except (ValueError, NotImplementedError):
                theory = {}
            out.update({f"theory_{k}": v for k, v in theory.items() if isinstance(v, float)})
    else:
        image = io.load_image(args.image, name=args.array)
        names = args.measure or ["volume_fraction", "specific_surface"]
        exact = sorted(set(names) & set(EXACT_MEASURES))
        if exact:
            raise SystemExit(f"--measure {exact}: measures of a geometry (.json)")
        labels = image if "cells" in names else None
        out = analysis.measure(image, names, labels=labels)
        out = {"file": str(args.image), "shape": list(image.shape), **out}
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    else:
        for key, value in out.items():
            print(f"{key:>20s}: {value}")
    return 0


def _exact_measure_names():
    from morphogen.morphology.measures import EXACT_MEASURES

    return EXACT_MEASURES


def cmd_identify(args) -> int:
    """``morphogen identify``: the model of an image among the candidates (see
    :mod:`morphogen.morphology.identification`), the best written as a configuration."""
    from morphogen.image import VoxelImage
    from morphogen.morphology import identification, segmentation

    image = io.load_image(args.image, name=args.array)
    if args.voxel_size is not None:
        if len(args.voxel_size) not in (1, 3):
            raise SystemExit("--voxel-size: one value, or three")
        h = args.voxel_size * 3 if len(args.voxel_size) == 1 else args.voxel_size
        image = VoxelImage(image.data, spacing=tuple(h), origin=image.origin,
                           periodic=image.periodic, name=image.name)  # fmt: skip
    if args.periodic:
        image.periodic = True
    data = image.data
    holds = data.dtype.kind in "iub" and int(data.min()) >= 0 and int(data.max()) < args.classes
    phases = image if holds else segmentation.segment(image, args.classes, sigma=args.sigma)
    candidates = args.candidates or identification.CANDIDATES
    found = identification.identify(phases, args.phase, candidates=candidates,
                                    realizations=args.realizations, seed=args.seed)  # fmt: skip
    if args.json:
        print(json.dumps(to_jsonable(found.as_dict()), indent=2))
    else:
        if not holds:
            print(f"thresholds: {phases.metadata['thresholds']}")
        d = found.descriptors
        print(f"fraction {d.volume_fraction:.4f}, specific surface {d.specific_surface:.4g}, "
              f"{'a section' if d.planar else 'a volume'}")  # fmt: skip
        print(found.table())
    if args.output:
        best = found.best
        lengths = np.asarray(phases.data.shape, dtype=float) * np.asarray(phases.spacing)
        if found.descriptors.planar:  # the model of a section is a model of the volume
            lengths[2] = min(lengths[0], lengths[1])
        config = {
            "model": best.model.to_config(),
            "domain": {"size": [float(v) for v in lengths], "periodic": bool(phases.periodic)},
            "seed": int(args.seed),
            "realizations": 1,
        }
        path = Path(args.output)
        path.write_text(yaml.safe_dump(to_jsonable(config), sort_keys=False), encoding="utf-8")
        print(f"{path}: the configuration of {best.name}")
    return 0


def _identification_candidates() -> tuple[str, ...]:
    from morphogen.morphology.identification import CANDIDATES

    return CANDIDATES


def _sizes(text: str) -> list[int]:
    """Box sizes, in voxels per edge: integers separated by commas."""
    try:
        return [int(v) for v in text.replace(" ", "").split(",") if v]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected integers separated by commas, got {text!r}"
        ) from None


def _percolation_scaling(args, cfg) -> int:
    """``morphogen percolation --sizes``: the thresholds of the boxes, extrapolated."""
    from morphogen.analysis.percolation import family_from_config, percolation_scaling

    result = percolation_scaling(
        family_from_config(cfg, args.parameter, sized=True),
        args.sizes,
        args.lower,
        args.upper,
        nu=args.nu,
        fit_nu=args.fit_nu,
        phase=args.phase,
        axis=args.axis,
        connectivity=args.connectivity,
        periodic=args.periodic,
        method=args.method,
        realizations=args.realizations,
        tol=args.tol,
        seed=cfg.seed if args.seed is None else args.seed,
    )
    if args.json:
        out = {
            "config": str(args.config),
            "model": cfg.model.name,
            "parameter": args.parameter,
            "method": args.method,
            "threshold": result.threshold,
            "stderr": result.stderr,
            "amplitude": result.amplitude,
            "nu": result.nu,
            "nu_stderr": result.nu_stderr,
            "realizations": args.realizations,
            "sizes": result.sizes,
            "thresholds": result.thresholds,
            "brackets": result.brackets,
            "residuals": result.residuals,
        }
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    along = {"any": "any axis", "all": "the three axes"}.get(args.axis, args.axis)
    nu = f"nu = {result.nu:.4g}"
    if result.nu_stderr is not None:
        nu += f" +/- {result.nu_stderr:.2g} fitted"
    print(
        f"percolation threshold of phase {args.phase} of {cfg.model.name} along {along}, "
        f"extrapolated from {len(result.sizes)} box sizes: {args.parameter} = "
        f"{result.threshold:.4g} +/- {result.stderr:.2g} (a = {result.amplitude:.4g}, {nu}; "
        f"{args.realizations} realizations{', forest fire' if args.method == 'fire' else ''})"
    )
    print(f"{'size':>8s}  {args.parameter:>20s}  {'bracket':>21s}  residual")
    for size, threshold, (lo, hi), residual in zip(
        result.sizes, result.thresholds, result.brackets, result.residuals, strict=True
    ):
        print(f"{size:8d}  {threshold:20.4g}  {f'[{lo:.4g}, {hi:.4g}]':>21s}  {residual:+.2e}")
    return 0


def _directions(text: str):
    """Directions of percolation: axes, lattice (the axes and the diagonals) or a number."""
    if text in ("axes", "lattice"):
        return text
    try:
        count = int(text)
    except ValueError:
        count = 0
    if count < 1:
        raise argparse.ArgumentTypeError(f"expected axes, lattice or a number, got {text!r}")
    return count


def _percolation_anisotropy(args, cfg) -> int:
    """``morphogen percolation --directions``: the thresholds along directions, their
    anisotropy and the threshold tensor."""
    from morphogen.analysis.percolation import family_from_config, percolation_anisotropy

    r = percolation_anisotropy(
        family_from_config(cfg, args.parameter),
        args.lower,
        args.upper,
        directions=args.directions,
        phase=args.phase,
        connectivity=args.connectivity,
        realizations=args.realizations,
        tol=args.tol,
        seed=cfg.seed if args.seed is None else args.seed,
    )
    names = ("directions", "thresholds", "stderr", "deviations", "deviation_stderr", "ratio",
             "ratio_stderr", "tensor", "eigenvalues", "eigenvalue_stderr", "principal",
             "residuals", "samples")  # fmt: skip
    if args.json:
        out = {"config": str(args.config), "model": cfg.model.name, "parameter": args.parameter,
               "realizations": r.realizations, **{k: getattr(r, k) for k in names}}  # fmt: skip
        print(json.dumps(to_jsonable(out), indent=2))
        return 0

    def vector(v):
        return "(" + ", ".join(f"{c:+.3f}" for c in v) + ")"

    print(
        f"percolation thresholds of phase {args.phase} of {cfg.model.name} along "
        f"{len(r.directions)} directions (across the cores of the inscribed ball, forest fire, "
        f"{r.realizations} realizations): largest over smallest {r.ratio:.4g} +/- "
        f"{r.ratio_stderr:.2g}"
    )
    if np.all(np.isfinite(r.eigenvalues)):
        axes = zip(r.eigenvalues, r.eigenvalue_stderr, r.principal, strict=True)
        terms = (f"{v:.4g} +/- {e:.2g} along {vector(a)}" for v, e, a in axes)
        print("threshold tensor: " + "; ".join(terms))
    print(f"{'direction':>24s}  {args.parameter:>20s}  {'stderr':>8s}  {'deviation':>10s}  paired")
    for n, t, e, d, p in zip(r.directions, r.thresholds, r.stderr, r.deviations,
                             r.deviation_stderr, strict=True):  # fmt: skip
        print(f"{vector(n):>24s}  {t:20.4g}  {e:8.2g}  {d:+10.2e}  {p:.2g}")
    return 0


def _fractions(text: str) -> list[float]:
    """Fractions of a sweep: numbers separated by commas."""
    try:
        return [float(v) for v in text.replace(" ", "").split(",") if v]
    except ValueError:
        raise argparse.ArgumentTypeError(
            f"expected numbers separated by commas, got {text!r}"
        ) from None


#: The solvers of the voxels of ``morphogen percolation --solver``, as the output names them
_SOLVED = {"fft": "FFT", "fe": "voxel FE"}


def _rigidity(args, cfg, family):
    """The rigidity threshold of the --sizes: where the elastic moduli of the phase vanish
    (``--rigidity``, and the threshold of ``--exponent elastic``)."""
    from morphogen.analysis.percolation import rigidity_threshold

    return rigidity_threshold(
        family,
        args.sizes,
        args.lower,
        args.upper,
        nu=args.nu,
        fit_nu=args.fit_nu and not args.exponent,
        phase=args.phase,
        axis=args.axis,
        cut=args.cut,
        realizations=args.realizations,
        tol=args.tol,
        device=args.device,
        solver=args.solver,
        seed=cfg.seed if args.seed is None else args.seed,
    )


def _percolation_rigidity(args, cfg) -> int:
    """``morphogen percolation --rigidity``: the rigidity threshold of the boxes, where the
    elastic moduli of the phase vanish, extrapolated."""
    from morphogen.analysis.percolation import family_from_config

    if not args.sizes:
        raise ValueError("--rigidity: give the box sizes of the finite-size scaling (--sizes)")
    if args.axis not in ("x", "y", "z"):
        raise ValueError(f"--rigidity: along one axis (x, y or z), got {args.axis!r}")
    r = _rigidity(args, cfg, family_from_config(cfg, args.parameter, sized=True))
    if args.json:
        names = ("threshold", "stderr", "amplitude", "nu", "nu_stderr", "sizes", "thresholds",
                 "brackets", "residuals", "cut", "contrast", "floppy", "rigid", "solver",
                 "solutions", "decided", "unresolved", "iterations", "residual")  # fmt: skip
        out = {"config": str(args.config), "model": cfg.model.name, "parameter": args.parameter,
               "criterion": "rigidity", "realizations": args.realizations,
               **{k: getattr(r, k) for k in names},
               "probabilities": [one.probabilities for one in r.results],
               "fractions": [one.fractions for one in r.results]}  # fmt: skip
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    nu = f"nu = {r.nu:.4g}"
    if r.nu_stderr is not None:
        nu += f" +/- {r.nu_stderr:.2g} fitted"
    print(
        f"rigidity threshold of phase {args.phase} of {cfg.model.name} along {args.axis}, "
        f"extrapolated from {len(r.sizes)} box sizes: {args.parameter} = {r.threshold:.4g} "
        f"+/- {r.stderr:.2g} (a = {r.amplitude:.4g}, {nu}; {args.realizations} realizations "
        f"bearing a uniaxial strain above {r.cut:.2g} of the Young's modulus of the phase, the "
        "other phases void)"
    )
    print(
        f"{r.solutions} {_SOLVED[r.solver]} solutions ({r.decided} images decided by their "
        f"connectivity or inclusion, {r.unresolved} energies above the cut unresolved by the "
        f"stress average), at most {r.iterations} iterations; moduli solved: floppy up to "
        f"{r.floppy:.2g}, rigid from {r.rigid:.2g}"
    )
    print(f"{'size':>8s}  {args.parameter:>20s}  {'bracket':>21s}  residual")
    for size, threshold, (lo, hi), residual in zip(
        r.sizes, r.thresholds, r.brackets, r.residuals, strict=True
    ):
        print(f"{size:8d}  {threshold:20.4g}  {f'[{lo:.4g}, {hi:.4g}]':>21s}  {residual:+.2e}")
    return 0


def _percolation_exponent(args, cfg) -> int:
    """``morphogen percolation --exponent``: the critical exponent of the conductivity or of
    the elastic moduli, by finite-size scaling at the threshold (extrapolated first by the
    same sizes unless given: that of the connectivity for the conductivity, that of the
    moduli, the rigidity, for the elastic moduli)."""
    from morphogen.analysis.percolation import (
        _extrapolated_threshold,
        family_from_config,
        percolation_exponent,
        percolation_scaling,
    )

    if not args.sizes:
        raise ValueError("--exponent: give the box sizes of the finite-size scaling (--sizes)")
    if args.axis not in ("x", "y", "z"):
        raise ValueError(f"--exponent: along one axis (x, y or z), got {args.axis!r}")
    family = family_from_config(cfg, args.parameter, sized=True)
    seed = cfg.seed if args.seed is None else args.seed
    scaling, threshold, stderr = None, args.threshold, args.threshold_stderr
    criterion = "given" if threshold is not None else "connectivity"
    if threshold is None and args.exponent == "elastic":
        criterion, scaling = "rigidity", _rigidity(args, cfg, family)
        threshold, error = _extrapolated_threshold(scaling, args.lower, args.upper)
        stderr = error if stderr is None else stderr
    elif threshold is None:
        scaling = percolation_scaling(
            family,
            args.sizes,
            args.lower,
            args.upper,
            nu=args.nu,
            phase=args.phase,
            axis=args.axis,
            connectivity=args.connectivity,
            periodic=args.periodic,
            method=args.method,
            realizations=args.realizations,
            tol=args.tol,
            seed=seed,
        )
        threshold, error = _extrapolated_threshold(scaling, args.lower, args.upper)
        stderr = error if stderr is None else stderr
    r = percolation_exponent(
        family,
        args.sizes,
        threshold,
        threshold_stderr=stderr or 0.0,
        fractions=args.fractions or (),
        physics=args.exponent,
        phase=args.phase,
        axis=args.axis,
        contrast=args.contrast,
        nu=args.nu,
        realizations=args.realizations,
        device=args.device,
        solver=args.solver,
        seed=None if seed is None else seed + 1,
    )
    name = "t" if r.physics == "thermal" else "f"
    total = float(np.hypot(r.stderr, r.threshold_error))
    if args.json:
        out = {"config": str(args.config), "model": cfg.model.name, "parameter": args.parameter,
               "physics": r.physics, "threshold": r.threshold,
               "threshold_stderr": stderr or 0.0, "exponent": r.exponent, "stderr": r.stderr,
               "threshold_error": r.threshold_error, "error": total, "ratio": r.ratio,
               "amplitude": r.amplitude, "nu": r.nu, "contrast": r.contrast,
               "realizations": r.realizations, "sizes": r.sizes, "means": r.means,
               "mean_stderr": r.mean_stderr, "residuals": r.residuals,
               "fractions": r.fractions, "values": r.values, "value_stderr": r.value_stderr,
               "sweep": r.sweep, "sweep_exponents": r.sweep_exponents,
               "sweep_stderr": r.sweep_stderr, "sweep_threshold_error": r.sweep_threshold_error,
               "solver": r.solver, "iterations": r.iterations, "residual": r.residual}  # fmt: skip
        out["threshold_criterion"] = criterion
        if scaling is not None:
            out["threshold_sizes"], out["thresholds"] = scaling.sizes, scaling.thresholds
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    prop = "conductivity" if r.physics == "thermal" else "uniaxial-strain modulus"
    origin = {"given": "given", "connectivity": "extrapolated",
              "rigidity": "extrapolated from the moduli"}[criterion]  # fmt: skip
    print(
        f"critical exponent of the {prop} of phase {args.phase} of {cfg.model.name} along "
        f"{args.axis}: {name} = {r.exponent:.3f} +/- {total:.2g} ({name}/nu = {r.ratio:.4g}, "
        f"nu = {r.nu:.4g}; statistical {r.stderr:.2g}, from the threshold {r.threshold_error:.2g})"
    )
    print(
        f"at the threshold {args.parameter} = {r.threshold:.4g} +/- {stderr or 0.0:.2g} "
        f"({origin}), contrast {r.contrast:.2g}, {r.realizations} realizations per size, at "
        f"most {r.iterations} iterations of the {_SOLVED[r.solver]} solver"
    )
    print(f"{'size':>8s}  {'mean':>12s}  {'stderr':>10s}  residual")
    for size, mean, error, residual in zip(r.sizes, r.means, r.mean_stderr, r.residuals,
                                           strict=True):  # fmt: skip
        print(f"{size:8d}  {mean:12.4e}  {error:10.2e}  {residual:+.2e}")
    if r.sweep.size:
        fractions = ", ".join(f"{f:.4g}" for f in r.sweep)
        print(f"sweep over {args.parameter} = {fractions}:")
        for size, e, s, d in zip(r.sizes, r.sweep_exponents, r.sweep_stderr,
                                 r.sweep_threshold_error, strict=True):  # fmt: skip
            print(f"{size:8d}  {name} = {e:.3f} +/- {s:.2g} (from the threshold {d:.2g})")
    return 0


def cmd_percolation(args) -> int:
    from morphogen.analysis.percolation import family_from_config, percolation_threshold

    cfg = load_config(args.config)
    if args.rigidity and args.exponent == "thermal":
        raise ValueError("--rigidity: the threshold of the elastic moduli, for --exponent elastic")
    if args.connectivity is None:  # the FFT solvers join voxels through their nodes
        args.connectivity = 26 if args.exponent else 6
    if args.exponent:
        if args.periodic is None:  # and are periodic
            args.periodic = True
        return _percolation_exponent(args, cfg)
    if args.rigidity:
        return _percolation_rigidity(args, cfg)
    if args.directions is not None:
        return _percolation_anisotropy(args, cfg)
    if args.sizes:
        return _percolation_scaling(args, cfg)
    result = percolation_threshold(
        family_from_config(cfg, args.parameter),
        args.lower,
        args.upper,
        phase=args.phase,
        axis=args.axis,
        connectivity=args.connectivity,
        periodic=args.periodic,
        method=args.method,
        realizations=args.realizations,
        tol=args.tol,
        seed=cfg.seed if args.seed is None else args.seed,
    )
    lo, hi = result.bracket
    if args.json:
        out = {
            "config": str(args.config),
            "model": cfg.model.name,
            "parameter": args.parameter,
            "method": args.method,
            "threshold": result.threshold,
            "bracket": [lo, hi],
            "realizations": result.realizations,
            "fractions": result.fractions,
            "probabilities": result.probabilities,
        }
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    along = {"any": "any axis", "all": "the three axes"}.get(args.axis, args.axis)
    print(
        f"percolation threshold of phase {args.phase} of {cfg.model.name} along {along}: "
        f"{args.parameter} = {result.threshold:.4g} in [{lo:.4g}, {hi:.4g}] "
        f"({result.realizations} realizations{', forest fire' if args.method == 'fire' else ''})"
    )
    print(f"{args.parameter:>20s}  probability")
    for fraction, probability in zip(result.fractions, result.probabilities, strict=True):
        print(f"{fraction:20.4g}  {probability:11.3f}")
    return 0


#: The theories of the beams of ``morphogen frame-stiffness``
BEAM_THEORIES = ("euler-bernoulli", "timoshenko")


def _realization(path: Path, seed: int | None, realization: int):
    """A realization of a file and its configuration: a geometry (.json, as ``morphogen
    run`` writes them; None) or a configuration, whose model is realized in its domain as
    the realization ``realization`` of its batch run (``seed``: the configuration's when
    None)."""
    from morphogen.models.base import Microstructure
    from morphogen.seeding import derive_seed

    if path.suffix.lower() == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict) and "kind" in data:
            if seed is not None or realization:
                raise ValueError("--seed, --realization: the realizations of a configuration")
            return Microstructure.from_dict(data), None
    cfg = load_config(path)
    if realization < 0:
        raise ValueError("--realization: an index from 0")
    seed = cfg.seed if seed is None else seed
    return cfg.model.generate(cfg.domain, derive_seed(seed, realization)), cfg


def _limits(pairs) -> dict:
    """The limits ``name=value`` of the command line (``min_wall=0.3 mm``, ``overhang=40``):
    numbers alone are in the unit of the part, strings keep their units."""
    out = {}
    for pair in pairs or ():
        name, sep, value = pair.partition("=")
        if not sep or not name.strip():
            raise ValueError(f"--limit: name=value, got {pair!r}")
        value = value.strip()
        try:
            out[name.strip()] = float(value)
        except ValueError:
            out[name.strip()] = value
    return out


def cmd_printability(args) -> int:
    """The printability of a part by an additive manufacturing process: the findings of
    its checks, its report and the map of its faults; the part made printable and written
    as STL or 3MF (its surface, or its struts as beams); its toolpath as 3MF. ``--list``:
    the processes and their limits; ``--literature``: the limits of the process against the
    peer-reviewed literature. The exit code is 1 for a part that is not printable with
    ``--strict``."""
    from morphogen import printing

    if args.literature:
        found = printing.compare_literature(args.process, args.unit or "mm")
        if args.json:
            print(json.dumps([{"criterion": c.criterion, "value": c.value, "unit": c.unit,
                               "verdict": c.verdict,
                               "evidence": [e.describe(c.unit) for e in c.evidence]}
                              for c in found], indent=2))  # fmt: skip
            return 0
        proc = printing.get_process(args.process)
        print(f"{proc.title} ({proc.category}): its limits against the literature")
        for c in found:
            print(c.describe())
        refs = printing.literature.literature_sources()
        keys = sorted({e.source for c in found for e in c.evidence})
        if keys:
            print("\nReferences:")
            print("\n".join(f"  [{k}] {refs[k]}" for k in keys))
        return 0
    if args.list:
        rows = []
        for name in printing.list_processes():
            p = printing.get_process(name)
            lim = p.lengths("mm")
            rows.append({"process": name, "category": p.category, "title": p.title,
                         **{k: lim[k] for k in ("layer", "min_wall", "min_strut", "min_hole",
                                                "drain", "gap")},
                         "overhang": p.overhang, "strut_overhang": p.strut_angle,
                         "supports": p.supports})  # fmt: skip
        if args.json:
            print(json.dumps(rows, indent=2))
            return 0
        width = max(len(r["process"]) for r in rows) + 1

        def cell(v, w=7):
            return f"{'-':>{w}}" if v is None else f"{v:>{w}.3g}"

        print(f"{'process':<{width}} {'category':<9} {'layer':>7} {'wall':>7} {'strut':>7} "
              f"{'hole':>7} {'drain':>7} {'gap':>7} {'overhang':>9} {'struts':>7}  "
              "(mm, degrees from the plate)")  # fmt: skip
        for r in rows:
            print(f"{r['process']:<{width}} {r['category']:<9} {cell(r['layer'])} "
                  f"{cell(r['min_wall'])} {cell(r['min_strut'])} {cell(r['min_hole'])} "
                  f"{cell(r['drain'])} {cell(r['gap'])} {cell(r['overhang'], 9)} "
                  f"{cell(r['strut_overhang'])}")  # fmt: skip
        return 0
    if args.file is None:
        raise ValueError("printability: a configuration, a geometry (.json) or an image")
    path = Path(args.file)
    if path.suffix.lower().lstrip(".") in io.IMAGE_FORMATS:
        if args.seed is not None or args.realization:
            raise ValueError("--seed, --realization: the realizations of a configuration")
        part = io.load_image(path, args.array)
    else:
        part, _ = _realization(path, args.seed, args.realization)
    limits = _limits(args.limit)
    common = {"unit": args.unit, "voxel_size": args.voxel_size, "build": args.build,
              "solid": args.solid}  # fmt: skip
    report = printing.printability(part, args.process, **common, **limits)
    written = []
    if args.report:
        written.append(report.write(args.report))
    if args.map:
        written.append(io.save_image(report.map, args.map))
    fixed = None
    if args.fix:
        fixed = printing.make_printable(part, report.process, fixes=args.fix, **common)
    if args.output:
        target = fixed if fixed is not None else part
        out = printing.write_part(target, args.output, beams=args.beams, unit=report.unit,
                                  voxel_size=args.voxel_size)  # fmt: skip
        written.extend(out if isinstance(out, list) else [out])
    if args.toolpath:
        from morphogen.printing.toolpaths import toolpath

        path_ = toolpath(fixed if fixed is not None else part, report.process, unit=report.unit)
        written.append(path_.write(args.toolpath))
    if args.json:
        out = report.to_dict()
        out["written"] = [str(w) for w in written]
        print(json.dumps(to_jsonable(out), indent=2))
    else:
        print(report)
        for w in written:
            print(f"written: {w}")
    return 1 if args.strict and not report.printable else 0


def cmd_frame_stiffness(args) -> int:
    """The stiffness of the frame of beams of a realization of a network model (its
    framework, kept in its metadata): the stiffness, engineering constants, energy split,
    affine ratio and non-affinity, and Ban et al.'s softening coefficients, against
    replicas of the stiffness of the beams on request."""
    from morphogen.homogenization.frames import cowper_coefficient
    from morphogen.homogenization.networks import (
        frame_stiffness,
        network_frame,
        softening,
        softening_coefficients,
    )
    from morphogen.homogenization.postprocess import notation

    if args.replicas:
        if not args.softening:
            raise ValueError("--replicas: of the modes of --softening")
        if args.replicas < 2:
            raise ValueError("--replicas: at least 2 (0: the coefficients alone)")
        if min(args.cv) < 0 or (args.distribution == "bimodal" and max(args.cv) >= 1):
            raise ValueError("--cv: non-negative (below 1 for the bimodal law)")
    elif args.table or args.figure:
        raise ValueError("--table, --figure: of the replicas (--replicas N)")
    micro, cfg = _realization(Path(args.file), args.seed, args.realization)
    timoshenko = args.beams == "timoshenko"
    if args.shear_coefficient is not None and not timoshenko:
        raise ValueError("--shear-coefficient: of Timoshenko beams (--beams timoshenko)")
    kappa = None
    if timoshenko:
        kappa = "cowper" if args.shear_coefficient is None else args.shear_coefficient
    frame = network_frame(micro, young=args.young, poisson=args.poisson, shear_coefficient=kappa,
                          rigid_joints=args.rigid_joints)  # fmt: skip
    result = frame_stiffness(frame)
    dim = result.dimension
    axis = "xyz".index(args.axis)
    if axis >= dim:
        raise ValueError("--axis: x or y for a plane network")
    out = {
        "file": str(args.file),
        "model": micro.model.name if micro.model is not None else micro.kind,
        "seed": None if cfg is None else (cfg.seed if args.seed is None else args.seed),
        "realization": None if cfg is None else args.realization,
        "dimension": dim,
        "nodes": len(frame.nodes),
        "beams": len(frame.beams),
        "radius": float(np.sqrt(frame.area[0] / np.pi)),
        "theory": args.beams,
        "shear_coefficient": None,
        "rigid_joints": args.rigid_joints,
        "young": args.young,
        "poisson": args.poisson,
        "fibre_volume_fraction": result.density,
        "mean_length": result.mean_length,
        "stiffness": result.stiffness,
        "compliance": result.compliance(),
        "notation": notation(result.stiffness),
        "affine": result.affine,
        "engineering": result.engineering(),
        "axes": result.by_axis(),
        "summary": result.summary(args.young),
    }
    if timoshenko:
        cowper = kappa == "cowper"
        out["shear_coefficient"] = float(cowper_coefficient(args.poisson) if cowper else kappa)
    studies = []
    if args.softening:
        out["softening"] = {"axis": args.axis}
        for mode in dict.fromkeys(args.softening):
            if args.replicas:
                options = {"law": args.distribution, "axis": axis, "seed": args.replica_seed}
                study = softening(frame, mode, args.cv, replicas=args.replicas, **options)
                studies.append(study)
                c = study.coefficients
            else:
                c = softening_coefficients(frame, mode, axis)
            out["softening"][mode] = {"young": c["young"], "s": c["mean"], "v": c["variance"]}
    written = []
    if studies:
        rows = [row for study in studies for row in study.rows()]
        out["replicas"] = {"axis": args.axis, "distribution": args.distribution,
                           "replicas": args.replicas, "seed": args.replica_seed,
                           "cv": list(args.cv), "rows": rows}  # fmt: skip
        if args.table:
            with open(args.table, "w", encoding="utf-8", newline="") as file:
                writer = csv.DictWriter(file, list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)
            written.append(f"table of the replicas written to {args.table}")
        if args.figure:
            from morphogen.viz.export import save_figure
            from morphogen.viz.figures import softening_figure

            title = (f"{out['model']}: replicas along {args.axis}, {args.distribution} law, "
                     f"{args.replicas} per CV")  # fmt: skip
            save_figure(softening_figure(studies, title=title), args.figure)
            written.append(f"figure of the replicas written to {args.figure}")
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    else:
        _print_frame_stiffness(out)
        for line in written:
            print(line)
    return 0


def cmd_particle_network(args) -> int:
    """The conduction through the contacts and the tunnelling gaps between the particles of a
    realization of a model, or of several: the critical gaps, the conductivities at the
    tunnelling lengths, the junctions that hold them back."""
    from morphogen.homogenization.particle_networks import ParticleNetwork, network_study

    lengths = [float(v) for v in args.length]
    options = {"conductance": args.conductance, "drop": args.drop}
    path = Path(args.file)
    if args.realizations > 1:
        if args.realization:
            raise ValueError("--realization: of a single one (--realizations 1)")
        if path.suffix.lower() == ".json":
            raise ValueError("--realizations: of a configuration, not of a geometry")
        cfg = load_config(path)
        seed = cfg.seed if args.seed is None else args.seed
        study = network_study(cfg.model, cfg.domain, lengths, realizations=args.realizations,
                              seed=seed, phases=args.phases, **options)  # fmt: skip
        rows = study.rows()
        out = {"file": str(path), "model": cfg.model.name, "seed": seed,
               "realizations": study.realizations, "particles": study.names,
               "conductance": args.conductance, "rows": rows}  # fmt: skip
        gap, error = study.critical_gap()
        text = [f"{cfg.model.name}: {study.realizations} realizations of seed {seed}, volume "
                f"fraction {study.fractions.mean():.4g}",
                f"critical gap {gap:.5g} +- {error:.2g} (standard error)"]  # fmt: skip
        for row in rows:
            text.append(
                f"tunnelling length {row['tunnelling_length']:g}: log10 of the conductivity "
                f"{row['log10_conductivity']:.3f} +- {row['log10_conductivity_error']:.2g}"
            )
    else:
        micro, cfg = _realization(path, args.seed, args.realization)
        network = ParticleNetwork(micro, phases=args.phases)
        name = micro.model.name if micro.model is not None else micro.kind
        gaps = network.critical_gaps()
        rows = []
        text = [f"{name}: {network.conductors} particles, volume fraction "
                f"{network.volume_fraction:.4g}",
                "critical gaps along x, y, z: " + ", ".join(f"{g:.5g}" for g in gaps)]  # fmt: skip
        for length in lengths:
            found = network.conductivity(length, **options)
            row = found.to_dict()
            text.append(f"tunnelling length {length:g}: log10 of the conductivity along x, y, z: "
                        + ", ".join(f"{v:.3f}" for v in found.log10))  # fmt: skip
            if args.shares and len(network):
                for (a, b), part in network.shares(length, **options).items():
                    row[f"share {a} - {b}"] = part
                    text.append(f"  lost between {a} and {b}: {100 * part:.1f} %")
            rows.append(row)
        seed = None if cfg is None else (cfg.seed if args.seed is None else args.seed)
        out = {"file": str(path), "model": name, "seed": seed,
               "realization": None if cfg is None else args.realization,
               "particles": network.kind_names, "volume_fraction": network.volume_fraction,
               "critical_gaps": gaps, "conductance": args.conductance, "rows": rows}  # fmt: skip
    if args.table:
        with open(args.table, "w", encoding="utf-8", newline="") as file:
            writer = csv.DictWriter(file, list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
        text.append(f"table written to {args.table}")
    print(json.dumps(to_jsonable(out), indent=2) if args.json else "\n".join(text))
    return 0


def cmd_synergy(args) -> int:
    """The test of hybrids of two fillers against each filler alone and against the additive
    rule: on measured values (a CSV file), or on the computed conduction of a mixture."""
    from morphogen.homogenization.hybrid_fillers import (
        hybrid_of,
        hybrid_study,
        read_compositions,
        synergy,
    )

    path = Path(args.file)
    out: dict = {"file": str(path)}
    text: list[str] = []
    if path.suffix.lower() in (".yaml", ".yml"):
        if args.length is None:
            raise ValueError("--length: the tunnelling length, for a computed hybrid")
        cfg = load_config(path)
        fillers, contents, options = hybrid_of(cfg.model)
        seed = cfg.seed if args.seed is None else args.seed
        study = hybrid_study(fillers, cfg.domain, [contents], length=args.length, seed=seed,
                             alone=args.alone, realizations=args.realizations,
                             level=args.level, **options)  # fmt: skip
        tests = study.tests
        out |= {"tunnelling_length": args.length, "seed": seed, "compositions": study.rows()}
        for row in study.rows():
            a, b = (f"{name} {row[name]:.4g}" for name in study.names)
            text.append(f"{a}, {b}: critical gap {row['critical_gap']:.4g}, log10 of the "
                        f"conductivity {row['log10_conductivity']:.3f} +- "
                        f"{row['log10_conductivity_error']:.2g}")  # fmt: skip
    else:
        if args.length is not None or args.alone is not None:
            raise ValueError("--length, --alone: of a computed hybrid (a configuration)")
        data, names = read_compositions(path)
        tests = synergy(data, names=names, better=args.better, level=args.level)
    out["tests"] = [test.to_dict() for test in tests]
    text += [test.text() for test in tests]
    print(json.dumps(to_jsonable(out), indent=2) if args.json else "\n".join(text))
    return 0


def cmd_electrodes(args) -> int:
    """The resistance of the electrodes and that of the material from readings at two spacings or
    more (a CSV file of one material or several)."""
    from morphogen.homogenization.electrode_contacts import electrode_contacts, read_spacings

    out, text = {}, []
    for name, readings in read_spacings(args.file).items():
        found = electrode_contacts(readings, section=args.section, level=args.level)
        out[name] = found.to_dict()
        text += ([f"{name}:"] if name else []) + [found.text()]
    if args.json:
        print(json.dumps(to_jsonable(out if set(out) != {""} else out[""]), indent=2))
    else:
        print("\n".join(text))
    return 0


def cmd_dma(args) -> int:
    """The storage and loss moduli of a dynamic mechanical analysis: whether they agree, and the
    viscoelastic material that they give."""
    from morphogen.homogenization.dynamic_tests import read_dynamic_test

    test = read_dynamic_test(args.file, modulus=args.modulus)
    check = test.check(args.tolerance)
    out = {
        "file": str(args.file),
        "frequencies": test.frequencies,
        "consistent": check.consistent,
        "largest_error": {"storage": check.storage, "loss": check.loss, "frequency": check.worst},
        "tolerance": check.tolerance,
        "local_ratio": check.local,
    }
    text = [check.text(), "frequency (Hz), loss modulus over pi/2 times the slope of the storage "
            "modulus (1: they agree locally):"]  # fmt: skip
    text += [f"  {f:g}: {r:.2f}" for f, r in zip(test.frequencies, check.local, strict=True)]
    if args.poisson is not None or args.bulk is not None:
        law = test.material(poisson=args.poisson, bulk=args.bulk, per_decade=args.per_decade)
        out["material"] = law.to_config()
        low, high = test.times
        out["times"] = [low, high]
        text.append(
            f"material: instantaneous Young's modulus {law.young:.5g}, Poisson's ratio "
            f"{law.poisson:.4f}; its relaxation known from {low:.3g} to {high:.3g} s"
        )
        if args.output:
            target = Path(args.output)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                yaml.safe_dump(to_jsonable(law.to_config()), sort_keys=False), encoding="utf-8"
            )
            text.append(f"written {target}")
        else:
            text.append(yaml.safe_dump(to_jsonable(law.to_config()), sort_keys=False).rstrip())
    elif args.output:
        raise ValueError("--output: the material needs --poisson or --bulk")
    print(json.dumps(to_jsonable(out), indent=2) if args.json else "\n".join(text))
    return 0


def _print_frame_stiffness(out: dict) -> None:
    """The text of ``morphogen frame-stiffness`` (``out``: its JSON output)."""
    plane = out["dimension"] == 2
    seed = ""
    if out["realization"] is not None:
        seed = f", realization {out['realization']}"
        seed += "" if out["seed"] is None else f" of seed {out['seed']}"
    beams = "Timoshenko" if out["theory"] == "timoshenko" else "Euler-Bernoulli"
    if out["shear_coefficient"] is not None:
        beams += f" beams (shear coefficient {out['shear_coefficient']:.4g})"
    else:
        beams += " beams"
    joints = ""
    if out["rigid_joints"] is not None:
        joints = f", rigid over {out['rigid_joints']:g} radii at the joints"
    print(
        f"{out['model']}{seed}: a {'plane ' if plane else ''}frame of {out['beams']} {beams} "
        f"of radius {out['radius']:.4g} between {out['nodes']} nodes{joints} (fibres "
        f"E = {out['young']:g}, nu = {out['poisson']:g}); fibre volume "
        f"{'per unit area' if plane else 'fraction'} {out['fibre_volume_fraction']:.4g}, mean "
        f"length {out['mean_length']:.4g}"
    )
    units = ("of the modulus of the fibres", "its inverse")
    if plane:
        units = ("of the modulus of the fibres times a length (per unit area)", "its inverse")
    _print_elastic(out["stiffness"], out["compliance"], units)
    constants = ", ".join(f"{k} {v:.5g}" for k, v in out["engineering"].items())
    print(f"engineering constants: {constants}")
    rows = out["axes"]
    parts = [k for k in ("stretching", "bending", "torsion", "shear") if k in rows[0]]
    print(f"{'uniaxial stress':>15s} {'E':>11s} {'nu':>7s} {'E/E_affine':>10s}"
          + "".join(f" {k:>10s}" for k in parts) + f" {'non-affinity':>12s}")  # fmt: skip
    for row in rows:
        print(f"{'along ' + row['axis']:>15s} {row['young']:11.5g} {row['poisson']:7.4f} "
              f"{row['affinity']:10.4f}" + "".join(f" {row[k]:10.4f}" for k in parts)
              + f" {row['nonaffinity']:12.4g}")  # fmt: skip
    means = ", ".join(f"{k} {v:.5g}" for k, v in out["summary"].items())
    print(f"means over the axes, the moduli relative to that of the fibres: {means}")
    if "softening" in out:
        print("softening of non-identical beams (Ban et al. 2016) under a uniaxial stress "
              f"along {out['softening']['axis']}: (E0 - <E>)/E0 = s CV^2, var(E)/E0^2 = v "
              "CV^2")  # fmt: skip
        print(f"{'mode':>10s} {'s':>9s} {'v':>11s}")
        for mode, c in out["softening"].items():
            if mode != "axis":
                print(f"{mode:>10s} {c['s']:9.4g} {c['v']:11.4g}")
    if "replicas" in out:
        r = out["replicas"]
        print(f"replicas ({r['distribution']} law, {r['replicas']} per CV, seed {r['seed']}): "
              "the mean of E/E0, plain and corrected by the control variate, against 1 - s "
              "CV^2; var(E)/E0^2 against v CV^2")  # fmt: skip
        print(f"{'mode':>10s} {'CV':>6s} {'<E>/E0':>9s} {'+-':>8s} {'corrected':>9s} {'+-':>8s} "
              f"{'1 - s CV^2':>10s} {'var/E0^2':>10s} {'+-':>8s} {'v CV^2':>10s}")  # fmt: skip
        for row in r["rows"]:
            print(f"{row['mode']:>10s} {row['cv']:6.3g} {row['mean']:9.6f} "
                  f"{row['mean_error']:8.2g} {row['corrected']:9.6f} "
                  f"{row['corrected_error']:8.2g} {row['theory']:10.6f} {row['scatter']:10.4g} "
                  f"{row['scatter_error']:8.2g} {row['theory_scatter']:10.4g}")  # fmt: skip


def cmd_fit_rule(args) -> int:
    """Cellular-automaton rule whose structures match the morphology of an image, on the
    square grid or on the cells of another tiling (``--tiling``)."""
    from morphogen.automata.tilings import PLANAR, QUASIPERIODIC
    from morphogen.design.search import fit_rule

    image = io.load_image(args.image, name=args.array)
    if image.data.dtype.kind == "f":
        raise ValueError("fit-rule needs a phase image (not partial volumes)")
    planar = image.shape[2] == 1
    if planar and args.tiling not in PLANAR:
        raise ValueError(f"--tiling {args.tiling}: three-dimensional images only")
    n = args.lattice or (64 if planar else 24)
    shape = (n, n, 1) if planar else (n, n, n)

    def progress(generation, genome, cost):
        log.info("generation %d: cost %.4g", generation, cost)

    fit = fit_rule(
        image,
        neighbourhood=args.neighbourhood,
        dims=2 if planar else 3,
        lattice=args.tiling,
        shape=shape,
        steps=args.steps,
        initial_fraction=args.initial_fraction,
        population=args.population,
        generations=args.generations,
        rng=np.random.default_rng(args.seed),
        callback=progress,
    )
    names = ["volume_fraction", "interface_density"] + [
        f"correlation_{h}" for h in range(1, len(fit.target) - 1)
    ]
    out = {
        "rule": fit.rule,
        "tiling": args.tiling,
        "initial_fraction": fit.initial_fraction,
        "cost": fit.cost,
        "evaluations": fit.evaluations,
        "target": dict(zip(names, fit.target.tolist(), strict=True)),
        "fitted": dict(zip(names, fit.descriptors.tolist(), strict=True)),
    }
    if args.output:
        h = float(np.mean(image.spacing[:2] if planar else image.spacing))
        lengths = [float(v) for v in np.asarray(image.shape) * np.asarray(image.spacing)]
        config = {
            "model": {
                "type": "cellular_automaton",
                "rule": fit.rule,
                "neighbourhood": args.neighbourhood,
                "steps": args.steps,
                "initial_fraction": round(fit.initial_fraction, 4),
                "cell_size": h,
                "dimension": 2 if planar else 3,
            },
            "domain": {"size": lengths, "periodic": args.tiling not in QUASIPERIODIC},
            "seed": 1,
            "voxels": {"shape": list(image.shape)},
            "outputs": {"directory": "out/fitted_rule", "name": "automaton", "image": ["vti"]},
            "analysis": ["volume_fraction", "specific_surface", "connectivity"],
        }
        if args.tiling != "square":
            config["model"]["lattice"] = args.tiling
        Path(args.output).write_text(
            f"# Cellular automaton fitted to {Path(args.image).name} (morphogen fit-rule)\n"
            + yaml.safe_dump(config, sort_keys=False),
            encoding="utf-8",
        )
        out["config"] = str(args.output)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    else:
        on = f", {args.tiling} tiling" if args.tiling != "square" else ""
        print(f"rule: {fit.rule}  (initial fraction {fit.initial_fraction:.3f}{on})")
        print(f"cost: {fit.cost:.4g} after {fit.evaluations} evaluations")
        print(f"{'descriptor':>18s} {'target':>9s} {'fitted':>9s}")
        for name in names:
            print(f"{name:>18s} {out['target'][name]:9.4f} {out['fitted'][name]:9.4f}")
        if args.output:
            print(f"configuration written to {args.output}")
    return 0


def cmd_learn(args) -> int:
    """A behaviour learned from data (:mod:`morphogen.learning`) of a configuration file:
    the data, the training, the errors, the file of the model."""
    from morphogen.learning import learn

    path = Path(args.config)
    loaded = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
    cfg = loaded.get("learning", loaded) if isinstance(loaded, dict) else None
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: a mapping of the learning (or a 'learning' mapping)")
    cfg = dict(cfg)
    # the files of the command line from the current directory, those of the file from it
    for key, value in (("output", args.output), ("save_data", args.data)):
        if value is not None:
            cfg[key] = str(Path(value).resolve())
    cfg.setdefault("output", f"{path.stem}.npz")
    overrides = (("model", "kind", args.model), ("training", "epochs", args.epochs),
                 ("data", "paths", args.paths), ("data", "seed", args.seed),
                 ("model", "seed", args.seed), ("training", "seed", args.seed))  # fmt: skip
    for section, key, value in overrides:
        if value is not None:
            cfg[section] = {**(cfg.get(section) or {}), key: value}

    def progress(epoch, train_loss, validation_loss):
        if epoch % 10 == 0:
            log.info("epoch %d: loss %.4g, validation %.4g", epoch, train_loss, validation_loss)

    _, out = learn(cfg, base=path.parent, callback=progress)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    t, v = out["training"], out["validation"]
    print(
        f"{out['model']} model, {out['paths']} paths of {out['points']} points: {t['epochs']} "
        f"epochs ({t['time_s']:.1f} s), the best {t['best_epoch']}; validation paths: relative "
        f"error {v['relative']:.4f} (mean {v['mean']:.4f}, max {v['max']:.4f})"
    )
    if "test" in out:  # held out of the training and of its early stopping
        e = out["test"]
        print(
            f"test paths: relative error {e['relative']:.4f} (mean {e['mean']:.4f}, max "
            f"{e['max']:.4f})"
        )
    if "band" in out:
        b = out["band"]
        widths = ", ".join(f"{w:.4g}" for w in b["halfwidths"])
        covered = (
            f"; it holds over {b['coverage']:.3f} of the test paths" if "coverage" in b else ""
        )
        print(
            f"conformal band at the level {b['level']} ({b['n']} calibration paths): ± "
            f"[{widths}]{covered}"
        )
    c = out["cost"]
    pays = (
        f"pays off beyond {c['break_even']:.1f} new paths"
        if np.isfinite(c["break_even"])
        else "never pays off"
    )
    print(
        f"cost: {c['solve']:.3g} s per path solved, {c['train']:.3g} s of training, "
        f"{c['infer']:.3g} s per path predicted: the model {pays}"
    )
    for name, row in out.get("tests", {}).items():
        failed = f" (failed: {row['failed']})" if "failed" in row else ""
        print(
            f"path {name}: stress gap {row['stress']:.4f}, strain gap {row['strain']:.4f}{failed}"
        )
    print(f"model: {out['output']}")
    if "save_data" in out:
        print(f"data: {out['save_data']}")
    return 0


def cmd_fracture_design(args) -> int:
    """The fracture design of a periodic cell of the plane from a configuration file (a
    section ``fracture_design``)."""
    from morphogen.optimization.fracture import load_fracture_config, run_fracture_design

    cfg = load_fracture_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.seed is not None:
        cfg.seed = args.seed

    def progress(iteration, record):
        log.info(
            "iteration %d: loss %.6g, volume %.4f, beta %.3g, change %.3g", iteration,
            record["loss"], record["volume"], record["beta"], record["change"],
        )  # fmt: skip

    design, rose, motifs, outdir = run_fracture_design(cfg, callback=progress)
    summary = design.summary()
    print(f"results written to {outdir}")
    print(
        f"{design.iterations} iterations, {design.time_s:.1f} s; solid fraction "
        f"{summary['solid_fraction']:.4f} (black and white: {summary['binary_fraction']:.4f}, "
        f"grey {summary['gray_fraction']:.3f}), final loss {summary['final_loss']:.6g}"
    )
    if rose is not None:
        cert = rose.summary()
        print(f"in {len(rose.directions)} directions (per unit area of solid):")
        for q in ("modulus", "peak", "work"):
            c = cert[q]
            print(
                f"{q:>10s}: mean {c['mean']:.6g}, worst direction {c['worst_direction']:g} deg "
                f"({c['worst_mean']:.6g}), CVaR 0.5 {c['cvar50']:.6g}, D {c['D']:.3f}, swing "
                f"{c['swing']:.3f}"
            )
    if motifs is not None:
        d = motifs["descriptors"]
        print(
            f"nearest motif: {motifs['motif']}; {d['pores']:g} pores per cell, "
            f"{d['neighbours']:.2f} neighbours, mu2 {d['mu2']:.2f}, walls CV {d['wall_cv']:.2f}, "
            f"anisotropy {d['anisotropy']:.2f}"
        )
    return 0


def cmd_heat_design(args) -> int:
    """The design of a part for the conduction of heat from a configuration file (a section
    ``heat_design``)."""
    from morphogen.optimization.heat_run import load_heat_config, run_heat_design

    cfg = load_heat_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.seed is not None and cfg.family is not None:
        cfg.family["seed"] = args.seed

    def progress(iteration, density, compliance):
        log.info(
            "iteration %d: compliance %.6g, density %.4f", iteration, compliance,
            float(density.mean()),
        )  # fmt: skip

    design, outdir = run_heat_design(cfg, callback=progress)
    print(f"results written to {outdir}")
    state = "converged" if design.converged else "not converged"
    print(
        f"{design.iterations} iterations ({state}), {design.time_s:.1f} s; cells: "
        f"{design.optimization.cell}, volume fraction {design.volume_fraction:.4f}"
    )
    print(f"compliance: {design.compliance:.6g}; largest rise of temperature: "
          f"{design.max_rise:.6g}")  # fmt: skip
    if design.bound is not None:
        print(
            f"no structure of this volume goes below {design.bound.value:.6g} (certified): the "
            f"design is {100 * design.excess:.1f} % above"
        )
    for row in design.resolved:
        print(
            f"cells of {row['cell_size']:g} drawn on {row['voxels']} voxels: compliance "
            f"{row['compliance']:.6g} at a volume fraction of {row['volume_fraction']:.4f}"
        )
    return 0


def cmd_optimize(args) -> int:
    """Topology optimization of a periodic cell, or the design of a part for the conduction of
    heat, from a configuration file."""
    from morphogen.config import read_config_file
    from morphogen.optimization.run import load_optimization_config, run_optimization

    data = read_config_file(args.config)
    if "fracture_design" in data:
        return cmd_fracture_design(args)
    if "heat_design" in data:
        return cmd_heat_design(args)
    cfg = load_optimization_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.seed is not None:
        cfg.seed = args.seed

    def progress(iteration, density, objective):
        log.info(
            "iteration %d: objective %.6g, volume %.4f", iteration, objective, float(density.mean())
        )

    design, outdir = run_optimization(cfg, callback=progress)
    props = design.properties()
    print(f"results written to {outdir}")
    state = "converged" if design.converged else "not converged"
    print(
        f"{design.iterations} iterations ({state}), {design.time_s:.1f} s; volume fraction "
        f"{design.volume_fraction:.4f} (thresholded design: {design.binary_fraction:.4f})"
    )
    units = getattr(design, "units", None)  # a design of units: those kept, whole
    if units is not None:
        print(f"the {units.noun} kept: {int(design.kept.sum())} of {units.n}")
    refined = design.check.get("properties", {})
    if refined:
        print(f"{'':>16s}  {'design grid':>12s}  {design.check['refinement']} x finer")
    for key, value in props.items():
        line = f"{key:>16s}: {value:12.6g}"
        if key in refined:
            line += f"  {refined[key]:12.6g}"
        print(line)
    tensor = design.binary_tensor
    if np.shape(tensor) == (6, 6) and np.all(np.isfinite(tensor)):  # an elastic design
        print("thresholded design:", end=" ")
        try:
            _print_elastic(tensor, units=("of the material", "its inverse"))
        except np.linalg.LinAlgError:
            print("a singular stiffness (no compliance)")
    if design.hinges and units is None:  # the units conduct by their coverage, not voxels
        print(
            f"warning: {design.hinges} blocks of voxels touch only along an edge or at a "
            "corner (hinges): check the constants on the finer grid, or use a larger "
            "filter radius or a softer projection"
        )
    return 0


def cmd_laser(args) -> int:
    """Laser-architectured sheets: the designs of a configuration file, its optimization,
    the results."""
    from morphogen.laser.run import load_laser_config, run_laser

    cfg = load_laser_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.seed is not None:
        cfg.seed = args.seed
    if args.evaluations is not None and cfg.optimization is not None:
        cfg.optimization["evaluations"] = args.evaluations
    if args.no_optimization:
        cfg.optimization = None

    def progress(row):
        log.info(
            "evaluation %d: objective %.6g%s", row["evaluation"], row["objective"],
            "" if row["feasible"] else " (infeasible)",
        )  # fmt: skip

    summary, outdir = run_laser(cfg, callback=progress, log=log.info)
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"results written to {outdir}")
    if cfg.case.loading.get("kind", "tension") == "bending":
        keys = ("bending_load_at_deflection", "bending_load", "bending_stiffness",
                "bending_energy", "volume_fraction", "path_length")  # fmt: skip
        heads = ("F(d) (N)", "F max (N)", "k (N/mm)", "W (mJ)", "treated", "path (mm)")
    else:
        keys = ("yield_strength", "tensile_strength", "uniform_elongation", "energy",
                "strength_ductility", "volume_fraction", "path_length")  # fmt: skip
        heads = ("Rp (MPa)", "Rm (MPa)", "Ag", "W (MJ/m3)", "Rm Ag", "treated", "path (mm)")

    print(f"{'design':>14s}  " + "  ".join(f"{h:>10s}" for h in heads))
    for name, d in summary["designs"].items():
        m = d["measures"]
        print(f"{name:>14s}  " + "  ".join(f"{m[k]:10.4g}" for k in keys))
    opt = summary.get("optimization")
    if opt is not None:
        vals = ", ".join(f"{k} = {v:.4g}" for k, v in opt["values"].items())
        state = "" if opt["feasible"] else " (no feasible design: the least infeasible)"
        print(f"optimum ({opt['method']}, {opt['evaluations']} evaluations): {vals}{state}")
    return 0


def cmd_lattice(args) -> int:
    """Lattice structures of struts: the analysis of a configuration file, the optimization
    of its radii, the stiffness of its periodic cell."""
    from morphogen.lattices.run import load_lattice_config, run_lattice

    cfg = load_lattice_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.no_optimization:
        cfg.optimization = None
    if args.iterations is not None and cfg.optimization is not None:
        cfg.optimization["maxiter"] = args.iterations
    summary, outdir = run_lattice(cfg, log=log.info)
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"results written to {outdir}")
    s = summary["structure"]
    print(
        f"structure: {s['cells_present']} cells of {' + '.join(s['families'])}, "
        f"{s['nodes']} nodes, {s['struts']} struts, radii {s.get('radius_min', 0):.4g} to "
        f"{s.get('radius_max', 0):.4g}"
    )
    a = summary.get("analysis")
    if a is not None:
        line = f"analysis: compliance {a['compliance']:.6g}"
        if "max_displacement" in a:
            line += f", largest displacement {a['max_displacement']:.4g}"
            line += f", largest von Mises stress {a['max_stress']:.4g}"
        if a.get("iterations"):
            line += f", {a['iterations']} iterations of the interface"
        print(line)
    o = summary.get("optimization")
    if o is not None:
        print(
            f"optimization ({o['method']}, {o['variables']} variables, {o['iterations']} "
            f"iterations): objective {o['initial_objective']:.6g} -> {o['objective']:.6g} "
            f"({100 * o['improvement']:.1f} %), relative density {o['density']:.4f}"
        )
    h = summary.get("homogenization")
    if h is not None and "engineering_constants" in h:
        e = h["engineering_constants"]
        print(
            "periodic cell: E1 {:.4g}, E2 {:.4g}, E3 {:.4g}, G23 {:.4g}, G31 {:.4g}, "
            "G12 {:.4g}".format(*(e[k] for k in ("E1", "E2", "E3", "G23", "G31", "G12")))
        )
    elif h is not None:
        print(f"periodic cell: {h['error']}")
    return 0


def cmd_biholar(args) -> int:
    """The confined biholar sheet: squeezed from its sides, then pressed: its curve, its
    regime, its snaps and the energy of a cycle."""
    from morphogen.snapping import Biholar, ConfinedBiholar, Rubber

    geometry = Biholar.of(args.ligament, args.difference, args.pitch, rows=args.rows,
                          columns=args.columns, below=args.ends, above=args.ends)  # fmt: skip
    rubber = Rubber(args.young, plane=args.plane, thickness=args.thickness)
    sheet = ConfinedBiholar(geometry, rubber, hold=args.hold, plates=args.plates, h=args.size)
    summary, rows = [], []
    for squeeze in args.squeeze:
        run = sheet.decompress if args.decompress else sheet.compress
        res = run(squeeze, args.strain)
        reading = res.reading
        summary.append({
            "squeeze": squeeze, "regime": res.regime, "loop": res.loop, "loop_mJ": reading.loop,
            "folds": [[(q - res.path.q[0]) / sheet.travel + float(res.strain[0]),
                       float(sheet.stress(f))] for q, f in reading.folds],
            "stress_fall": res.fall, "polarization": [float(res.polarization[0]),
                                                      float(res.polarization[-1])],
        })  # fmt: skip
        rows += [{"squeeze": squeeze, **row} for row in res.rows()]
    if args.output:
        path = Path(args.output)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    if args.json:
        print(json.dumps(summary, indent=2))
        return 0
    print(f"holes {geometry.large:g} and {geometry.small:g} mm at {geometry.pitch:g} mm, "
          f"ligaments {geometry.ligament:g} mm")  # fmt: skip
    for r in summary:
        folds = ", ".join(f"{e:.4f}" for e, _ in r["folds"]) or "none"
        print(f"squeeze {r['squeeze']:.4g}: regime ({r['regime']}), folds at strains {folds}, "
              f"energy of a cycle {r['loop_mJ']:.4g} mJ")  # fmt: skip
    if args.output:
        print(f"curves: {args.output}")
    return 0


def _kirigami_design(args, sheet: bool = True):
    """The string and the sheet of the design of a command: the string given, or the
    design of the corpus named (its own sheet, unless ``-L``, ``-W`` replace it)."""
    from morphogen.kirigami import corpus

    length = width = None
    if getattr(args, "corpus", None):
        if args.design:
            raise ValueError("kirigami: a string or --corpus, not both")
        entry = corpus.get(args.corpus)
        string, length, width = entry.string, entry.length, entry.width
    elif args.design:
        string = args.design
    else:
        raise ValueError("kirigami: a string of the notation, or --corpus NAME")
    length = args.length if getattr(args, "length", None) is not None else length
    width = args.width if getattr(args, "width", None) is not None else width
    if sheet and (length is None or width is None):
        raise ValueError("kirigami: the size of the sheet: --length and --width (mm)")
    return string, length, width


def cmd_kirigami(args) -> int:
    """Kirigami written in one line: the string checked, its canonical form and geometry
    key, the designs of the corpus, its mesh, its cut files and back, its simulation."""
    from morphogen.kirigami import corpus, notation

    action = args.action
    if action == "corpus":
        if args.name:
            e = corpus.get(args.name)
            out = {"name": e.name, "string": e.string, "canonical": notation.canonical(e.string),
                   "sheet": [e.length, e.width], "key": e.key(),
                   "references": e.references}  # fmt: skip
            if args.json:
                print(json.dumps(out, indent=2))
            else:
                print(f"{e.name}: {e.length:g} x {e.width:g} mm, key {out['key']} "
                      f"({e.references})\n{e.string}")  # fmt: skip
            return 0
        rows = [{"name": e.name, "sheet": [e.length, e.width], "characters": len(e.string),
                 "key": e.key()} for e in corpus.CORPUS]  # fmt: skip
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                size = f"{r['sheet'][0]:g} x {r['sheet'][1]:g}"
                print(f"{r['name']:48s} {size:>11s} mm {r['characters']:5d} {r['key']}")
        return 0
    if action == "import":
        from morphogen.kirigami.files import read_cut_file

        found = read_cut_file(args.file, args.length, args.width, tolerance=args.tolerance)
        if args.json:
            print(json.dumps(to_jsonable({
                "string": found.string, "sheet": [found.length, found.width],
                "origin": list(found.origin), "deviation": found.deviation,
                "tolerance": found.tolerance, "counts": found.counts, "skipped": found.skipped,
                "key": found.key()}), indent=2))  # fmt: skip
        else:
            print(found)
            print(found.string)
        return 0
    string, length, width = _kirigami_design(args, sheet=action != "canonical")
    if action == "canonical":
        print(notation.canonical(string))
        return 0
    if action == "key":
        print(notation.geometry_key(string, length, width))
        return 0
    if action == "check":
        from morphogen.kirigami.checks import check

        report = check(string, length, width, min_width=args.min_width)
        print(json.dumps(report.as_dict(), indent=2) if args.json else report)
        return 1 if args.strict and not report.valid else 0
    if action == "mesh":
        from morphogen.kirigami.mesh import mesh_sheet

        mesh = mesh_sheet(string, length, width, h_cut=args.h_cut, h_far=args.h_far,
                          overcut=args.overcut)  # fmt: skip
        mesh.write(args.output, args.format)
        print(f"{mesh.n_nodes} nodes, {mesh.n_triangles} triangles, smallest angle "
              f"{mesh.min_angles().min():.1f} degrees, area {mesh.area():.6g} mm2: "
              f"{args.output}")  # fmt: skip
        return 0
    if action == "export":
        from morphogen.kirigami import files

        suffix = Path(args.output).suffix.lower()
        if suffix == ".svg":
            files.write_svg(string, args.output, length, width, overcut=args.overcut)
        elif suffix == ".dxf":
            files.write_dxf(string, args.output, length, width, overcut=args.overcut)
        elif suffix == ".stl":
            if args.thickness is None:
                raise ValueError("kirigami export: the thickness of the sheet (--thickness, "
                                 "mm) for an STL file")  # fmt: skip
            files.write_stl(string, args.output, length, width, thickness=args.thickness,
                            kerf=args.kerf)  # fmt: skip
        else:
            raise ValueError("kirigami export: a cut file .svg or .dxf, or a solid .stl")
        print(f"{notation.canonical(string)[:60]} on {length:g} x {width:g} mm: {args.output}")
        return 0
    # simulate
    from morphogen.kirigami.plate import Material, simulate

    material = Material(args.young, args.poisson, args.thickness, args.law)
    if args.shell and args.in_plane:
        raise ValueError("kirigami simulate: --shell or --in-plane, not both")
    probes = {}
    for k, text in enumerate(args.probe or [], start=1):
        values = [float(v) for v in text.split(",")]
        if len(values) != 4:
            raise ValueError(f"kirigami simulate: a probe is X1,Y1,X2,Y2 (mm), not {text!r}")
        probes[f"probe{k}"] = ((values[0], values[1]), (values[2], values[3]))
    kind = "membrane" if args.in_plane else "shell" if args.shell else "plate"
    run = simulate(string, length, width, material=material, mode=args.mode, delta=args.delta,
                   steps=args.steps, in_plane=args.in_plane, sign=args.sign,
                   h_cut=args.h_cut, h_far=args.h_far, model="shell" if args.shell else "plate",
                   penalty=args.penalty, probes=probes)  # fmt: skip
    out = {"string": notation.canonical(string), "sheet": [length, width],
           "material": {"young": material.young, "poisson": material.poisson,
                        "thickness": material.thickness, "law": material.law},
           "mode": args.mode, "model": kind, "mesh": {"nodes": run.mesh.n_nodes,
                                                      "triangles": run.mesh.n_triangles},
           "linear": dict(run.linear), "path": run.table()}  # fmt: skip
    k0 = material.stretching * width / length
    if run.linear:
        out["linear"]["stiffness_ratio"] = run.linear["stiffness"] / k0
    extra = [f"{name}_{key}" for name in probes for key in ("tilt", "rotation", "lift")]
    if args.table and run.path is not None:
        units = {"tilt": "deg", "rotation": "deg", "lift": "mm"}
        header = ["delta_mm", "force_N", "deflection_mm"]
        header += [f"{c}_{units[c.rsplit('_', 1)[1]]}" for c in extra]
        with open(args.table, "w", encoding="utf-8", newline="") as file:
            file.write(",".join(header) + "\n")
            for row in out["path"]:
                values = [row["delta"], row["force"], row["deflection"], *(row[c] for c in extra)]
                file.write(",".join(f"{v:.9g}" for v in values) + "\n")
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(f"{out['string'][:60]} on {length:g} x {width:g} mm, {args.mode}, {kind}: "
          f"{run.mesh.n_triangles} triangles")  # fmt: skip
    lin = run.linear
    if lin:
        print(f"stiffness {lin['stiffness']:.6g} N/mm ({lin['stiffness'] / k0:.4f} of the "
              f"uncut sheet); buckling at {lin['threshold']:.6g} mm, force "
              f"{lin['force']:.6g} N; second threshold x{lin.get('second', float('nan')):.4g}; "
              f"c = {lin['c']:.4g}")  # fmt: skip
    if run.path is not None:
        print(f"{'delta (mm)':>12s} {'force (N)':>12s} {'deflection (mm)':>16s}"
              + "".join(f" {c:>16s}" for c in extra))  # fmt: skip
        for row in out["path"]:
            print(f"{row['delta']:12.6g} {row['force']:12.6g} {row['deflection']:16.6g}"
                  + "".join(f" {row[c]:16.6g}" for c in extra))  # fmt: skip
    if args.table and run.path is not None:
        print(f"the path written to {args.table}")
    return 0


def _view_source(path: Path, shape):
    """Microstructure or image of a file: geometry (.json), configuration (first
    realization of its model) or voxel image."""
    from morphogen.models.base import Microstructure

    ext = path.suffix.lower()
    if ext in (".json", ".yaml", ".yml", ".toml"):
        data = json.loads(path.read_text(encoding="utf-8")) if ext == ".json" else None
        if data is not None and "kind" in data:
            return Microstructure.from_dict(data), None
        cfg = load_config(path)
        return cfg.model.generate(cfg.domain, cfg.seed), cfg
    return io.load_image(path), None


def cmd_view(args) -> int:
    """Figures of a microstructure, an image or the formation of a structure."""
    from morphogen.viz import figures

    path = Path(args.file)
    micro, cfg = _view_source(path, args.shape)
    stem = path.with_suffix("")
    if args.animate:
        if cfg is None or not hasattr(cfg.model, "evolution"):
            raise ValueError("--animate needs a configuration of an automaton or growth model")
        frames = cfg.model.evolution(cfg.domain, cfg.seed, args.frames)
        axis_frames = [np.flipud(np.take(f, f.shape[2] // 2, axis=2).T) for f in frames]
        kind = "labels" if frames[-1].dtype == np.int32 else "auto"
        figures.save_gif(axis_frames, args.animate, fps=args.fps, kind=kind)
        print(f"animation written to {args.animate} ({len(frames)} frames)")
        return 0
    if args.surface:
        fig = figures.surface_figure(micro, shape=args.shape)
    elif args.tile:
        fig = figures.tiled_figure(micro, tiles=args.tile, shape=args.shape)
    elif args.history:
        history = getattr(micro, "attributes", {}).get("history")
        if history is None:
            raise ValueError("this structure has no history (automata record one)")
        fig = figures.history_figure(history)
    elif args.kinetics:
        fig = figures.kinetics_figure(micro)
    else:
        title = micro.model.name if getattr(micro, "model", None) is not None else path.name
        fig = figures.slices_figure(micro, shape=args.shape, labels=args.labels, title=title)
    out = Path(args.output) if args.output else Path(f"{stem}_view.png")
    fig.savefig(out)
    print(f"figure written to {out}")
    return 0


def _export_source(path: Path, array: str | None):
    """The object of a file to export and the arrays of a mesh: a microstructure (.json
    geometry), a table, a tetrahedral mesh (.vtu with its point and cell arrays, .mesh)
    or a voxel image (the array ``array``, or the first one)."""
    ext = path.suffix.lower()
    if ext == ".json":
        return io.load_microstructure(path), {}
    if ext in (".csv", ".txt", ".tsv", ".dat", ".xlsx"):
        return io.read_table(path), {}
    if ext in (".vtu", ".mesh"):
        arrays = {}
        if ext == ".vtu":
            from morphogen.io.vtk import read_vtu

            data = read_vtu(path)
            arrays = {**data["point_data"], **data["cell_data"]}
        return io.read_tet_mesh(path), arrays
    return io.load_image(path, array), {}


def _export_options(obj, arrays: dict, args, video: bool) -> dict:
    """The options of :func:`morphogen.export` given on the command line, for the kind of
    object and of output."""
    from morphogen.image import VoxelImage
    from morphogen.mesh.tetra import TetMesh
    from morphogen.models.base import Microstructure

    def given(**kw) -> dict:
        return {k: v for k, v in kw.items() if v is not None}

    size = args.size or []
    pixels = tuple(size) if len(size) == 2 else ((size[0], size[0] * 3 // 4) if size else None)
    side = max(size) if size else None
    lo, hi = args.clim or (None, None)
    clim = tuple(args.clim) if args.clim else None

    def array(name: str):
        if name not in arrays:
            raise ValueError(f"no array {name!r} in the mesh (arrays: {', '.join(arrays)})")
        return arrays[name]

    if args.particles is not None:  # one phase without its matrix, for the DEM
        if not isinstance(obj, (VoxelImage, Microstructure)):
            raise ValueError("--particles: the particles of a geometry (.json) or an image")
        options = {"particles": args.particles}
        if args.format == "yade":
            options["format"] = "yade"
        if args.tetrahedra:
            options["elements"] = "tetrahedra"
        if args.element_size is not None:
            options["size"] = args.element_size
        if isinstance(obj, Microstructure):
            options.update(given(shape=args.shape, voxel_size=args.voxel_size))
        return options
    if args.format == "yade":
        raise ValueError("--format yade: the spheres of the particles of a phase (--particles)")
    if args.tetrahedra or args.element_size is not None:
        raise ValueError("--tetrahedra, --element-size: the particles of a phase (--particles)")
    options = given(fps=args.fps, mode=args.mode, repeat=args.repeat) if video else {}
    if isinstance(obj, Microstructure):
        options.update(given(shape=args.shape, voxel_size=args.voxel_size))
    if isinstance(obj, (VoxelImage, Microstructure)) and video:
        kind = args.kind or "sections"
        options["kind"] = kind
        if kind == "sections":
            options.update(given(axis=args.axis, size=side, cmap=args.cmap, vmin=lo, vmax=hi))
        elif kind == "orthoslices":
            options.update(given(frames=args.frames, size=side, cmap=args.cmap, vmin=lo, vmax=hi))
        else:
            options.update(given(phase=args.phase, frames=args.frames, size=pixels))
    elif isinstance(obj, TetMesh) and (
        video or Path(args.output).suffix.lower() in (".png", ".tif", ".jpg")
    ):
        field = None
        if args.field:
            field = "phase" if args.field == "phase" else array(args.field)
        options.update(given(field=field, size=pixels, cmap=args.cmap, clim=clim))
        if args.field:
            options.setdefault("title", args.field)
        if video:
            kind = args.kind or ("field" if args.displacement else "turntable")
            options.update(kind=kind, **given(frames=args.frames))
            if kind == "sweep":
                options.update(given(axis=args.axis))
            elif kind == "field":
                if not args.displacement:
                    raise ValueError("--kind field: give the displacement (--displacement NAME)")
                options.update(
                    displacement=array(args.displacement),
                    **given(
                        magnification=args.magnification,
                        wave=args.wave,
                        section=tuple(args.section) if args.section else None,
                    ),
                )
    return options


def cmd_export(args) -> int:
    """Convert a file (image, mesh, geometry, table) to another format, a figure or a
    video."""
    from morphogen.io.export import VIDEOS, export

    source = Path(args.input)
    obj, arrays = _export_source(source, args.array)
    out = Path(args.output)
    video = out.suffix.lower() in VIDEOS or args.format == "frames"
    written = export(obj, out, **_export_options(obj, arrays, args, video))
    files = written if isinstance(written, list) else [written]
    print("written to " + ", ".join(str(f) for f in files))
    return 0


def _behaviour_law(text: str):
    """A behaviour of bricks from the command line: a configuration file (the bricks, or a
    material with ``bricks``) or a rheological formula."""
    from morphogen.behaviours import Behaviour

    path = Path(text)
    if path.is_file():
        if path.suffix.lower() not in (".yaml", ".yml", ".json", ".toml"):
            raise ValueError(f"{path.name}: a configuration file (.yaml, .json, .toml) of bricks")
        spec = read_config_file(path)
        for key in ("bricks", "behaviour", "law"):
            if isinstance(spec, dict) and key in spec:
                spec = spec[key]
        return Behaviour.from_config(spec)
    return Behaviour.from_formula(text)


def _behaviour_tests(items, args) -> list:
    """The tests of ``morphogen behaviour fit|discover``: data files (the options of the
    command read them) or configuration files listing tests."""
    from morphogen.behaviours import Experiment

    out = []
    for item in items:
        path = Path(item)
        if path.suffix.lower() in (".yaml", ".yml", ".json", ".toml"):
            if path.suffix.lower() == ".toml":
                spec = read_config_file(path)
            else:  # a mapping, or the list of the tests
                spec = yaml.safe_load(path.read_text(encoding="utf-8"))
            specs = spec.get("experiments", spec.get("tests")) if isinstance(spec, dict) else spec
            for one in specs if isinstance(specs, list) else [specs]:
                if isinstance(one, dict) and "file" in one:
                    one = {**one, "file": str(path.parent / one["file"])}
                out.append(Experiment.from_config(one))
            continue
        out.append(Experiment.from_csv(
            path, control=args.control, kind=args.kind, rate=args.rate,
            component=args.component, scale_strain=args.scale_strain,
            scale_stress=args.scale_stress))  # fmt: skip
    if not out:
        raise ValueError("behaviour: give the data of the tests (CSV files, or a YAML list)")
    return out


def _standard_test(text: str):
    """``tension:strain=0.05,rate=1e-3`` (the functions of morphogen.behaviours.experiments)."""
    from morphogen.behaviours import Experiment

    kind, _, rest = text.partition(":")
    options = {}
    for item in filter(None, (t.strip() for t in rest.split(","))):
        key, sep, value = item.partition("=")
        if not sep:
            raise ValueError(f"--test {text!r}: options as key=value")
        try:
            options[key.strip()] = (
                int(value) if value.strip().lstrip("+-").isdigit() else float(value)
            )
        except ValueError:
            options[key.strip()] = value.strip()
    return Experiment.from_config({kind.strip(): options})


def cmd_behaviour(args) -> int:
    """Behaviours of bricks: describe, simulate, identify on data, search the bricks, export
    (``morphogen behaviour show|run|fit|discover|export``)."""
    from morphogen.behaviours import calibration as cb
    from morphogen.behaviours import experiments as ex
    from morphogen.behaviours import rheology as rh

    out_dir = Path(args.output) if args.output else None
    if args.action in ("show", "run", "fit", "export") and not args.items:
        raise ValueError(f"behaviour {args.action}: give the behaviour (a file or a formula)")
    if args.action == "show":
        law = _behaviour_law(args.items[0])
        exact = rh.exact_formula(law)
        summary = {
            "description": law.describe(),
            "parameters": law.parameters(),
            "formula": exact or rh.formula(rh.network(law)),
            "formula_exact": exact is not None,  # else a skeleton of the behaviour
            "configuration": law.to_config(),
        }
        if args.json:
            print(json.dumps(to_jsonable(summary), indent=2))
        else:
            print("\n".join(summary["description"]))
            what = "rheological formula:" if exact else "rheological skeleton:"
            print(what, summary["formula"])
            print("parameters:", ", ".join(f"{k} = {v:g}" for k, v in law.parameters().items()))
        return 0
    if args.action == "export":
        law = _behaviour_law(args.items[0])
        if not args.output:
            raise ValueError("behaviour export: -o file (.yaml, .json, .svg)")
        target = Path(args.output)
        target.parent.mkdir(parents=True, exist_ok=True)
        suffix = target.suffix.lower()
        if suffix in (".yaml", ".yml"):
            target.write_text(yaml.safe_dump(to_jsonable({"bricks": law.to_config()}),
                                             sort_keys=False), encoding="utf-8")  # fmt: skip
        elif suffix == ".json":
            target.write_text(json.dumps(to_jsonable({"bricks": law.to_config()}), indent=2),
                              encoding="utf-8")  # fmt: skip
        elif suffix == ".svg":
            target.write_text(rh.svg(law, title=law.name), encoding="utf-8")
        else:
            raise ValueError(f"behaviour export: {target.name}: .yaml, .json or .svg")
        print(f"written {target}")
        return 0
    if args.action == "run":
        law = _behaviour_law(args.items[0])
        tests = [_standard_test(t) for t in (args.test or ["tension"])]
        tests += _behaviour_tests(args.items[1:], args) if args.items[1:] else []
        responses = [t.run(law) for t in tests]
        rows = []
        for r in responses:
            last = r.rows()[-1]
            rows.append({"test": r.experiment.label(), "failed": r.failed, **last})
            if r.failed:  # the step that failed, in the points of the test
                rows[-1]["failed_at"] = float(
                    r.experiment.times[(r.status - 1) // r.experiment.steps]
                )
            if out_dir is not None:
                out_dir.mkdir(parents=True, exist_ok=True)
                _write_rows(out_dir / f"{_slug(r.experiment.label())}.csv", r.rows())
        if out_dir is not None:
            ex.plot_responses(responses, out_dir / "responses.png", title=law.name)
        if args.json:
            print(json.dumps(to_jsonable(rows), indent=2))
        else:
            for row in rows:
                flag = (f" (failed after t = {row['failed_at']:.6g}: a stress beyond the "
                        "strength of the behaviour?)" if row["failed"] else "")  # fmt: skip
                print(f"{row['test']}{flag}: at t = {row['time']:.6g}, strain {row['strain']:.6g}"
                      f", stress {row['stress']:.6g}, p {row['p']:.6g}")  # fmt: skip
        return 0
    if args.action == "fit":
        law = _behaviour_law(args.items[0])
        tests = _behaviour_tests(args.items[1:], args)
        free = [f.strip() for f in args.free.split(",")] if args.free else None
        result = cb.calibrate(law, tests, free, method=args.method,
                              max_evaluations=args.max_evaluations)  # fmt: skip
        summary, best, title = result.summary(), result, "calibration"
        text = result.table()
    elif args.action == "discover":
        tests = _behaviour_tests(args.items, args)
        moves = [m.strip() for m in args.moves.split(",")] if args.moves else None
        progress = print if args.verbose else None
        found = cb.discover(tests, moves=moves, criterion=args.criterion, callback=progress)
        summary, best, title = found.summary(), found.best, "discovery"
        text = found.table() + "\n\n" + cb.structure(found.law) + "\n" + found.best.table()
    else:  # pragma: no cover (argparse checks the choices)
        raise ValueError(f"behaviour: unknown action {args.action!r}")
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        (out_dir / "law.yaml").write_text(
            yaml.safe_dump(to_jsonable({"bricks": best.law.to_config()}), sort_keys=False),
            encoding="utf-8")  # fmt: skip
        (out_dir / f"{title}.json").write_text(json.dumps(to_jsonable(summary), indent=2),
                                               encoding="utf-8")  # fmt: skip
        cb.plot(best, out_dir / f"{title}.png", title=cb.structure(best.law))
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
    else:
        print(text)
        print("\n".join(best.law.describe()))
        if out_dir is not None:
            print(f"written {out_dir / 'law.yaml'}, {title}.json and {title}.png")
    return 0


def _slug(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text).strip("_") or "test"


def _write_rows(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def cmd_zmat(args) -> int:
    """How morphoGen reads a material file of Z-mat, or what of Z-mat it covers."""
    from morphogen.homogenization import zmat

    if args.coverage:
        sys.stdout.write(zmat.coverage_markdown())
        return 0
    if not args.file:
        raise ValueError("zmat: give a material file of Z-mat (or --coverage)")
    out = zmat.describe(Path(args.file), args.behaviour)
    if args.output and out["translation"] == "mfront":
        stem = zmat.mfront_name(Path(args.file).stem)
        b = zmat.read_zmat(Path(args.file))[args.behaviour]
        target = Path(args.output) / f"{stem}.mfront"
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(zmat.zmat_mfront_source(b, stem), encoding="utf-8")
        out["written"] = str(target)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    elif out["translation"] == "native":
        print("morphoGen's kernels (finite elements, FFT, GPU); the material of a configuration:")
        for note in out.get("notes", []):
            print(f"  note: {note}")
        print(yaml.safe_dump(to_jsonable(out["material"]), sort_keys=False).rstrip())
    elif out["translation"] == "bricks":
        print(f"the bricks of morphogen.behaviours ({out['reason']}), integrated by their "
              "compiled kernels; the material of a configuration:")  # fmt: skip
        print(yaml.safe_dump(to_jsonable(out["material"]), sort_keys=False).rstrip())
    else:
        print(f"an MFront behaviour ({out['reason']}): MFront compiles it, MGIS integrates it;")
        print(out.get("written") or out["source"])
    return 0


def _print_cad_body(out: dict) -> None:
    """The text of ``morphogen cad info`` (``out``: the summary of the envelope)."""
    unit = out["unit"]
    lower, upper = out["lower"], out["upper"]
    print(f"{out['file']}: {len(out['solids'])} solid(s), {len(out['faces'])} faces, in "
          f"{unit} (the file: {out['file_unit'] or 'no unit'})")  # fmt: skip
    print(
        f"volume {out['volume']:.10g}, area {out['area']:.10g}, box from "
        f"{', '.join(f'{v:.6g}' for v in lower)} to {', '.join(f'{v:.6g}' for v in upper)}"
    )
    for s in out["solids"]:
        print(f"  solid {s['id']} {s['name']!r}: volume {s['volume']:.10g}, faces "
              f"{', '.join(map(str, s['faces']))}")  # fmt: skip
    print(f"{'face':>6s} {'kind':>16s} {'area':>12s}  {'centroid':>32s}  {'normal':>24s}")
    for f in out["faces"]:
        centre = ", ".join(f"{v:9.4g}" for v in f["centroid"])
        normal = ", ".join(f"{v:6.3f}" for v in f["normal"])
        print(f"{f['id']:6d} {f['kind'][:16]:>16s} {f['area']:12.6g}  {centre:>32s}  {normal:>24s}")


def _cad_action(args) -> int:
    """The actions of ``morphogen cad`` on CAD files: info, convert, mesh, fill."""
    from morphogen.io import cad as cad_files

    if args.action == "convert":
        target = cad_files.convert_to_step(args.file, args.output, program=args.program)
        print(f"STEP file written to {target}")
        return 0
    body = cad_files.read_cad(args.file, unit=args.unit, file_unit=args.file_unit)
    if args.action == "info":
        out = body.summary()
        if args.json:
            print(json.dumps(to_jsonable(out), indent=2))
        else:
            _print_cad_body(out)
        return 0
    if args.action == "mesh":
        mesh = cad_files.mesh_cad(body, size=args.size, order=args.order)
        io.save_mesh(mesh.mesh, args.output)
        s = mesh.summary()
        print(
            f"{s['elements']} tetrahedra of order {s['order']}, {s['nodes']} nodes, volume "
            f"{s['volume']:.10g} (the part: {body.volume:.10g}) written to {args.output}"
        )
        return 0
    from morphogen.interop.cad import infill_config
    from morphogen.structures.run import fill_part

    target = Path(args.output)
    infill = infill_config(args.architecture, args.cell_size, args.volume_fraction, args.variant)
    out = fill_part(body, infill, shell=args.shell, resolution=args.resolution,
                    formats=[target.suffix.lower().lstrip(".")], directory=target.parent,
                    name=target.stem)  # fmt: skip
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    else:
        print(f"the part filled ({out['faces']} triangles) written to {target}: volume "
              f"{out['part_volume']:.6g} of {out['body_volume']:.6g}, fraction "
              f"{out['fraction']:.4f}")  # fmt: skip
    return 0


def cmd_cad(args) -> int:
    """morphoGen in CAD programs: a request of the add-in of Fusion or of the script of
    Rhino run (a body filled), or the add-in and the script installed; and CAD files
    read, converted, meshed or filled."""
    from morphogen.interop import cad

    if args.action in ("info", "convert", "mesh", "fill"):
        return _cad_action(args)
    if args.action == "run":
        try:
            result = cad.run_request(args.request)
        except Exception as exc:  # the error is in result.json for the program
            print(f"error: {exc}", file=sys.stderr)
            return 1
        print(json.dumps({k: v for k, v in result.items() if k != "model"}, indent=2))
        return 0
    target = cad.install(args.program, args.target, args.python)
    if args.program == "fusion":
        print(f"the add-in of Fusion installed in {target}: in Fusion, Utilities > Add-Ins "
              "(Shift+S), tab Add-Ins, run MorphoGen; the command morphoGen infill is in the "
              "Create panel of the Solid tab")  # fmt: skip
    else:
        print(f"the script of Rhino installed in {target}: in Rhino 8, run "
              f"_-RunPythonScript \"{target / 'morphogen_rhino.py'}\" (or open it in the "
              "ScriptEditor); for Grasshopper: morphogen hops")  # fmt: skip
    return 0


def cmd_structure(args) -> int:
    """The static analysis of a part read from its CAD file, with the homogenized behaviour
    of an architecture, from a configuration file (a section ``structure``)."""
    from morphogen.structures.domains import run_on_ranks
    from morphogen.structures.run import load_structure_config, run_structure

    def run(comm=None):
        cfg = load_structure_config(args.config)
        if args.output is not None:
            cfg.directory = Path(args.output)
        return run_structure(cfg, log=log.info, comm=comm, threads=args.threads)

    if args.mpi:
        settings.set_num_threads(args.threads or 1)
        done = run_on_ranks(run)
        if done is None:  # a rank that served the first
            return 0
        summary, outdir = done
    else:
        summary, outdir = run()
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    print(f"results written to {outdir}")
    part, mesh, r = summary["part"], summary["mesh"], summary["results"]
    print(
        f"the part: volume {part['volume']:.6g} {part['unit']}^3, {len(part['faces'])} "
        f"faces; the mesh: {mesh['elements']} tetrahedra of order {mesh['order']}"
    )
    for m in summary["materials"]:
        e = m["engineering"]
        rho = m["relative_density"]
        rho = "" if rho is None else f", relative density {rho:.4f}"
        print(f"{m['name']}: E1 {e['E1']:.6g}, E2 {e['E2']:.6g}, E3 {e['E3']:.6g}, G12 "
              f"{e['G12']:.6g}, nu12 {e['nu12']:.4f}{rho}")  # fmt: skip
    print(f"largest displacement {r['max_displacement']:.6g}, largest von Mises stress "
          f"{r['max_von_mises']:.6g}, compliance {r['compliance']:.6g}")  # fmt: skip
    for name, value in r["reactions"].items():
        print(f"  reaction of {name}: {', '.join(f'{v:.6g}' for v in value)}")
    for name, value in r["loads"].items():
        print(f"  resultant of {name}: {', '.join(f'{v:.6g}' for v in value)}")
    for point in r["local"]:
        safety = point.get("safety_factor")
        extra = "" if safety is None else f", safety factor {safety:.3g}"
        at = ", ".join(f"{v:.4g}" for v in point["position"])
        print(f"  local stress of {point['solid']} at ({at}): peak {point['local_peak']:.6g} "
              f"(99 % {point['local_p99']:.6g}) for {point['macro_von_mises']:.6g} "
              f"macroscopic{extra}")  # fmt: skip
    if "grains" in summary:
        g = summary["grains"]
        print(f"{g['grains']} grains of mean diameter {g['mean_diameter']:.4g}, "
              f"{g['surface_grains']} at the surface; von Mises stress of the grains "
              f"{g['von_mises']['mean']:.6g} on average, "
              f"{g['von_mises']['max']:.6g} at most")  # fmt: skip
        for grain in g["highest"][:3]:
            at = ", ".join(f"{v:.4g}" for v in grain["centre"])
            print(f"  grain {grain['grain']} at ({at}): {g['measure']} {grain[g['measure']]:.6g}")
        if "largest" in g:
            law = g["largest"]
            print(f"  the largest of the parts that one can draw: {law['q50']:.6g} (median), "
                  f"{law['q5']:.6g} to {law['q95']:.6g} (5 to 95 %)")  # fmt: skip
    if "fill" in summary:
        f = summary["fill"]
        print(f"filled part: fraction {f['fraction']:.4f} of the volume, files "
              f"{', '.join(f['files'].values())}")  # fmt: skip
    return 0


def cmd_verify(args) -> int:
    """The analysis of parts checked on benchmarks of published reference values (NAFEMS LE1
    and LE10, Cook's membrane; the thermal stresses of NAFEMS LE11 and T1; the conduction
    of NAFEMS T3 and T4 and the thermal stresses of a hollow sphere): the value of each
    case against its reference, or its convergence as its mesh is refined (Richardson's
    extrapolation). The exit status is 1 when a value lies outside the tolerance of its
    case."""
    from morphogen.structures.verification import CASES, convergence, format_table, verify

    cases = list(args.cases) or list(CASES)
    unknown = [c for c in cases if c not in CASES]
    if unknown:
        raise ValueError(f"cases: among {', '.join(CASES)}, got {', '.join(unknown)}")
    options = {"order": args.order, "directory": args.output, "size": args.size}
    if args.convergence:
        studies = [convergence(c, tuple(args.refinements), **options) for c in cases]
        if args.json:
            out = [{**s, "runs": [r.to_dict() for r in s["runs"]]} for s in studies]
            print(json.dumps(to_jsonable(out), indent=2))
            return 0
        for s in studies:
            print(format_table(s["runs"]))
            r = s["richardson"]
            print(f"{s['case']}: observed order {r['order']:.3g}, extrapolated "
                  f"{r['extrapolated']:.6g} ({100 * r['error']:+.3f} % from the reference), "
                  f"grid convergence index {100 * r['gci']:.3g} %"
                  + (" (oscillating)" if r["oscillating"] else "") + "\n")  # fmt: skip
        return 0
    results = [verify(c, refine=args.refine, **options) for c in cases]
    if args.json:
        print(json.dumps(to_jsonable([r.to_dict() for r in results]), indent=2))
    else:
        print(format_table(results))
    return 0 if all(r.passed for r in results) else 1


def cmd_benchmark(args) -> int:
    """The benchmarks open to other codes: their list, protocols and templates, their
    inputs, morphoGen's solutions, the scores of a descriptor, and the check and comparison
    of results files."""
    from morphogen import benchmarks as bm

    action = args.action
    files = args.results if action in ("check", "compare") else None
    if action == "score" or getattr(args, "name", None) == "descriptors" or (
        files and bm.descriptors.is_results(files if action == "check" else files[0])
    ):  # fmt: skip
        return _benchmark_descriptors(args)
    if action == "list":
        rows = []
        for bench in bm.benchmarks().values():
            for case in bench.cases:
                rows.append({"benchmark": bench.name, "case": case.name, "title": case.title,
                             "quantities": " ".join(q.name for q in case.quantities)})  # fmt: skip
        about = bm.descriptors.describe()
        for name, case in about["cases"].items():
            size = " x ".join(str(n) for n in case["voxels"])
            noise = f", {100 * case['noise']:g} % of noise" if case["noise"] else ""
            rows.append({"benchmark": "descriptors", "case": name,
                         "title": f"{case['images']} images of 12 structures, {size}{noise}",
                         "quantities": " ".join(case["scores"])})  # fmt: skip
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            print(bm.format_rows(rows))
        return 0
    if action == "show":
        bench = bm.benchmark(args.name)
        print(json.dumps(bench.describe(), indent=2) if args.json else bm.protocol(bench.name))
        return 0
    if action == "template":
        text = bm.template_text(args.name)
        if args.output:
            Path(args.output).write_text(text, encoding="utf-8")
            print(f"the results file of {args.name} to fill in: {args.output}")
        else:
            print(text, end="")
        return 0
    if action == "inputs":
        written = bm.write_inputs(
            args.name,
            args.output,
            cases=args.case,
            voxels=args.voxels or (),
            mesh_size=args.mesh_size,
            image_formats=args.image_format or ("vti", "npy"),
            mesh_formats=args.mesh_format,
            code_aster=args.code_aster,
            openfoam=args.openfoam,
        )
        if args.json:
            print(json.dumps([str(w) for w in written], indent=2))
        else:
            print(f"{len(written)} files of the benchmark {args.name} in {args.output}: "
                  "README.md (the protocol), results_template.yaml (to fill in)")  # fmt: skip
        return 0
    if action == "solve":
        if args.descriptor or args.processes != 1:
            raise ValueError(f"{args.name}: --descriptor and --processes are for the benchmark "
                             "descriptors")  # fmt: skip

        def progress(case, res) -> None:
            if not args.json:
                print(f"{case}: {res['discretization']}, {res['time_s']} s", file=sys.stderr)

        doc = bm.document(args.name, cases=args.case, method=args.method,
                          resolution=args.resolution, quick=args.quick,
                          progress=progress)  # fmt: skip
        if args.output:
            bm.write_results(args.output, doc)
        if args.json:
            print(json.dumps(doc, indent=2))
        else:
            rows = bm.check(doc)
            print(bm.format_rows(rows))
            if args.output:
                print(f"the results in {args.output}")
        return 0
    if action == "check":
        rows = bm.check(args.results)
        counts = bm.summary(rows)
        if args.json:
            print(json.dumps({"rows": rows, "summary": counts}, indent=2))
        else:
            print(bm.format_rows(rows, markdown=args.markdown))
            print(", ".join(f"{n} {status}" for status, n in sorted(counts.items())))
        return 1 if counts.get("fail") else 0
    rows = bm.compare(args.results)
    if args.json:
        print(json.dumps(rows, indent=2))
    else:
        print(bm.format_rows(rows, markdown=args.markdown))
    return 0


def _benchmark_descriptors(args) -> int:
    """The benchmark of descriptors: its protocol, its images, the scores of a table of
    numbers, those of morphoGen's descriptors, results files checked and ranked."""
    from morphogen.benchmarks import descriptors as bd
    from morphogen.benchmarks import format_rows

    def show(rows, *, markdown: bool = False) -> None:
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            rounded = [{k: f"{v:.3g}" if k.startswith("ms") and v is not None else
                        f"{v:.1f}" if isinstance(v, float) else
                        v.split(":")[0] if k == "descriptor" else v for k, v in row.items()}
                       for row in rows]  # fmt: skip
            print(format_rows(rounded, markdown=markdown))

    action = args.action
    if action == "show":
        print(json.dumps(bd.describe(), indent=2) if args.json else bd.protocol())
        return 0
    if action == "inputs":
        for option in ("voxels", "mesh_size", "code_aster", "openfoam"):
            if getattr(args, option):
                raise ValueError(f"descriptors: its images are given, without "
                                 f"--{option.replace('_', '-')}")  # fmt: skip
        written = bd.write_inputs(args.output, cases=args.case,
                                  formats=args.image_format or ("npy",))  # fmt: skip
        if args.json:
            print(json.dumps([str(w) for w in written], indent=2))
        else:
            print(f"{len(written)} files of the benchmark descriptors in {args.output}: "
                  "README.md (the protocol), images.csv, the images")  # fmt: skip
        return 0
    if action == "solve":
        if args.method or args.resolution or args.quick:
            raise ValueError("descriptors: solve takes --descriptor, --case and --processes")

        def progress(done, count) -> None:
            if done % 60 == 0 and not args.json:
                print(f"{done} images of {count}", file=sys.stderr)

        documents = bd.solve(args.descriptor, cases=args.case or bd.CASES,
                             processes=args.processes, progress=progress)  # fmt: skip
        if args.output and len(documents) == 1:
            bd.write_results(args.output, *documents.values())
        elif args.output:
            for name, doc in documents.items():
                bd.write_results(Path(args.output) / f"morphogen_{name}.yaml", doc)
        show(bd.ranking(documents.values()))
        return 0
    if action in ("check", "compare"):
        files = [args.results] if action == "check" else args.results
        show(bd.ranking(files), markdown=args.markdown)
        return 0
    tables = {}
    for text in args.tables:
        case, equals, path = text.partition("=")
        if not equals or case not in bd.CASES:
            raise ValueError(f"score: CASE=FILE, CASE among {list(bd.CASES)}, got {text!r}")
        tables[case] = bd.read_numbers(path)
    scores = {case: bd.score(case, tables[case]) for case in bd.CASES if case in tables}
    if args.output:
        bd.write_results(args.output, {"benchmark": "descriptors", "version": bd.VERSION,
                                       "descriptor": args.descriptor or "",
                                       "code": args.code or "", "cases": scores})  # fmt: skip
    if args.structures:
        rows = [{"case": case, **row} for case in scores
                for row in bd.by_structure(case, tables[case])]  # fmt: skip
        show(rows)
    if args.json and not args.structures:
        print(json.dumps(scores, indent=2))
    elif not args.json:
        rows = [{"case": case, "numbers": s["numbers"], "recognition": s["recognition"],
                 "standard error": bd.standard_error(s["recognition"]),
                 "conductivity error": s.get("conductivity_error")}
                for case, s in scores.items()]  # fmt: skip
        show(rows)
        print(f"in %; chance recognizes {bd.CHANCE:.1f} %")
        if args.output:
            print(f"the results in {args.output}: complete its first lines")
    return 0


def cmd_calculix(args) -> int:
    """An input deck run by CalculiX (``.inp``), or a results file of CalculiX (``.frd``),
    turned into the files of ParaView with the script of ParaView that shows them."""
    from morphogen.io.calculix import (
        frd_to_vtu,
        frd_von_mises,
        read_dat,
        read_frd,
        run_calculix,
        run_paraview,
        write_paraview_script,
    )

    path = Path(args.file)
    run = None
    if path.suffix.lower() == ".frd":
        frd = read_frd(path)
        dat = path.with_suffix(".dat")
        tables = read_dat(dat) if dat.exists() else []
    else:  # an input deck, or its job
        run = run_calculix(path, threads=args.threads, timeout=args.timeout)
        frd, tables = run.frd, run.dat
    directory = Path(args.output) if args.output else frd.path.parent
    name = args.name or frd.path.stem
    files = frd_to_vtu(frd, directory, name=name)
    script = write_paraview_script(
        directory / f"{name}_paraview.py", files[-1], field=args.field, view=args.view,
        scale=args.scale, levels=args.levels, frames=args.frames,
        picture=directory / f"{name}.png", animation=directory / f"{name}_animation.png",
    )  # fmt: skip
    summary = frd.summary()
    for k, (frame, out) in enumerate(zip(frd.frames, summary["outputs"], strict=True)):
        if "DISP" in frame.blocks:
            out["max_displacement"] = float(np.nanmax(np.linalg.norm(frd.field("DISP", k), axis=1)))
        if "STRESS" in frame.blocks:
            out["max_von_mises"] = float(np.nanmax(frd_von_mises(frd.field("STRESS", k))))
    summary["totals"] = {t.set: t.values[-1].tolist() for t in tables
                         if t.name.lower().startswith("total") and t.values.size}  # fmt: skip
    if run is not None:
        summary["time_s"] = run.time_s
        summary["warnings"] = run.warnings
    summary["files"] = [str(f) for f in files] + [str(script)]
    if args.render:
        run_paraview(script)
        summary["files"] += [str(directory / f"{name}.png")]
    if args.json:
        print(json.dumps(to_jsonable(summary), indent=2))
        return 0
    took = "" if run is None else f" ({run.time_s:.2f} s)"
    print(f"{summary['program'] or 'CalculiX'}{took}: {summary['nodes']} nodes, "
          f"{summary['elements']} elements ({', '.join(summary['element_types'])})")  # fmt: skip
    for out in summary["outputs"]:
        extremes = []
        if "max_displacement" in out:
            extremes.append(f"largest displacement {out['max_displacement']:.6g}")
        if "max_von_mises" in out:
            extremes.append(f"largest von Mises stress {out['max_von_mises']:.6g}")
        print(f"  {out['label']}: {', '.join(extremes) or ', '.join(out['fields'])}")
    for label, values in summary["totals"].items():
        print(f"  total force of {label}: {', '.join(f'{v:.6g}' for v in values)}")
    for warning in summary.get("warnings", [])[:5]:
        print(f"  {warning}")
    print(f"for ParaView: {', '.join(Path(f).name for f in files)} in {directory}")
    if args.render:
        print(f"drawn by ParaView: {directory / f'{name}.png'} and the frames of its animation")
    else:
        print(f"to draw it: pvpython {script}")
    return 0


def cmd_hops(args) -> int:
    """morphoGen's components of Grasshopper served through Hops."""
    from morphogen.interop.grasshopper import serve

    serve(args.host, args.port)
    return 0


def cmd_gui(args) -> int:
    """Graphical interface in the web browser."""
    from morphogen.gui import serve

    serve(args.port, open_browser=not args.no_browser)
    return 0


def cmd_desktop(args) -> int:
    """The graphical interface in a window of its own (the stand-alone application)."""
    from morphogen.gui.desktop import run

    return run(session_dir=args.session, debug=args.debug, browser=args.browser)


def cmd_drop(args) -> int:
    """The drop of a rigid striker on a specimen, at once from its stiffness."""
    from morphogen.dynamics import Striker, drop_estimate

    if args.stiffness is None:
        if None in (args.modulus, args.area, args.height):
            raise ValueError("--stiffness, or --modulus, --area and --height of the specimen")
        if not (args.modulus > 0 and args.area > 0 and args.height > 0):
            raise ValueError("--modulus, --area and --height: > 0")
        stiffness = args.modulus * args.area / args.height
    else:
        stiffness = args.stiffness
    spec = {"mass": args.mass, "gravity": args.gravity}
    if args.speed is not None:
        spec["speed"] = args.speed
    if args.fall is not None:
        spec["height"] = args.fall
    terms = []
    for word in args.relaxation or []:
        g, _, tau = word.partition(":")
        try:
            terms.append((float(g), float(tau)))
        except ValueError:
            raise ValueError(f"--relaxation: terms g:tau, got {word!r}") from None
    drop = drop_estimate(stiffness, Striker.from_config(spec), terms, duration=args.duration)
    if args.output:
        from morphogen.io.tables import write_table

        rows = drop.rows()
        write_table(args.output, {k: np.array([r[k] for r in rows]) for k in rows[0]})
    _radioss_print({"stiffness": stiffness, **drop.summary()}, args.json)
    return 0


def _radioss_print(out: dict, as_json: bool) -> None:
    if as_json:
        print(json.dumps(to_jsonable(out), indent=2))
        return
    for key, value in out.items():
        if isinstance(value, float):
            value = f"{value:.6g}"
        print(f"{key:>34s}: {value}")


def _radioss_mesh(args, materials):
    """The mesh of the source of ``morphogen radioss export``: a geometry (.json) meshed by
    its voxels or conformingly, or the voxels of an image."""
    from morphogen.dynamics import explicit_mesh

    path = Path(args.source)
    if path.suffix.lower() == ".json":
        micro = io.load_microstructure(path)
        mesh = explicit_mesh(
            micro,
            materials,
            mesh=args.mesh,
            resolution=args.voxels or 24,
            element_size=args.element_size,
            order=args.order,
        )
        names = {int(k): str(v) for k, v in (getattr(micro, "phase_names", None) or {}).items()}
        return mesh, names, getattr(micro, "kind", None) or path.stem
    if args.mesh != "voxels":
        raise ValueError("--mesh conforming: a geometry (.json), not an image")
    from morphogen.mesh.voxel import voxel_mesh

    image = io.load_image(path, name=args.array)
    present = {int(q) for q in np.unique(image.data)}
    missing = sorted(present - set(materials))
    if missing:
        raise ValueError(f"phases {missing} of the image: no material (give theirs, or 'void')")
    solid = sorted(q for q in present if materials[q] is not None)
    if not solid:
        raise ValueError("every phase of the image is void")
    return voxel_mesh(image, solid if len(solid) < len(present) else None), {}, path.stem


def _radioss_loading(args):
    from morphogen.dynamics import ExplicitLoading

    spec = {
        "kind": args.loading,
        "axis": args.axis,
        "strain": args.strain,
        "lateral": args.lateral,
        "contact": not args.no_contact,
        "friction": args.friction,
    }
    if args.rate is not None:
        spec["strain_rate"] = args.rate
    if args.velocity is not None:
        spec["velocity"] = args.velocity
    if args.mass is not None:
        spec["mass"] = args.mass
    if args.gravity is not None:
        spec["gravity"] = args.gravity
    if args.duration is not None:
        spec["duration"] = args.duration
    if args.shear_axis is not None:
        spec["shear_axis"] = args.shear_axis
    return ExplicitLoading.from_config(spec)


def _radioss_summary(directory: Path, args) -> int:
    from morphogen.dynamics import read_explicit_run, summary, write_frames, write_tables

    result = read_explicit_run(directory)
    out = summary(result)
    out["forces from"] = result.source
    write_tables(result, directory)
    if args.frames_vtu:
        out["frames written"] = len(write_frames(result, directory / "frames"))
    for note in result.warnings:
        print(f"warning: {note}", file=sys.stderr)
    _radioss_print(out, args.json)
    return 0


def cmd_radioss(args) -> int:
    """OpenRadioss, the explicit solver: its installation, the inputs of a morphology,
    their runs and their results."""
    from morphogen import dynamics

    if args.action == "info":
        try:
            install = dynamics.find_openradioss(args.path)
        except FileNotFoundError as exc:
            if args.json:
                print(json.dumps({"found": False, "reason": str(exc)}, indent=2))
            else:
                print(f"OpenRadioss: not found ({exc})")
            return 1
        _radioss_print({"found": True, **install.describe()}, args.json)
        return 0
    if args.action == "install":

        def report(fraction, message):
            print(f"\r{100 * fraction:5.1f} % {message[:70]:<70s}", end="", file=sys.stderr)

        install = dynamics.install_openradioss(args.output, tag=args.tag, progress=report)
        print(file=sys.stderr)
        _radioss_print(install.describe(), args.json)
        return 0
    if args.action == "export":
        if not args.materials:
            raise ValueError("--materials: a YAML/JSON file of the materials of the phases")
        spec = yaml.safe_load(Path(args.materials).read_text(encoding="utf-8"))
        spec = spec.get("materials", spec) if isinstance(spec, dict) else spec
        materials = dynamics.explicit_materials(spec, density=args.density, units=args.units)
        mesh, names, stem = _radioss_mesh(args, materials)
        loading = _radioss_loading(args)
        target = Path(args.output or f"{Path(args.source).stem}_openradioss")
        inputs = io.write_radioss(
            target,
            mesh,
            {q: m for q, m in materials.items() if m is not None},
            loading,
            name=args.name or stem,
            units=args.units,
            frames=args.frames,
            time_step=args.time_step,
            length_scale=args.length_scale,
            phase_names=names,
            title=f"{loading.kind} of {stem}",
        )
        m = inputs.manifest
        out = {
            "directory": str(inputs.directory),
            "name": inputs.name,
            "elements": f"{m['n_elements']} {m['elements']}",
            "nodes": m["n_nodes"],
            "end time": m["end_time"],
            "stable time step (estimate)": m["critical_time_step"],
            "cycles (estimate)": round(m["cycles"]),
        }
        if args.run:
            dynamics.run_openradioss(
                target, threads=args.threads, mpi=args.mpi, installation=args.path
            )
            return _radioss_summary(Path(target), args)
        _radioss_print(out, args.json)
        return 0
    directory = Path(args.source)
    if args.action == "run":

        def report(fraction, message):
            if args.verbose:
                print(f"\r{100 * fraction:5.1f} % {message[:60]:<60s}", end="", file=sys.stderr)

        run = dynamics.run_openradioss(
            directory, threads=args.threads, mpi=args.mpi, installation=args.path, progress=report
        )
        if args.verbose:
            print(file=sys.stderr)
        for note in run.warnings:
            print(f"warning: {note}", file=sys.stderr)
    elif args.convert:  # read: the outputs converted first when they can be
        try:
            install = dynamics.find_openradioss(args.path)
        except FileNotFoundError as exc:
            print(f"warning: outputs not converted ({exc})", file=sys.stderr)
        else:
            from morphogen.io.radioss import read_manifest

            run = dynamics.RadiossRun(directory, read_manifest(directory)["name"], [], None, {})
            dynamics.convert_outputs(run, install)
    return _radioss_summary(directory, args)


def cmd_models(args) -> int:
    if args.name is None:
        for name in list_models():
            doc = (get_model(name).__doc__ or "").strip().splitlines()[0]
            print(f"{name:20s} {doc}")
        return 0
    cls = get_model(args.name)
    params = cls.parameters()
    if args.json:
        print(json.dumps({"name": cls.name, "parameters": params}, indent=2))
        return 0
    print(f"{cls.name}: {(cls.__doc__ or '').strip()}")
    print()
    print("phases: " + ", ".join(f"{k} = {v}" for k, v in cls.phases.items()))
    print("parameters:")
    for p in params:
        default = "required" if p["required"] else f"default {p['default']!r}"
        unit = f" [{p['unit']}]" if p["unit"] else ""
        print(f"  {p['name']} ({p['kind']}{unit}, {default}): {p['doc']}")
    return 0


def _number(value) -> str:
    """A value of the library for a table: four significant digits, a tensor its values."""
    if value is None:
        return "-"
    if isinstance(value, tuple):
        return " ".join(_number(v) for v in value)
    return f"{value:.4g}"


def cmd_materials(args) -> int:
    from morphogen import library as lib

    library = lib.resolve_library(args.library or None)
    units = lib.Units.parse(args.units)
    if args.chart:
        path = library.ashby(args.chart, args.x, args.y, units=units,
                             categories=args.category and [args.category])  # fmt: skip
        print(f"chart written to {path}")
        return 0
    if args.names:
        entries = [library[n] for n in args.names]
    else:
        entries = library.search(args.search, category=args.category)
        if not entries:
            raise ValueError("no material of the library matches (morphogen materials lists them)")
    if args.config:
        phases = args.phases or list(range(len(entries)))
        if len(phases) != len(entries):
            raise ValueError("--phases: one phase for each material named")
        block = {"units": units.to_config()}
        for phase, e in zip(phases, entries, strict=True):
            block[int(phase)] = e.config(units)
        text = yaml.safe_dump({"materials": block}, sort_keys=False, allow_unicode=True)
        names = ", ".join(f"{p}: {e.name}" for p, e in zip(phases, entries, strict=True))
        sys.stdout.write(f"# the materials of the library of morphoGen {__version__} ({names})\n")
        sys.stdout.write(text)
        return 0
    if args.json:
        if args.names:
            out = [{"name": e.name, "title": e.title, "category": e.category,
                    "units": units.to_config(), "values": e.rows(units), "sources": [
                        {"key": k, "reference": library.reference(k)} for k in e.sources],
                    "note": e.note, "material": e.config(units)} for e in entries]  # fmt: skip
        else:
            out = library.table(entries, args.properties, units)
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    if args.names:
        for e in entries:
            at = f", at {e.temperature - 273.15:.4g} °C" if e.temperature else ""
            print(f"{e.name}: {e.title} ({e.category}){at}")
            if e.description:
                print(f"  {e.description}")
            if e.aliases:
                print(f"  also: {', '.join(e.aliases)}")
            rows = e.rows(units)
            width = max(len(r["property"]) for r in rows)
            for r in rows:
                print(f"  {r['property']:<{width}s}  {_number(r['value']):>14s} {r['unit']:<12s} "
                      f"{r['description']}")  # fmt: skip
            if e.behaviours:
                print(f"  behaviours: {', '.join(e.behaviours)} (behaviour: NAME)")
            print("  sources:")
            for k in e.sources:
                print(f"    [{k}] {library.reference(k)}")
            if e.note:
                print(f"  note: {e.note}")
            print()
        print(f"units: {units.describe()}")
        return 0
    rows = library.table(entries, args.properties, units)
    heads = ["name", "category", *args.properties]
    names = {p: f"{p} ({lib.unit_name(p, units)})" if lib.unit_name(p, units) else p
             for p in args.properties}  # fmt: skip
    cells = [[r["name"], r["category"], *(_number(r[p]) for p in args.properties)] for r in rows]
    widths = [max(len(names.get(h, h)), *(len(c[i]) for c in cells)) for i, h in enumerate(heads)]
    print("  ".join(names.get(h, h).ljust(w) for h, w in zip(heads, widths, strict=True)))
    for c in cells:
        print("  ".join(v.ljust(w) for v, w in zip(c, widths, strict=True)))
    print(f"\n{len(rows)} materials; units: {units.describe()} (the crystals by the Hill average "
          "of their orientations, the fibres along their axis; morphogen materials NAME: all "
          "the values of a material and their sources)")  # fmt: skip
    return 0


def _tensor_file(path: Path):
    """The tensor of a file: .json (a matrix, or a mapping of them), .npy, .txt or .csv."""
    ext = path.suffix.lower()
    if ext == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return {k: v for k, v in data.items()} if isinstance(data, dict) else np.asarray(data)
    if ext == ".npy":
        return np.load(path)
    if ext in (".txt", ".csv", ".dat"):
        text = path.read_text(encoding="utf-8").replace(",", " ")
        rows = [[float(v) for v in line.split()] for line in text.splitlines()
                if line.strip() and not line.lstrip().startswith("#")]  # fmt: skip
        return np.asarray(rows)
    raise ValueError(f"{path}: a tensor in a .json, .npy, .txt or .csv file")


def cmd_directional(args) -> int:
    """A property in every direction (morphogen.homogenization.directional): the extremes of
    its quantities with their directions, the anisotropy of an elastic tensor, its figure
    and the file of its surface."""
    from morphogen import library as lib
    from morphogen.homogenization.directional import (
        DIMENSIONS,
        ElasticTensor,
        directional_tensor,
    )

    path = Path(args.source)
    units = lib.Units.parse(args.units)
    stress = units.name("stress")
    speed = ""
    if path.is_file():
        source = _tensor_file(path)
        kind = args.kind
        density = args.density
    else:
        material = lib.material(args.source, units)
        kind, source = args.kind, material
        density = args.density
        if density is None and material.density is not None and (kind or "elastic") == "elastic":
            # the speeds in m/s: rho in the units of the density over Pa per unit of stress
            density = (
                material.density / units.convert(1.0, "density") * units.convert(1.0, "stress")
            )
            speed = "m/s"
    tensor = directional_tensor(source, kind, density=density, notation=args.notation,
                                compliance=args.compliance, form=args.form)  # fmt: skip
    names = args.quantity or list(tensor.summary_quantities)
    for name in names:
        tensor.members(name)  # (unknown names stop here)
    planes = []
    for plane in args.plane:
        planes.append(plane if plane in ("xy", "yz", "zx", "yx", "zy", "xz")
                      else [float(v) for v in plane.split(",")])  # fmt: skip
    elastic = isinstance(tensor, ElasticTensor)

    def unit_of(name: str) -> str:
        quantity = tensor.members(name)[0]
        dim = DIMENSIONS.get(quantity, "")
        if dim == "stress" and elastic and (args.units or not path.is_file()):
            return stress
        if dim == "compliance" and elastic and (args.units or not path.is_file()):
            return f"1/{stress}"
        return {"speed": speed, "slowness": f"1/({speed})" if speed else "",
                "angle": "degrees"}.get(dim, "")  # fmt: skip

    extremes = {name: tensor.extremes(name).to_dict() for name in names}
    out = {"source": str(args.source), "kind": tensor.name or "tensor",
           "dimension": tensor.dimension,
           "units": {name: unit_of(name) for name in names}, "extremes": extremes}  # fmt: skip
    if elastic:
        out["anisotropy"] = tensor.anisotropy()
    written = []
    if args.output:
        from morphogen.viz.export import save_figure
        from morphogen.viz.figures import directional_figure

        label = {name: unit_of(name) for name in names}
        fig = directional_figure(tensor, names, planes=planes if tensor.dimension == 3 else (),
                                 label=label, title=str(args.source))  # fmt: skip
        written.append(str(save_figure(fig, args.output)))
    if args.surface:
        first = tensor.members(names[0])[0]
        surface = tensor.surface(first, subdivisions=args.subdivisions)
        written.append(str(surface.save(args.surface)))
    out["written"] = written
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
        return 0
    print(f"{args.source}: {tensor.name or 'tensor'} tensor "
          f"({'in space' if tensor.dimension == 3 else 'of a plane'})")  # fmt: skip
    for name, e in extremes.items():
        unit = f" {out['units'][name]}" if out["units"][name] else ""
        low = f"{e['minimum']:.6g}{unit} along {e['min_label']}"
        high = f"{e['maximum']:.6g}{unit} along {e['max_label']}"
        if "min_second_label" in e:
            low += f", m {e['min_second_label']}"
            high += f", m {e['max_second_label']}"
        print(f"  {name}: least {low}; largest {high}")
    if elastic:
        a = out["anisotropy"]
        if tensor.dimension == 3:
            print(f"  universal anisotropy index {a['universal_anisotropy']:.6g} (0: isotropic), "
                  f"Zener ratio {a['zener_ratio']:.6g}{' (cubic)' if a['cubic'] else ''}, "
                  f"log-Euclidean index {a['log_euclidean_anisotropy']:.6g}")  # fmt: skip
        print(f"  Young's modulus largest / least {a['young_ratio']:.6g}, shear modulus "
              f"{a['shear_ratio']:.6g}")  # fmt: skip
    for path_written in written:
        print(f"written: {path_written}")
    return 0


def cmd_template(args) -> int:
    templates = _templates()
    if args.name is None:
        for name in sorted(templates):
            print(name)
        return 0
    if args.name not in templates:
        raise ValueError(
            f"unknown template {args.name!r}; available: {', '.join(sorted(templates))}"
        )
    text = templates[args.name]
    if args.output:
        Path(args.output).write_text(text, encoding="utf-8")
        print(f"template written to {args.output}")
    else:
        sys.stdout.write(text)
    return 0


def cmd_info(args) -> int:
    import numba

    from morphogen.homogenization import mfront
    from morphogen.mesh.conforming import mmg_executable

    for key, value in pipeline.versions().items():
        print(f"{key:>10s}: {value}")
    try:
        mmg = mmg_executable()
    except (ImportError, FileNotFoundError) as exc:
        mmg = f"not found ({exc})"
    print(f"{'mmg3d':>10s}: {mmg}")
    from morphogen.dynamics import find_openradioss

    try:
        radioss = find_openradioss()
        radioss = f"{radioss.root}" + (f" ({radioss.version})" if radioss.version else "")
    except FileNotFoundError:
        radioss = "not found (morphogen radioss install)"
    print(f"{'openradioss':>10s}: {radioss}")
    print(f"{'threads':>10s}: {numba.get_num_threads()}")
    device = gpu.info()
    if device["gpu"] is None:
        print(f"{'gpu':>10s}: not available ({device['reason']})")
    else:
        print(f"{'gpu':>10s}: {device['gpu']} ({device['memory_gb']} GB, CuPy {device['cupy']})")
    behaviours = mfront.info()
    if not behaviours["mgis"]:
        print(f"{'mfront':>10s}: not available ({behaviours['reason']})")
    elif behaviours["mfront"] is None:
        print(f"{'mfront':>10s}: MGIS without the mfront generator (compiled libraries only)")
    else:
        mode = behaviours["compatibility_mode"]
        mode = f"; compiled in the compatibility mode {mode}" if mode else ""
        print(f"{'mfront':>10s}: TFEL {behaviours['tfel']} and MGIS ({behaviours['mfront']}){mode}")
    print(f"{'rhino':>10s}: {_rhino_info()}")
    print(f"{'models':>10s}: {', '.join(list_models())}")
    print(
        f"{'programs':>10s}: morphogen doctor (the programs and packages found, how to "
        "install the others)"
    )
    return 0


def cmd_doctor(args) -> int:
    import shutil

    from morphogen import doctor

    try:
        findings = doctor.check(args.names or None, run=not args.quick)
    except KeyError as exc:
        print(f"error: {exc.args[0]}", file=sys.stderr)
        return 2
    if args.json:
        out = {"versions": pipeline.versions(), "items": [f.as_dict() for f in findings]}
        print(json.dumps(out, indent=2))
    else:
        width = max(min(shutil.get_terminal_size((100, 20)).columns, 110), 60)
        text = doctor.report(findings, width=width)
        encoding = sys.stdout.encoding or "utf-8"  # a path that the console cannot show
        sys.stdout.write(text.encode(encoding, "replace").decode(encoding))
    return 1 if args.names and not all(f.found for f in findings) else 0


def _rhino_info() -> str:
    """The versions of rhino3dm and ghhops-server (Rhino files, Grasshopper), or how to
    install them."""
    from importlib.metadata import PackageNotFoundError, version

    found = []
    for name in ("rhino3dm", "ghhops-server"):
        try:
            found.append(f"{name} {version(name)}")
        except PackageNotFoundError:
            pass
    return ", ".join(found) or 'not installed (pip install "morphogen[rhino]")'


def build_parser() -> argparse.ArgumentParser:
    from morphogen.automata.tilings import LATTICES
    from morphogen.homogenization.networks import LAWS as NETWORK_LAWS
    from morphogen.homogenization.networks import MODES as NETWORK_MODES

    parser = argparse.ArgumentParser(
        prog="morphogen",
        description="Morphological modelling and generation of virtual microstructures.",
    )
    parser.add_argument("--version", action="version", version=f"morphogen {__version__}")
    parser.add_argument("-v", "--verbose", action="store_true", help="print progress")
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("run", help="generate realizations or run an RVE study from a config file")
    p.add_argument("config", help="configuration file (.yaml, .json or .toml)")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="base seed (overrides the configuration)")
    p.add_argument(
        "--task-id",
        default="0",
        help="index of this task when the run is split (e.g. $SLURM_ARRAY_TASK_ID), or "
        "'auto': the index of the job array of the scheduler",
    )
    p.add_argument("--n-tasks", type=int, default=1, help="number of tasks of a split run")
    p.add_argument("-j", "--jobs", type=int, default=1, help="processes running the realizations")
    p.add_argument(
        "--threads", type=int, help="number of threads (shared by the processes; default all)"
    )
    p.add_argument(
        "--resume", action="store_true", help="skip the realizations already done (records)"
    )
    p.add_argument(
        "--mpi", action="store_true", help="one task per MPI rank (mpirun ...; needs mpi4py)"
    )
    p.add_argument("-q", "--quiet", action="store_true", help="do not print the RVE report")
    p.add_argument("--db", help="add the run to this database of results (outputs.database)")
    p.set_defaults(func=cmd_run)

    p = sub.add_parser(
        "amitex", help="runs of AMITEX_FFTP on an image (export), and their results (read)"
    )
    p.add_argument("action", choices=("export", "read"), help="write the inputs, or read results")
    p.add_argument(
        "target", help="export: an image, or a geometry (.json) with --voxels; read: the "
        "directory of an export"
    )  # fmt: skip
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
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

    p = sub.add_parser(
        "code-aster",
        help="studies of Code_Aster of the apparent properties of a conforming mesh (export), "
        "their runs (run: run_aster, or MORPHOGEN_RUN_ASTER) and their results (read)",
    )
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
    _library_arguments(p)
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
        choices=("auto", "all", "solid"),
        default="auto",
        help="mesh both phases, or phase 1 only (auto: solid when a phase is a void)",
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

    p = sub.add_parser(
        "opensg",
        help="structure genomes of OpenSG of a mesh and its materials (export): the law of a "
        "solid, a plate or a beam; their runs (run: opensg on the PATH, or MORPHOGEN_OPENSG) "
        "and their results (read)",
    )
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
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
    p.add_argument("--size", type=float, help="element size of the conforming mesh (.json)")
    p.add_argument("--hausdorff", type=float, help="Hausdorff distance of the interface mesh")
    p.add_argument(
        "--order",
        type=int,
        choices=(1, 2),
        default=2,
        help="10-node tetrahedra or 6-node triangles (2, default), or linear (1)",
    )
    p.add_argument(
        "--mesh-phases",
        choices=("auto", "all", "solid"),
        default="auto",
        help="mesh both phases, or phase 1 only (auto: solid when a phase is a void)",
    )
    p.add_argument("--periodic", action="store_true", help="a periodic mesh (.vtu, .mesh)")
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
    p.set_defaults(func=cmd_opensg, voxels=None, cells="box", min_feature=None, array=None,
                   mesh_method="auto", plane=None, z=None)  # fmt: skip

    p = sub.add_parser(
        "openfoam",
        help="cases of OpenFOAM of an image or a conforming mesh (export): the flow through the "
        "pores or the diffusion through a phase, their runs (run: OpenFOAM's environment, or "
        "MORPHOGEN_OPENFOAM naming its etc/bashrc) and their results (read); Forchheimer's law "
        "of the pores from periodic flows at finite Reynolds numbers (forchheimer)",
    )
    p.add_argument(
        "action",
        choices=("export", "run", "read", "forchheimer"),
        help="write the case, run it with OpenFOAM, read its results, or run the flows of "
        "Forchheimer's law and fit it",
    )
    p.add_argument(
        "sample",
        help="export, forchheimer: an image, a geometry (.json, with --voxels or --size) or a "
        "tetrahedral mesh (.vtu, .mesh); run, read: the directory of a case",
    )
    p.add_argument(
        "--kind",
        choices=("flow", "diffusion"),
        default="flow",
        help="flow through the pores (simpleFoam) or diffusion (laplacianFoam)",
    )
    p.add_argument(
        "--phases",
        type=int,
        nargs="+",
        default=[0],
        help="the phases of the cells (default 0: the pores)",
    )
    p.add_argument(
        "--axis",
        type=int,
        choices=(0, 1, 2),
        default=0,
        help="from the face <axis>MIN to <axis>MAX (default 0: x)",
    )
    p.add_argument(
        "--lateral",
        choices=("symmetryPlane", "cyclic"),
        help="the other faces (default: cyclic for a periodic sample)",
    )
    p.add_argument("--viscosity", type=float, default=1.0, help="kinematic viscosity (flow)")
    p.add_argument(
        "--pressure-drop",
        type=float,
        default=1.0,
        help="kinematic pressure drop from the inlet to the outlet (flow)",
    )
    p.add_argument("--diffusivity", type=float, default=1.0, help="DT (diffusion)")
    p.add_argument(
        "--difference", type=float, default=1.0, help="T at the inlet, 0 at the outlet (diffusion)"
    )
    p.add_argument(
        "--iterations",
        type=int,
        help="largest number of iterations (default 2000; forchheimer: 10000 per flow)",
    )
    p.add_argument(
        "--reynolds",
        type=float,
        nargs="+",
        help="forchheimer: the Reynolds numbers U sqrt(k) / nu of the flows "
        "(default 0.1 0.3 1 3 10)",
    )
    p.add_argument(
        "--fit-from",
        type=float,
        default=1.0,
        help="forchheimer: the Reynolds number from which Forchheimer's law is fitted, the weak "
        "inertia below (default 1)",
    )
    p.add_argument(
        "--velocity",
        type=float,
        help="export: the flow periodic along the axis too, driven to this filtration velocity "
        "(meanVelocityForce) rather than by a pressure drop",
    )
    p.add_argument(
        "--convection",
        choices=("linear", "linearUpwind"),
        default="linear",
        help="the scheme of the convection of the flow (default linear: central differences)",
    )
    p.add_argument(
        "--all-cells",
        action="store_true",
        help="keep the closed pores (default: only what joins the inlet to the outlet)",
    )
    p.add_argument(
        "--dual",
        choices=("auto", "yes", "no"),
        default="auto",
        help="solve on the polyhedral dual of a tetrahedral mesh (auto: for the flow)",
    )
    p.add_argument("--voxels", type=int, help="voxels along the longest edge of a geometry")
    p.add_argument("--size", type=float, help="element size of a conforming mesh of a geometry")
    p.add_argument("--hausdorff", type=float, help="Hausdorff distance of the interface mesh")
    p.add_argument("--periodic", action="store_true", help="a periodic sample (image or mesh)")
    p.add_argument("--array", help="array of the image file")
    p.add_argument(
        "-o",
        "--output",
        help="export, forchheimer: directory; run, read: CSV table to append to",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_openfoam)

    p = sub.add_parser(
        "mfront", help="MFront sources of the materials (von Mises, porous plasticity, "
        "crystals, learned laws; in finite strains, elasticity too)"
    )  # fmt: skip
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
    p.add_argument("--kinematics", choices=("small", "finite"), default="small",
                   help="finite: Hencky elasticity and von Mises plasticity in the "
                   "logarithmic strain space, crystals by morphoGen's kernel")  # fmt: skip
    p.add_argument("--name", help="stem of the behaviours (default: that of --materials)")
    p.add_argument("-o", "--output", help="directory of the sources (default: here)")
    p.set_defaults(func=cmd_mfront)

    p = sub.add_parser(
        "db", help="database of the configurations tested and their results (SQLite)"
    )
    p.add_argument(
        "action",
        choices=("add", "list", "keys", "export", "remove"),
        help="add run directories, list the runs, list the keys of the records, export "
        "the records (CSV), remove runs",
    )
    p.add_argument("items", nargs="*", help="run directories (add) or run ids (remove)")
    p.add_argument("--db", default="morphogen.db", help="database file (default morphogen.db)")
    p.add_argument("--name", help="name of the runs added (default: outputs.name)")
    p.add_argument(
        "--where",
        nargs="+",
        help="conditions on the records, e.g. 'model.type == gyroid' 'solid_fraction < 0.3'",
    )
    p.add_argument("-o", "--output", help="output file of export (.csv)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_db)

    p = sub.add_parser("ashby", help="Ashby chart of the records of a database")
    p.add_argument("-o", "--output", default="ashby.png", help="chart file (.png, .svg, .pdf)")
    p.add_argument("--db", default="morphogen.db", help="database file (default morphogen.db)")
    p.add_argument("--x", help="key of the x axis (default solid_fraction)")
    p.add_argument("--y", help="key of the y axis (default: a relative modulus)")
    p.add_argument("--by", default="model.type", help="key of the families ('none': one)")
    p.add_argument("--groups", nargs="+", help="families shown first (three in colour)")
    p.add_argument("--where", nargs="+", help="conditions on the records (see 'db')")
    p.add_argument("--linear", action="store_true", help="linear axes (default logarithmic)")
    p.add_argument(
        "--guides", nargs="*", type=float, help="exponents n of the lines y = x^n (default 1 2)"
    )
    p.add_argument("--theme", choices=("light", "dark"), default="light", help="colours")
    p.add_argument("--title", help="title of the chart")
    p.add_argument("--table", help="also write the points as a table (.csv)")
    p.set_defaults(func=cmd_ashby)

    p = sub.add_parser("merge", help="gather the results of the tasks of a split run")
    p.add_argument("directory", help="output directory of the run")
    p.add_argument("--no-report", action="store_true", help="do not write the RVE report")
    p.add_argument("-q", "--quiet", action="store_true", help="do not print the RVE report")
    p.set_defaults(func=cmd_merge)

    p = sub.add_parser("status", help="realizations done and missing in a run directory")
    p.add_argument("directory", help="output directory of the run")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_status)

    p = sub.add_parser(
        "submit",
        help="job array of a configuration on a cluster (SLURM, PBS, Torque, SGE, OAR, LSF), "
        "or the MPI job of the analysis of a part (a section 'structure')",
    )
    p.add_argument("config", help="configuration file (.yaml, .json or .toml)")
    p.add_argument(
        "--scheduler",
        required=True,
        choices=("slurm", "pbs", "torque", "sge", "oar", "lsf"),
        help="batch scheduler",
    )
    p.add_argument(
        "--tasks", type=int, required=True, help="number of tasks of the array, or of MPI ranks"
    )
    p.add_argument("-j", "--jobs", type=int, default=1, help="processes per task")
    p.add_argument("--threads", type=int, default=1, help="threads per process")
    p.add_argument("--time", default="01:00:00", help="time limit of a task (HH:MM:SS)")
    p.add_argument("--memory", help="memory of a task (e.g. 8G, scheduler syntax)")
    p.add_argument("--queue", help="partition or queue")
    p.add_argument("--account", help="account or project")
    p.add_argument("--name", help="job name")
    p.add_argument(
        "--setup",
        nargs="+",
        help="shell lines run before morphoGen (e.g. 'module load python')",
    )
    p.add_argument(
        "--launcher",
        default="mpirun -n {ranks}",
        help="how the cluster starts the ranks of a part (default: 'mpirun -n {ranks}'; srun)",
    )
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="seed of the run (default: the configuration's)")
    p.add_argument(
        "--submit", action="store_true", help="submit the jobs (default: write the scripts)"
    )
    p.set_defaults(func=cmd_submit)

    p = sub.add_parser("fit", help="RVE scaling-law fit of results tables (morphoGen or external)")
    p.add_argument("results", nargs="+", help="results CSV files or directories (results*.csv)")
    p.add_argument("--property", nargs="+", help="columns to analyse (default: all measures)")
    p.add_argument("--volume-column", default="volume", help="column holding the sample volume")
    p.add_argument("--eps", nargs="+", type=float, default=[0.01, 0.05], help="relative errors")
    p.add_argument("--n", nargs="+", type=int, default=[1, 10], help="numbers of realizations")
    p.add_argument(
        "--gamma",
        type=float,
        help="impose the scaling exponent (sections and meshes of the plane, whose volumes are "
        "the cubes of their sizes: 2/3 of that of their areas, 0.6667 for 1)",
    )
    p.add_argument("--min-volume", type=float, help="smallest volume used in the fit")
    p.add_argument("--max-volume", type=float, help="largest volume used in the fit")
    p.add_argument(
        "--group-by", help="column splitting the rows into series (e.g. a boundary condition)"
    )
    p.add_argument(
        "--bootstrap", type=int, default=1000, help="bootstrap replicates (0: no intervals)"
    )
    p.add_argument(
        "--weights",
        choices=("none", "n"),
        default="none",
        help="weights of the sizes in the fit ('n': (n - 1) / 2)",
    )
    p.add_argument("-o", "--output", help="directory for rve_report.json/.md/.tex and figures")
    p.set_defaults(func=cmd_fit)

    p = sub.add_parser(
        "homogenize",
        help="apparent elastic and thermal properties of a sample: finite elements on a "
        "conforming mesh, or FFT on a voxel image",
    )
    p.add_argument(
        "sample",
        help="geometry (.json, meshed with --size), tetrahedral mesh (.vtu, .mesh) or phase "
        "image (.vti, .vtk, .mhd, .npz, .npy, .tif: FFT solver, periodic conditions)",
    )
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument(
        "--size",
        type=float,
        help="element size of the conforming mesh of a geometry (.json; default: the shortest "
        "edge of its domain over 10, a light mesh): finite elements, unless --voxels",
    )
    p.add_argument(
        "--voxels",
        type=int,
        help="FFT solver on an image of N voxels per edge of the geometry (.json) instead of "
        "a conforming mesh",
    )
    p.add_argument("--hausdorff", type=float, help="Hausdorff distance of the interface mesh")
    p.add_argument(
        "--mesh-method",
        choices=("auto", "exact", "grid"),
        default="auto",
        help="conforming mesh of the exact geometry, without a grid (cells, convex pieces or "
        "adaptive level set), or of the level set sampled on a background grid; auto "
        "(default): exact when the model has an exact geometry, the grid otherwise",
    )
    p.add_argument(
        "--min-feature",
        type=float,
        help="tessellations: features of the cells smaller than this length are removed "
        "before meshing (default size / 4; 0 keeps the exact cells)",
    )
    p.add_argument(
        "--cells",
        choices=("whole", "box"),
        default="whole",
        help="periodic tessellations: mesh the whole grains, periodized at the design "
        "(default), or the grains cut by the faces of the box",
    )
    p.add_argument(
        "--order",
        type=int,
        choices=(1, 2),
        default=2,
        help="elements of the conforming mesh: 2 (default), 10-node tetrahedra whose edges "
        "follow the interfaces; 1, 4-node tetrahedra (faster, stiffer)",
    )
    p.add_argument(
        "--mesh-phases",
        choices=("auto", "all", "solid"),
        default="auto",
        help="mesh both phases, or phase 1 only (auto: solid when a phase is a void)",
    )
    p.add_argument(
        "--plane",
        choices=("generalized", "strain"),
        help="the finite elements of the plane on triangles: generalized plane strain (the "
        "anti-plane fluctuation free) or plane strain; a geometry (.json) is then meshed in "
        "its plane z (by default for the columnar grains of coplanar germs, generalized)",
    )
    p.add_argument(
        "--z",
        type=float,
        help="with --plane: the height of the section of a geometry (default: the middle "
        "of its box)",
    )
    p.add_argument(
        "--integration",
        choices=("full", "bbar", "reduced"),
        help="of the elements: full (every point), or bbar (also: reduced), the volume "
        "change of each element as its mean (B-bar, F-bar), for nearly incompressible "
        "phases and plastic flow; default: full on a mesh, bbar for the loading paths of "
        "an image",
    )
    p.add_argument(
        "--loading",
        action="append",
        metavar="[NAME:] COMPONENTS",
        help="a macroscopic loading to solve, e.g. 'tension: E11=0.01' (strain E, stress S, "
        "gradient G, flux Q, change of temperature dT; free components: zero stress or "
        "flux); repeatable",
    )
    p.add_argument(
        "--path",
        action="append",
        metavar="[NAME:] ITEMS",
        help="a loading path followed in time with the nonlinear behaviours (finite "
        "elements, periodic or kubc; FFT on images, periodic), e.g. "
        "'tension: t=0,10 n=20 E11=0,0.02' (times t, "
        "increments n, strain E and stress S components and change of temperature dT at the "
        "times; free components: zero stress); repeatable",
    )
    p.add_argument("--paths", help="YAML/JSON file mapping names to loading paths")
    p.add_argument(
        "--finite",
        action="store_true",
        help="follow the loading paths in finite strains (strains E: components of the upper "
        "triangular gradient F - I, nominal strains and simple shears; stresses S: nominal "
        "stresses; the curves add the logarithmic strains LE and the Cauchy stresses TS)",
    )
    p.add_argument(
        "--contact",
        nargs="?",
        type=float,
        const=0.0,
        metavar="MU",
        help="the walls of the pores that close along the loading paths press on each other "
        "(and on their images across the faces of a periodic cell), with Coulomb's friction "
        "MU (default 0): finite elements on the mesh of the solid, in finite strains; the "
        "curves add the area in contact, the largest pressure, the deepest penetration and "
        "the energy that friction dissipated",
    )
    p.add_argument(
        "--interfaces",
        metavar="KEY:VALUE,...",
        help="the interfaces of the phases of a mesh debond along the loading paths: their "
        "traction-separation law (normal_strength:N,mode_I:G for the bilinear law, with "
        "shear_strength, mode_II, eta, stiffness; law:exponential,strength:N,energy:G; "
        "law:contact for lips without adhesion), Coulomb's friction of the broken "
        "interfaces (friction:MU), the faces that are interfaces (faces:phases, grains or "
        "pairs 0-1+0-2), the time of the viscous regularization (viscosity:T) and the "
        "elastic slip of the friction (slip:D); the "
        "curves add the debonded area, the mean damage and the largest opening of the "
        "interfaces and the energy that friction dissipated",
    )
    p.add_argument(
        "--curves", default=".", help="directory for the curves of the loading paths (.csv)"
    )
    p.add_argument("--save-mesh", help="write the conforming mesh to this file (.vtu, .inp...)")
    p.add_argument(
        "--material",
        nargs="+",
        help="PHASE=void, PHASE=NAME (a material of the library: morphogen materials), "
        "PHASE=NAME,young:E (one with values of its own) or PHASE=young:E,poisson:nu"
        "[,conductivity:k] (or bulk:k,shear:mu; "
        "crystals: cubic:C11/C12/C44, hexagonal:C11/C12/C13/C33/C44; thermal expansion "
        "expansion:a, density:rho; the other transport coefficients electrical_conductivity:s, "
        "permittivity:e, permeability:m, diffusivity:d, each one value or k1/k2/k3)",
    )
    p.add_argument(
        "--materials",
        help="YAML/JSON file mapping phases to materials (with their plasticity or crystal "
        "plasticity, if any)",
    )
    _library_arguments(p)
    p.add_argument(
        "--bc",
        nargs="+",
        default=["periodic"],
        help="boundary conditions: kubc, mixed, periodic, subc (aliases utg, mtbc, pbc, uhf)",
    )
    p.add_argument(
        "--property",
        nargs="+",
        default=["bulk_modulus", "shear_modulus"],
        choices=_apparent_properties(),
        metavar="PROPERTY",
        help="apparent properties: " + ", ".join(_apparent_properties()),
    )
    p.add_argument(
        "--frequencies",
        nargs="+",
        type=float,
        help="angular frequencies of the harmonic properties (dynamic_stiffness, "
        "complex_conductivity)",
    )
    p.add_argument(
        "--wavelengths",
        nargs="+",
        type=float,
        help="wavelengths of the effective refractive index (refractive_index)",
    )
    p.add_argument(
        "--fluid-bulk-modulus",
        type=float,
        help="bulk modulus of the fluid of the pores: the undrained response of the "
        "property poroelastic (Gassmann, Skempton)",
    )
    p.add_argument(
        "--solver",
        choices=("auto", "direct", "amg", "cg", "fenicsx"),
        default="auto",
        help="linear solver of the finite element problems (fenicsx: FEniCSx, Linux/WSL)",
    )
    p.add_argument("--tol", type=float, default=1e-8, help="relative residual of iterative solvers")
    p.add_argument("--periodic", action="store_true", help="treat the sample as periodic")
    p.add_argument("--fields", help="directory for the local fields (.vtu or .vti)")
    p.add_argument(
        "--device",
        choices=("cpu", "gpu", "auto"),
        default="cpu",
        help="device of the FFT solver of images: the GPU needs CuPy (morphogen info)",
    )
    p.add_argument("-o", "--output", help="write the results to this JSON file")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.add_argument("--threads", type=int, help="number of threads")
    p.set_defaults(func=cmd_homogenize)

    p = sub.add_parser(
        "periodic",
        help="the periodic element of the mesh of one cell of any shape (a box, the cell of "
        "an oblique lattice, whole grains): its effective law, loadings in strain and stress, "
        "couplings, loading paths, and the links of its nodes",
    )
    p.add_argument(
        "sample",
        help="mesh (.vtu, .mesh: tetrahedra, or triangles of the plane) or geometry (.json: "
        "the whole grains of a periodic tessellation, the whole cells of coplanar germs in the "
        "plane, those of its germs repeated by an oblique lattice of space (--periods with "
        "three rows), or the conforming mesh of its box)",
    )
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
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
    p.add_argument("--mesh-phases", choices=("auto", "all", "solid"), default="auto")
    p.add_argument("--periodic", action="store_true",
                   help="a periodic mesh of a box (.vtu, .mesh)")  # fmt: skip
    p.add_argument("--save-mesh", help="write the mesh of the cell (.vtu, .mesh, .inp...)")
    p.add_argument("--links", help="write the links of the nodes, the MPC (CSV)")
    p.add_argument("--equations", help="write the periodic equations of Abaqus/CalculiX (.inp)")
    p.add_argument("-o", "--output", help="write the results to this JSON file")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_periodic, voxels=None, array=None, z=None)

    def contact_test(name: str, help_text: str):
        """The parser of a test of contact, with the arguments of its sample."""
        p = sub.add_parser(name, help=help_text)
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
            "--mesh-phases", choices=("auto", "all", "solid"), default="auto",
            help="mesh both phases, or phase 1 only (auto: solid when a phase is a void)",
        )  # fmt: skip
        p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize")
        p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
        _library_arguments(p)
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
        return p

    p = contact_test(
        "compress",
        "compression of a sample between two rigid platens, its walls free to close on "
        "themselves (contact and friction): nominal stress against nominal strain",
    )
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

    p = contact_test(
        "indent",
        "indentation of the upper face of a sample by a rigid sphere or cone: force against "
        "depth, area of the contact, and the modulus that the force reads",
    )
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

    p = sub.add_parser(
        "bands",
        help="band structure of the Bloch waves of a periodic cell: elastic waves, the "
        "scalar waves of sonic and planar photonic crystals, or light in a "
        "three-dimensional photonic crystal, and their band gaps",
    )
    p.add_argument(
        "sample",
        help="phase image of the cell (.vti, .vtk, .mhd, .npz, .npy, .tif: cut into "
        "tetrahedra; its voxels carry the plane waves of the electromagnetic waves) or "
        "tetrahedral mesh (.vtu, .mesh) with matching opposite faces",
    )
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument(
        "--material",
        nargs="+",
        help="materials, as for morphogen homogenize (with density:rho for the elastic, "
        "acoustic and shear waves; permittivity:e and permeability:m for tm, te and "
        "electromagnetic)",
    )
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
    p.add_argument(
        "--waves",
        choices=("elastic", "plane", "acoustic", "shear", "tm", "te", "electromagnetic"),
        default="elastic",
        help="elastic waves of the solid, or those polarized in the plane of a cell invariant "
        "along z (plane); scalar waves: acoustic (the pressure of fluids), "
        "shear (antiplane), tm and te (light in the plane of a cell invariant along z); "
        "electromagnetic: light in a three-dimensional cell (plane waves on the voxels "
        "of an image)",
    )
    p.add_argument(
        "--path",
        nargs="+",
        metavar="CORNER",
        help="corners of the Brillouin zone: G, X, Y, Z, M, R (default: G X M G R; G X M G "
        "in the plane of an image one voxel thick and for a plate)",
    )
    p.add_argument(
        "--plate",
        action="store_true",
        help="the cell of a plate normal to z, periodic along x and y, its faces free: its "
        "guided waves (Lamb waves) along its plane, the band gaps of phononic plates (holes, "
        "inclusions, pillars)",
    )
    p.add_argument(
        "--forces",
        type=float,
        nargs=3,
        metavar=("N11", "N22", "N12"),
        help="--plate: its waves prestressed by these membrane forces per unit length "
        "(negative in compression): its flexural waves soften, to vanish where it buckles",
    )
    p.add_argument(
        "--temperature",
        type=float,
        metavar="DT",
        help="--plate: its waves prestressed by a change of temperature (the expansions of "
        "its phases), held with --held",
    )
    p.add_argument(
        "--held",
        choices=("plane", "flat"),
        help="--plate: the plate held in its plane (its membrane strains zero, between edges "
        "that do not move) or flat under --temperature",
    )
    p.add_argument(
        "--load",
        metavar="PATH",
        help="the waves of the cell under a load, in finite strains: the text of a loading "
        "path, such as 't=0,1 n=8 E11=0,-0.1 E33=0' (strains E, nominal stresses S, change of "
        "temperature dT; the components not given are free of stress); its phases elastic or "
        "hyperelastic; the band gaps at each state and the first instability",
    )
    p.add_argument(
        "--at",
        nargs="+",
        type=float,
        metavar="T",
        help="--load: the times of the states (ends of steps of the path; by default the "
        "natural state and the end of each segment)",
    )
    p.add_argument(
        "--coarsen",
        type=int,
        default=1,
        metavar="N",
        help="electromagnetic waves: plane waves on a grid N times coarser than the voxels, "
        "whose cells cut by the interfaces take an averaged permittivity tensor (voxelize "
        "2 to 4 times finer than the plane waves)",
    )
    p.add_argument("--bands", type=int, default=8, help="number of bands (the lowest)")
    p.add_argument("--points", type=int, default=8, help="wave vectors per segment of the path")
    p.add_argument("--order", type=int, choices=(1, 2), default=2, help="1: 4-node, 2: 10-node")
    p.add_argument("--phases", type=int, nargs="+", help="phases of an image kept in the cell")
    p.add_argument("-o", "--output", help="CSV file of the bands (a row per wave vector)")
    p.add_argument("--figure", help="figure of the bands with their gaps (.png, .svg, .pdf)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_bands)

    p = sub.add_parser(
        "row",
        help="a wave through a finite number of cells: the shares of its power reflected, "
        "transmitted and dissipated, or the motion of the end of a row shaken at its base",
    )
    p.add_argument(
        "sample",
        nargs="+",
        help="the cell (a phase image, cut into tetrahedra, or a tetrahedral mesh with matching "
        "end faces), or the cells of a graded row in their order",
    )
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize, with "
                   "density:rho")  # fmt: skip
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
    p.add_argument("--count", type=int, default=1, metavar="N",
                   help="how many times the cells are repeated")  # fmt: skip
    p.add_argument("--frequencies", type=float, nargs="+", metavar="W", help="angular frequencies")
    p.add_argument("--range", type=float, nargs=3, metavar=("LOW", "HIGH", "N"),
                   help="N angular frequencies from LOW to HIGH")  # fmt: skip
    p.add_argument("--wave", nargs="+", default=["P"], metavar="D",
                   help="the direction of the motion: P (along the row), S (across it) or three "
                   "components")  # fmt: skip
    p.add_argument("--axis", choices=("x", "y", "z"), default="x", help="the axis of the row")
    p.add_argument("--free", metavar="AXES",
                   help="axes across the row whose faces are free, such as yz (a beam); periodic "
                   "by default (a slab)")  # fmt: skip
    p.add_argument("--shaken", action="store_true",
                   help="the first face moves by a unit displacement, the last one is free: the "
                   "transmissibility, in decibels")  # fmt: skip
    p.add_argument("--held", action="store_true", help="--shaken: the last face held")
    p.add_argument("--load", metavar="PATH",
                   help="--shaken: the small vibrations of the row under a load, each cell at a "
                   "state of the endless medium in finite strains: the text of a loading path, as "
                   "for morphogen bands")  # fmt: skip
    p.add_argument(
        "--at",
        type=float,
        metavar="T",
        help="--load: the time of the state, the end of a step (default: the last one)",
    )
    p.add_argument("--decibels", type=float, default=20.0, metavar="DB",
                   help="--shaken: report where the end moves at least DB decibels less than the "
                   "base (default 20)")  # fmt: skip
    p.add_argument("--loss", nargs="+", metavar="PHASE=FACTOR",
                   help="loss factors of phases (their moduli times 1 + i eta)")  # fmt: skip
    p.add_argument("--live", nargs="+", metavar="PHASE:SIDE",
                   help="the live electrode of the piezoelectric patches of a cell: phases and the "
                   "side of each that it covers, such as 1:+z 2:-z")  # fmt: skip
    p.add_argument("--ground", nargs="+", metavar="PHASE:SIDE", help="their grounded electrode")
    p.add_argument("--shunt", nargs="+", metavar="R=OHM",
                   help="the circuit of each cell: R=, L=, C= (in parallel, or series), RL= the "
                   "resistance of the inductor; none: open")  # fmt: skip
    p.add_argument("--dielectric-loss", nargs="+", metavar="PHASE=TAN",
                   help="loss tangents of the piezoelectric phases")  # fmt: skip
    p.add_argument("--order", type=int, choices=(1, 2), default=2, help="1: 4-node, 2: 10-node")
    p.add_argument("--phases", type=int, nargs="+", help="phases of an image kept in the cell")
    p.add_argument("-o", "--output", help="CSV file (a row per frequency)")
    p.add_argument("--figure", help="figure of the shares or of the transmissibility")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_row)

    p = sub.add_parser(
        "dynamic-density",
        help="the dynamic mass density of a cell with soft resonators in a stiff matrix: its "
        "resonances and the band gaps where it is negative",
    )
    p.add_argument("sample", help="phase image of the cell or its tetrahedral mesh")
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument("--material", nargs="+", help="materials, as for morphogen homogenize, with "
                   "density:rho")  # fmt: skip
    p.add_argument("--materials", help="YAML/JSON file of the materials of the phases")
    _library_arguments(p)
    p.add_argument("--matrix", type=int, nargs="+", default=[0], metavar="P",
                   help="the phases that move as a rigid body (default 0)")  # fmt: skip
    p.add_argument("--modes", type=int, default=24, help="resonances of the inclusions")
    p.add_argument("--frequencies", type=float, nargs="+", metavar="W", help="angular frequencies")
    p.add_argument("--range", type=float, nargs=3, metavar=("LOW", "HIGH", "N"),
                   help="N angular frequencies from LOW to HIGH (by default 200 up to twice the "
                   "end of the first gap)")  # fmt: skip
    p.add_argument("--loss", nargs="+", metavar="PHASE=FACTOR",
                   help="loss factors of phases (their moduli times 1 + i eta)")  # fmt: skip
    p.add_argument("--order", type=int, choices=(1, 2), default=2, help="1: 4-node, 2: 10-node")
    p.add_argument("--phases", type=int, nargs="+", help="phases of an image kept in the cell")
    p.add_argument("--axis", choices=("x", "y", "z"), default="x", help="the density drawn")
    p.add_argument("-o", "--output", help="CSV file of the density (a row per frequency)")
    p.add_argument("--figure", help="figure of the density with its gaps")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_dynamic_density)

    p = sub.add_parser(
        "alloy",
        help="the scales of an alloy (its phases from a tool of alloy design) as microstructures",
        description="An alloy (JSON or YAML: composition, grain size, phases with their roles, "
        "fractions, radii and elastic constants, the properties predicted; see "
        "morphogen.interop.alloys): its scales (the precipitates in the matrix, the grains), "
        "their configurations for morphogen run, and their effective elasticity by FFT.",
    )
    p.add_argument("alloy", help="the alloy (.json, .yaml)")
    p.add_argument("--config", metavar="DIR", help="write the configuration of each scale here")
    p.add_argument("--homogenize", action="store_true", help="the effective elasticity by FFT")
    p.add_argument("--shape", type=int, default=32, help="voxels per edge (default 32)")
    p.add_argument("--seed", type=int, default=1, help="seed of the realizations (default 1)")
    p.add_argument("--json", help="write the results of --homogenize to this JSON file")
    p.set_defaults(func=cmd_alloy)

    p = sub.add_parser(
        "analyze",
        help="morphological measurements on a voxel image, or on the implicit geometry of a "
        "realization (a geometry .json: exact_* measures, beside the theory of its model)",
    )
    p.add_argument("image", help="image file (.vti, .vtk, .mhd, .npz, .npy, .tif) or geometry")
    p.add_argument("--array", help="array name in multi-array files")
    p.add_argument(
        "--measure",
        nargs="+",
        choices=sorted(analysis.MEASURES) + sorted(_exact_measure_names()),
        help="measures to compute (default: volume_fraction specific_surface of an image, "
        "exact_fraction exact_surface of a geometry)",
    )
    p.add_argument("--seed", type=int, default=0, help="seed of the probes of a geometry")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_analyze)

    p = sub.add_parser(
        "identify",
        help="the morphological model of an image or a volume: candidate models fitted to "
        "its measures, simulated on its voxels and ranked",
    )
    p.add_argument("image", help="image file (.vti, .vtk, .mhd, .npz, .npy, .tif stacks)")
    p.add_argument("--array", help="array name in multi-array files")
    p.add_argument("--phase", type=int, default=1, help="the phase modelled (default 1)")
    p.add_argument(
        "--classes", type=int, default=2,
        help="phases of a grey-level image, split by Otsu's thresholds (default 2)",
    )  # fmt: skip
    p.add_argument(
        "--sigma", type=float, default=0.0,
        help="Gaussian smoothing of the grey levels before the thresholds, in voxels",
    )  # fmt: skip
    p.add_argument(
        "--voxel-size", type=float, nargs="+", metavar="H",
        help="the size of the voxels (one value, or three), if the file has none",
    )  # fmt: skip
    p.add_argument("--periodic", action="store_true", help="the image is periodic")
    p.add_argument(
        "--candidates", nargs="+", choices=list(_identification_candidates()),
        help="the candidate models (default: all)",
    )  # fmt: skip
    p.add_argument(
        "--realizations", type=int,
        help="simulated images per candidate (default: 2, then 8 for the first and those near it)",
    )  # fmt: skip
    p.add_argument("--seed", type=int, default=0, help="seed of the simulations (default 0)")
    p.add_argument("-o", "--output", help="write the best model as a configuration (.yaml)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_identify)

    p = sub.add_parser(
        "texture",
        help="grains and texture of an orientation map (EBSD): pole figures, inverse pole "
        "figure, disorientations of the boundaries; texture of the lattices of the fields "
        "of a loading path",
    )
    p.add_argument(
        "map",
        help="orientation map: an .ang (EDAX/TSL) or a .ctf (Oxford/HKL) file; or the "
        "fields of a loading path with the orientations of the lattices (.vti, .vtu)",
    )
    p.add_argument(
        "--lattice",
        default="cubic",
        choices=("cubic", "hexagonal"),
        help="lattice of the crystals of the fields of a path (a map gives its own)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        default=5.0,
        help="disorientation (degrees) below which two neighbouring points are in one grain",
    )
    p.add_argument(
        "--min-size",
        type=int,
        default=5,
        help="points: smaller grains are given to their neighbours",
    )
    p.add_argument(
        "--axes",
        choices=("map", "file"),
        default="map",
        help="map: the orientations brought into the axes of the image of the map (x to "
        "the right, y upwards, z towards the viewer); file: as the file gives them",
    )
    p.add_argument(
        "--setting",
        type=int,
        choices=(1, 2, 3, 4),
        default=1,
        help="axes of the orientations of an .ang file: their first axis down the image "
        "(1, the usual setting), up (2), to the right (3) or to the left (4)",
    )
    p.add_argument(
        "--poles",
        nargs="+",
        type=_indices,
        metavar="HKL",
        help="families of planes of the pole figures: 100 110 111 (cubic), 0001 10-10 "
        "10-11 (hexagonal) by default",
    )
    p.add_argument(
        "--direction",
        type=_sample_direction,
        default=(0.0, 0.0, 1.0),
        help="direction of the sample of the inverse pole figure and of the colours of "
        "the map: x, y, z (default) or a,b,c",
    )
    p.add_argument(
        "--halfwidth",
        type=float,
        default=10.0,
        help="half-width (degrees) of the kernel that spreads each pole",
    )
    p.add_argument(
        "-o",
        "--output",
        help="folder for the tables (grains.csv, boundaries.csv), the map in the colours "
        "of its orientations and, with matplotlib, the figures",
    )
    p.add_argument(
        "--format",
        default="png",
        choices=("png", "svg", "pdf"),
        help="format of the figures",
    )
    p.add_argument(
        "--convert",
        metavar="FILE",
        help="also write the map as this .ang or .ctf file (the other format, other axes)",
    )
    p.add_argument(
        "--clean",
        action="store_true",
        help="with --convert: write the map of the grains (each point with the mean "
        "orientation of its grain, the points that were not indexed filled)",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_texture)

    p = sub.add_parser(
        "percolation",
        help="percolation threshold of the model of a configuration against a parameter",
    )
    p.add_argument("config", help="configuration file: its model, domain and voxels sections")
    p.add_argument(
        "--parameter",
        default="volume_fraction",
        help="parameter of the model varied (default volume_fraction)",
    )
    p.add_argument("--lower", type=float, default=0.05, help="lower bound (default 0.05)")
    p.add_argument("--upper", type=float, default=0.95, help="upper bound (default 0.95)")
    p.add_argument("--phase", type=int, default=1, help="phase that percolates (default 1)")
    p.add_argument(
        "--axis",
        choices=("x", "y", "z", "any", "all"),
        default="x",
        help="joined along this axis, any of them or all three (default x)",
    )
    p.add_argument(
        "--connectivity",
        type=int,
        choices=(4, 6, 8, 18, 26),
        help="neighbours: 6 through faces, 18 and edges, 26 and corners; 4 or 8 in 2-D (one "
        "voxel along z; default 6, which is 4 there; 26 with --exponent thermal, the voxels "
        "of the FFT solvers joining through their nodes)",
    )
    p.add_argument(
        "--periodic",
        action=argparse.BooleanOptionalAction,
        help="wrapping around the box, or (--no-periodic) joining two faces (default: as "
        "the domain; periodic with --exponent, as the FFT solvers)",
    )
    p.add_argument(
        "--directions",
        type=_directions,
        help="anisotropy: the thresholds across the cores of the box along these directions "
        "(axes; lattice: the axes and the diagonals, 4 in 2-D and 13 in 3-D; or a number "
        "sampled over the half circle or sphere), their ratio and threshold tensor",
    )
    p.add_argument(
        "--method",
        choices=("labels", "fire"),
        default="labels",
        help="components labelled, or a forest fire lit on a face reaching the other "
        "(open along the axis, periodic or not across it; default labels)",
    )
    p.add_argument("--realizations", type=int, default=9, help="images at each fraction")
    p.add_argument("--tol", type=float, default=0.005, help="width of the final bracket")
    p.add_argument("--seed", type=int, help="seed (default: the configuration's)")
    p.add_argument(
        "--sizes",
        type=_sizes,
        help="finite-size scaling: the thresholds of cubes of these sizes (voxels per edge, "
        "separated by commas, at least 3) at the voxel size of the configuration, "
        "extrapolated to the infinite medium as p_c + a L^(-1/nu)",
    )
    p.add_argument(
        "--nu",
        type=float,
        help="exponent of the correlation length (default that of random percolation: "
        "0.8765 in 3-D, 4/3 in 2-D)",
    )
    p.add_argument("--fit-nu", action="store_true", help="fit nu too (at least 4 sizes)")
    p.add_argument(
        "--rigidity",
        action="store_true",
        help="the threshold of the elastic moduli over the --sizes, where the phase becomes "
        "rigid (its voxels joined at corners and edges turn about them, so that no "
        "connectivity gives it): where half the realizations bear a uniaxial strain along the "
        "axis with a modulus above --cut, the other phases void, by the --solver of the voxels "
        "(on --device); that of --exponent elastic",
    )
    p.add_argument(
        "--cut",
        type=float,
        default=None,
        help="rigidity: the modulus above which a realization bears, over the Young's modulus "
        "of the phase (default 1e-8 with --solver fft, 1e-12 with fe, whose energies resolve "
        "the moduli down to the round-off)",
    )
    p.add_argument(
        "--exponent",
        choices=("thermal", "elastic"),
        help="critical exponent of the conductivity (t) or of the elastic moduli (f) of the "
        "phase, by the --solver of the voxels: the finite-size scaling of their means at the "
        "threshold over the --sizes, L^(-t/nu)",
    )
    p.add_argument(
        "--threshold",
        type=float,
        help="threshold of the exponent (default: extrapolated first over the --sizes, for t "
        "with the criterion, through 26 neighbours and wrapping around the box by default, "
        "for f by the moduli as with --rigidity)",
    )
    p.add_argument(
        "--threshold-stderr",
        type=float,
        help="standard error of the threshold, whose effect on the exponent is computed "
        "(default: that of the extrapolation; 0 with --threshold)",
    )
    p.add_argument(
        "--fractions",
        type=_fractions,
        help="exponent: a sweep too, over these fractions above the threshold (at least 3, "
        "separated by commas)",
    )
    p.add_argument(
        "--contrast",
        type=float,
        default=1e-8,
        help="exponent: the properties of the other phases over those of the phase (default "
        "1e-8; 0: void)",
    )
    p.add_argument(
        "--device",
        choices=("cpu", "gpu", "auto"),
        default="auto",
        help="exponent and rigidity: the device of the FFT solver (default auto: the GPU when "
        "there is one)",
    )
    p.add_argument(
        "--solver",
        choices=("fft", "fe"),
        default="fft",
        help="exponent and rigidity: the solver of the trilinear voxels, fft (default, on "
        "--device) or fe, their matrix assembled on the voxels of the materials and solved by "
        "conjugate gradients preconditioned by its sparse factorization, on the CPU: the same "
        "moduli in a few iterations where the FFT solver takes thousands, near the rigidity "
        "threshold with void around (--contrast 0)",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_percolation)

    p = sub.add_parser(
        "frame-stiffness",
        help="stiffness of the frame of beams of a fibre network, open foam or random lattice "
        "(a realization of delaunay_network, open_foam or random_lattice)",
    )
    p.add_argument(
        "file",
        help="configuration of a network model (a realization of it), or the geometry (.json) "
        "of a realization",
    )
    p.add_argument("--seed", type=int, help="seed (default: the configuration's)")
    p.add_argument(
        "--realization",
        type=int,
        default=0,
        help="the realization of the configuration, seeded as in its batch run (default 0)",
    )
    p.add_argument(
        "--beams",
        choices=BEAM_THEORIES,
        default="euler-bernoulli",
        help="Euler-Bernoulli beams (default), or Timoshenko beams (shear stiffness kappa G A)",
    )
    p.add_argument(
        "--shear-coefficient",
        type=float,
        help="kappa of Timoshenko beams (default Cowper's, 6(1 + nu)/(7 + 6 nu) for circles)",
    )
    p.add_argument(
        "--rigid-joints",
        type=float,
        metavar="C",
        help="beams rigid over C of their radii from each node (default none; a third "
        "matches the continuum for Timoshenko beams)",
    )
    p.add_argument("--young", type=float, default=1.0, help="Young's modulus of the fibres")
    p.add_argument("--poisson", type=float, default=0.3, help="Poisson's ratio of the fibres")
    p.add_argument(
        "--softening",
        nargs="+",
        choices=NETWORK_MODES,
        help="Ban et al.'s coefficients s and v of the softening of non-identical beams, the "
        "stiffness of a mode varying from beam to beam: axial (EA), bending (EI), modulus (E) "
        "or area (EA and kappa G A)",
    )
    p.add_argument(
        "--axis",
        choices=("x", "y", "z"),
        default="x",
        help="axis of the uniaxial stress of the softening coefficients (default x)",
    )
    p.add_argument(
        "--replicas",
        type=int,
        default=0,
        metavar="N",
        help="N replicas per CV of the stiffness of the beams of each mode of --softening, on "
        "the same geometry, against s and v (default 0: the coefficients alone; one solve each)",
    )
    p.add_argument(
        "--cv",
        type=float,
        nargs="+",
        default=[0.1, 0.2, 0.3],
        help="coefficients of variation of the replicas (default 0.1 0.2 0.3)",
    )
    p.add_argument(
        "--distribution",
        choices=NETWORK_LAWS,
        default="normal",
        help="law of the stiffness of the replicas: normal (draws below 1e-3 raised to it, the "
        "default), lognormal or bimodal (1 - CV or 1 + CV)",
    )
    p.add_argument("--replica-seed", type=int, default=1, help="seed of the replicas (default 1)")
    p.add_argument("--table", help="write the table of the replicas (.csv)")
    p.add_argument("--figure", help="figure of the replicas (.png, .svg, .pdf)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_frame_stiffness)

    p = sub.add_parser(
        "particle-network",
        help="conduction through the contacts and the tunnelling gaps between conducting "
        "particles (platelets, rods, spheres, fibres): critical gaps and conductivity",
    )
    p.add_argument(
        "file",
        help="configuration of a model of spheres, particles, grains or fibres, or the geometry "
        "(.json) of a realization",
    )
    p.add_argument(
        "--length",
        type=float,
        nargs="+",
        required=True,
        metavar="XI",
        help="tunnelling lengths xi, in the unit of the structure: the conductance of a gap d "
        "is G0 exp(-2 d / xi) (0.1 to 10 nm)",
    )
    p.add_argument(
        "--conductance",
        type=float,
        default=1.0,
        metavar="G0",
        help="conductance of a contact (default 1: conductivities in units of G0 per length)",
    )
    p.add_argument(
        "--phases",
        type=int,
        nargs="+",
        help="the phases that conduct (default: all but the matrix)",
    )
    p.add_argument("--seed", type=int, help="seed (default: the configuration's)")
    p.add_argument(
        "--realization",
        type=int,
        default=0,
        help="the realization of the configuration, seeded as in its batch run (default 0)",
    )
    p.add_argument(
        "--realizations",
        type=int,
        default=1,
        metavar="N",
        help="N independent realizations: the means and their standard errors (default 1)",
    )
    p.add_argument(
        "--shares",
        action="store_true",
        help="the part of the power lost between each two kinds of particles (one realization)",
    )
    p.add_argument(
        "--drop",
        type=float,
        default=1e-6,
        help="leave out the junctions below this part of the conductance of the critical one "
        "(default 1e-6)",
    )
    p.add_argument("--table", metavar="CSV", help="write a row per tunnelling length")
    p.add_argument("--json", action="store_true", help="print the results as JSON")
    p.set_defaults(func=cmd_particle_network)

    p = sub.add_parser(
        "synergy",
        help="do two fillers together do better than each alone at the same total content, and "
        "better than the additive rule? (measured values, or a computed mixture)",
    )
    p.add_argument(
        "file",
        help="CSV file of the values (the contents of the two fillers, then the value: a row per "
        "repeat; or the columns mean, std and n), or the configuration (.yaml) of a model "
        "granular with two shapes of given volume_share, computed with each filler alone",
    )
    p.add_argument(
        "--better",
        choices=("higher", "lower"),
        default="higher",
        help="CSV: whether a good material has a higher value (default) or a lower one "
        "(a resistance)",
    )
    p.add_argument(
        "--level", type=float, default=0.95, help="level of the intervals (default 0.95)"
    )
    p.add_argument(
        "--length", type=float, metavar="XI", help="configuration: the tunnelling length"
    )
    p.add_argument(
        "--alone",
        type=float,
        nargs="+",
        metavar="F",
        help="configuration: volume fractions of each filler alone (default 0.5, 0.71, 1 and "
        "1.41 times that of the hybrid)",
    )
    p.add_argument(
        "--realizations",
        type=int,
        default=5,
        metavar="N",
        help="configuration: realizations of each composition (default 5)",
    )
    p.add_argument("--seed", type=int, help="seed (default: the configuration's)")
    p.add_argument("--json", action="store_true", help="print the results as JSON")
    p.set_defaults(func=cmd_synergy)

    p = sub.add_parser(
        "electrodes",
        help="the resistance of the electrodes apart from that of the material, from readings at "
        "two spacings or more",
    )
    p.add_argument(
        "file",
        help="CSV file: the spacing, then the resistance, a row per reading (or the columns mean, "
        "std and n); a first column of names tells several materials apart",
    )
    p.add_argument(
        "--section", type=float, metavar="A", help="area of the section, for the resistivity"
    )
    p.add_argument(
        "--level", type=float, default=0.95, help="level of the intervals (default 0.95)"
    )
    p.add_argument("--json", action="store_true", help="print the results as JSON")
    p.set_defaults(func=cmd_electrodes)

    p = sub.add_parser(
        "printability",
        help="printability of a part by an additive manufacturing process: its checks, the "
        "part made printable, its surface or beams as STL or 3MF, its toolpath as 3MF",
    )
    p.add_argument(
        "file",
        nargs="?",
        help="configuration (a realization of it), geometry (.json) of a realization, or "
        "voxel image (phase 1: the solid)",
    )
    p.add_argument("--list", action="store_true", help="list the processes and their limits")
    p.add_argument(
        "--literature",
        action="store_true",
        help="the limits of the process against the peer-reviewed literature, with its references",
    )
    p.add_argument(
        "--process",
        default="pbf_lb_m",
        help="process: a name of --list or an alias (lpbf, ebm, sls, sla, 2pp, fff, "
        "polyjet, bjt, ded; default pbf_lb_m)",
    )
    p.add_argument(
        "--limit",
        nargs="+",
        metavar="NAME=VALUE",
        help="limits of the process replaced: min_wall='0.3 mm', overhang=40 (numbers in the "
        "unit of the part, degrees for overhang and strut_overhang)",
    )
    p.add_argument("--unit", help="unit of the part (default: that of its domain, else mm)")
    p.add_argument("--voxel-size", type=float, help="voxels of the checks (default: a sixth "
                   "of the smallest limit)")  # fmt: skip
    p.add_argument(
        "--build",
        choices=("+x", "-x", "+y", "-y", "+z", "-z", "x", "y", "z"),
        default="+z",
        help="build direction (default +z; the plate at the opposite face)",
    )
    p.add_argument("--solid", type=int, default=1, help="phase printed (default 1)")
    p.add_argument("--seed", type=int, help="seed (default: the configuration's)")
    p.add_argument("--realization", type=int, default=0, help="realization of the configuration")
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument(
        "--fix",
        nargs="+",
        choices=("walls", "pores", "trapped", "unsupported", "islands"),
        help="faults removed before writing the part (morphogen.printing.make_printable)",
    )
    p.add_argument("--output", help="the part: its surface as .stl or .3mf")
    p.add_argument(
        "--beams",
        action="store_true",
        help="write the struts of a lattice as a 3MF beam lattice (--output .3mf)",
    )
    p.add_argument("--toolpath", help="the toolpath of the part, contours and hatches or "
                   "perimeters and infill (.3mf)")  # fmt: skip
    p.add_argument("--report", help="the report (.json, or text for other suffixes)")
    p.add_argument("--map", help="the map of the faults of the voxels (.vti...)")
    p.add_argument("--strict", action="store_true",
                   help="exit with 1 when the part is not printable")  # fmt: skip
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_printability)

    p = sub.add_parser(
        "fit-rule",
        help="find a cellular-automaton rule whose structures match the morphology of an "
        "image (volume fraction, interface density, correlation function)",
    )
    p.add_argument("image", help="phase image (phase 1: state 1); one voxel per cell")
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument(
        "--neighbourhood",
        default="moore",
        choices=("von_neumann", "moore", "edges", "euclidean"),
        help="neighbourhood of the automaton",
    )
    p.add_argument("--steps", type=int, default=15, help="updates from the initial noise")
    p.add_argument(
        "--initial-fraction", type=float, help="density of the initial noise (default: searched)"
    )
    p.add_argument("--lattice", type=int, help="cells per edge of the trial lattices")
    p.add_argument(
        "--tiling",
        default="square",
        choices=LATTICES,
        help="cells of the automaton: square (the grid), triangular, hexagonal, penrose, "
        "ammann_beenker (prisms in 3-D), bcc, fcc or icosahedral (3-D); quasi-periodic "
        "tilings run on free patches and their configurations on non-periodic domains",
    )
    p.add_argument("--population", type=int, default=24, help="rules per generation")
    p.add_argument("--generations", type=int, default=15, help="generations of the search")
    p.add_argument("--seed", type=int, default=0, help="seed of the search")
    p.add_argument("-o", "--output", help="write a configuration of the fitted automaton")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_fit_rule)

    p = sub.add_parser(
        "optimize",
        help="topology optimization of a periodic cell (inverse homogenization, FFT solver; "
        "or the fracture design of a cell of the plane, or the design of a part for the "
        "conduction of heat)",
    )
    p.add_argument(
        "config",
        help="configuration file with an 'optimization', 'fracture_design' or 'heat_design' "
        "section",
    )
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="seed (random initial designs)")
    p.add_argument("--threads", type=int, help="number of threads")
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser(
        "laser",
        help="architectured sheets by localized laser treatment: treatment, tensile test and "
        "optimization of the laser path",
    )
    p.add_argument("config", help="configuration file with a 'laser_sheet' section")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="seed of the optimization")
    p.add_argument("--evaluations", type=int, help="evaluations of the optimization")
    p.add_argument("--no-optimization", action="store_true", help="evaluate the designs only")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_laser)

    p = sub.add_parser(
        "lattice",
        help="lattice structures of struts: frames of beams with stiffened joints, their "
        "decomposition into cells, the optimization of their radii",
    )
    p.add_argument("config", help="configuration file with a 'lattice' section")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--iterations", type=int, help="iterations of the optimization")
    p.add_argument("--no-optimization", action="store_true", help="analyse the structure only")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_lattice)

    p = sub.add_parser(
        "kirigami",
        help="kirigami written in one line (KiriSMILES): a string checked, its canonical form "
        "and geometry key, the designs of the corpus, its mesh, its cut files (SVG, DXF, STL) "
        "and back, its stretching simulated",
    )
    actions = p.add_subparsers(dest="action", required=True)
    for name, text in (
        ("check", "whether the pattern can be cut and clamped: its faults, located"),
        ("canonical", "the canonical string"),
        ("key", "the geometry key of the pattern on its sheet"),
        ("mesh", "the triangular mesh of the cut sheet (.msh, .inp, .bdf, .vtk, .vtu, .xdmf)"),
        ("export", "the cut file of the pattern (.svg, .dxf) or the solid sheet (.stl)"),
        ("simulate", "the sheet stretched: its stiffness, buckling and post-buckling (plate, "
                     "or shell for large rotations), or its in-plane path (membrane)"),
    ):  # fmt: skip
        action = actions.add_parser(name, help=text)
        action.add_argument("design", nargs="?", help="a string of the notation (quoted)")
        action.add_argument(
            "--corpus",
            metavar="NAME",
            help="a design of the corpus instead (its name or part of it)",
        )
        if name != "canonical":
            action.add_argument("-L", "--length", type=float, help="length of the sheet (mm)")
            action.add_argument("-W", "--width", type=float, help="width of the sheet (mm)")
        if name == "check":
            action.add_argument("--min-width", type=float, default=1.0,
                                help="narrowest ligament (mm, default 1)")  # fmt: skip
            action.add_argument("--strict", action="store_true",
                                help="exit with 1 when the pattern has faults")  # fmt: skip
            action.add_argument("--json", action="store_true", help="JSON output")
        if name in ("mesh", "simulate"):
            action.add_argument("--h-cut", type=float, help="element size at the cuts (mm)")
            action.add_argument("--h-far", type=float, help="element size far from them (mm)")
        if name in ("mesh", "export"):
            action.add_argument("-o", "--output", required=True, help="the file")
            action.add_argument(
                "--overcut",
                type=float,
                default=1.0,
                help="slots run beyond a free edge (mm, default 1)",
            )
        if name == "mesh":
            action.add_argument("--format", help="format (default: by the suffix)")
        if name == "export":
            action.add_argument("--thickness", type=float, help="thickness of an STL sheet (mm)")
            action.add_argument(
                "--kerf", type=float, help="width of the cuts of zero width in a sheet (mm)"
            )
        if name == "simulate":
            action.add_argument("--young", type=float, default=3500.0,
                                help="Young's modulus (MPa, default 3500: PET)")  # fmt: skip
            action.add_argument("--poisson", type=float, default=0.38,
                                help="Poisson's ratio (default 0.38)")  # fmt: skip
            action.add_argument("--thickness", type=float, default=0.127,
                                help="thickness (mm, default 0.127)")  # fmt: skip
            action.add_argument("--law", choices=("svk", "neo-hookean"), default="svk",
                                help="law of the membrane (--in-plane, --shell)")  # fmt: skip
            action.add_argument("--mode", choices=("clamped", "roller", "biaxial"),
                                default="clamped", help="loading (default clamped)")  # fmt: skip
            action.add_argument(
                "--delta", type=float, help="displacement of the pulled end (mm): its path"
            )
            action.add_argument("--steps", type=int, default=20, help="steps of the path")
            action.add_argument("--in-plane", action="store_true",
                                help="the geometrically exact membrane, held flat")  # fmt: skip
            action.add_argument(
                "--shell",
                action="store_true",
                help="the geometrically exact Kirchhoff-Love shell, for rotations of tens of "
                "degrees (default: the plate)",
            )
            action.add_argument(
                "--penalty",
                type=float,
                default=10.0,
                help="the interior penalty alpha of the shell (default 10)",
            )
            action.add_argument("--probe", action="append", metavar="X1,Y1,X2,Y2",
                                help="a segment of the flat sheet (mm from its corner) whose "
                                     "tilt, in-plane rotation and lift are recorded (shell; "
                                     "repeatable)")  # fmt: skip
            action.add_argument("--sign", type=int, choices=(1, -1), default=1,
                                help="the side the sheet buckles to")  # fmt: skip
            action.add_argument("--table", help="the path as a table (.csv)")
            action.add_argument("--json", action="store_true", help="JSON output")
        action.set_defaults(func=cmd_kirigami)
    action = actions.add_parser("corpus", help="the designs of the corpus, or one of them")
    action.add_argument("name", nargs="?", help="a design (its name, or part of it)")
    action.add_argument("--json", action="store_true", help="JSON output")
    action.set_defaults(func=cmd_kirigami)
    action = actions.add_parser("import", help="the string of a cut file (.svg, .dxf)")
    action.add_argument("file", help="the cut file")
    action.add_argument(
        "-L",
        "--length",
        type=float,
        help="length of the sheet (default: the rectangle of the drawing)",
    )
    action.add_argument("-W", "--width", type=float, help="width of the sheet")
    action.add_argument(
        "--tolerance",
        type=float,
        default=0.01,
        help="curves flattened within it (mm, default 0.01)",
    )
    action.add_argument("--json", action="store_true", help="JSON output")
    action.set_defaults(func=cmd_kirigami)

    p = sub.add_parser(
        "learn",
        help="learn a behaviour from data: random paths, a network trained, evaluated, saved",
    )
    p.add_argument("config", help="configuration file (a 'learning' section, or its keys)")
    p.add_argument("-o", "--output", help="file of the model (.npz; overrides output)")
    p.add_argument("--data", help="also save the data (.npz; overrides save_data)")
    p.add_argument("--model", choices=["feedforward", "potential", "recurrent", "standard"],
                   help="kind of model (overrides model.kind)")  # fmt: skip
    p.add_argument("--epochs", type=int, help="epochs of the training")
    p.add_argument("--paths", type=int, help="random paths of the data")
    p.add_argument("--seed", type=int, help="seed of the paths, of the model and of the training")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_learn)

    p = sub.add_parser(
        "view",
        help="figures of a microstructure (sections, tiling, 3D surface, history) or "
        "animation of its formation",
    )
    p.add_argument(
        "file",
        help="geometry (.json), configuration (its first realization) or voxel image",
    )
    p.add_argument("--shape", type=int, help="voxels per edge to voxelize a geometry")
    p.add_argument("--labels", action="store_true", help="show the cell (grain) labels")
    p.add_argument(
        "--tile",
        type=int,
        help="tile the middle sections of a periodic cell (those normal to x, y and z; the "
        "section of a planar one)",
    )
    p.add_argument("--surface", action="store_true", help="3D view of the phase-1 boundary")
    p.add_argument("--history", action="store_true", help="history of an automaton")
    p.add_argument("--kinetics", action="store_true", help="transformation kinetics (JMAK)")
    p.add_argument("--animate", help="write an animated GIF of the formation (configuration)")
    p.add_argument("--frames", type=int, default=24, help="frames of the animation")
    p.add_argument("--fps", type=int, default=8, help="frames per second of the animation")
    p.add_argument("-o", "--output", help="figure file (default: <file>_view.png)")
    p.set_defaults(func=cmd_view)

    p = sub.add_parser(
        "export",
        help="convert an image, a mesh, a geometry or a table to another format, a figure or "
        "a video (mp4, gif)",
        description="The output format follows the suffix: data (.vti, .vtu, .msh, .inp, .xdmf, "
        ".stl...), tables (.csv, .txt, .xlsx), figures (.png, .tif, .svg, .pdf, .tex: TikZ), "
        "videos (.mp4, .gif; or --format frames and a folder). With --particles PHASE, the "
        "particles of that phase without its matrix, for the discrete element method: a "
        "closed surface per particle (.stl, .obj, .vtu; .msh, Gmsh 2.2 as LMGC90 reads it, "
        "its tetrahedra with --tetrahedra), whole across periodic faces; a table (.csv, "
        ".txt, .xlsx); the spheres of a union of spheres and segments as a LAMMPS / "
        "LIGGGHTS data file (.data) or YADE's columns (--format yade).",
    )
    p.add_argument(
        "input",
        help="image, mesh (.vtu with its arrays, .mesh), geometry (.json) "
        "or table (.csv, .txt, .xlsx)",
    )
    p.add_argument("output", help="output file (its suffix chooses the format) or folder")
    p.add_argument(
        "--format",
        choices=("frames", "yade"),
        help="PNG frames in the output folder; yade: the spheres of --particles as YADE reads them",
    )
    p.add_argument(
        "--particles",
        type=int,
        metavar="PHASE",
        help="the particles of this phase without its matrix (DEM): surfaces, tables, spheres",
    )
    p.add_argument(
        "--tetrahedra",
        action="store_true",
        help="--particles in a .msh file: their tetrahedra (gmsh), not their triangles",
    )
    p.add_argument(
        "--element-size",
        type=float,
        metavar="H",
        help="--particles: their surfaces remeshed by MMG (mmgs) at triangles of this size",
    )
    p.add_argument("--array", help="array of a multi-array image")
    p.add_argument(
        "--kind",
        choices=("sections", "orthoslices", "turntable", "sweep", "field"),
        help="video: sections, orthoslices or turntable (images); turntable, sweep or field "
        "(meshes)",
    )
    p.add_argument("--axis", type=int, choices=(0, 1, 2), help="axis of sections and sweeps")
    p.add_argument("--phase", type=int, help="phase of the surface of an image (turntable)")
    p.add_argument("--field", help="array colouring a mesh ('phase': the phases)")
    p.add_argument("--displacement", help="point array displacing a mesh (kind field)")
    p.add_argument("--magnification", type=float, help="of the displacement (default: auto)")
    p.add_argument("--wave", choices=("ramp", "sine"), help="load growing or oscillating")
    p.add_argument(
        "--section",
        nargs=2,
        type=float,
        metavar=("AXIS", "FRACTION"),
        help="cut the mesh by a plane normal to AXIS at FRACTION of the box",
    )
    p.add_argument("--frames", type=int, help="number of frames")
    p.add_argument("--fps", type=float, help="frames per second")
    p.add_argument("--mode", choices=("once", "loop", "bounce"), help="once, loop, back and forth")
    p.add_argument("--repeat", type=int, help="loops of the video")
    p.add_argument("--cmap", help="matplotlib colormap (viridis, inferno, coolwarm...)")
    p.add_argument("--clim", nargs=2, type=float, metavar=("LOW", "HIGH"), help="colour range")
    p.add_argument(
        "--size", nargs="+", type=int, help="pixels: W [H] of 3D views, side of sections"
    )
    p.add_argument("--shape", type=int, help="voxels per edge to voxelize a geometry")
    p.add_argument("--voxel-size", type=float, help="voxel size to voxelize a geometry")
    p.set_defaults(func=cmd_export)

    p = sub.add_parser(
        "behaviour",
        help="behaviours assembled from bricks: describe, simulate tests, identify the "
        "parameters (fit) or the bricks (discover) on data, export",
        description="Behaviours of bricks (morphogen.behaviours). A behaviour is a "
        "configuration file (its bricks) or a rheological formula "
        'such as "spring(200e3) - (slider(250) | spring(2e3))". Examples: '
        "'morphogen behaviour show law.yaml'; 'morphogen behaviour run law.yaml --test "
        "tension:strain=0.05,rate=1e-3 --test creep:stress=300,duration=1e4 -o out'; "
        "'morphogen behaviour fit law.yaml test1.csv test2.csv --free R0,Q1,b1 -o fit' "
        "(--method evolution: a global search); "
        "'morphogen behaviour discover test1.csv test2.csv -o found'; 'morphogen behaviour "
        "export law.yaml -o law.svg' (.yaml, .json, .svg).",
    )
    p.add_argument("action", choices=("show", "run", "fit", "discover", "export"),
                   help="show the bricks, run tests, fit the parameters, discover the bricks, "
                   "export")  # fmt: skip
    p.add_argument("items", nargs="*",
                   help="the behaviour (show, run, fit, export), then the data of the tests "
                   "(CSV files, or a YAML list of tests)")  # fmt: skip
    p.add_argument("--test", action="append",
                   help="run: a standard test, e.g. tension:strain=0.05,rate=1e-3, cyclic:"
                   "amplitude=0.01,cycles=3, creep:stress=100,duration=1e4, relaxation:"
                   "strain=0.01,duration=1e3 (repeatable)")  # fmt: skip
    p.add_argument("--free", help="fit: the parameters identified, e.g. R0,Q1,b1 (default all "
                   "but Poisson's ratios)")  # fmt: skip
    p.add_argument("--moves", help="discover: the bricks that may be added, among plasticity, "
                   "linear, voce, armstrong_frederick, prager, norton, creep, dashpot, "
                   "kelvin")  # fmt: skip
    p.add_argument("--criterion", default="bic", choices=("bic", "aic", "aicc"),
                   help="discover: the information criterion (default bic)")  # fmt: skip
    p.add_argument("--method", default="trust_region",
                   choices=("trust_region", "nelder_mead", "evolution"),
                   help="fit: the optimizer, the trust region (default: Levenberg-Marquardt "
                   "within bounds), the simplex of Nelder and Mead, or the differential "
                   "evolution (a global search) polished by the trust region")  # fmt: skip
    p.add_argument("--max-evaluations", type=int,
                   help="fit: the evaluations of the gap (default 100; 200 per parameter for "
                   "the simplex, 500 for the evolution)")  # fmt: skip
    p.add_argument("--control", choices=("strain", "stress"),
                   help="data files: the variable that drives the tests (default: the strain "
                   "when both are given)")  # fmt: skip
    p.add_argument("--kind", choices=("tension", "cyclic", "creep", "relaxation", "history"),
                   help="data files: the kind of tests")  # fmt: skip
    p.add_argument("--rate", type=float,
                   help="data files without times: the strain rate of the tests")  # fmt: skip
    p.add_argument("--component", default="11", help="data files: the component (default 11)")
    p.add_argument("--scale-strain", type=float, default=1.0,
                   help="data files: factor of the strains (0.01 for percents)")  # fmt: skip
    p.add_argument("--scale-stress", type=float, default=1.0,
                   help="data files: factor of the stresses")  # fmt: skip
    p.add_argument("-o", "--output", help="output folder (export: the file written)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_behaviour)

    p = sub.add_parser(
        "dma",
        help="the storage and loss moduli of a dynamic mechanical analysis: whether they agree "
        "(Kramers-Kronig), and the viscoelastic material that they give",
    )
    p.add_argument(
        "file",
        help="CSV file with columns named frequency (Hz; or omega, in rad/s), storage and loss (or "
        "tan delta), at one temperature",
    )
    p.add_argument(
        "--modulus",
        choices=("young", "shear"),
        default="young",
        help="the modulus measured: in tension or bending (default), or in shear or torsion",
    )
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.05,
        help="the relative accuracy of the moduli (default 0.05)",
    )
    group = p.add_mutually_exclusive_group()
    group.add_argument("--poisson", type=float, help="the material, at a constant Poisson's ratio")
    group.add_argument(
        "--bulk", type=float, help="the material, at a constant bulk modulus (unit of the file)"
    )
    p.add_argument(
        "--per-decade", type=int, default=6, help="relaxation times per decade (default 6)"
    )
    p.add_argument("-o", "--output", metavar="YAML", help="write the material")
    p.add_argument("--json", action="store_true", help="print the results as JSON")
    p.set_defaults(func=cmd_dma)

    p = sub.add_parser(
        "zmat",
        help="read a material file of Z-mat (Z-set): its translation to morphoGen, or the "
        "coverage of Z-mat's library",
    )
    p.add_argument("file", nargs="?", help="material file of Z-mat (***behavior gen_evp ...)")
    p.add_argument("--behaviour", type=int, default=0, help="index of the behaviour in the file")
    p.add_argument("-o", "--output", help="folder for the MFront source (when one is needed)")
    p.add_argument("--coverage", action="store_true", help="the coverage of Z-mat (Markdown)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_zmat)

    p = sub.add_parser(
        "structure",
        help="static analysis of a part read from its CAD file (STEP, IGES, BREP, meshes, "
        "CATIA and SolidWorks files) with the homogenized behaviour of an architecture",
    )
    p.add_argument("config", help="configuration file with a 'structure' section")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--threads", type=int, help="number of threads (with --mpi: of each rank)")
    p.add_argument(
        "--mpi",
        action="store_true",
        help="the subdomains of the part on the MPI ranks (mpirun ...; needs mpi4py)",
    )
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_structure)

    p = sub.add_parser(
        "verify",
        help="the analysis of parts checked on benchmarks of published reference values "
        "(NAFEMS LE1 and LE10, Cook's membrane; NAFEMS LE11 and T1 in thermal stresses, T3 "
        "and T4 in conduction, the thermal stresses of a hollow sphere): each value against "
        "its reference, or its convergence as the mesh is refined",
    )
    p.add_argument(
        "cases",
        nargs="*",
        help="cases among le1, le10, cook, le11, t1, t3, t4 and sphere (default: all)",
    )
    p.add_argument("--refine", type=float, default=1.0,
                   help="the meshes refined by this factor (sizes divided by it)")  # fmt: skip
    p.add_argument("--size", type=float, help="the largest element (default: that of the case)")
    p.add_argument("--order", type=int, choices=(1, 2), default=2,
                   help="4-node (1) or 10-node (2) tetrahedra (default 2)")  # fmt: skip
    p.add_argument("--convergence", action="store_true",
                   help="each case on three meshes, and Richardson's extrapolation")  # fmt: skip
    p.add_argument("--refinements", type=float, nargs=3, default=(1.0, 1.5, 2.25),
                   metavar="F", help="the factors of the three meshes (default 1 1.5 "
                                     "2.25)")  # fmt: skip
    p.add_argument("-o", "--output", help="folder of the STEP files of the parts")
    p.add_argument("--threads", type=int, help="number of threads")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser(
        "calculix",
        help="an input deck run by CalculiX (.inp: ccx on the PATH, or MORPHOGEN_CCX) or its "
        "results (.frd), turned into the files of ParaView (.vtu, .pvd) with the script of "
        "ParaView that draws the deformed part coloured by a stress and animates it",
    )
    p.add_argument("file", help="input deck (.inp) or results file (.frd) of CalculiX")
    p.add_argument("-o", "--output", help="folder of the files of ParaView (default: the file's)")
    p.add_argument("--name", help="name of the files of ParaView (default: the job's)")
    p.add_argument("--threads", type=int, help="number of threads of CalculiX")
    p.add_argument("--timeout", type=float, help="seconds after which the run is stopped")
    p.add_argument("--field", help="the field drawn (default: the von Mises stress, "
                                   "STRESS_von_Mises)")  # fmt: skip
    p.add_argument("--view", choices=("iso", "+x", "-x", "+y", "-y", "+z", "-z"), default="iso",
                   help="the direction of the view: iso, or the axis it looks along "
                        "(--view=-z: from above)")  # fmt: skip
    p.add_argument("--scale", type=float, help="magnification of the displacements (default: "
                                               "the largest 5 %% of the diagonal)")  # fmt: skip
    p.add_argument("--levels", type=int, default=10, help="bands of colours (default 10)")
    p.add_argument("--frames", type=int, default=30, help="frames of the animation of an output")
    p.add_argument("--render", action="store_true", help="run the script with ParaView (pvbatch, "
                   "pvpython or MORPHOGEN_PARAVIEW): the picture and the frames")  # fmt: skip
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_calculix)

    p = sub.add_parser(
        "benchmark",
        help="the benchmarks that compare codes on the apparent properties of periodic "
        "cells, and descriptors on random structures: their list and protocols (list, "
        "show), their inputs for any code (inputs), the results file to fill in (template), "
        "morphoGen's results (solve), the scores of a descriptor (score), a results file "
        "against the references (check), several side by side (compare)",
    )
    actions = p.add_subparsers(dest="action", required=True)
    action = actions.add_parser("list", help="the benchmarks, their cases and quantities")
    action.add_argument("--json", action="store_true", help="JSON output")
    action.set_defaults(func=cmd_benchmark)
    names = ("spheres", "lattices", "flow")
    for name, text in (("show", "the protocol of a benchmark (Markdown), or its definitions "
                                "(--json)"),
                       ("template", "the results file of a benchmark, to fill in"),
                       ("inputs", "the inputs of a benchmark for any code: definitions, "
                                  "protocol, template, shapes, images, meshes"),
                       ("solve", "morphoGen's results of a benchmark, as a results "
                                 "file")):  # fmt: skip
        action = actions.add_parser(name, help=text)
        action.add_argument(
            "name",
            help="the benchmark",
            choices=names if name == "template" else (*names, "descriptors"),
        )
        if name in ("inputs", "solve"):
            action.add_argument("--case", nargs="+", help="some of its cases (default: all)")
        if name == "inputs":
            action.add_argument("-o", "--output", required=True, help="the directory")
            action.add_argument("--voxels", type=int, nargs="+",
                                help="images of these numbers of voxels along an "
                                     "edge")  # fmt: skip
            action.add_argument("--image-format", nargs="+",
                                choices=("vti", "npy", "raw"),
                                help="formats of the images (default: vti and npy; "
                                     "descriptors: npy)")  # fmt: skip
            action.add_argument("--mesh-size", type=float,
                                help="periodic conforming meshes of this element size")  # fmt: skip
            action.add_argument("--mesh-format", nargs="+", default=["msh", "inp"],
                                choices=("msh", "inp", "vtu"),
                                help="formats of the meshes")  # fmt: skip
            action.add_argument("--code-aster", action="store_true",
                                help="the studies of Code_Aster of the meshes (spheres, "
                                     "lattices)")  # fmt: skip
            action.add_argument(
                "--openfoam",
                action="store_true",
                help="the cases of OpenFOAM of the largest images (flow)",
            )
        if name == "solve":
            action.add_argument("--method", choices=("fe", "fft", "lbm"),
                                help="finite elements (default), FFT (spheres, lattices) or "
                                     "lattice Boltzmann (flow)")  # fmt: skip
            action.add_argument(
                "--resolution", type=float, help="the element size (fe) or the voxels along an edge"
            )
            action.add_argument(
                "--quick",
                action="store_true",
                help="coarse resolutions: a check in seconds or minutes",
            )
            action.add_argument("--descriptor", nargs="+", metavar="NAME",
                                help="descriptors: some of those of morphoGen "
                                     "(default: all)")  # fmt: skip
            action.add_argument("--processes", type=int, default=1,
                                help="descriptors: the processes to share the images")  # fmt: skip
            action.add_argument("-o", "--output", help="the results file (YAML), or the "
                                "directory of the files of several descriptors")  # fmt: skip
        if name == "template":
            action.add_argument("-o", "--output", help="the file (default: printed)")
        if name in ("show", "inputs", "solve"):
            action.add_argument("--json", action="store_true", help="JSON output")
        action.set_defaults(func=cmd_benchmark)
    action = actions.add_parser(
        "score",
        help="the scores of a descriptor in the benchmark descriptors, from the table of its "
        "numbers on the images of each case",
    )
    action.add_argument("tables", nargs="+", metavar="CASE=FILE",
                        help="volumes, noisy or sections and its table: one line per image, in "
                             "their order (text, or .npy)")  # fmt: skip
    action.add_argument("--structures", action="store_true",
                        help="the recognition of each structure, and what it is mistaken "
                             "for")  # fmt: skip
    action.add_argument("--descriptor", help="what the numbers are, for the results file")
    action.add_argument("--code", help="the code that computes them, for the results file")
    action.add_argument("-o", "--output", help="the results file (YAML)")
    action.add_argument("--json", action="store_true", help="JSON output")
    action.set_defaults(func=cmd_benchmark)
    for name, text in (("check", "a results file against the references (exit status 1 if "
                                 "a value is out of its tolerance)"),
                       ("compare", "several results files of a benchmark side by "
                                   "side")):  # fmt: skip
        action = actions.add_parser(name, help=text)
        if name == "check":
            action.add_argument("results", help="the results file (YAML)")
        else:
            action.add_argument("results", nargs="+", help="the results files (YAML)")
        action.add_argument("--markdown", action="store_true", help="a Markdown table")
        action.add_argument("--json", action="store_true", help="JSON output")
        action.set_defaults(func=cmd_benchmark)

    p = sub.add_parser(
        "cad",
        help="CAD files and programs: the envelope of a part (info), its STEP file exported "
        "by CATIA or SolidWorks (convert), its tetrahedral mesh (mesh), the part filled with "
        "an architecture (fill); the add-in of Autodesk Fusion and the script of Rhino "
        "(install fusion|rhino) and the requests they write (run REQUEST.json)",
    )
    actions = p.add_subparsers(dest="action", required=True)
    for name, text in (("info", "the solids, faces, volume, area and box of a part"),
                       ("mesh", "the tetrahedral mesh of a part (.vtu, .inp, .msh, .mail)"),
                       ("fill", "a part filled with an architecture inside a shell (STL, "
                                "3MF, STEP, 3DM by the suffix of -o)")):  # fmt: skip
        action = actions.add_parser(name, help=text)
        action.add_argument("file", help="STEP, IGES, BREP, STL, OBJ, PLY, 3MF, 3DM, or a "
                                         "file of CATIA V5 or SolidWorks")  # fmt: skip
        action.add_argument("--unit", help="unit of the coordinates (default: the file's)")
        action.add_argument("--file-unit", help="unit of the coordinates written in the file "
                                                "(BREP files and meshes; millimeter)")  # fmt: skip
        if name == "info":
            action.add_argument("--json", action="store_true", help="JSON output")
        if name == "mesh":
            action.add_argument("--size", type=float, help="largest element (default: a "
                                                           "twentieth of the box)")  # fmt: skip
            action.add_argument("--order", type=int, choices=(1, 2), default=1,
                                help="4-node (1) or 10-node (2) tetrahedra")  # fmt: skip
            action.add_argument("-o", "--output", required=True, help="the mesh file")
        if name == "fill":
            action.add_argument("--architecture", default="gyroid",
                                help="a TPMS (gyroid...), a cell of strut lattice (octet...) "
                                     "or spinodoid")  # fmt: skip
            action.add_argument("--variant", default="sheet", help="sheet, network...")
            action.add_argument("--cell-size", type=float, required=True, help="cell size")
            action.add_argument("--volume-fraction", type=float, default=0.2,
                                help="volume fraction of the architecture")  # fmt: skip
            action.add_argument("--shell", type=float, default=0.0, help="wall thickness")
            action.add_argument("--resolution", type=int, default=128,
                                help="nodes along the longest edge")  # fmt: skip
            action.add_argument("-o", "--output", required=True, help="the filled part")
            action.add_argument("--json", action="store_true", help="JSON output")
        action.set_defaults(func=cmd_cad)
    conv = actions.add_parser(
        "convert",
        help="the STEP file of a part of CATIA V5 or SolidWorks, exported by the program "
        "itself (Windows, pywin32)",
    )
    conv.add_argument("file", help="the .CATPart, .CATProduct, .sldprt or .sldasm file")
    conv.add_argument("-o", "--output", help="the STEP file (default: beside the part)")
    conv.add_argument("--program", choices=("catia", "solidworks"), help="the program")
    conv.set_defaults(func=cmd_cad)
    run = actions.add_parser("run", help="fill the body of a request (JSON)")
    run.add_argument("request", help="the request written by the add-in or the script")
    run.set_defaults(func=cmd_cad)
    inst = actions.add_parser("install", help="install the add-in of Fusion or the script of Rhino")
    inst.add_argument("program", choices=("fusion", "rhino"), help="the program")
    inst.add_argument(
        "--target",
        help="the folder (default: the add-ins of Fusion, or Documents/morphoGen/rhino)",
    )
    inst.add_argument("--python", help="the Python that runs morphoGen (default: this one)")
    inst.set_defaults(func=cmd_cad)

    p = sub.add_parser(
        "hops",
        help="morphoGen's components of Grasshopper served through Hops (model, tpms, lattice, "
        "infill, strand, printability at http://HOST:PORT/morphogen/<name>; needs "
        "'morphogen[rhino]')",
    )
    p.add_argument("--host", default="127.0.0.1", help="the address served (default 127.0.0.1)")
    p.add_argument("--port", type=int, default=5000, help="the port (default 5000, Hops')")
    p.set_defaults(func=cmd_hops)

    p = sub.add_parser("gui", help="graphical interface in the web browser (local server)")
    p.add_argument("--port", type=int, default=8765, help="port of the local server")
    p.add_argument("--no-browser", action="store_true", help="do not open the browser")
    p.set_defaults(func=cmd_gui)

    p = sub.add_parser(
        "desktop",
        help="the graphical interface as a stand-alone application, in a window of its own "
        "(pip install 'morphogen[desktop]')",
    )
    p.add_argument(
        "--session", help="folder of the files of the session (default: a temporary one)"
    )
    p.add_argument("--debug", action="store_true", help="the developer tools of the page")
    p.add_argument(
        "--browser",
        action="store_true",
        help="in the web browser rather than a window (as morphogen gui)",
    )
    p.set_defaults(func=cmd_desktop)

    p = sub.add_parser(
        "biholar",
        help="a rubber sheet with holes of two sizes in turn, squeezed from its sides, then "
        "pressed: its curve through the snaps, its regime, the energy of a cycle",
    )
    p.add_argument("--ligament", type=float, default=0.15, help="thickness of the ligaments over "
                   "the pitch (default 0.15)")  # fmt: skip
    p.add_argument("--difference", type=float, default=0.2, help="difference of the diameters "
                   "over the pitch (default 0.2)")  # fmt: skip
    p.add_argument("--pitch", type=float, default=10.0, help="pitch of the holes (mm, default 10)")
    p.add_argument("--rows", type=int, default=5, help="rows of holes (odd, default 5)")
    p.add_argument("--columns", type=int, default=5, help="whole holes of a row (odd, default 5)")
    p.add_argument("--ends", type=float, default=7.0, help="from the centres of the first and last "
                   "rows to the ends of the sheet (mm, default 7)")  # fmt: skip
    p.add_argument("--squeeze", type=float, nargs="+", default=[0.15], metavar="STRAIN",
                   help="lateral strains held (default 0.15)")  # fmt: skip
    p.add_argument("--strain", type=float, default=0.045, help="largest vertical strain "
                   "(default 0.045)")  # fmt: skip
    p.add_argument("--decompress", action="store_true", help="press first, then squeeze, and "
                   "release the press: the branches the other order misses")  # fmt: skip
    p.add_argument("--plane", choices=("generalized", "stress", "strain"), default="generalized",
                   help="a thick slab free across its thickness (default), a thin sheet, or a "
                   "slab held across its thickness")  # fmt: skip
    p.add_argument("--hold", choices=("arcs", "rods", "glued"), default="arcs", help="the clamps: "
                   "arcs of the side holes, rods without friction, or glued rods")  # fmt: skip
    p.add_argument("--plates", choices=("held", "free"), default="held",
                   help="the two plates during the squeeze")  # fmt: skip
    p.add_argument("--young", type=float, default=0.22, help="Young's modulus (MPa, default 0.22)")
    p.add_argument("--thickness", type=float, default=1.0, help="thickness (mm, default 1)")
    p.add_argument("--size", type=float, default=1.0, help="size of the elements on the edges of "
                   "the holes (mm, default 1)")  # fmt: skip
    p.add_argument("-o", "--output", help="the curves (.csv)")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_biholar)

    p = sub.add_parser(
        "radioss",
        help="explicit dynamics with OpenRadioss: its installation, the inputs of a morphology "
        "(crushing, tension, shear, impact, drop), their runs and their results",
    )
    p.add_argument(
        "action",
        choices=("info", "install", "export", "run", "read"),
        help="info: the installation found; install: a release from GitHub; export: the "
        "inputs of a geometry (.json) or an image; run: run inputs written by export; read: "
        "the results of a run (made here or elsewhere)",
    )
    p.add_argument("source", nargs="?", help="export: geometry or image; run, read: folder")
    p.add_argument("-o", "--output", help="export: folder of the inputs; install: folder")
    p.add_argument("--path", help="folder of OpenRadioss (default: found)")
    p.add_argument("--tag", help="install: the tag of a release (default: the latest)")
    p.add_argument(
        "--materials",
        help="export: YAML/JSON file of the materials of the phases "
        "(young, poisson, density, plasticity, johnson_cook or flow_stress, viscoelasticity, "
        "failure_strain; 'void')",
    )
    p.add_argument("--density", type=float, help="export: density of the materials that give none")
    p.add_argument(
        "--units",
        default="Mg mm s",
        help="export: units of mass, length and time of "
        "every value (default 'Mg mm s': MPa, Mg/mm³, mm/s)",
    )
    p.add_argument(
        "--length-scale",
        type=float,
        default=1.0,
        help="export: the length unit of the units per unit of the geometry",
    )
    p.add_argument("--mesh", choices=("voxels", "conforming"), default="voxels")
    p.add_argument("--voxels", type=int, help="export: voxels per edge of a geometry (24)")
    p.add_argument(
        "--element-size", type=float, help="export: conforming meshes, the largest element"
    )
    p.add_argument("--order", type=int, choices=(1, 2), default=1, help="conforming: tetrahedra")
    p.add_argument("--array", help="export: the array of an image (default: its first)")
    p.add_argument(
        "--loading",
        choices=("compression", "tension", "shear", "impact", "drop"),
        default="compression",
    )
    p.add_argument("--axis", default="z", help="normal to the loaded faces (x, y, z)")
    p.add_argument("--shear-axis", help="shear: the direction of the drive")
    p.add_argument("--strain", type=float, default=0.2, help="final nominal strain (0.2)")
    p.add_argument("--rate", type=float, help="nominal strain rate, in 1/time (default 100)")
    p.add_argument("--velocity", type=float, help="impact and drop: speed, in length/time")
    p.add_argument("--mass", type=float, help="drop: mass of the striker")
    p.add_argument("--gravity", type=float, help="drop: that pulls it (default: none)")
    p.add_argument("--duration", type=float, help="duration (default: from the strain)")
    p.add_argument(
        "--lateral",
        choices=("fixed", "free"),
        default="fixed",
        help="the loaded faces held across the axis, or free to slide",
    )
    p.add_argument("--friction", type=float, default=0.0, help="of the contacts")
    p.add_argument("--no-contact", action="store_true", help="no self contact")
    p.add_argument("--frames", type=int, default=50, help="export: animations over the run")
    p.add_argument("--time-step", type=float, help="export: minimum time step (mass scaling)")
    p.add_argument("--name", help="export: name of the run")
    p.add_argument("--run", action="store_true", help="export: run the inputs at once")
    p.add_argument("--threads", type=int, help="run: OpenMP threads (default: all the cores)")
    p.add_argument("--mpi", type=int, help="run: MPI processes")
    p.add_argument(
        "--no-convert",
        dest="convert",
        action="store_false",
        help="read: do not convert the outputs with OpenRadioss's tools",
    )
    p.add_argument(
        "--frames-vtu",
        action="store_true",
        help="run, read: the animations as .vtu files in <folder>/frames",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_radioss)

    p = sub.add_parser(
        "drop",
        help="a drop test at once: a rigid striker on a specimen of a given stiffness, whose "
        "solid relaxes (peak force, impulse, stroke, rebound)",
    )
    p.add_argument("--stiffness", type=float, help="force over shortening of the specimen")
    p.add_argument("--modulus", type=float, help="instead: its effective modulus, with")
    p.add_argument("--area", type=float, help="its section and")
    p.add_argument("--height", type=float, help="its height")
    p.add_argument("--mass", type=float, required=True, help="of the striker")
    p.add_argument("--speed", type=float, help="of the striker at the contact")
    p.add_argument("--fall", type=float, help="instead: the height that it falls from")
    p.add_argument(
        "--gravity", type=float, default=9.81, help="that pulls the striker (9.81; 0: none)"
    )
    p.add_argument(
        "--relaxation",
        nargs="+",
        metavar="G:TAU",
        help="terms of the Prony series of the solid: shares of its instantaneous modulus and "
        "times (default: elastic)",
    )
    p.add_argument("--duration", type=float, help="the longest one (default: 40 half-periods)")
    p.add_argument("-o", "--output", help="the force, stroke and speed over time (.csv)")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_drop)

    p = sub.add_parser("models", help="list the models or describe one")
    p.add_argument("name", nargs="?")
    p.add_argument("--json", action="store_true")
    p.set_defaults(func=cmd_models)

    p = sub.add_parser(
        "materials",
        help="the library of materials: its materials and their values, a material's values "
        "and sources, a block of materials for a configuration, an Ashby chart",
    )
    p.add_argument("names", nargs="*", help="materials of the library (omit to list them)")
    p.add_argument("--category", help="the materials of one category (metal, polymer...)")
    p.add_argument("--search", help="the materials whose names or descriptions hold this text")
    p.add_argument(
        "--units",
        help="the units of the values (SI by default; GPa: the moduli in GPa; 'MPa mm'...)",
    )
    p.add_argument(
        "--properties",
        nargs="+",
        default=["density", "young", "poisson", "conductivity", "expansion"],
        help="the values of the table (density, young, poisson, conductivity, expansion, "
        "specific_heat, electrical_conductivity, permittivity, refractive_index, "
        "yield_strength, tensile_strength, toughness...)",
    )
    p.add_argument(
        "--config",
        action="store_true",
        help="the materials named as the block 'materials' of a configuration (YAML), their "
        "values in the units",
    )
    p.add_argument("--phases", nargs="+", type=int, help="--config: the phase of each material")
    p.add_argument("--chart", help="an Ashby chart of the library in this file (.png, .svg, .pdf)")
    p.add_argument("--x", default="density", help="--chart: the value along x (density)")
    p.add_argument("--y", default="young", help="--chart: the value along y (young)")
    p.add_argument(
        "--library",
        action="append",
        help="a file (or folder) of materials of one's own added to the library (repeatable)",
    )
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_materials)

    p = sub.add_parser(
        "directional",
        help="a property in every direction: the elastic moduli, Poisson's ratio, wave "
        "speeds, second- and third-order tensors; their extremes and directions, surfaces "
        "and polar sections",
    )
    p.add_argument(
        "source",
        help="a material of the library (copper_crystal...), or a file of a tensor: .json (a "
        "matrix, or a mapping with its 'tensor'), .npy, .txt or .csv (a matrix)",
    )
    p.add_argument(
        "--kind",
        help="what to take: elastic (a 3 x 3 matrix as a plane stiffness; by default 6 x 6 is "
        "elastic, 3 x 6 third order, 3 x 3 second order), conductivity, "
        "electrical_conductivity, permittivity, permeability, diffusivity, expansion (of a "
        "material), or the key of a mapping (d of a piezoelectric law)",
    )
    p.add_argument(
        "--quantity",
        nargs="+",
        help="young, linear_compressibility, shear, poisson, velocity, slowness, longitudinal, "
        "transverse... (default: the main ones)",
    )
    p.add_argument(
        "--units",
        help="the units of a material of the library (GPa: the moduli in GPa, the speeds in "
        "m/s), or of the stiffness of a file for the display",
    )
    p.add_argument("--density", type=float, help="the density (the waves), in the units of "
                   "the tensor (GPa and g/cm^3 give km/s)")  # fmt: skip
    p.add_argument("--notation", choices=("voigt", "mandel"), default="voigt",
                   help="of a 6 x 6 (3 x 3) matrix: Voigt (11 22 33 23 31 12, engineering "
                   "shears; default) or Mandel")  # fmt: skip
    p.add_argument("--compliance", action="store_true", help="the matrix is a compliance")
    p.add_argument("--form", choices=("strain", "stress"), default="strain",
                   help="of a 3 x 6 matrix: strain (d, d_k4 = 2 d_k23) or stress (e)")  # fmt: skip
    p.add_argument(
        "--plane",
        nargs="+",
        default=["xy", "yz", "zx"],
        help="the planes of the polar sections: xy, yz, zx, or normals as h,k,l",
    )
    p.add_argument("-o", "--output", help="the figure: surfaces and sections (.png, .svg, .pdf)")
    p.add_argument("--surface", help="the surface of the first quantity (.vtp, .vtu, .ply), "
                   "its values at its points, for ParaView")  # fmt: skip
    p.add_argument("--subdivisions", type=int, default=5,
                   help="of the sphere of the surface (5: 10242 directions)")  # fmt: skip
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_directional)

    p = sub.add_parser("template", help="print an example configuration")
    p.add_argument("name", nargs="?", help="template name (omit to list them)")
    p.add_argument("-o", "--output", help="write to this file")
    p.set_defaults(func=cmd_template)

    p = sub.add_parser("info", help="versions and settings")
    p.set_defaults(func=cmd_info)

    p = sub.add_parser(
        "doctor",
        help="the programs and Python packages that morphoGen uses when they are installed: "
        "those found, where and their versions, how to install the others",
    )
    p.add_argument("names", nargs="*", help="only these (calculix, gmsh, mfront...); the exit "
                   "status is then 1 when one of them is missing")  # fmt: skip
    p.add_argument("--quick", action="store_true", help="look for them without running the "
                   "programs or importing the packages: no versions of the programs, and a "
                   "package that does not load is not seen")  # fmt: skip
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_doctor)

    p = sub.add_parser(
        "map",
        help="the map of morphoGen: its layers and packages, the modules of a package by "
        "theme, the stages of a study and their commands",
    )
    p.add_argument("package", nargs="?", help="a package whose modules are listed "
                   "(homogenization, behaviours...)")  # fmt: skip
    p.add_argument("--stages", action="store_true", help="the stages of a study, their commands")
    p.add_argument("--markdown", action="store_true", help="Markdown output")
    p.set_defaults(func=cmd_map)
    _commands_by_stage(parser, sub)
    return parser


def _commands_by_stage(parser: argparse.ArgumentParser, sub) -> None:
    """``morphogen --help`` lists the commands by stage of a study
    (:data:`morphogen.architecture.STAGES`) instead of one long list."""
    import shutil
    import textwrap

    from morphogen.architecture import STAGES

    helps = {a.dest: a.help or "" for a in sub._choices_actions}
    width = max(min(shutil.get_terminal_size((100, 20)).columns, 110), 60)
    lines = ["commands, by stage of a study ('morphogen <command> --help' for each one):"]
    for stage in STAGES:
        lines.append("")
        lines.append(f"{stage.title}:")
        for name in stage.commands:
            text = textwrap.wrap(helps.get(name, ""), width - 22) or [""]
            lines.append(f"  {name:18s}{text[0]}")
            lines.extend(f"{'':20s}{rest}" for rest in text[1:])
    listed = {c for stage in STAGES for c in stage.commands}
    others = [name for name in helps if name not in listed]
    if others:  # a command not yet in the map
        lines += ["", "Other commands:"] + [f"  {n:18s}{helps[n]}" for n in others]
    lines += ["", "morphogen map: the layers and packages of the library; morphogen map <package>:"
              " its modules."]  # fmt: skip
    parser.epilog = "\n".join(lines)
    parser.formatter_class = argparse.RawDescriptionHelpFormatter
    sub.metavar = "<command>"
    sub.help = "the command to run (below)"
    sub._choices_actions.clear()  # listed by stage in the epilog


def cmd_map(args) -> int:
    """The map of morphoGen (:mod:`morphogen.architecture`)."""
    from morphogen import architecture

    if args.stages:
        sys.stdout.write(architecture.stages_overview(markdown=args.markdown))
    elif args.package:
        try:
            sys.stdout.write(architecture.package_overview(args.package, markdown=args.markdown))
        except KeyError:
            folder = Path(architecture.__file__).parent
            names = [n for n in architecture.packages() if (folder / n / "__init__.py").is_file()]
            raise ValueError(f"map: {args.package!r} is not a package of morphoGen; among "
                             f"{', '.join(names)}") from None  # fmt: skip
    else:
        sys.stdout.write(architecture.overview(markdown=args.markdown))
    return 0


def main(argv=None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=logging.INFO if args.verbose else logging.WARNING, format="%(message)s"
    )
    if getattr(args, "threads", None):
        settings.set_num_threads(args.threads)
    full_speed()  # Windows: the long runs kept off the efficiency cores (EcoQoS)
    np.seterr(all="ignore")
    try:
        return int(args.func(args) or 0)
    except (ConfigError, ValueError, FileNotFoundError, RuntimeError, ImportError, KeyError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
