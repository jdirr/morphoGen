"""``morphogen radioss``: explicit dynamics with OpenRadioss."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.cli.samples import read_section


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
    its voxels or conformingly, or the voxels of an image; with the names of its phases, its
    name and the unit of its lengths."""
    from morphogen import io
    from morphogen.dynamics import explicit_mesh
    from morphogen.units import unit_of

    path = Path(args.source)
    if path.suffix.lower() == ".json":
        micro = io.load_microstructure(path)
        mesh = explicit_mesh(
            micro,
            materials,
            mesh=args.mesh,
            resolution=args.voxels,
            element_size=args.element_size,
            order=args.order,
        )
        names = {int(k): str(v) for k, v in (getattr(micro, "phase_names", None) or {}).items()}
        return mesh, names, getattr(micro, "kind", None) or path.stem, unit_of(micro)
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
    mesh = voxel_mesh(image, solid if len(solid) < len(present) else None)
    return mesh, {}, path.stem, unit_of(image)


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


def radioss_options(p) -> None:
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
        "(young, poisson, density, plasticity, johnson_cook or flow_stress, failure_strain; "
        "'void')",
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
        help="export: the length unit of the units per unit of the geometry (default: from "
        "the unit of its domain, 1 when it names none)",
    )
    p.add_argument("--mesh", choices=("voxels", "conforming"), default="voxels")
    p.add_argument(
        "--voxels", type=int, default=24, help="export: voxels per edge of a geometry (24)"
    )
    p.add_argument(
        "--element-size", type=float, help="export: conforming meshes, the largest element"
    )
    p.add_argument("--order", type=int, choices=(1, 2), default=1, help="conforming: tetrahedra")
    p.add_argument("--array", help="export: the array of an image (default: its first)")
    p.add_argument(
        "--loading", choices=("compression", "tension", "shear", "impact"), default="compression"
    )
    p.add_argument("--axis", default="z", help="normal to the loaded faces (x, y, z)")
    p.add_argument("--shear-axis", help="shear: the direction of the drive")
    p.add_argument("--strain", type=float, default=0.2, help="final nominal strain (0.2)")
    p.add_argument("--rate", type=float, help="nominal strain rate, in 1/time (default 100)")
    p.add_argument("--velocity", type=float, help="impact: speed, in length/time")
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


def cmd_radioss(args) -> int:
    """OpenRadioss, the explicit solver: its installation, the inputs of a morphology,
    their runs and their results."""
    from morphogen import dynamics, io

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
        spec = read_section(args.materials, "materials")
        materials = dynamics.explicit_materials(spec, density=args.density, units=args.units)
        mesh, names, stem, unit = _radioss_mesh(args, materials)
        scale = args.length_scale
        if scale is None:
            scale = dynamics.UnitSystem.parse(args.units).length_scale(unit)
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
            length_scale=scale,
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
