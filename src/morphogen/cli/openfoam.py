"""``morphogen openfoam``: cases of OpenFOAM."""

from __future__ import annotations

import json
from pathlib import Path

from morphogen._utils import to_jsonable
from morphogen.cli.text import properties_table


def _openfoam_sample(args):
    """The sample of a case of OpenFOAM: an image, a geometry (.json) voxelized
    (``--voxels``) or meshed (``--size``), or a tetrahedral mesh (.vtu, .mesh)."""
    from morphogen import io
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


def openfoam_options(p) -> None:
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


def cmd_openfoam(args) -> int:
    from morphogen import io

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
        properties_table(args.output, {"case": str(args.sample), **run.properties})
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
