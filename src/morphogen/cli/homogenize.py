"""``morphogen homogenize``: the apparent properties of a mesh, geometry or image."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import yaml

from morphogen._utils import to_jsonable
from morphogen.cli.samples import homogenization_sample, library_arguments, material_spec
from morphogen.cli.text import matrix_text, print_elastic


def _apparent_properties() -> tuple[str, ...]:
    """The apparent properties of ``morphogen homogenize --property``."""
    from morphogen.homogenization.apparent import COUPLED, FLOW, HARMONIC, PROPERTIES, TENSORS

    scalars = [p for p in PROPERTIES if p not in ("bulk_modulus", "shear_modulus")]
    return ("bulk_modulus", "shear_modulus", "stiffness", "thermal_expansion", *scalars,
            *(t for t in TENSORS if t not in ("stiffness", "thermal_expansion")),
            *COUPLED, *HARMONIC, *FLOW)  # fmt: skip


def _print_harmonic(res: dict) -> None:
    """The scalar entries of a harmonic property (a row per frequency or wavelength)."""
    axis = "wavelengths" if "wavelengths" in res else "frequencies"
    values = np.asarray(res[axis])
    names = sorted({k.rsplit("_", 1)[0] for k, v in res.items()
                    if isinstance(v, float) and k.rsplit("_", 1)[-1].isdigit()})  # fmt: skip
    print("  " + f"{axis[:-1]:>12s} " + " ".join(f"{n:>16s}" for n in names))
    for i, x in enumerate(values):
        print("  " + f"{x:12.6g} " + " ".join(f"{res[f'{n}_{i + 1}']:16.6g}" for n in names))


def interface_options(text: str) -> dict:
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
        out["interfaces"] = interface_options(args.interfaces)
    return out or None


def homogenize_options(p) -> None:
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
        choices=("auto", "all", "solid", "matrix"),
        default="auto",
        help="the phases meshed: all but the voids (auto, default), all of them, phase 1 "
        "alone (solid) or phase 0 alone (matrix)",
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
    library_arguments(p)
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


def cmd_homogenize(args) -> int:
    from morphogen import analysis, io, pipeline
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

    materials = materials_from_config(material_spec(args))
    sample, grains = homogenization_sample(args, materials, plane=True)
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
                    print(matrix_text(value))
            constants = {n: v for n, v in res.items() if isinstance(v, float) and n != "residual"}
            print("  constants: " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
        elif key.partition(".")[0] in ("hydraulic_permeability", "acoustic"):
            unit = "the coordinates" if isinstance(sample, TriMesh) else "the voxels"
            print(f"{key} (lengths in the unit of {unit}, permeabilities in its square):")
            tensor = res.get("tensor", res.get("permeability_tensor"))
            print("  permeability tensor k (<v> = -k grad p / viscosity):")
            print(matrix_text(tensor))
            constants = {n: v for n, v in res.items() if isinstance(v, float) and len(n) > 3}
            print("  " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
        elif key.partition(".")[0] == "poroelastic":  # drained C and S, Biot, Gassmann
            print(f"{key} (Sigma = C E - b p; porosity change = b : E + p / N):")
            print_elastic(res["tensor"], res["compliance"])
            print("  tensor of Biot b:")
            print(matrix_text(res["biot"]))
            if "skempton" in res:
                print("  undrained stiffness:")
                print(matrix_text(res["undrained_stiffness"]))
                print("  tensor of Skempton B (p = -B : Sigma / 3):")
                print(matrix_text(res["skempton"]))
            constants = {n: v for n, v in res.items() if isinstance(v, float) and len(n) > 3}
            print("  constants: " + ", ".join(f"{n} {v:.6g}" for n, v in constants.items()))
        elif isinstance(res, dict) and "compliance" in res:  # C, S = C^-1, the constants
            print(f"{key}:")
            print_elastic(res["tensor"], res["compliance"])
            names = [f"E{i}" for i in (1, 2, 3)] + ["G23", "G31", "G12"]
            names += [f"nu{i}{j}" for i in (1, 2, 3) for j in (1, 2, 3) if i != j]
            print("engineering constants: " + ", ".join(f"{n} {res[n]:.6g}" for n in names))
        elif not isinstance(res, Apparent):
            print(f"{key}:")
            print(matrix_text(res["tensor"]))
    for prop, b in out["bounds"].items():
        print(f"bounds of {prop}: " + ", ".join(f"{k} {v:.6g}" for k, v in b.items()))
    return 0
