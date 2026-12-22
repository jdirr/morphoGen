"""``morphogen kirigami``: sheets with cuts written in one line."""

from __future__ import annotations

import json
from pathlib import Path

from morphogen._utils import to_jsonable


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


def kirigami_options(p) -> None:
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
