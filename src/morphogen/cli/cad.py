"""``morphogen cad``: CAD files as the envelope of a part."""

from __future__ import annotations

import json
import sys
from pathlib import Path

from morphogen._utils import to_jsonable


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
    from morphogen import io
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


def cad_options(p) -> None:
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
