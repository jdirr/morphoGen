"""``morphogen printability``: a part against the limits of additive manufacturing."""

from __future__ import annotations

import json
from pathlib import Path

from morphogen._utils import to_jsonable
from morphogen.cli.samples import realization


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


def printability_options(p) -> None:
    p.add_argument(
        "file",
        nargs="?",
        help="configuration (a realization of it), geometry (.json) of a realization, or "
        "voxel image",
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
    p.add_argument("--solid", type=int, action="append", metavar="PHASE",
                   help="phase printed (repeatable; default 1, or all the wires of a strand or "
                   "a rope)")  # fmt: skip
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


def cmd_printability(args) -> int:
    """The printability of a part by an additive manufacturing process: the findings of
    its checks, its report and the map of its faults; the part made printable and written
    as STL or 3MF (its surface, or its struts as beams); its toolpath as 3MF. ``--list``:
    the processes and their limits; ``--literature``: the limits of the process against the
    peer-reviewed literature. The exit code is 1 for a part that is not printable with
    ``--strict``."""
    from morphogen import io, printing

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
        part, _ = realization(path, args.seed, args.realization)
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
    target, solid = (part, args.solid) if fixed is None else (fixed, None)
    if args.output:
        out = printing.write_part(target, args.output, beams=args.beams, unit=report.unit,
                                  voxel_size=args.voxel_size, solid=solid)  # fmt: skip
        written.extend(out if isinstance(out, list) else [out])
    if args.toolpath:
        from morphogen.printing.toolpaths import toolpath

        path_ = toolpath(target, report.process, unit=report.unit, solid=solid)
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
