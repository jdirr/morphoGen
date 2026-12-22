"""``morphogen calculix``: decks of CalculiX."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable


def calculix_options(p) -> None:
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
