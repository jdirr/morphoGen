"""Studies run from a file: ``laser``, ``lattice``, ``structure`` and ``verify``."""

from __future__ import annotations

import json
import logging
from pathlib import Path

from morphogen._utils import to_jsonable

log = logging.getLogger("morphogen")


def laser_options(p) -> None:
    p.add_argument("config", help="configuration file with a 'laser_sheet' section")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="seed of the optimization")
    p.add_argument("--evaluations", type=int, help="evaluations of the optimization")
    p.add_argument("--no-optimization", action="store_true", help="evaluate the designs only")
    p.add_argument("--threads", type=int, help="number of threads")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_laser)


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
    if args.threads is not None:
        cfg.threads = args.threads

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


def lattice_options(p) -> None:
    p.add_argument("config", help="configuration file with a 'lattice' section")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--iterations", type=int, help="iterations of the optimization")
    p.add_argument("--no-optimization", action="store_true", help="analyse the structure only")
    p.add_argument("--threads", type=int, help="number of threads")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_lattice)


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
    if args.threads is not None:
        cfg.threads = args.threads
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


def structure_options(p) -> None:
    p.add_argument("config", help="configuration file with a 'structure' section")
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--threads", type=int, help="number of threads")
    p.add_argument("--json", action="store_true", help="print the summary as JSON")
    p.set_defaults(func=cmd_structure)


def cmd_structure(args) -> int:
    """The static analysis of a part read from its CAD file, with the homogenized behaviour
    of an architecture, from a configuration file (a section ``structure``)."""
    from morphogen.structures.run import load_structure_config, run_structure

    cfg = load_structure_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.threads is not None:
        cfg.threads = args.threads
    summary, outdir = run_structure(cfg, log=log.info)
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
    if "fill" in summary:
        f = summary["fill"]
        print(f"filled part: fraction {f['fraction']:.4f} of the volume, files "
              f"{', '.join(f['files'].values())}")  # fmt: skip
    return 0


def verify_options(p) -> None:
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
