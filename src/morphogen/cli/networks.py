"""``morphogen frame-stiffness``: the stiffness of a network of struts."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.cli.samples import realization
from morphogen.cli.text import print_elastic

#: The theories of the beams of ``morphogen frame-stiffness``
BEAM_THEORIES = ("euler-bernoulli", "timoshenko")


def frame_stiffness_options(p) -> None:
    from morphogen.homogenization.networks import LAWS as NETWORK_LAWS
    from morphogen.homogenization.networks import MODES as NETWORK_MODES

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
        type=lambda name: name.replace("_", "-"),  # written euler_bernoulli in the interface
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
    micro, cfg = realization(Path(args.file), args.seed, args.realization)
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
    print_elastic(out["stiffness"], out["compliance"], units)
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
