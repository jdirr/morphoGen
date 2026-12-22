"""``morphogen percolation``: the thresholds and exponents of a model."""

from __future__ import annotations

import argparse
import json

import numpy as np

from morphogen._utils import to_jsonable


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


def percolation_options(p) -> None:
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


def cmd_percolation(args) -> int:
    from morphogen.analysis.percolation import family_from_config, percolation_threshold
    from morphogen.config import load_config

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
