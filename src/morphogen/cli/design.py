"""Designs: ``optimize`` (cells and parts) and ``fit-rule`` (automata for a target)."""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable, write_yaml
from morphogen.cli.text import print_elastic

log = logging.getLogger("morphogen")


def fit_rule_options(p) -> None:
    from morphogen.automata.tilings import LATTICES

    p.add_argument("image", help="phase image (phase 1: state 1); one voxel per cell")
    p.add_argument("--array", help="array name in multi-array image files")
    p.add_argument(
        "--neighbourhood",
        default="moore",
        choices=("von_neumann", "moore", "edges", "euclidean"),
        help="neighbourhood of the automaton",
    )
    p.add_argument("--steps", type=int, default=15, help="updates from the initial noise")
    p.add_argument(
        "--initial-fraction", type=float, help="density of the initial noise (default: searched)"
    )
    p.add_argument("--lattice", type=int, help="cells per edge of the trial lattices")
    p.add_argument(
        "--tiling",
        default="square",
        choices=LATTICES,
        help="cells of the automaton: square (the grid), triangular, hexagonal, penrose, "
        "ammann_beenker (prisms in 3-D), bcc, fcc or icosahedral (3-D); quasi-periodic "
        "tilings run on free patches and their configurations on non-periodic domains",
    )
    p.add_argument("--population", type=int, default=24, help="rules per generation")
    p.add_argument("--generations", type=int, default=15, help="generations of the search")
    p.add_argument("--seed", type=int, default=0, help="seed of the search")
    p.add_argument("-o", "--output", help="write a configuration of the fitted automaton")
    p.add_argument("--json", action="store_true", help="JSON output")
    p.set_defaults(func=cmd_fit_rule)


def cmd_fit_rule(args) -> int:
    """Cellular-automaton rule whose structures match the morphology of an image, on the
    square grid or on the cells of another tiling (``--tiling``)."""
    from morphogen import io
    from morphogen.automata.tilings import PLANAR, QUASIPERIODIC
    from morphogen.design.search import fit_rule

    image = io.load_image(args.image, name=args.array)
    if image.data.dtype.kind == "f":
        raise ValueError("fit-rule needs a phase image (not partial volumes)")
    planar = image.shape[2] == 1
    if planar and args.tiling not in PLANAR:
        raise ValueError(f"--tiling {args.tiling}: three-dimensional images only")
    n = args.lattice or (64 if planar else 24)
    shape = (n, n, 1) if planar else (n, n, n)

    def progress(generation, genome, cost):
        log.info("generation %d: cost %.4g", generation, cost)

    fit = fit_rule(
        image,
        neighbourhood=args.neighbourhood,
        dims=2 if planar else 3,
        lattice=args.tiling,
        shape=shape,
        steps=args.steps,
        initial_fraction=args.initial_fraction,
        population=args.population,
        generations=args.generations,
        rng=np.random.default_rng(args.seed),
        callback=progress,
    )
    names = ["volume_fraction", "interface_density"] + [
        f"correlation_{h}" for h in range(1, len(fit.target) - 1)
    ]
    out = {
        "rule": fit.rule,
        "tiling": args.tiling,
        "initial_fraction": fit.initial_fraction,
        "cost": fit.cost,
        "evaluations": fit.evaluations,
        "target": dict(zip(names, fit.target.tolist(), strict=True)),
        "fitted": dict(zip(names, fit.descriptors.tolist(), strict=True)),
    }
    if args.output:
        h = float(np.mean(image.spacing[:2] if planar else image.spacing))
        lengths = [float(v) for v in np.asarray(image.shape) * np.asarray(image.spacing)]
        config = {
            "model": {
                "type": "cellular_automaton",
                "rule": fit.rule,
                "neighbourhood": args.neighbourhood,
                "steps": args.steps,
                "initial_fraction": round(fit.initial_fraction, 4),
                "cell_size": h,
                "dimension": 2 if planar else 3,
            },
            "domain": {"size": lengths, "periodic": args.tiling not in QUASIPERIODIC},
            "seed": 1,
            "voxels": {"shape": list(image.shape)},
            "outputs": {"directory": "out/fitted_rule", "name": "automaton", "image": ["vti"]},
            "analysis": ["volume_fraction", "specific_surface", "connectivity"],
        }
        if args.tiling != "square":
            config["model"]["lattice"] = args.tiling
        Path(args.output).write_text(
            f"# Cellular automaton fitted to {Path(args.image).name} (morphogen fit-rule)\n"
            + write_yaml(config),
            encoding="utf-8",
        )
        out["config"] = str(args.output)
    if args.json:
        print(json.dumps(to_jsonable(out), indent=2))
    else:
        on = f", {args.tiling} tiling" if args.tiling != "square" else ""
        print(f"rule: {fit.rule}  (initial fraction {fit.initial_fraction:.3f}{on})")
        print(f"cost: {fit.cost:.4g} after {fit.evaluations} evaluations")
        print(f"{'descriptor':>18s} {'target':>9s} {'fitted':>9s}")
        for name in names:
            print(f"{name:>18s} {out['target'][name]:9.4f} {out['fitted'][name]:9.4f}")
        if args.output:
            print(f"configuration written to {args.output}")
    return 0


def cmd_fracture_design(args) -> int:
    """The fracture design of a periodic cell of the plane from a configuration file (a
    section ``fracture_design``)."""
    from morphogen.optimization.fracture import load_fracture_config, run_fracture_design

    cfg = load_fracture_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.threads is not None:
        cfg.threads = args.threads
    if args.seed is not None:
        cfg.seed = args.seed

    def progress(iteration, record):
        log.info(
            "iteration %d: loss %.6g, volume %.4f, beta %.3g, change %.3g", iteration,
            record["loss"], record["volume"], record["beta"], record["change"],
        )  # fmt: skip

    design, rose, motifs, outdir = run_fracture_design(cfg, callback=progress)
    summary = design.summary()
    print(f"results written to {outdir}")
    print(
        f"{design.iterations} iterations, {design.time_s:.1f} s; solid fraction "
        f"{summary['solid_fraction']:.4f} (black and white: {summary['binary_fraction']:.4f}, "
        f"grey {summary['gray_fraction']:.3f}), final loss {summary['final_loss']:.6g}"
    )
    if rose is not None:
        cert = rose.summary()
        print(f"in {len(rose.directions)} directions (per unit area of solid):")
        for q in ("modulus", "peak", "work"):
            c = cert[q]
            print(
                f"{q:>10s}: mean {c['mean']:.6g}, worst direction {c['worst_direction']:g} deg "
                f"({c['worst_mean']:.6g}), CVaR 0.5 {c['cvar50']:.6g}, D {c['D']:.3f}, swing "
                f"{c['swing']:.3f}"
            )
    if motifs is not None:
        d = motifs["descriptors"]
        print(
            f"nearest motif: {motifs['motif']}; {d['pores']:g} pores per cell, "
            f"{d['neighbours']:.2f} neighbours, mu2 {d['mu2']:.2f}, walls CV {d['wall_cv']:.2f}, "
            f"anisotropy {d['anisotropy']:.2f}"
        )
    return 0


def optimize_options(p) -> None:
    p.add_argument(
        "config", help="configuration file with an 'optimization' or 'fracture_design' section"
    )
    p.add_argument("-o", "--output", help="output directory (overrides outputs.directory)")
    p.add_argument("--seed", type=int, help="seed (random initial designs)")
    p.add_argument("--threads", type=int, help="number of threads")
    p.set_defaults(func=cmd_optimize)


def cmd_optimize(args) -> int:
    """Topology optimization of a periodic cell from a configuration file."""
    from morphogen.config import file_kind, read_config_file
    from morphogen.optimization.run import load_optimization_config, run_optimization

    if file_kind(read_config_file(args.config)) == "fracture_design":
        return cmd_fracture_design(args)
    cfg = load_optimization_config(args.config)
    if args.output is not None:
        cfg.directory = Path(args.output)
    if args.threads is not None:
        cfg.threads = args.threads
    if args.seed is not None:
        cfg.seed = args.seed

    def progress(iteration, density, objective):
        log.info(
            "iteration %d: objective %.6g, volume %.4f", iteration, objective, float(density.mean())
        )

    design, outdir = run_optimization(cfg, callback=progress)
    props = design.properties()
    print(f"results written to {outdir}")
    state = "converged" if design.converged else "not converged"
    print(
        f"{design.iterations} iterations ({state}), {design.time_s:.1f} s; volume fraction "
        f"{design.volume_fraction:.4f} (thresholded design: {design.binary_fraction:.4f})"
    )
    units = getattr(design, "units", None)  # a design of units: those kept, whole
    if units is not None:
        print(f"the {units.noun} kept: {int(design.kept.sum())} of {units.n}")
    refined = design.check.get("properties", {})
    if refined:
        print(f"{'':>16s}  {'design grid':>12s}  {design.check['refinement']} x finer")
    for key, value in props.items():
        line = f"{key:>16s}: {value:12.6g}"
        if key in refined:
            line += f"  {refined[key]:12.6g}"
        print(line)
    tensor = design.binary_tensor
    if np.shape(tensor) == (6, 6) and np.all(np.isfinite(tensor)):  # an elastic design
        print("thresholded design:", end=" ")
        try:
            print_elastic(tensor, units=("of the material", "its inverse"))
        except np.linalg.LinAlgError:
            print("a singular stiffness (no compliance)")
    if design.hinges and units is None:  # the units conduct by their coverage, not voxels
        print(
            f"warning: {design.hinges} blocks of voxels touch only along an edge or at a "
            "corner (hinges): check the constants on the finer grid, or use a larger "
            "filter radius or a softer projection"
        )
    return 0
