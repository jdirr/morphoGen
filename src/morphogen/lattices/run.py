"""Configuration files of lattice structures (``morphogen lattice``).

Example (a beam of hybrid cells in three-point bending, its radii optimized cell by cell)::

    lattice:
      cells: [12, 2, 4]
      cell_size: 5.0                    # mm: one width, or three
      families: [bcc, cubic]            # or mappings {cell, reinforcement, axis, curvature}
      radius: [0.4, 0.3]                # one per family
      gradients:                        # optional
        - {property: radius, along: x, values: [1.0, 1.4]}
      remove: {box: [[0, 0, 0], [5, 10, 5]]}   # optional: cells removed (or {i: [0, 1]})
      random: {cv: 0.05, seed: 1}       # optional: scattered radii (or low, high)
      perturb: {sigma: 0.02, seed: 2}   # optional: scattered nodes
      map: {cylindrical: {radius: 20}}  # optional: cylindrical, surface or coordinates
      trim: {shape: cylinder, radius: 9, axis: x}  # optional: box, cylinder, tube, sphere
      # several kinds of cells, in the place of families and radius (lattices.zones):
      # kinds:
      #   - {module: expanded_octahedron, orientation: regular, radius: [1.25, 0.71]}
      #   - {families: [bcc], radius: 0.5, name: around}
      # zones: {pattern: core, inner: [2, 2, 1], at: {z: max}}    # or layers, column, map
    material: Ti-6Al-4V                 # of the library (in units), or {young, poisson, density}
    units: MPa mm                       # the moduli in MPa, the lengths in mm
    analysis:
      conditions:
        - {type: pinned, where: {box: [[0, 0, 0], [0, 10, 0]]}}
        - {type: pinned, where: {box: [[60, 0, 0], [60, 10, 0]]}}
        - {type: force, where: {box: [[30, 0, 20], [30, 10, 20]]}, value: [0, 0, -100]}
      joints: penalized                 # none, rigid
      rule: angle                       # or a number c: ends of c r
      factor: 1.5                       # of the penalized ends: one, one per kind, or fitted
      fit: {shape: 96, on: modes}       # fitted: on the solid cell of each kind
      shear: cowper                     # none: Euler-Bernoulli
      solver: direct                    # cg, decomposition
      surrogate: {lower: 0.02, upper: 0.12, samples: 9}   # decomposition: surrogate cells
    optimization:                       # optional
      parameterization: cell            # global, family, graded (axes, degree)
      objective: compliance             # displacement (where, component, sense), mechanism
      density: 0.15                     # largest relative density (first order)
      bounds: [0.1, 1.0]                # mm: the radii
      method: mma                       # slsqp
      maxiter: 60
    homogenization: true                # optional: the stiffness of the periodic cell
    outputs:
      directory: out/lattice
      vtu: true                         # the struts and their results (ParaView)
      structure: true                   # structure.json (and optimized.json)
      beams_3mf: false                  # the struts as a 3MF beam lattice, lengths as in units
      figures: true                     # PNG figures

The types of conditions are those of :mod:`morphogen.lattices.conditions` (``fixed``
with ``components``, ``pinned``, ``displacement``, ``force`` and ``moment`` with
``value`` and ``per_node``, ``gravity``). Results: ``lattice.json`` (the settings, the
structure, the analysis, the optimization, the homogenization), ``results.vtu``,
``optimized.vtu``, ``history.csv`` (the iterations of the optimization), the structures
and the figures.
"""

from __future__ import annotations

import csv
import json
import logging
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.config import ConfigError, _check_keys, read_config_file

TOP = {
    "lattice",
    "material",
    "units",
    "analysis",
    "optimization",
    "homogenization",
    "outputs",
    "version",
    "threads",
}
LATTICE = {
    "cells",
    "cell_size",
    "families",
    "radius",
    "origin",
    "gradients",
    "remove",
    "random",
    "perturb",
    "map",
    "trim",
    "kinds",
    "zones",
}
ANALYSIS = {
    "conditions",
    "joints",
    "rule",
    "factor",
    "fraction",
    "fit",
    "shear",
    "solver",
    "surrogate",
}
OPTIMIZATION = {
    "parameterization",
    "families",
    "axes",
    "degree",
    "objective",
    "where",
    "component",
    "sense",
    "output",
    "output_component",
    "density",
    "bounds",
    "method",
    "maxiter",
    "tol",
    "move",
}
SURROGATE = {"lower", "upper", "samples", "sampling", "interpolation", "tolerance", "scale"}
FIT = {"shape", "on", "tol"}
OUTPUTS = {"directory", "vtu", "structure", "beams_3mf", "figures"}
SOLVERS = ("direct", "cg", "decomposition")


@dataclass
class LatticeConfig:
    """A validated configuration: the structure, its material, the analysis, the
    optimization and the homogenization, the outputs."""

    structure: object
    material: object
    units: str | None
    analysis: dict
    conditions: list
    optimization: dict | None
    homogenization: bool
    directory: Path
    outputs: dict
    source: dict = field(default_factory=dict)


def structure_from_config(sec: dict):
    """The lattice structure of a section ``lattice`` (see the module)."""
    from morphogen.lattices.structure import coordinates, cylindrical, lattice_structure, surface

    _check_keys("lattice", sec, LATTICE, {"cells"})
    if sec.get("kinds") is not None:
        from morphogen.lattices.zones import zoned_lattice

        if {"families", "radius"} & set(sec):
            raise ValueError("lattice.kinds: each with its families and radius")
        zones = sec.get("zones")
        if zones is None and len(sec["kinds"]) > 1:
            raise ValueError("lattice.zones: where the kinds of cells are")
        s = zoned_lattice(
            sec["cells"],
            sec.get("cell_size", 1.0),
            sec["kinds"],
            zones,
            origin=sec.get("origin", (0.0, 0.0, 0.0)),
            gradients=sec.get("gradients"),
        )
    elif sec.get("zones") is not None:
        raise ValueError("lattice.zones: with the kinds of cells")
    else:
        s = lattice_structure(
            sec["cells"],
            sec.get("cell_size", 1.0),
            sec.get("families", ("bcc",)),
            sec.get("radius", 0.1),
            origin=sec.get("origin", (0.0, 0.0, 0.0)),
            gradients=sec.get("gradients"),
        )
    if sec.get("remove") is not None:
        which = sec["remove"]
        if isinstance(which, dict) and "box" in which:
            which = np.asarray(which["box"], dtype=float)
        s = s.remove_cells(which)
    if sec.get("random") is not None:
        r = dict(sec["random"])
        _check_keys("lattice.random", r, {"low", "high", "cv", "families", "seed"})
        s = s.random_radii(
            r.get("low"), r.get("high"), cv=r.get("cv"), families=r.get("families"),
            seed=r.get("seed"),
        )  # fmt: skip
    if sec.get("perturb") is not None:
        p = dict(sec["perturb"])
        _check_keys("lattice.perturb", p, {"sigma", "hold", "seed"}, {"sigma"})
        s = s.perturbed(float(p["sigma"]), hold=p.get("hold", "boundary"), seed=p.get("seed"))
    if sec.get("map") is not None:
        m = dict(sec["map"])
        if len(m) != 1:
            raise ValueError("lattice.map: one of cylindrical, surface, coordinates")
        ((kind, spec),) = m.items()
        spec = dict(spec or {})
        if kind == "cylindrical":
            s = s.mapped(cylindrical(**spec))
        elif kind == "surface":
            s = s.mapped(surface(**spec))
        elif kind == "coordinates":
            s = s.mapped(coordinates(**spec))
        else:
            raise ValueError("lattice.map: one of cylindrical, surface, coordinates")
    if sec.get("trim") is not None:
        t = dict(sec["trim"])
        s = s.trimmed(t.pop("shape", "box"), **t)
    return s


def load_lattice_config(source, *, base_dir=None) -> LatticeConfig:
    """Validate a configuration (file path or mapping)."""
    from morphogen.lattices.conditions import loads_of
    from morphogen.lattices.joints import JOINTS
    from morphogen.lattices.optimization import METHODS, OBJECTIVES, PARAMETERIZATIONS

    if isinstance(source, (str, Path)):
        path = Path(source)
        data = read_config_file(path)
        base = path.parent if base_dir is None else Path(base_dir)
    else:
        data = dict(source)
        base = Path.cwd() if base_dir is None else Path(base_dir)
    _check_keys("configuration", data, TOP, {"lattice"})
    try:
        structure = structure_from_config(dict(data["lattice"] or {}))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"lattice: {exc}") from None
    analysis = dict(data.get("analysis") or {})
    _check_keys("analysis", analysis, ANALYSIS)
    if analysis.get("joints", "penalized") not in JOINTS:
        raise ConfigError(f"analysis.joints: one of {JOINTS}")
    if analysis.get("solver", "direct") not in SOLVERS:
        raise ConfigError(f"analysis.solver: one of {SOLVERS}")
    if analysis.get("surrogate") is not None:
        _check_keys("analysis.surrogate", dict(analysis["surrogate"]), SURROGATE,
                    {"lower", "upper"})  # fmt: skip
        if analysis.get("solver") != "decomposition":
            raise ConfigError("analysis.surrogate: with the solver decomposition")
        if len(structure.metadata.get("kinds", [0])) > 1:
            raise ConfigError("analysis.surrogate: a lattice of one kind of cells")
    _check_factor(analysis, structure)
    try:
        conditions = loads_of(analysis.get("conditions") or [])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"analysis.conditions: {exc}") from None
    opt = data.get("optimization")
    if opt is not None:
        opt = dict(opt)
        _check_keys("optimization", opt, OPTIMIZATION)
        if opt.get("parameterization", "cell") not in PARAMETERIZATIONS:
            raise ConfigError(f"optimization.parameterization: one of {PARAMETERIZATIONS}")
        if opt.get("objective", "compliance") not in OBJECTIVES:
            raise ConfigError(f"optimization.objective: one of {OBJECTIVES}")
        if opt.get("method", "mma") not in METHODS:
            raise ConfigError(f"optimization.method: one of {METHODS}")
        if not conditions:
            raise ConfigError("optimization: the analysis needs its conditions")
    out = dict(data.get("outputs") or {})
    _check_keys("outputs", out, OUTPUTS)
    directory = Path(out.get("directory", "morphogen_lattice"))
    if not directory.is_absolute():
        directory = base / directory
    return LatticeConfig(
        structure=structure,
        material=data.get("material"),
        units=data.get("units"),
        analysis=analysis,
        conditions=conditions,
        optimization=opt,
        homogenization=bool(data.get("homogenization", False)),
        directory=directory,
        outputs={
            "vtu": bool(out.get("vtu", True)),
            "structure": bool(out.get("structure", True)),
            "beams_3mf": bool(out.get("beams_3mf", False)),
            "figures": bool(out.get("figures", True)),
        },
        source=data,
    )


def _check_factor(analysis: dict, structure) -> None:
    """The ``factor`` of the joints (a number, one per kind of cells or ``fitted``) and the
    settings of their ``fit``."""
    factor = analysis.get("factor")
    if analysis.get("fit") is not None:
        _check_keys("analysis.fit", dict(analysis["fit"]), FIT)
        if factor != "fitted":
            raise ConfigError("analysis.fit: with the factor fitted")
    if factor is None or isinstance(factor, (int, float)):
        return
    if factor == "fitted":
        if analysis.get("joints", "penalized") != "penalized":
            raise ConfigError("analysis.factor: fitted, for penalized joints")
        return
    kinds = len(structure.metadata.get("kinds", [0]))
    if not isinstance(factor, (list, tuple)) or len(factor) != kinds:
        raise ConfigError(f"analysis.factor: a number, one per kind of cells ({kinds}) or fitted")


def _factors(cfg, analysis: dict, summary: dict) -> dict:
    """The analysis with the factor of each strut: that of its kind of cells, given or fitted
    on its solid cell (the fits are kept in the ``summary``)."""
    factor = analysis.get("factor")
    if factor is None or isinstance(factor, (int, float)):
        return analysis
    from morphogen.lattices.zones import strut_factors

    s = cfg.structure
    if factor == "fitted":
        from morphogen.lattices.jointfit import fit_kinds

        keys = ("shear", "rule", "fraction")
        options = {**{k: analysis[k] for k in keys if k in analysis}, **(analysis.get("fit") or {})}
        fits = fit_kinds(s, cfg.material, units=cfg.units, **options)
        names = s.metadata.get("kinds", ["cell"])
        summary["joints"] = [
            {"kind": name, **f.summary()} for name, f in zip(names, fits, strict=True)
        ]
        factor = [f.factor for f in fits]
    if len(factor) == 1:
        return {**analysis, "factor": float(factor[0])}
    return {**analysis, "factor": strut_factors(s, factor)}


def _beam_options(analysis: dict) -> dict:
    from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR

    factor = analysis.get("factor", PENALTY_FACTOR)
    return {
        "shear": analysis.get("shear", "cowper"),
        "joints": analysis.get("joints", "penalized"),
        "rule": analysis.get("rule", "angle"),
        "factor": factor if isinstance(factor, np.ndarray) else float(factor),
        "fraction": float(analysis.get("fraction", END_FRACTION)),
    }


def _surrogate(cfg: LatticeConfig, options: dict):
    from morphogen.lattices.reduced import train_surrogate

    spec = cfg.analysis.get("surrogate")
    if spec is None:
        return None
    spec = dict(spec)
    s = cfg.structure
    return train_surrogate(
        s.families,
        spec.pop("lower"),
        spec.pop("upper"),
        material=cfg.material,
        units=cfg.units,
        **options,
        **spec,
    )


def _unit_3mf(units) -> str:
    """The 3MF unit of the lengths of ``units``: millimeter when they name no length, and,
    with a warning, when 3MF does not have theirs."""
    from morphogen.io.printing import unit_3mf
    from morphogen.library import Units

    words = units if isinstance(units, dict) else str(units).split()
    try:
        name = Units.parse(units).name("length")  # m too when they name no length
        return unit_3mf(name if name != "m" or {"m", "SI", "length"} & set(words) else "mm")
    except ValueError as exc:
        logging.getLogger("morphogen").warning("outputs.beams_3mf: in millimeter (%s)", exc)
        return "millimeter"


def run_lattice(cfg: LatticeConfig, *, log=None, progress=None, figure=None) -> tuple[dict, Path]:
    """Run a configuration: the analysis of the structure, its optimization and the
    homogenization of its periodic cell; the results written in its directory. ``log(msg,
    *args)`` hears of each stage, ``progress(fraction, message)`` of its progress,
    ``figure(fig, name, title)`` keeps each Matplotlib figure (by default a PNG of the
    directory)."""
    from morphogen.lattices.analysis import BeamModel, effective_stiffness
    from morphogen.lattices.decomposition import decompose
    from morphogen.lattices.optimization import RadiusOptimization

    say = log or (lambda *a: None)
    step = progress or (lambda *a: None)
    out = cfg.directory
    out.mkdir(parents=True, exist_ok=True)
    s = cfg.structure
    summary: dict = {"structure": s.summary(), "settings": to_jsonable(cfg.source)}
    if cfg.analysis.get("factor") == "fitted":
        say("fitting the joints on the solid cells")
        step(0.02, "fitting the joints on the solid cells")
    options = _beam_options(_factors(cfg, cfg.analysis, summary))
    if cfg.outputs["structure"]:
        s.save(out / "structure.json")
    if cfg.outputs["beams_3mf"]:
        s.write_3mf(out / "structure.3mf", unit=_unit_3mf(cfg.units))
    solver = cfg.analysis.get("solver", "direct")
    if solver == "decomposition" and cfg.analysis.get("surrogate") is not None:
        step(0.05, "training the surrogate of the cells")
    surrogate = _surrogate(cfg, options) if solver == "decomposition" else None
    if surrogate is not None:
        summary["surrogate"] = surrogate.summary()
    result = None
    if cfg.conditions:
        t0 = time.perf_counter()
        say("analysis of %d struts (%s)", s.n_struts, solver)
        step(0.1, f"analysis of {s.n_struts} struts")
        if solver == "decomposition":
            d = decompose(s, cfg.material, units=cfg.units, conditions=cfg.conditions, **options)
            res = d.solve(cfg.conditions, surrogate=surrogate)
            summary["analysis"] = res.summary()
        else:
            model = BeamModel.from_structure(s, cfg.material, units=cfg.units, **options)
            result = model.solve(cfg.conditions, solver=solver)
            summary["analysis"] = result.summary()
            if cfg.outputs["vtu"]:
                result.write_vtu(out / "results.vtu")
        summary["analysis"]["seconds"] = time.perf_counter() - t0
    if cfg.optimization is not None:
        opt = dict(cfg.optimization)
        run = {k: opt.pop(k) for k in ("method", "maxiter", "tol", "move") if k in opt}
        if "bounds" in opt:
            opt["bounds"] = tuple(float(v) for v in opt["bounds"])
        say("optimization of the radii (%s)", opt.get("parameterization", "cell"))
        problem = RadiusOptimization(
            s,
            cfg.conditions,
            cfg.material,
            units=cfg.units,
            solver="decomposition" if solver == "decomposition" else "frame",
            surrogate=surrogate,
            **options,
            **opt,
        )

        total = int(run.get("maxiter", 50))

        def iterated(iteration, ev):
            say("iteration %d: objective %.6g, density %.4f", iteration, ev.objective,
                ev.density)  # fmt: skip
            step(0.2 + 0.7 * min(iteration / max(total, 1), 1.0),
                 f"iteration {iteration}: objective {ev.objective:.6g}")  # fmt: skip

        best = problem.run(callback=iterated, **run)
        summary["optimization"] = best.summary()
        summary["optimization"]["variables"] = problem.parameters.size
        with (out / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, ["iteration", "objective", "density", "change"])
            writer.writeheader()
            writer.writerows(best.history)
        if cfg.outputs["structure"]:
            best.structure.save(out / "optimized.json")
        if cfg.outputs["vtu"] and solver != "decomposition":
            model = BeamModel.from_structure(best.structure, cfg.material, units=cfg.units,
                                             **options)  # fmt: skip
            model.solve(cfg.conditions).write_vtu(out / "optimized.vtu")
        if cfg.outputs["figures"]:
            _figures(out, best, result, figure)
    elif cfg.outputs["figures"] and result is not None:
        _figures(out, None, result, figure)
    if cfg.homogenization:
        say("homogenization of the periodic cell")
        step(0.92, "homogenization of the periodic cell")
        try:
            h = effective_stiffness(s, cfg.material, units=cfg.units, **options)
            modes = h.modes()
            summary["homogenization"] = {
                "stiffness": h.stiffness.tolist(),
                "engineering_constants": h.engineering_constants(),
                "relative_density_first_order": h.strut_volume / h.volume,
                "modes": modes.summary(),
                "affine": {
                    "stiffness": h.affine.tolist(),
                    "ratios": [float(v) for v in modes.ratios(h.affine)],
                },
            }
        except ValueError as exc:
            summary["homogenization"] = {"error": str(exc)}
    (out / "lattice.json").write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return summary, out


def _figures(out: Path, best, result, figure=None) -> None:
    """The figures of the structure (its stresses) and of the optimization, kept by
    ``figure(fig, name, title)`` (by default PNG files of ``out``)."""
    try:
        from matplotlib.figure import Figure
    except ImportError:
        return

    def keep(fig, name, title):
        if figure is not None:
            figure(fig, name, title)
        else:
            fig.savefig(out / f"{name}.png", dpi=150)

    if result is not None:
        ax = result.plot()
        keep(ax.figure, "stress", "the deformed struts, coloured by their von Mises stress")
    if best is not None:
        ax = best.structure.plot(color="radius")
        keep(ax.figure, "optimized", "the optimized struts, coloured by their radius")
        fig = Figure(figsize=(8, 3), layout="constrained")
        axes = fig.subplots(1, 2)
        it = [h["iteration"] for h in best.history]
        axes[0].plot(it, [h["objective"] for h in best.history], marker="o", ms=3)
        axes[0].set(xlabel="iteration", ylabel="objective")
        axes[1].plot(it, [h["density"] for h in best.history], marker="o", ms=3)
        axes[1].set(xlabel="iteration", ylabel="relative density")
        keep(fig, "history", "the objective and the relative density, iteration by iteration")
