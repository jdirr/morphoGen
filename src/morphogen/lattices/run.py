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
    material: Ti-6Al-4V                 # of the library (in units), or {young, poisson, density}
    units: MPa mm                       # the moduli in MPa, the lengths in mm
    analysis:
      conditions:
        - {type: pinned, where: {box: [[0, 0, 0], [0, 10, 0]]}}
        - {type: pinned, where: {box: [[60, 0, 0], [60, 10, 0]]}}
        - {type: force, where: {box: [[30, 0, 20], [30, 10, 20]]}, value: [0, 0, -100]}
      joints: penalized                 # none, rigid
      rule: angle                       # or a number c: ends of c r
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
      beams_3mf: false                  # the struts as a 3MF beam lattice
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
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.config import ConfigError
from morphogen.config._checks import (
    _check_keys,
    _file,
    _floats,
    _mapping,
    _numbers,
    _positive_float,
)
from morphogen.config._files import _read_source
from morphogen.units import known_unit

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
}
ANALYSIS = {
    "conditions",
    "joints",
    "rule",
    "factor",
    "fraction",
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
    from morphogen.lattices.analysis import BeamModel, shear_coefficients, strut_materials
    from morphogen.lattices.conditions import loads_of
    from morphogen.lattices.joints import JOINTS
    from morphogen.lattices.optimization import (
        METHODS,
        OBJECTIVES,
        PARAMETERIZATIONS,
        RadiusOptimization,
    )
    from morphogen.library.units import Units

    data, base = _read_source(source, base_dir, "lattice")
    _check_keys("configuration", data, TOP, {"lattice"})
    try:
        structure = structure_from_config(dict(data["lattice"] or {}))
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"lattice: {exc}") from None
    material, units = data.get("material"), data.get("units")
    try:
        Units.parse(units)
        strut_materials(structure.material, structure.materials, material, units)
    except (TypeError, ValueError, KeyError) as exc:
        raise ConfigError(f"material, units: {exc}") from None
    analysis = _mapping("analysis", data.get("analysis"))
    _check_keys("analysis", analysis, ANALYSIS)
    _numbers("analysis", analysis, BeamModel.from_structure)
    try:
        shear_coefficients(analysis.get("shear", "cowper"), 0.3)
    except ValueError as exc:
        raise ConfigError(f"analysis.{exc}") from None
    if analysis.get("joints", "penalized") not in JOINTS:
        raise ConfigError(f"analysis.joints: one of {JOINTS}")
    if analysis.get("solver", "direct") not in SOLVERS:
        raise ConfigError(f"analysis.solver: one of {SOLVERS}")
    if analysis.get("surrogate") is not None:
        _check_keys("analysis.surrogate", analysis["surrogate"], SURROGATE,
                    {"lower", "upper"})  # fmt: skip
        if analysis.get("solver") != "decomposition":
            raise ConfigError("analysis.surrogate: with the solver decomposition")
    try:
        conditions = loads_of(analysis.get("conditions") or [])
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"analysis.conditions: {exc}") from None
    opt = data.get("optimization")
    if opt is not None:
        opt = _mapping("optimization", opt)
        _check_keys("optimization", opt, OPTIMIZATION)
        if opt.get("parameterization", "cell") not in PARAMETERIZATIONS:
            raise ConfigError(f"optimization.parameterization: one of {PARAMETERIZATIONS}")
        if opt.get("objective", "compliance") not in OBJECTIVES:
            raise ConfigError(f"optimization.objective: one of {OBJECTIVES}")
        if opt.get("method", "mma") not in METHODS:
            raise ConfigError(f"optimization.method: one of {METHODS}")
        if not conditions:
            raise ConfigError("optimization: the analysis needs its conditions")
        _numbers("optimization", opt, RadiusOptimization)
        _numbers("optimization", opt, RadiusOptimization.run)
        _positive_float("optimization.density", opt.get("density"), optional=True)
        if opt.get("bounds") is not None:
            bounds = _floats("optimization.bounds", opt["bounds"])
            if len(bounds) != 2 or not 0 < bounds[0] < bounds[1]:
                raise ConfigError("optimization.bounds: 0 < lower < upper radii")
    out = _mapping("outputs", data.get("outputs"))
    _check_keys("outputs", out, OUTPUTS)
    directory = _file("outputs.directory", out.get("directory", "morphogen_lattice"), base)
    return LatticeConfig(
        structure=structure,
        material=material,
        units=units,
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


def _unit_3mf(units, say) -> str:
    """The unit of the struts in a 3MF file: that of the lengths in ``units``, millimetres
    when they name none (``MPa`` alone, whose forces are in newtons) and for one that the
    format does not have, ``say`` told."""
    from morphogen.io.printing import UNITS_3MF
    from morphogen.library.units import SYSTEMS, Units

    if isinstance(units, str):
        named = units.strip() in SYSTEMS or any(known_unit(word) for word in units.split())
    else:
        named = units is not None and (isinstance(units, Units) or "length" in units)
    if not named:
        return "millimeter"
    length = Units.parse(units).name("length")
    unit = known_unit(length, UNITS_3MF)
    if unit is None:
        say("structure.3mf: the format has no %s, the numbers are written as millimetres", length)
    return unit or "millimeter"


def _beam_options(analysis: dict) -> dict:
    from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR

    return {
        "shear": analysis.get("shear", "cowper"),
        "joints": analysis.get("joints", "penalized"),
        "rule": analysis.get("rule", "angle"),
        "factor": float(analysis.get("factor", PENALTY_FACTOR)),
        "fraction": float(analysis.get("fraction", END_FRACTION)),
    }


def _surrogate(cfg: LatticeConfig):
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
        **{k: v for k, v in _beam_options(cfg.analysis).items()},
        **spec,
    )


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
    options = _beam_options(cfg.analysis)
    summary: dict = {"structure": s.summary(), "settings": to_jsonable(cfg.source)}
    if cfg.outputs["structure"]:
        s.save(out / "structure.json")
    if cfg.outputs["beams_3mf"]:
        s.write_3mf(out / "structure.3mf", unit=_unit_3mf(cfg.units, say))
    solver = cfg.analysis.get("solver", "direct")
    if solver == "decomposition" and cfg.analysis.get("surrogate") is not None:
        step(0.05, "training the surrogate of the cells")
    surrogate = _surrogate(cfg) if solver == "decomposition" else None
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
        if opt.get("bounds") is not None:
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
            summary["homogenization"] = {
                "stiffness": h.stiffness.tolist(),
                "engineering_constants": h.engineering_constants(),
                "relative_density_first_order": h.strut_volume / h.volume,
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
