"""Configuration files of laser-architectured sheets (``morphogen laser``).

Example (the reference case of Wang 2022, thesis ch. 5, and its optimization)::

    laser_sheet:
      material: annealed_ms1500        # aisi430, dp1180, or a mapping (preset + changes)
      treatment: hardening             # carburizing, nitriding, alloying
      configuration: symmetric         # single: the upper face only
      layers: 4                        # through the thickness
      laser:
        beam: {power: 150, speed: 10, radius: 0.5, absorptivity: 0.55}
        bottom: {power: 100, speed: 10, radius: 0.6, absorptivity: 0.55, profile: tophat}
        pause: 30                      # s between tracks
      specimen: {kind: dogbone, length: 30, width: 5, thickness: 1.0}
      element: 0.5                     # mm
      pattern: {kind: corrugated, count: 1, amplitude: 1.0, period: 15}
      loading: {kind: tension}         # or {kind: bending, span: 30, deflection: 1.0}
      directions: [0, 45, 90]          # optional: a specimen per direction (anisotropy)
      compare:                         # reference patterns, evaluated too
        base: {kind: none}
        straight: {kind: straight, count: 1}
    optimization:                      # optional
      method: bayesian                 # grid, nelder_mead, differential_evolution, genetic
      evaluations: 30
      objective: strength_ductility    # energy, uniform_elongation, tensile_strength...
      parameters: {pattern.amplitude: [0.0, 2.5], pattern.period: [6.0, 30.0]}
      constraints: {yield_strength: [400, null]}
      check_element: 0.25              # the best design again on a finer mesh
    cellular:                          # optional: a cellular design (laser.cells)
      phases: wang                     # ferrite and martensite of Wang et al. 2023
      size: 0.5                        # mm, the cells
      objective: ductility             # energy, tensile_strength, strength_ductility
      constraints: {tensile_strength: [700, null]}
      start: {amplitude: 1.5, period: 10}  # a track drawn by a spot of min_width cells
      method: exchange                 # swap (BESO), hca, topology
      symmetry: [point]
      period: 10                       # mm: the cells change by periods
      min_width: 2                     # cells: the spot (null: tracks of any width)
      fracture_radius: 1.5             # mm: the mean strain that breaks (null: that of a point)
      iterations: 40
      realize: true                    # its tracks treated by the process above
    seed: 1
    outputs:
      directory: out/laser
      figures: true                    # PNG figures (matplotlib)
      fields: [vti]                    # hardness and peak temperature maps
      gcode: true                      # the laser path of the best design

Results: ``laser.json`` (the settings, the measures of each design: the pattern, the
references, the optimum and its check), ``curves.csv`` (the engineering curves),
``history.csv`` (the evaluations of the optimization), ``path.gcode`` and
``path.csv`` (the tracks), ``fields.vti`` (hardness, treated share and peak temperature
of the sheet, a pixel per 0.05 mm, a layer per slice) and the figures; with a cellular
design, ``cells.csv`` (its history), ``cells_design.csv`` (the phase of each cell, a
row per row of cells), ``cells_path.gcode`` (its tracks) and ``cells.png``; the measures
of its tracks treated by the process are the design ``cellular`` of ``laser.json``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._utils import as_limit, to_jsonable
from morphogen.config import ConfigError
from morphogen.config._checks import (
    _array,
    _check_keys,
    _float,
    _folder,
    _integer,
    _items,
    _limit,
    _list_of,
    _mapping,
    _numbers,
    _optional,
    _seed,
    _switch,
    _threads,
    _values,
)
from morphogen.config._files import _read_source
from morphogen.laser.design import (
    METHOD_OPTIONS,
    METHODS,
    OBJECTIVES,
    Parameter,
    SheetCase,
    _Problem,
    optimize,
)
from morphogen.laser.heat import Beam
from morphogen.laser.materials import SheetMaterial
from morphogen.laser.patterns import check_pattern
from morphogen.laser.specimen import Specimen
from morphogen.settings import set_num_threads

SECTION = {
    "directions",
    "material",
    "treatment",
    "alloying",
    "configuration",
    "layers",
    "laser",
    "specimen",
    "element",
    "pattern",
    "compare",
    "loading",
    "ambient",
}
OPTIMIZATION = {
    "method",
    "evaluations",
    "objective",
    "parameters",
    "constraints",
    "target",
    "initial",
    "levels",
    "penalty",
    "check_element",
    "options",
}
OUTPUTS = {"directory", "figures", "fields", "gcode", "resolution"}
CELLULAR = {
    "case",
    "phases",
    "critical",
    "size",
    "element",
    "objective",
    "constraints",
    "start",
    "method",
    "budget",
    "symmetry",
    "period",
    "min_width",
    "candidates",
    "iterations",
    "patience",
    "realize",
    "fracture_radius",
}
CELL_METHODS = ("exchange", "swap", "hca", "topology")
#: The start of a cellular design: its tracks, or those of a corrugation
CELL_START = {"tracks", "amplitude", "period", "count"}


@dataclass
class LaserConfig:
    """A validated configuration: the case, the references, the optimization."""

    case: SheetCase
    compare: dict
    optimization: dict | None
    seed: int
    cellular: dict | None
    directory: Path
    figures: bool
    fields: list
    gcode: bool
    resolution: float
    source: dict = field(default_factory=dict)
    #: The number of threads (None: that of the program)
    threads: int | None = None


def load_laser_config(source, *, base_dir=None) -> LaserConfig:
    """Validate a configuration (file path or mapping)."""
    data, base = _read_source(source, base_dir, "laser_sheet")
    if "laser_sheet" in data:  # (left empty: a case of the defaults alone)
        data["laser_sheet"] = _mapping("laser_sheet", data["laser_sheet"])
    _check_keys(
        "configuration",
        data,
        {"laser_sheet", "optimization", "cellular", "seed", "outputs", "version", "threads"},
        {"laser_sheet"},
    )
    sec = _mapping("laser_sheet", data["laser_sheet"])
    _check_keys("laser_sheet", sec, SECTION)
    try:
        case = case_from_config(sec)
        case.laser_treatment()  # (made, not applied: its kind, its alloying)
    except ConfigError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"laser_sheet: {exc}") from None
    compare = {str(k): v for k, v in _mapping("laser_sheet.compare", sec.get("compare")).items()}
    for name, pat in compare.items():
        try:
            compare[name] = check_pattern(pat)
        except ValueError as exc:
            raise ConfigError(f"laser_sheet.compare.{name}: {exc}") from None
    opt = _optional("optimization", data.get("optimization"))
    if opt is not None:
        opt = _checked_optimization(opt, case)
    cel = _optional("cellular", data.get("cellular"))
    if cel is not None:
        cel = _checked_cellular(cel, case)
    seed = _seed(data) or 0
    out = _mapping("outputs", data.get("outputs"))
    _check_keys("outputs", out, OUTPUTS)
    directory = _folder(out, "morphogen_laser", base)
    return LaserConfig(
        case=case,
        compare=compare,
        optimization=opt,
        seed=seed,
        cellular=cel,
        directory=directory,
        figures=_switch("outputs.figures", out, True),
        fields=_list_of("outputs.fields", out.get("fields"), ("vti", "vtk", "npz"), "vti"),
        gcode=_switch("outputs.gcode", out, True),
        resolution=_float("outputs.resolution", out.get("resolution", 0.05)),
        source=data,
        threads=_threads(data),
    )


def _checked_optimization(opt: dict, case: SheetCase) -> dict:
    """The section ``optimization``, its numbers read: its parameters are those of the case, its
    bounds those of measures (what the optimization would find after the first evaluations)."""
    _check_keys("optimization", opt, OPTIMIZATION, {"parameters"})
    method = opt.get("method", "bayesian")
    if method not in METHODS:
        raise ConfigError(f"optimization.method: one of {METHODS}")
    if opt.get("objective", "strength_ductility") not in OBJECTIVES:
        raise ConfigError(f"optimization.objective: one of {OBJECTIVES}")
    if not isinstance(opt["parameters"], dict) or not opt["parameters"]:
        raise ConfigError("optimization.parameters: a mapping of names to [low, high]")
    # a design inside all the ranges, where no value is whole by chance; one alone may not hold
    # beside the values of the case: it is looked for once they do not hold together
    inside = {}
    for name, bounds in opt["parameters"].items():
        try:
            inside[name] = Parameter.from_config(name, bounds).value(0.382)
        except ValueError as exc:
            raise ConfigError(f"optimization.parameters.{name}: {exc}") from None
    error = _refusal(case, inside)
    if error is not None:
        alone = ((f".{name}", _refusal(case, {name: value})) for name, value in inside.items())
        name, error = next((found for found in alone if found[1] is not None), ("", error))
        raise ConfigError(f"optimization.parameters{name}: {error}")
    opt["options"] = options = _values(_mapping("optimization.options", opt.get("options")))
    for key in ("levels", "initial", "penalty"):  # (of `optimize` itself, also taken there)
        if key in options and key not in opt:
            opt[key] = options.pop(key)
    several = isinstance(opt.get("levels"), (list, tuple, np.ndarray))
    if several:
        opt["levels"] = [_integer("optimization.levels", n) for n in opt["levels"]]
        if len(opt["levels"]) != len(inside):
            raise ConfigError(f"optimization.levels: a number, or one for each of the "
                              f"{len(inside)} parameters")  # fmt: skip
    # (Nelder-Mead's method may go on until it converges; those that draw designs need their number)
    endless = ["evaluations"] if method in ("nelder_mead", "grid") else []
    opt = _numbers("optimization", opt, optimize, *(["levels"] if several else []), limits=endless)
    if method != "grid" and opt.get("evaluations", 1) < 1:
        raise ConfigError("optimization.evaluations: one at least")
    if opt.get("check_element"):
        opt["check_element"] = _float("optimization.check_element", opt["check_element"])
    known = METHOD_OPTIONS[method]
    _check_keys(f"optimization.options (of {method})", options, set(known))
    kinds = {int: _integer, as_limit: _limit, float: _float, list: _array}
    for name, value in options.items():
        where = f"optimization.options.{name}"
        if known[name] is bool:
            options[name] = _switch(where, options)
        elif known[name] in kinds:
            options[name] = kinds[known[name]](where, value)
    objective = opt.get("objective", "strength_ductility")
    limits, target = (_mapping(f"optimization.{k}", opt.get(k)) for k in ("constraints", "target"))
    try:
        _Problem(case, [], objective, limits, target, opt.get("penalty", 100.0), None)
    except ValueError as exc:
        raise ConfigError(f"optimization: {exc}") from None
    return opt


def _refusal(case: SheetCase, values: dict) -> str | None:
    """Why the case does not take values of its parameters, None when it does."""
    try:
        case.with_values(values)
    except (TypeError, ValueError, OverflowError, LookupError) as exc:
        return str(exc)
    return None


def _checked_cellular(cel: dict, case: SheetCase) -> dict:
    """The section ``cellular``, its numbers read: the cells, their phases and their symmetry
    are made once, as the design makes them."""
    _check_keys("cellular", cel, CELLULAR)
    kept = ("min_width", "fracture_radius")  # (null, 0: any width; the radius of each point)
    cel = {key: value for key, value in cel.items() if value is not None or key in kept}
    method = cel.get("method", "exchange")
    if method not in CELL_METHODS:
        raise ConfigError(f"cellular.method: one of {CELL_METHODS}")
    start = _mapping("cellular.start", cel.get("start"))
    _check_keys("cellular.start", start, CELL_START)
    for section, values, keys, read in (
        ("cellular.start", start, ("tracks",), _tracks),
        ("cellular.start", start, ("amplitude", "period"), _float),
        ("cellular.start", start, ("count",), _integer),
        ("cellular", cel, ("size", "element", "critical", "period", "budget"), _float),
        ("cellular", cel, ("min_width", "candidates", "iterations", "patience"), _integer),
    ):
        for key in keys:
            if values.get(key) is not None:
                values[key] = read(f"{section}.{key}", values[key])
            elif key != "min_width":  # (its default)
                values.pop(key, None)
    if cel.get("fracture_radius"):
        cel["fracture_radius"] = _float("cellular.fracture_radius", cel["fracture_radius"])
    cel["realize"] = _switch("cellular.realize", cel, True)
    cel["start"] = start
    cel["symmetry"] = _items("cellular.symmetry", cel.get("symmetry") or [])
    try:
        grid = cellular_problem(cel, case).grid
        if method in ("exchange", "swap"):  # (the others change each cell by itself)
            grid.orbits(cel["symmetry"], cel.get("period"))
    except ConfigError:
        raise
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"cellular: {exc}") from None
    return cel


def _tracks(section: str, value) -> list:
    """Tracks given by their points."""
    try:
        return check_pattern({"kind": "polylines", "tracks": value})["tracks"]
    except ValueError as exc:
        raise ConfigError(f"{section}: {exc}") from None


def _part(section: str, kind, spec):
    """An object of a part of the section ``laser_sheet`` (``kind.from_config``)."""
    try:
        return kind.from_config(spec)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ConfigError(f"laser_sheet.{section}: {exc}") from None


def _beside(values: dict, **defaults) -> dict:
    """The values given, and the ``defaults`` of the others."""
    return {**defaults, **{k: v for k, v in values.items() if v is not None}}


def case_from_config(sec: dict) -> SheetCase:
    """A :class:`SheetCase` of a ``laser_sheet`` section."""
    laser = _mapping("laser_sheet.laser", sec.get("laser"))
    _check_keys("laser_sheet.laser", laser, {"beam", "bottom", "pause"})
    material = _part("material", SheetMaterial, sec.get("material", "annealed_ms1500"))
    configuration = sec.get("configuration", "symmetric")
    beam_cfg = _mapping("laser_sheet.laser.beam", laser.get("beam")) or {
        "power": 150.0, "speed": 10.0, "radius": 0.5}  # fmt: skip
    beam_cfg = _beside(beam_cfg, absorptivity=material.absorptivity)
    beam = _part("laser.beam", Beam, beam_cfg)
    bottom = None
    if configuration != "single":
        bottom = _optional("laser_sheet.laser.bottom", laser.get("bottom"))
    if bottom is not None:
        bottom = _beside(bottom, absorptivity=material.absorptivity, speed=beam.speed)
        bottom = _part("laser.bottom", Beam, bottom)
    spec = _mapping("laser_sheet.specimen", sec.get("specimen"))
    spec = _beside(spec, thickness=material.thickness)
    pattern = _mapping("laser_sheet.pattern", sec.get("pattern"))
    return SheetCase(
        material=material,
        specimen=_part("specimen", Specimen, spec),
        beam=beam,
        bottom=bottom,
        configuration=configuration,
        treatment=sec.get("treatment", "hardening"),
        alloying=_optional("laser_sheet.alloying", sec.get("alloying")),
        layers=_integer("laser_sheet.layers", sec.get("layers", 4)),
        pattern=pattern or {"kind": "straight", "count": 1},
        pause=_float("laser_sheet.laser.pause", laser.get("pause", 30.0)),
        element=_float("laser_sheet.element", sec.get("element", 0.5)),
        loading=_mapping("laser_sheet.loading", sec.get("loading")),
        ambient=_float("laser_sheet.ambient", sec.get("ambient", 20.0)),
        directions=sec.get("directions"),
    )


def cellular_problem(cel: dict, case: SheetCase):
    """The :class:`~morphogen.laser.cells.CellProblem` of a ``cellular`` section on the
    specimen of the case."""
    from morphogen.laser.cells import CellProblem, Phase, wang_phases

    phases = cel.get("phases", "wang")
    if phases == "wang":
        phases = wang_phases(**{k: cel[k] for k in ("critical",) if k in cel})
    elif isinstance(phases, (list, tuple)):
        phases = tuple(Phase.from_config(p) for p in phases)
    else:
        raise ValueError("phases: wang, or a list of phases {name, law, critical, cost}")
    extra = {}
    if "fracture_radius" in cel:
        extra["fracture_radius"] = cel["fracture_radius"]
    structure = _optional("cellular.case", cel.get("case"))
    if structure is not None:  # compact tension, L-shaped plate
        from morphogen.laser.structures import case_from_config as structure_from_config

        extra["case"] = structure_from_config(structure)
    return CellProblem(
        specimen=case.specimen,
        phases=phases,
        size=cel.get("size", 0.5),
        element=cel.get("element", case.element),
        objective=cel.get("objective", "ductility"),
        constraints=_mapping("cellular.constraints", cel.get("constraints")),
        **extra,
    )


def run_cellular(cel: dict, case: SheetCase, *, log=None):
    """Run the cellular design of a ``cellular`` section: the start (a track drawn by
    the spot), the automaton or the densities, and the tracks of the result treated by
    the process of the case (``realize``). Returns the optimization, the start and the
    evaluated case of the tracks (or None)."""
    from morphogen.laser.cells import beso, corrugation, design_tracks, hca, topology

    say = log or (lambda *a: None)
    problem = cellular_problem(cel, case)
    grid = problem.grid
    start_cfg = dict(cel.get("start") or {})
    width = int(cel.get("min_width", 2) or 1)
    if "tracks" in start_cfg:  # polylines (mm) drawn by the spot
        lines = [np.asarray(t, dtype=float) for t in start_cfg["tracks"]]
    else:
        period = start_cfg.get("period")
        lines = corrugation(
            problem.specimen,
            float(start_cfg.get("amplitude", 0.0)),
            float(period) if period else None,
            count=int(start_cfg.get("count", 1)),
        )
    start = grid.stamp(lines, width=max(width, 1))
    method = cel.get("method", "exchange")
    budget = cel.get("budget")
    iterations = int(cel.get("iterations", 40))
    say(f"cellular design ({method}, cells of {problem.size} mm)")
    if method in ("exchange", "swap"):
        run = beso(
            problem,
            start,
            budget=budget,
            moves=method,
            symmetry=tuple(cel.get("symmetry") or ()),
            period=cel.get("period"),
            min_width=width if width > 1 else None,
            candidates=int(cel.get("candidates", 6)),
            iterations=iterations,
            patience=int(cel.get("patience", 8)),
        )
    else:
        fun = hca if method == "hca" else topology
        run = fun(
            problem,
            start.astype(float),
            budget=float(start.mean() if budget is None else budget),
            iterations=iterations,
        )
    realized = None
    if cel.get("realize", True) and problem.case.kind == "tension":
        tracks = design_tracks(grid, run.design)
        sub = case.with_values({})
        sub.pattern = {"kind": "polylines", "tracks": [t.tolist() for t in tracks]}
        say(f"treating the {len(tracks)} track(s) of the design")
        realized = sub.evaluate(keep_fields=True)
    return run, start, realized


def run_laser(cfg: LaserConfig, *, callback=None, log=None) -> tuple[dict, Path]:
    """Evaluate the designs of a configuration, optimize when asked, write the results;
    returns the summary and the folder."""
    if cfg.threads is not None:
        set_num_threads(cfg.threads)
    t0 = time.perf_counter()
    say = log or (lambda *a: None)
    designs = {}
    say("evaluating the pattern of the configuration")
    designs["pattern"] = cfg.case.evaluate(keep_fields=True)
    for name, pat in cfg.compare.items():
        say(f"evaluating the reference {name}")
        ref = cfg.case.with_values({})  # shares the cached kernels of the case
        ref.pattern = dict(pat)
        designs[name] = ref.evaluate(keep_fields=True)
    opt_out = None
    if cfg.optimization is not None:
        o = dict(cfg.optimization)
        check = o.pop("check_element", None)
        options = dict(o.pop("options", {}) or {})
        say(f"optimizing ({o.get('method', 'bayesian')}, {o.get('evaluations', 40)} evaluations)")
        opt_out = optimize(
            cfg.case, o.pop("parameters"), seed=cfg.seed, callback=callback, **o, **options
        )
        best_case = cfg.case.with_values(opt_out.values)
        designs["optimum"] = best_case.evaluate(keep_fields=True)
        if check:
            say(f"checking the optimum on elements of {check} mm")
            fine = best_case.with_values({"element": float(check)})
            designs["optimum_check"] = fine.evaluate(keep_fields=True)
    cells_out = None
    if cfg.cellular is not None:
        cells_out = run_cellular(cfg.cellular, cfg.case, log=say)
        if cells_out[2] is not None:
            designs["cellular"] = cells_out[2]
    summary = write_laser_results(cfg, designs, opt_out)
    if cells_out is not None:
        summary["cellular"] = write_cellular_results(cfg, cells_out)
    summary["time_s"] = time.perf_counter() - t0
    (cfg.directory / "laser.json").write_text(
        json.dumps(to_jsonable(summary), indent=2), encoding="utf-8"
    )
    return summary, cfg.directory


def write_laser_results(cfg: LaserConfig, designs: dict, opt_out) -> dict:
    """Write the files of the results (see the module); returns the summary."""
    from morphogen import pipeline

    out = cfg.directory
    out.mkdir(parents=True, exist_ok=True)
    summary = {
        "versions": pipeline.versions(),
        "config": cfg.source,
        "material": cfg.case.material.name,
        "designs": {
            k: {
                "measures": v.measures,
                "time_s": v.time_s,
                "tracks": len(v.path),
                "steps": v.tensile.steps if v.tensile is not None else 0,
            }
            for k, v in designs.items()
        },
    }
    # curves
    rows = []
    for name, res in designs.items():
        for d, r in (res.directions or {None: res}).items():
            tag = name if d is None else f"{name}_{d:g}"
            if r.tensile is not None:
                t = r.tensile
                for e, st, f, u in zip(t.strain, t.stress, t.force, t.displacement, strict=True):
                    rows.append(
                        {"design": tag, "strain": e, "stress": st, "force": f, "displacement": u}
                    )
            if r.bending is not None:
                b = r.bending
                for u, f in zip(b.deflection, b.load, strict=True):
                    rows.append({"design": tag, "deflection": u, "load": f})
    pipeline.write_rows(out / "curves.csv", rows)
    if opt_out is not None:
        pipeline.write_rows(out / "history.csv", opt_out.history)
        summary["optimization"] = {
            "method": opt_out.method,
            "values": opt_out.values,
            "objective": opt_out.objective,
            "feasible": opt_out.feasible,
            "evaluations": opt_out.evaluations,
            "time_s": opt_out.time_s,
            "settings": opt_out.settings,
        }
    best = designs.get("optimum", designs["pattern"])
    best_case = cfg.case if "optimum" not in designs else cfg.case.with_values(opt_out.values)
    if cfg.gcode and len(best.path):
        (out / "path.gcode").write_text(best.path.to_gcode(), encoding="utf-8")
        prow = []
        for k, t in enumerate(best.path):
            for x, y in t.points:
                prow.append(
                    {
                        "track": k,
                        "x": x,
                        "y": y,
                        "power": t.beam.power,
                        "bottom_power": t.bottom.power if t.bottom is not None else 0.0,
                        "speed": t.beam.speed,
                    }
                )
        pipeline.write_rows(out / "path.csv", prow)
    if cfg.fields:
        _write_fields(best_case, best, out, cfg.fields, cfg.resolution)
    if cfg.figures:
        try:
            from morphogen.laser import figures

            figures.write_figures(best_case, designs, opt_out, out, resolution=cfg.resolution)
        except ImportError:  # matplotlib missing
            summary["figures"] = "matplotlib is needed for the figures"
    return summary


def write_cellular_results(cfg: LaserConfig, cells_out) -> dict:
    """Write the files of a cellular design (see the module); returns its summary."""
    from morphogen import pipeline

    run, start, realized = cells_out
    out = cfg.directory
    out.mkdir(parents=True, exist_ok=True)
    pipeline.write_rows(out / "cells.csv", run.history)
    np.savetxt(out / "cells_design.csv", np.asarray(run.design), fmt="%d", delimiter=",")
    if cfg.gcode and realized is not None and len(realized.path):
        (out / "cells_path.gcode").write_text(realized.path.to_gcode(), encoding="utf-8")
    first = run.history[0] if run.history else {}
    summary = {
        "method": run.method,
        "evaluations": run.evaluations,
        "time_s": run.time_s,
        "start": {
            k: first.get(k)
            for k in ("value", "tensile_strength", "failure_strain", "energy", "budget")
        },
        "best": {"value": run.evaluation.value, **run.evaluation.measures},
    }
    if cfg.figures:
        try:
            from morphogen.laser.figures import cells_figure

            problem = cellular_problem(cfg.cellular, cfg.case)
            grid = problem.grid
            curves = {}
            for name, d in (("start", start), ("design", run.design)):
                ev = problem.evaluate(d)
                curves[name] = (ev.result.strain, ev.result.stress, ev.measures["failure_strain"])
            cells_figure(grid, {"start": start, "design": run.design}, curves, out / "cells.png")
        except ImportError:  # matplotlib missing
            summary["figures"] = "matplotlib is needed for the figures"
    return summary


def hardness_map(case: SheetCase, path, resolution: float = 0.05) -> dict:
    """The treated parallel part of a case on a grid of pixels (``resolution`` mm): the
    hardness, treated share and peak temperature of each layer, ``(nx, ny, layers)``."""
    x0, x1, y0, y1 = case.specimen.band()
    nx = max(2, round((x1 - x0) / resolution))
    ny = max(2, round((y1 - y0) / resolution))
    xs = x0 + (np.arange(nx) + 0.5) * (x1 - x0) / nx
    ys = y0 + (np.arange(ny) + 0.5) * (y1 - y0) / ny
    pts = np.column_stack([np.repeat(xs, ny), np.tile(ys, nx)])
    res = case.laser_treatment().apply(path, pts)
    shape = (nx, ny, res.layers)
    return {
        "x": xs,
        "y": ys,
        "spacing": ((x1 - x0) / nx, (y1 - y0) / ny),
        "hardness": res.hardness.reshape(shape),
        "treated": res.treated.reshape(shape),
        "peak": res.peak.reshape(shape),
        "carbon": res.carbon.reshape(shape),
    }


def _write_fields(case: SheetCase, res, out: Path, formats, resolution: float) -> None:
    from morphogen import io
    from morphogen.image import VoxelImage

    maps = hardness_map(case, res.path, resolution)
    dz = case.specimen.thickness / case.layers
    spacing = (*maps["spacing"], dz)
    images = [
        VoxelImage(maps[k].astype(np.float32), spacing=spacing, name=k)
        for k in ("hardness", "treated", "peak", "carbon")
    ]
    for fmt in formats:
        if fmt == "npz":
            np.savez_compressed(out / "fields.npz", **{k: maps[k] for k in maps})
        else:
            io.save_image(images, out / f"fields.{fmt}")
