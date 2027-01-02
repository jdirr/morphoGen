"""Configuration files of the parts designed for their stiffness (``morphogen optimize``, a section
``solid_part_design``; :mod:`morphogen.optimization.solid_parts`).

Example (a bracket held by two bolts, that carries a mass, as light as its first natural frequency
allows)::

    solid_part_design:
      size: [80, 40, 12]            # a box, and its voxels
      grid: [80, 40, 12]
      young: 68900                  # MPa, with mm and t/mm3: masses in tonnes, frequencies in Hz
      poisson: 0.33
      density: 2.7e-9
      zones:                        # what is always solid and what never is; the last one wins
        - {type: solid, name: boss, cylinder: {center: [70, 20, 0], axis: z, radius: 7}}
        - {type: void, name: left, cylinder: {center: [8, 8, 0], axis: z, radius: 3}}
        - {type: void, name: right, cylinder: {center: [8, 32, 0], axis: z, radius: 3}}
        - {type: void, name: bore, cylinder: {center: [70, 20, 0], axis: z, radius: 3}}
      conditions:                   # those of morphogen structure, on the faces of the voxels
        - {type: fixed, names: [left, right]}
        - {type: mass, names: [bore], value: 2.0e-4, at: [70, 20, 30]}
      cases:                        # the loads, each case solved apart
        lift: [{type: force, names: [bore], value: [0, 0, 100]}]
      objective: mass               # compliance, frequency or mass
      limits: {frequency: 200}      # mass or volume_fraction, frequency, compliance, stress
      filter_radius: 2.5            # a length of the part
      iterations: 200
      bound: true                   # what no design on this grid can do better than, proved
      body: {size: 2.0}             # the smooth body, meshed at this size and solved again;
                                    # passes: how many times the design is taken again when the
                                    # stresses of the body pass their limits (2 by default)
    outputs:
      directory: out/bracket
      name: bracket
      image: [vti]                  # the layout, the density before it and the zones
      body: [stl, step]             # the smooth body: its surface, or a CAD solid (with gmsh; of
                                    # plane triangles without it), in millimetres; {formats: [stl,
                                    # step], unit: meter} for a part whose lengths are in metres

``body.shaping`` corrects the CAD body itself, ``<name>.step``, until its stresses keep their limits
on two meshes (:func:`~morphogen.optimization.solid_parts.shape.shape_design`, whose options it
takes; true for the default ones): local peaks that the voxels do not see cost a little material
where they are. ``passes`` is then 0 by default::

    solid_part_design:
      limits: {stress: 184}
      body: {shaping: {trim: 0.15, least: 0.5}}

``finer`` designs again on voxels ``times`` smaller, only within ``reach`` (in the first voxels) of
the first design, from which it starts
(:meth:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization.finer`); ``iterations``,
``tolerance``, ``move`` and ``filter_radius`` may have other values there::

    solid_part_design:
      finer: {times: 2, reach: 2, iterations: 80}

``bracket`` replaces the part (``size``, ``grid``, ``origin``, ``young``, ``poisson``,
``density``, ``conditions``, ``cases``) by that of a problem of NASA's Text-to-Structure challenge:
its ``problem`` (the file ``problem.json``), the edge of its ``voxel``, and the options of
:func:`~morphogen.interop.text_to_structure.design_part` (``margin``, ``lower``, ``upper``,
``depth``, ``wall``, ``loads``)::

    solid_part_design:
      bracket: {problem: cases/A65/problem.json, voxel: 1.0, depth: 17.6}
      objective: mass
      limits: {frequency: 103, stress: allowed}

where ``stress: allowed`` is the yield stress over the safety factor of the problem, and ``apart``
the distance to the held bores within which its rules leave the stresses out.

``architecture`` designs voxels of oriented walls or struts first (:mod:`morphogen.optimization.
solid_parts.architecture`), on ``grid``, then draws them (:mod:`morphogen.optimization.
solid_parts.drawing`) on voxels ``refine`` times smaller and optimizes what is drawn for ``polish``
iterations, with a filter of 1.5 times the ``thickness``; its ``iterations`` and its
``filter_radius`` are those of the first design, that of the section by default::

    solid_part_design:
      architecture: {kind: walls, cell: 4.0, thickness: 0.8, refine: 2, polish: 40}

The body is then left out unless it is asked for: its walls make a large mesh. The limits on the
stresses are those of the last design alone, when ``polish`` is not zero.

``cells`` fills the part with the cells of a family, each voxel one of its own density
(:mod:`morphogen.optimization.solid_parts.graded`): the keys of
:func:`~morphogen.optimization.family.family_from_config` (``model``, ``design``, ``start`` or
``law``, with ``voxels``, ``width``, ``frame``, ``samples`` of its law...), ``layout`` (false: no
voxel void but by a zone) and ``finish``, the iterations of the densities once the layout is fixed.
``resolve`` draws the cells at a size and solves the drawing, and ``outputs.drawing`` writes it, as
an image or as its surface (``stl``)::

    solid_part_design:
      limits: {volume_fraction: 0.4}
      cells: {model: {type: tpms, surface: gyroid, variant: sheet, volume_fraction: 0.3},
              voxels: 32}
      resolve: {cell_size: 4.0, voxels: 16}

Results: ``solid_part_design.json`` (the settings, the objective, the compliances, the frequencies,
the bound, the body solved again, the rounds of its shaping), ``history.csv`` and the files above,
the body solved with its fields as ``<name>_body.vtu``.
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass
from functools import cached_property
from importlib.util import find_spec
from pathlib import Path

from morphogen.config import ConfigError, _check_keys, _list_of, read_config_file
from morphogen.io.cad import unit_name
from morphogen.optimization.family import check_family_config, family_from_config
from morphogen.optimization.solid_parts.optimizer import SolidPartDesign, SolidPartOptimization
from morphogen.optimization.solid_parts.part import SolidPart, Zone

__all__ = ["SolidPartDesignConfig", "load_solid_part_config", "run_solid_part_design"]

log = logging.getLogger("morphogen")

IMAGE_FORMATS = ("vti", "vtk", "mhd", "npz", "npy", "tif", "tiff", "raw")
#: The files of the surface of the body
BODY_FORMATS = ("stl", "step")
#: The keys of the part (a box), of the design and of the checks
PART = ("size", "grid", "origin", "young", "poisson", "density", "conditions", "cases")
DESIGN = ("objective", "limits", "weights", "penalty", "filter_radius", "projection", "symmetry",
          "modes", "iterations", "tolerance", "move", "apart")  # fmt: skip
CHECKS = ("bound", "body")
#: The keys of the finer voxels, beside those of the design that they may change
FINER = ("times", "reach")
#: The keys of an architecture, and those of the design that it leaves out
ARCHITECTURE = ("kind", "cell", "thickness", "gap", "refine", "polish", "iterations",
                "filter_radius")  # fmt: skip
SOLID = ("penalty", "projection", "apart")
#: The keys of the cells of a graded part, beside those of their family, and of their drawings
CELLS, DRAWN = ("layout", "finish"), ("cell_size", "voxels")
#: The keys of the corrections of the CAD body
SHAPING = ("margin", "rounds", "trim", "size", "element", "finer", "skin", "fillet", "least")
#: The iterations of the drawing of an architecture, by default
POLISH = 40
#: What a smooth body may miss a limit by, relative, without another pass
MISSED = 5e-3
#: The keys of the part of a problem of the Text-to-Structure challenge
BRACKET = ("problem", "voxel", "margin", "lower", "upper", "depth", "wall", "loads")


@dataclass
class SolidPartDesignConfig:
    """A validated configuration (:func:`load_solid_part_config`)."""

    part: dict
    bracket: dict | None
    zones: list[Zone]
    design: dict
    architecture: dict | None
    cells: dict | None
    resolve: list[dict]
    finer: dict | None
    bound: dict | None
    body: dict | None
    shaping: dict | None
    buckling: bool
    directory: Path
    name: str
    image: list[str]
    surface: list[str]
    drawing: list[str]
    unit: str
    base: Path
    source: dict

    @cached_property
    def problem(self):
        """The problem of the bracket."""
        from morphogen.interop.text_to_structure import read_problem

        path = Path(self.bracket["problem"])
        return read_problem(path if path.is_absolute() else self.base / path)

    def build_part(self) -> SolidPart:
        """The part to design."""
        if self.bracket is not None:
            from morphogen.interop.text_to_structure import design_part

            spec = {k: v for k, v in self.bracket.items() if k not in ("problem", "voxel")}
            return design_part(self.problem, self.bracket["voxel"], zones=self.zones, **spec)
        spec = dict(self.part)
        return SolidPart(spec.pop("size"), spec.pop("grid"), spec.pop("conditions"),
                         zones=self.zones, **spec)  # fmt: skip


def _mapping(where: str, value) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: a mapping")
    return dict(value)


def _switched(where: str, value, keys) -> dict | None:
    """The options of a check: true or false, or a mapping of ``keys``."""
    if value is None or isinstance(value, bool):
        return {} if value else None
    value = _mapping(where, value)
    _check_keys(where, value, set(keys))
    return value


def load_solid_part_config(source, *, base_dir=None) -> SolidPartDesignConfig:
    """Validate a configuration with a section ``solid_part_design`` (a file or a mapping; see the
    module)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = read_config_file(path)
        base = path.parent if base_dir is None else Path(base_dir)
    else:
        data = dict(source)
        base = Path.cwd() if base_dir is None else Path(base_dir)
    _check_keys("configuration", data, {"solid_part_design", "outputs", "threads", "version"},
                {"solid_part_design"})  # fmt: skip
    where = "solid_part_design"
    spec = _mapping(where, data[where])
    _check_keys(where, spec, {*PART, *DESIGN, *CHECKS, "zones", "bracket", "architecture",
                                "cells", "resolve", "finer"}, {"limits"})  # fmt: skip
    part = {k: spec[k] for k in PART if k in spec}
    bracket = spec.get("bracket")
    if bracket is not None:
        bracket = _mapping(f"{where}.bracket", bracket)
        _check_keys(f"{where}.bracket", bracket, set(BRACKET), {"problem", "voxel"})
        if part:
            raise ConfigError(f"{where}.{next(iter(part))}: given by the problem of the bracket")
    else:
        missing = [k for k in ("size", "grid", "young", "poisson", "conditions") if k not in part]
        if missing:
            raise ConfigError(f"{where}: {', '.join(missing)} missing (or a bracket)")
        if not isinstance(part["conditions"], (list, tuple)) or not part["conditions"]:
            raise ConfigError(f"{where}.conditions: a list of conditions")
        if "cases" in part:
            _mapping(f"{where}.cases", part["cases"])
    zones = spec.get("zones") or []
    if not isinstance(zones, (list, tuple)):
        raise ConfigError(f"{where}.zones: a list")
    try:
        zones = [Zone.from_config(z, base) for z in zones]
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"{where}.zones: {exc}") from None
    limits = _mapping(f"{where}.limits", spec["limits"])
    out = dict(data.get("outputs") or {})
    _check_keys("outputs", out, {"directory", "name", "image", "body", "drawing"})
    directory = Path(out.get("directory", "morphogen_solid_part_design"))
    if limits.get("stress") == "allowed" and bracket is None:
        raise ConfigError(f"{where}.limits.stress: a value (allowed: with a bracket)")
    if spec.get("bound") and spec.get("objective") == "mass" and set(limits) == {"stress"}:
        raise ConfigError(f"{where}.bound: a limit on a frequency or a compliance (the stresses "
                          "alone prove no least mass)")  # fmt: skip
    architecture = spec.get("architecture")
    if architecture is not None:
        architecture = _mapping(f"{where}.architecture", architecture)
        _check_keys(f"{where}.architecture", architecture, set(ARCHITECTURE),
                    {"cell", "thickness"})  # fmt: skip
        if limits.get("stress") is not None and not architecture.get("polish", POLISH):
            raise ConfigError(f"{where}.limits.stress: with an architecture, its polish")
    cells, resolve = _cells(where, spec, limits, out)
    finer = spec.get("finer")
    if finer is not None:
        finer = _mapping(f"{where}.finer", finer)
        _check_keys(f"{where}.finer", finer,
                    {*FINER, "iterations", "tolerance", "move", "filter_radius"})  # fmt: skip
        if architecture is not None or cells is not None or spec.get("bound"):
            raise ConfigError(f"{where}.finer: neither with an architecture (its key refine) nor "
                              "with a bound (it would hold for its voxels alone)")  # fmt: skip
    body = _switched(f"{where}.body", spec.get("body", architecture is None and cells is None),
                     {"size", "order", "mesher", "passes", "shaping", "buckling"})  # fmt: skip
    shaping = _switched(f"{where}.body.shaping", (body or {}).pop("shaping", None), SHAPING)
    buckling = (body or {}).pop("buckling", False)
    if not isinstance(buckling, bool):
        raise ConfigError(f"{where}.body.buckling: true or false")
    if shaping is not None:
        if limits.get("stress") is None:
            raise ConfigError(f"{where}.body.shaping: with a limit on the stresses")
        body.setdefault("passes", 0)
    passes = (body or {}).get("passes", 0)
    if isinstance(passes, bool) or not isinstance(passes, int) or passes < 0:
        raise ConfigError(f"{where}.body.passes: a number, zero or more")
    surface, unit = out.get("body"), "millimeter"
    if isinstance(surface, dict):
        _check_keys("outputs.body", surface, {"formats", "unit"})
        surface, unit = surface.get("formats", ["stl"]), surface.get("unit", unit)
    surface = _list_of("outputs.body", surface, BODY_FORMATS)
    try:
        unit = unit_name(unit)
    except ValueError as exc:
        raise ConfigError(f"outputs.body.{exc}") from None
    if surface and body is None:
        raise ConfigError("outputs.body: the files of the body, which solid_part_design.body "
                          "leaves out")  # fmt: skip
    return SolidPartDesignConfig(
        part=part,
        bracket=bracket,
        zones=zones,
        design={**{k: spec[k] for k in DESIGN if k in spec}, "limits": limits},
        architecture=architecture,
        cells=cells,
        resolve=resolve,
        finer=finer,
        bound=_switched(f"{where}.bound", spec.get("bound"), {"tolerance", "iterations"}),
        body=body,
        shaping=shaping,
        buckling=buckling,
        directory=directory if directory.is_absolute() else base / directory,
        name=str(out.get("name", "part")),
        image=_list_of("outputs.image", out.get("image"), IMAGE_FORMATS),
        surface=surface,
        drawing=_list_of("outputs.drawing", out.get("drawing"), (*IMAGE_FORMATS, "stl")),
        unit=unit,
        base=base,
        source=data,
    )


def _cells(where: str, spec: dict, limits: dict, out: dict) -> tuple[dict | None, list[dict]]:
    """The cells of a graded part and the drawings that are solved, checked."""
    cells, resolve = spec.get("cells"), spec.get("resolve") or []
    resolve = [resolve] if isinstance(resolve, dict) else list(resolve)
    if cells is None:
        if resolve or out.get("drawing"):
            raise ConfigError(f"{where}.resolve, outputs.drawing: those of the cells of a part "
                              "(cells)")  # fmt: skip
        return None, []
    cells = check_family_config(f"{where}.cells", cells, CELLS)
    for k, one in enumerate(resolve):
        _check_keys(f"{where}.resolve[{k}]", _mapping(f"{where}.resolve", one), set(DRAWN),
                    {"cell_size"})  # fmt: skip
    if resolve and "law" in cells:
        raise ConfigError(f"{where}.resolve: the cells of a model, a design or a realization (a "
                          "law alone is not drawn)")  # fmt: skip
    if out.get("drawing") and not resolve:
        raise ConfigError(f"outputs.drawing: the size of the cells, in {where}.resolve")
    for key in ("architecture", "body"):
        if spec.get(key):
            raise ConfigError(f"{where}.{key}: not with cells")
    if limits.get("stress") is not None:
        raise ConfigError(f"{where}.limits.stress: not with cells")
    return cells, [dict(one) for one in resolve]


def _options(cfg: SolidPartDesignConfig) -> dict:
    """The options of the optimization, the stresses that a bracket allows in their place."""
    options = {**cfg.design, "limits": dict(cfg.design["limits"])}
    if options["limits"].get("stress") == "allowed":
        from morphogen.interop.text_to_structure import HOLE_SHARE

        options["limits"]["stress"] = cfg.problem.allowed_stress
        options.setdefault("apart", HOLE_SHARE * min(f.hole for f in cfg.problem.fixed))
    return options


def build_solid_part_design(cfg: SolidPartDesignConfig) -> SolidPartOptimization:
    """The optimization of a configuration: with an ``architecture``, that of the voxels that hold
    it, without the limits on the stresses, which come with its drawing."""
    try:
        options = _options(cfg)
        objective = options.pop("objective", "compliance")
        if cfg.cells is not None:
            from morphogen.optimization.solid_parts.graded import GradedPartOptimization

            options.pop("apart", None)
            options |= {k: cfg.cells[k] for k in (*CELLS, "samples") if k in cfg.cells}
            cells = family_from_config(cfg.cells, cfg.base, cfg.name)
            return GradedPartOptimization(cfg.build_part(), objective, cells=cells, **options)
        if cfg.architecture is None:
            return SolidPartOptimization(cfg.build_part(), objective, **options)
        from morphogen.optimization.solid_parts.architecture import ArchitectedOptimization

        options = {k: v for k, v in options.items() if k not in SOLID}
        options["limits"].pop("stress", None)
        for key in ("iterations", "filter_radius"):
            if key in cfg.architecture:
                options[key] = cfg.architecture[key]
        kind = cfg.architecture.get("kind", "walls")
        return ArchitectedOptimization(cfg.build_part(), objective, architecture=kind, **options)
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"solid_part_design: {exc}") from None


def _drawn(cfg: SolidPartDesignConfig, architected, callback) -> SolidPartDesign:
    """The drawing of an architected design, optimized from there."""
    from morphogen.optimization.solid_parts.drawing import draw

    keys = ("cell", "thickness", "gap", "refine")
    options = _options(cfg)
    final = {k: options[k] for k in ("penalty", "projection", "apart", "move") if k in options}
    if "stress" in options["limits"]:
        final["limits"] = options["limits"]
    return draw(architected, **{k: cfg.architecture[k] for k in keys if k in cfg.architecture},
                polish=cfg.architecture.get("polish", POLISH), callback=callback,
                **final)  # fmt: skip


def _passed(optimization, design, options: dict, callback):
    """The best design of the passes whose bodies are held to the limits on the stresses, the mesh
    of its body, and what each pass gave."""
    passes = options.pop("passes", 2)
    sign = -1.0 if optimization.objective == "frequency" else 1.0
    best, tried = None, []
    while True:
        mesh = design.body.mesh(**options)
        checked = design.body.check(mesh=mesh)
        missed = max(checked["excess"], design.excess)
        limits = dict(zip(checked["stresses"], optimization.strength.limits.tolist(), strict=False))
        tried.append({"objective": design.value, "stresses": checked["stresses"],
                      "limits_of_the_voxels": limits, "excess": missed})  # fmt: skip
        rank = (max(missed - MISSED, 0.0), sign * design.value)
        if best is None or rank < best[0]:
            best = (rank, design, mesh)
        if len(tried) > passes or missed <= MISSED:
            return best[1], best[2], tried
        log.info("the stresses of the body pass their limits: the design is taken again")
        after = optimization.refine(design, checked["stresses"], callback)
        if after is None:  # another limit is missed
            return best[1], best[2], tried
        design = after


def run_solid_part_design(cfg: SolidPartDesignConfig, callback=None):
    """The design of a configuration
    (:class:`~morphogen.optimization.solid_parts.optimizer.SolidPartDesign`), the check of its body
    (:meth:`~morphogen.optimization.solid_parts.body.DesignBody.check`; None when it is left out)
    and the folder of its results; ``callback(iteration, density, value)`` follows the iterations.
    A body whose stresses pass their limits sends the design back to
    :meth:`~morphogen.optimization.solid_parts.optimizer.SolidPartOptimization.refine`, ``passes``
    times at the most; the best design whose body meets the limits is kept, or the one that misses
    them the least."""
    from morphogen import io, pipeline
    from morphogen._utils import to_jsonable
    from morphogen.io.cad import read_cad
    from morphogen.mesh.surface import surface_mesh
    from morphogen.optimization.solid_parts.cad import write_design
    from morphogen.optimization.solid_parts.shape import shape_design

    optimization = build_solid_part_design(cfg)
    design = optimization.run(callback=callback)
    if cfg.finer is not None:
        try:
            optimization, start = optimization.finer(design, **cfg.finer)
        except (TypeError, ValueError) as exc:
            raise ConfigError(f"solid_part_design.finer: {exc}") from None
        design = optimization.run(callback=callback, start=start)
    architected = None
    if cfg.architecture is not None:
        architected = design
        if cfg.bound is not None:
            architected.certify(**cfg.bound)
        design = _drawn(cfg, architected, callback)
        optimization = design.optimization
    mesh, tried = None, []
    if cfg.body is not None and optimization.strength is not None:
        design, mesh, tried = _passed(optimization, design, dict(cfg.body), callback)
    if cfg.bound is not None and architected is None:
        design.certify(**cfg.bound)
    outdir = cfg.directory
    outdir.mkdir(parents=True, exist_ok=True)
    for k, one in enumerate(cfg.resolve):  # the cells of a graded part
        design.resolve(**one)
        if cfg.drawing:
            image = design.drawing(**one)
            label = f"{cfg.name}_cells" + (f"_{k + 1}" if len(cfg.resolve) > 1 else "")
            for fmt in cfg.drawing:
                if fmt == "stl":
                    io.write_stl(outdir / f"{label}.stl", surface_mesh(image))
                else:
                    io.save_image(image, outdir / f"{label}.{fmt}")
    for name, values in design.fields().items():
        for fmt in cfg.image:
            io.save_image(design.part.image(values, name), outdir / f"{cfg.name}_{name}.{fmt}")
    if architected is not None:
        for name, values in architected.fields().items():
            for fmt in cfg.image:
                image = architected.part.image(values, name)
                io.save_image(image, outdir / f"{cfg.name}_architecture_{name}.{fmt}")
    rows = [dict(zip(design.history, values, strict=True))
            for values in zip(*design.history.values(), strict=True)]  # fmt: skip
    pipeline.write_rows(outdir / "history.csv", rows)
    data = {"versions": pipeline.versions(), "config": cfg.source, **design.summary()}
    if architected is not None:
        data["architecture"] = architected.summary()
    if cfg.cells is not None:
        data["law"] = {**optimization.law.to_dict(), "check": optimization.law.check()}

    def write() -> None:
        text = json.dumps(to_jsonable(data), indent=2) + "\n"
        (outdir / "solid_part_design.json").write_text(text, encoding="utf-8")

    write()  # before the body, whose mesh may fail
    checked = None
    if cfg.body is not None:
        if mesh is None:
            mesh = design.body.mesh(**{k: v for k, v in cfg.body.items() if k != "passes"})
        if cfg.shaping is None:
            for fmt in cfg.surface:
                path = outdir / f"{cfg.name}.{fmt}"
                if fmt == "step" and find_spec("gmsh") is not None:
                    write_design(design, path, size=cfg.body.get("size"), unit=cfg.unit,
                                 mesher=cfg.body.get("mesher", "auto"))  # fmt: skip
                else:
                    if fmt == "step":
                        log.warning("gmsh is missing: %s is a solid of plane triangles, without "
                                    "the true bores of the CAD body", path.name)  # fmt: skip
                    design.body.write(path, mesh=mesh, unit=cfg.unit)
        checked = design.body.check(mesh=mesh, path=outdir / f"{cfg.name}_body.vtu",
                                    buckling=cfg.buckling)  # fmt: skip
        data["body"] = checked if len(tried) < 2 else {**checked, "passes": tried}
        write()
    if cfg.shaping is not None:
        mesher = cfg.body.get("mesher", "auto")
        shaped = shape_design(design, outdir / f"{cfg.name}.step", mesher=mesher,
                              buckling=cfg.buckling, unit=cfg.unit, **cfg.shaping)  # fmt: skip
        if "stl" in cfg.surface:
            surface = read_cad(shaped.path, unit=cfg.unit).surface
            io.write_stl(outdir / f"{cfg.name}.stl", surface)
        data["shaped"] = shaped.summary()
        write()
    return design, checked, outdir
