"""Configuration files of the parts designed for their stiffness (``morphogen optimize``, a section
``stiffness_design``; :mod:`morphogen.optimization.stiffness`).

Example (a bracket held by two bolts, that carries a mass, as light as its first natural frequency
allows)::

    stiffness_design:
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
      limits: {frequency: 200}      # mass or volume_fraction, frequency, compliance
      filter_radius: 2.5            # a length of the part
      iterations: 200
      bound: true                   # what no design on this grid can do better than, proved
      body: {size: 2.0}             # the smooth body, meshed at this size and solved again
    outputs:
      directory: out/bracket
      name: bracket
      image: [vti]                  # the layout, the density before it and the zones
      body: [stl, step]             # the surface of the smooth body

``bracket`` replaces the part (``size``, ``grid``, ``origin``, ``young``, ``poisson``,
``density``, ``conditions``, ``cases``) by that of a problem of NASA's Text-to-Structure challenge:
its ``problem`` (the file ``problem.json``), the edge of its ``voxel``, and the options of
:func:`~morphogen.interop.t2s.design_part` (``margin``, ``lower``, ``upper``, ``depth``, ``wall``,
``loads``)::

    stiffness_design:
      bracket: {problem: cases/A65/problem.json, voxel: 1.0, depth: 17.6}
      objective: mass
      limits: {frequency: 103}

Results: ``stiffness_design.json`` (the settings, the objective, the compliances, the frequencies,
the bound, the body solved again), ``history.csv`` and the files above, the body solved with its
fields as ``<name>_body.vtu``.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from morphogen.config import ConfigError, _check_keys, _list_of, read_config_file
from morphogen.optimization.stiffness import StiffnessDesign, StiffnessOptimization
from morphogen.optimization.stiffness_parts import StiffnessPart, Zone

__all__ = ["StiffnessDesignConfig", "load_stiffness_config", "run_stiffness_design"]

IMAGE_FORMATS = ("vti", "vtk", "mhd", "npz", "npy", "tif", "tiff", "raw")
#: The files of the surface of the body
BODY_FORMATS = ("stl", "step")
#: The keys of the part (a box), of the design and of the checks
PART = ("size", "grid", "origin", "young", "poisson", "density", "conditions", "cases")
DESIGN = ("objective", "limits", "weights", "penalty", "filter_radius", "projection", "symmetry",
          "modes", "iterations", "tolerance", "move")  # fmt: skip
CHECKS = ("bound", "body")
#: The keys of the part of a problem of the Text-to-Structure challenge
BRACKET = ("problem", "voxel", "margin", "lower", "upper", "depth", "wall", "loads")


@dataclass
class StiffnessDesignConfig:
    """A validated configuration (:func:`load_stiffness_config`)."""

    part: dict
    bracket: dict | None
    zones: list[Zone]
    design: dict
    bound: dict | None
    body: dict | None
    directory: Path
    name: str
    image: list[str]
    surface: list[str]
    base: Path
    source: dict

    def build_part(self) -> StiffnessPart:
        """The part to design."""
        if self.bracket is not None:
            from morphogen.interop.t2s import design_part, read_problem

            spec = dict(self.bracket)
            path = Path(spec.pop("problem"))
            problem = read_problem(path if path.is_absolute() else self.base / path)
            return design_part(problem, spec.pop("voxel"), zones=self.zones, **spec)
        spec = dict(self.part)
        return StiffnessPart(spec.pop("size"), spec.pop("grid"), spec.pop("conditions"),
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


def load_stiffness_config(source, *, base_dir=None) -> StiffnessDesignConfig:
    """Validate a configuration with a section ``stiffness_design`` (a file or a mapping; see the
    module)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = read_config_file(path)
        base = path.parent if base_dir is None else Path(base_dir)
    else:
        data = dict(source)
        base = Path.cwd() if base_dir is None else Path(base_dir)
    _check_keys("configuration", data, {"stiffness_design", "outputs", "threads", "version"},
                {"stiffness_design"})  # fmt: skip
    where = "stiffness_design"
    spec = _mapping(where, data[where])
    _check_keys(where, spec, {*PART, *DESIGN, *CHECKS, "zones", "bracket"}, {"limits"})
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
    _check_keys("outputs", out, {"directory", "name", "image", "body"})
    directory = Path(out.get("directory", "morphogen_stiffness_design"))
    body = _switched(f"{where}.body", spec.get("body", True), {"size", "order", "mesher"})
    surface = _list_of("outputs.body", out.get("body"), BODY_FORMATS)
    if surface and body is None:
        raise ConfigError("outputs.body: the files of the body, which stiffness_design.body leaves "
                          "out")  # fmt: skip
    return StiffnessDesignConfig(
        part=part,
        bracket=bracket,
        zones=zones,
        design={**{k: spec[k] for k in DESIGN if k in spec}, "limits": limits},
        bound=_switched(f"{where}.bound", spec.get("bound"), {"tolerance", "iterations"}),
        body=body,
        directory=directory if directory.is_absolute() else base / directory,
        name=str(out.get("name", "part")),
        image=_list_of("outputs.image", out.get("image"), IMAGE_FORMATS),
        surface=surface,
        base=base,
        source=data,
    )


def build_stiffness_design(cfg: StiffnessDesignConfig) -> StiffnessOptimization:
    """The optimization of a configuration."""
    try:
        options = dict(cfg.design)
        return StiffnessOptimization(cfg.build_part(), options.pop("objective", "compliance"),
                                     **options)  # fmt: skip
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"stiffness_design: {exc}") from None


def run_stiffness_design(cfg: StiffnessDesignConfig, callback=None):
    """The design of a configuration (:class:`~morphogen.optimization.stiffness.StiffnessDesign`),
    the check of its body (:meth:`~morphogen.optimization.stiffness_body.DesignBody.check`; None
    when it is left out) and the folder of its results; ``callback(iteration, density, value)``
    follows the iterations."""
    from morphogen import io, pipeline
    from morphogen._utils import to_jsonable

    optimization = build_stiffness_design(cfg)
    design: StiffnessDesign = optimization.run(callback=callback)
    if cfg.bound is not None:
        design.certify(**cfg.bound)
    outdir = cfg.directory
    outdir.mkdir(parents=True, exist_ok=True)
    for name, values in design.fields().items():
        for fmt in cfg.image:
            io.save_image(design.part.image(values, name), outdir / f"{cfg.name}_{name}.{fmt}")
    rows = [dict(zip(design.history, values, strict=True))
            for values in zip(*design.history.values(), strict=True)]  # fmt: skip
    pipeline.write_rows(outdir / "history.csv", rows)
    data = {"versions": pipeline.versions(), "config": cfg.source, **design.summary()}

    def write() -> None:
        text = json.dumps(to_jsonable(data), indent=2) + "\n"
        (outdir / "stiffness_design.json").write_text(text, encoding="utf-8")

    write()  # before the body, whose mesh may fail
    checked = None
    if cfg.body is not None:
        mesh = design.body.mesh(**cfg.body)
        for fmt in cfg.surface:
            design.body.write(outdir / f"{cfg.name}.{fmt}", mesh=mesh)
        checked = design.body.check(mesh=mesh, path=outdir / f"{cfg.name}_body.vtu")
        data["body"] = checked
        write()
    return design, checked, outdir
