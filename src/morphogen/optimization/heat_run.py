"""Configuration files of the parts designed for the conduction of heat (``morphogen
optimize``, a section ``heat_design``; :mod:`morphogen.optimization.heat`).

Example (a plate heated uniformly, cooled by the middle of one side)::

    heat_design:
      size: [200, 200, 1]           # a box, and its elements (nz = 1: a planar part)
      grid: [100, 100, 1]
      conductivity: 1.0
      void: 1.0e-3                  # the conductivity of the void over that of the solid
      volume_fraction: 0.275
      conditions:                   # those of morphogen structure, at one temperature of sink
        - {type: source, value: 5.0e-4}
        - {type: temperature, value: 0, plane: {x: min}, box: [[0, 90, 0], [0, 110, 1]]}
      cell: walls                   # solid, uniform, graded, aligned, walls
      widths: [0.05, 1.0]           # of the walls, fractions of the cell
      filter_radius: 6.0            # a length of the part
      iterations: 300
      bound: true                   # the lower bound of every structure, certified
      resolve: {cell_size: 4.0, voxels: 16}   # the cells drawn at a size, and solved (binary:
                                    # true, no voxel filled in part)
    outputs:
      directory: out/heat_sink
      name: plate
      image: [vti]                  # density, grading and temperature of the elements
      drawing: [vti]                # the cells drawn

A CAD file, or a simple part (``{box: ..., holes: [...]}``, as in ``morphogen structure``),
replaces the box: ``part``, its ``unit`` and ``file_unit``, and ``mesh``, the size of its
4-node tetrahedra; its results are written as ``<name>.vtu``, and its cells cannot be drawn.

``family`` gives the cells of ``uniform`` (with their ``density``), ``graded`` and ``aligned``:
one of ``design``, an ``optimization`` of a cell (with its ``seed``; the settings of
:mod:`morphogen.optimization.run`), ``model``, a model of the registry in a periodic cell,
``start``, the ``.json`` of a realization, or ``law``, that of a law (:meth:`~morphogen.
optimization.family.DensityLaw.save`); with ``voxels`` (of the cell; for a design its
``refinement``), ``width`` (of the skeleton, in voxels), ``skeleton``, ``frame`` (``{width,
kind}``: :func:`~morphogen.optimization.family.cell_frame`) and ``samples`` of its law.

Results: ``heat_design.json`` (settings, compliance, bound, the largest rise of temperature,
the drawings solved, the law of the cells), ``history.csv`` and the files above.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen.config import ConfigError, _check_keys, _list_of, read_config_file
from morphogen.optimization.family import CellFamily, DensityLaw
from morphogen.optimization.heat import HeatDesign, HeatOptimization
from morphogen.optimization.heat_parts import GridPart, MeshPart

__all__ = ["HeatDesignConfig", "load_heat_config", "run_heat_design"]

IMAGE_FORMATS = ("vti", "vtk", "mhd", "npz", "npy", "tif", "tiff", "raw")
#: The keys of the part, of the design and of the checks
PART = ("size", "grid", "origin", "part", "unit", "file_unit", "mesh", "conditions")
DESIGN = ("volume_fraction", "conductivity", "void", "cell", "density", "widths", "layout",
          "penalty", "filter_radius", "projection", "iterations", "tolerance",
          "move")  # fmt: skip
CHECKS = ("bound", "resolve")
#: The keys of a family, and the sources of its cell (one of them)
SOURCES = ("design", "model", "start", "law")
FAMILY = (*SOURCES, "seed", "voxels", "refinement", "phase", "width", "skeleton", "frame",
          "samples")  # fmt: skip


@dataclass
class HeatDesignConfig:
    """A validated configuration (:func:`load_heat_config`)."""

    part: dict
    design: dict
    family: dict | None
    bound: dict | None
    resolve: list[dict]
    directory: Path
    name: str
    image: list[str]
    drawing: list[str]
    base: Path
    source: dict

    def build_part(self):
        """The finite elements of the part."""
        spec = self.part
        if "grid" in spec:
            return GridPart(spec["size"], spec["grid"], spec["conditions"],
                            origin=spec.get("origin", (0.0, 0.0, 0.0)))  # fmt: skip
        from morphogen.io.cad import mesh_cad, shape_step

        source, unit = spec["part"], spec.get("unit")
        if isinstance(source, dict):
            self.directory.mkdir(parents=True, exist_ok=True)
            source = shape_step(self.directory / "part.step", source,
                                unit=unit or "millimeter")  # fmt: skip
        else:
            source = Path(source)
            source = source if source.is_absolute() else self.base / source
        mesh = mesh_cad(source, size=spec.get("mesh"), order=1, unit=unit,
                        file_unit=spec.get("file_unit"))  # fmt: skip
        return MeshPart(mesh, spec["conditions"])

    def build_family(self):
        """The cells of the design: a family, or its law alone; None for the others."""
        if self.family is None:
            return None
        spec = dict(self.family)
        kind = next(k for k in SOURCES if k in spec)
        given = spec.pop(kind)

        def located(path) -> Path:
            path = Path(path)
            return path if path.is_absolute() else self.base / path

        if kind == "law":
            return DensityLaw.load(located(given))
        options = {k: spec[k] for k in ("width", "skeleton") if k in spec}
        seed = spec.get("seed", 0)
        if kind == "design":
            from morphogen.optimization.run import load_optimization_config

            cfg = load_optimization_config({"optimization": given, "seed": seed},
                                           base_dir=self.base)  # fmt: skip
            design = cfg.optimization.run(np.random.default_rng(seed))
            family = CellFamily.from_design(design, refinement=spec.get("refinement", 2),
                                            name=self.name, **options)  # fmt: skip
        else:
            from morphogen import io
            from morphogen.domain import Domain
            from morphogen.models.base import model_from_config

            if kind == "start":
                micro = io.load_microstructure(located(given))
            else:
                micro = model_from_config(given).generate(Domain(size=(1.0,) * 3, periodic=True),
                                                          seed)  # fmt: skip
            family = CellFamily.from_microstructure(
                micro, spec.get("voxels", 64), phase=spec.get("phase", 1), name=kind, **options
            )
        frame = spec.get("frame")
        return family if frame is None else family.framed(**frame)


def _mapping(where: str, value) -> dict:
    if not isinstance(value, dict):
        raise ConfigError(f"{where}: a mapping")
    return dict(value)


def load_heat_config(source, *, base_dir=None) -> HeatDesignConfig:
    """Validate a configuration with a section ``heat_design`` (a file or a mapping; see the
    module)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        data = read_config_file(path)
        base = path.parent if base_dir is None else Path(base_dir)
    else:
        data = dict(source)
        base = Path.cwd() if base_dir is None else Path(base_dir)
    _check_keys("configuration", data, {"heat_design", "outputs", "threads", "version"},
                {"heat_design"})  # fmt: skip
    spec = _mapping("heat_design", data["heat_design"])
    _check_keys("heat_design", spec, {*PART, *DESIGN, *CHECKS, "family"},
                {"conditions", "volume_fraction"})  # fmt: skip
    part = {k: spec[k] for k in PART if k in spec}
    if ("grid" in part) == ("part" in part):
        raise ConfigError("heat_design: a box (size and grid), or a part of a CAD file (part)")
    if "grid" in part:
        for key in ("unit", "file_unit", "mesh"):
            if key in part:
                raise ConfigError(f"heat_design.{key}: for the part of a CAD file")
        if "size" not in part:
            raise ConfigError("heat_design.size: the edges of the box")
    elif "size" in part or "origin" in part:
        raise ConfigError("heat_design.size: for a box (its grid), not for a CAD file")
    if not isinstance(part["conditions"], (list, tuple)) or not part["conditions"]:
        raise ConfigError("heat_design.conditions: a list of thermal conditions")
    family = spec.get("family")
    if family is not None:
        family = _mapping("heat_design.family", family)
        _check_keys("heat_design.family", family, set(FAMILY))
        if sum(k in family for k in SOURCES) != 1:
            raise ConfigError(f"heat_design.family: one of {', '.join(SOURCES)}")
        if family.get("frame") is not None:
            frame = _mapping("heat_design.family.frame", family["frame"])
            _check_keys("heat_design.family.frame", frame, {"width", "kind"})
    bound = spec.get("bound", True)
    if isinstance(bound, bool):
        bound = {} if bound else None
    else:
        bound = _mapping("heat_design.bound", bound)
        _check_keys("heat_design.bound", bound, {"tolerance", "iterations"})
    resolve = spec.get("resolve") or []
    resolve = [resolve] if isinstance(resolve, dict) else list(resolve)
    for k, one in enumerate(resolve):
        _check_keys(f"heat_design.resolve[{k}]", _mapping("heat_design.resolve", one),
                    {"cell_size", "voxels", "binary"}, {"cell_size"})  # fmt: skip
    if resolve and "grid" not in part:
        raise ConfigError("heat_design.resolve: the cells of a box are drawn, not those of a mesh")
    out = dict(data.get("outputs") or {})
    _check_keys("outputs", out, {"directory", "name", "image", "drawing"})
    directory = Path(out.get("directory", "morphogen_heat_design"))
    return HeatDesignConfig(
        part=part,
        design={k: spec[k] for k in DESIGN if k in spec},
        family=family,
        bound=bound,
        resolve=[dict(r) for r in resolve],
        directory=directory if directory.is_absolute() else base / directory,
        name=str(out.get("name", "part")),
        image=_list_of("outputs.image", out.get("image"), IMAGE_FORMATS),
        drawing=_list_of("outputs.drawing", out.get("drawing"), IMAGE_FORMATS),
        base=base,
        source=data,
    )


def build_heat_design(cfg: HeatDesignConfig) -> HeatOptimization:
    """The optimization of a configuration, its part meshed and its cells made."""
    try:
        family = cfg.build_family()
        options = dict(cfg.design)
        if family is not None:
            options["family"] = family
            if "samples" in cfg.family:
                options["law_samples"] = int(cfg.family["samples"])
        volume = options.pop("volume_fraction")
        return HeatOptimization(cfg.build_part(), volume, **options)
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"heat_design: {exc}") from None


def run_heat_design(cfg: HeatDesignConfig, callback=None) -> tuple[HeatDesign, Path]:
    """The design of a configuration, its bound and its drawings if asked, and the folder of
    its results; ``callback(iteration, density, compliance)`` follows the iterations."""
    from morphogen import io, pipeline
    from morphogen._utils import to_jsonable

    optimization = build_heat_design(cfg)
    design = optimization.run(callback=callback)
    if cfg.bound is not None:
        design.certify(**cfg.bound)
    outdir = cfg.directory
    outdir.mkdir(parents=True, exist_ok=True)
    part = design.part
    fields = design.fields()
    if isinstance(part, GridPart):
        fields["temperature"] = design.temperature[part.elements].mean(axis=1)
        for key, values in fields.items():
            columns = values.reshape(len(values), -1)
            for j, column in enumerate(columns.T):
                name = key if columns.shape[1] == 1 else f"{key}_{'xyz'[j]}"
                for fmt in cfg.image:
                    io.save_image(part.image(column, name), outdir / f"{cfg.name}_{name}.{fmt}")
        for k, one in enumerate(cfg.resolve):
            design.resolve(**one)
            if cfg.drawing:
                image = design.drawing(**one)
                label = f"{cfg.name}_cells" + (f"_{k + 1}" if len(cfg.resolve) > 1 else "")
                for fmt in cfg.drawing:
                    io.save_image(image, outdir / f"{label}.{fmt}")
    else:
        from morphogen.io.meshes import write_vtu_tet

        write_vtu_tet(outdir / f"{cfg.name}.vtu", part.cad.mesh, cell_data=fields,
                      point_data={"temperature": design.temperature})  # fmt: skip
    rows = [dict(zip(design.history, values, strict=True))
            for values in zip(*design.history.values(), strict=True)]  # fmt: skip
    pipeline.write_rows(outdir / "history.csv", rows)
    data = {"versions": pipeline.versions(), "config": cfg.source, **design.summary()}
    if optimization.law is not None:
        data["law"] = {**optimization.law.to_dict(), "check": optimization.law.check()}
    (outdir / "heat_design.json").write_text(
        json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8"
    )
    return design, outdir
