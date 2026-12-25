"""Configuration files of topology optimizations (``morphogen optimize``).

Example::

    optimization:
      objective: poisson_ratio      # bulk_modulus, shear_modulus, conductivity, target,
                                    # target_conductivity (with target: [k_x, k_y])
      volume_fraction: 0.35
      grid: [64, 64, 1]             # voxels of the cell (nz = 1: planar, prismatic cell)
      cell_size: 1.0                # edge of the cell along x
      material: {young: 1.0, poisson: 0.3}
      method: mma                   # oc, mma, beso, hca, tobs
      filter_radius: 3.0            # voxels
      projection: 8.0               # final sharpness of the Heaviside projection
      symmetry: cubic               # none, orthotropic, cubic (square in 2D)
      iterations: 300
    seed: 1
    outputs:
      directory: out/auxetic
      name: cell
      image: [vti]                  # thresholded design
      density: [vti]                # density field
      geometry: [json]              # lattice microstructure: re-voxelize, mesh, homogenize
      check_refinement: 2           # re-evaluate the design on a grid twice as fine (0: no)

A morphology of units (``start``, the .json of a realization: Boolean or Cox spheres, a
packing, fibres, a lattice of struts, a tessellation) gives a design of units (``design:
units``, see :mod:`morphogen.optimization.units`): each of its particles, fibres, struts or
grains is kept or removed whole, on a grid of the box of the morphology in space;
``volume_fraction`` is then optional (a bound on the units kept, that of the start by
default); with ``motion: true`` the units move too (grains by their germs, within
``size_limit`` of their volumes; ``travel``, ``step``, and ``hard_core`` for particles),
with ``weights: true`` the Laguerre weights of grains vary too (``weight_limit``),
with ``turn: true`` they turn about their centres
(``turn_limit`` degrees about each axis). Without ``design``, a ``start`` gives the
initial densities of the voxels (and the volume fraction, when it is not given).

``method: tobs`` keeps the voxels solid or void, or the units kept or removed, at every
iteration (:mod:`morphogen.optimization.tobs`): ``flip_limit``, the largest fraction of the
variables that flip an iteration; ``relaxation``, the fraction of its value by which a
constraint moves toward its bound an iteration; ``window`` and ``tolerance``, the stopping
rule (the objective settles over twice ``window`` iterations); ``filter_radius`` filters
the estimates (for units too, their radius by default).

A random ``model`` of units (a mapping with a ``type``: Boolean or Cox spheres, fibres, a
tessellation...) gives a design of its intensity (``design: intensity``, see
:mod:`morphogen.optimization.intensity`): the retention field of an independent thinning of
its units, trained on ``realizations`` realizations of it in the periodic cell of edge
``cell_size`` (seeds derived from ``seed``), its values at ``controls`` nodes along each
axis; ``risk: cvar`` makes it for the mean of the worst ``alpha`` of the realizations (their
conditional value at risk) rather than for their mean; ``refresh: 1`` draws a new batch of
realizations every iteration (every ``refresh`` iterations); ``validation`` realizations it
never saw are checked at the end (8 by default). The
random model designed is written as a configuration of ``morphogen run``
(``<name>_model.json``: the model ``thinned``), the retention field with the densities.

Results: ``optimization.json`` (settings, homogenized tensors of the density and of the
thresholded designs, ``tensor`` and ``binary_tensor``, with their compliances
``compliance`` and ``binary_compliance`` for the elastic designs, ``S = C^-1`` in the
notation stated, engineering constants, convergence, hinges, and the constants of the
design on the finer grid) and ``history.csv``.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from morphogen import io
from morphogen._utils import as_triplet, to_jsonable
from morphogen.config import ConfigError
from morphogen.config._checks import (
    _check_keys,
    _file,
    _float,
    _folder,
    _list_of,
    _mapping,
    _name,
    _natural,
    _numbers,
    _seed,
    _threads,
    _values,
)
from morphogen.config._files import _model_paths, _read_source
from morphogen.homogenization.materials import Material
from morphogen.optimization.intensity import IntensityDesign, IntensityOptimization
from morphogen.optimization.topology import CellDesign, CellOptimization, initial_density
from morphogen.optimization.units import UnitDesign, UnitOptimization
from morphogen.settings import set_num_threads

#: The formats of the images of a design: those that :func:`morphogen.io.save_image` writes
IMAGE_FORMATS = (*io.IMAGE_FORMATS, "tiff")
SETTINGS = {
    "objective",
    "volume_fraction",
    "grid",
    "cell_size",
    "material",
    "method",
    "penalty",
    "filter_radius",
    "projection",
    "symmetry",
    "stiffness_floor",
    "iterations",
    "tolerance",
    "move",
    "target",
    "target_error",
    "max_conductivity",
    "min_stiffness",
    "evolution_rate",
    "initial",
    "design",
    "start",
    "supersampling",
    "motion",
    "travel",
    "step",
    "hard_core",
    "turn",
    "turn_limit",
    "size_limit",
    "weights",
    "weight_limit",
    "model",
    "realizations",
    "controls",
    "validation",
    "risk",
    "alpha",
    "refresh",
    "flip_limit",
    "relaxation",
    "window",
}
#: The settings of the designs of units alone
UNIT_SETTINGS = ("supersampling", "motion", "travel", "step", "hard_core", "turn", "turn_limit",
                 "size_limit", "weights", "weight_limit")  # fmt: skip
#: The settings of the designs of intensity alone
INTENSITY_SETTINGS = ("model", "realizations", "controls", "validation", "risk", "alpha",
                      "refresh")  # fmt: skip
_MADE = {"voxels": CellOptimization, "units": UnitOptimization,
         "intensity": IntensityOptimization}  # fmt: skip
#: The settings of TOBS alone (``method: tobs``)
TOBS_SETTINGS = ("flip_limit", "relaxation", "window")
#: The designs: the densities of the voxels, the units of the start, or the intensity of a
#: random model of units
DESIGNS = tuple(_MADE)


@dataclass
class OptimizationConfig:
    optimization: CellOptimization
    seed: int | None
    directory: Path
    name: str
    image: list[str]
    density: list[str]
    geometry: list[str]
    source: dict
    check_refinement: int = 2
    #: The realizations that a design of intensity never saw, checked at the end
    validation: int = 0
    #: The number of threads (None: that of the program)
    threads: int | None = None


def load_optimization_config(source, *, base_dir=None) -> OptimizationConfig:
    """Validate an optimization configuration (file path or mapping)."""
    data, base = _read_source(source, base_dir, "optimization")
    _check_keys(
        "configuration",
        data,
        {"optimization", "seed", "outputs", "threads", "version"},
        {"optimization"},
    )
    seed = _seed(data)
    opt = _mapping("optimization", data["optimization"])
    _check_keys("optimization", opt, SETTINGS, {"grid"})
    opt = _values(opt)
    grid = opt.pop("grid")
    try:
        grid = as_triplet(grid, "optimization.grid", positive=True, integer=True)
    except ValueError as exc:
        raise ConfigError(f"{exc} (three positive integers, nz = 1 for planar cells)") from None
    design = opt.pop("design", "voxels")
    if design not in DESIGNS:
        raise ConfigError(f"optimization.design: one of {', '.join(DESIGNS)}, got {design!r}")
    for made in (CellOptimization, _MADE[design]):
        opt = _numbers("optimization", opt, made)
    start = opt.pop("start", None)
    micro = None
    if start is not None:
        path = _file("optimization.start", start, base)
        try:
            micro = io.load_microstructure(path)
        except (OSError, ValueError, KeyError) as exc:
            raise ConfigError(f"optimization.start: {exc}") from None
    material = opt.pop("material", None)
    validation = 0
    if opt.get("method", "mma") != "tobs":
        for key in TOBS_SETTINGS:
            if key in opt:
                raise ConfigError(f"optimization.{key}: for the method tobs")
    if design != "intensity":
        for key in INTENSITY_SETTINGS:
            if key in opt:
                raise ConfigError(f"optimization.{key}: for a design of intensity")
    try:
        mat = Material.from_config(material) if material is not None else None
        if mat is not None and mat.void:
            raise ConfigError(
                "optimization.material: a design is made of a solid, not of a void: its moduli "
                "{young, poisson}, or the name of a material"
            )
        if design == "intensity":
            opt["model"] = _model_paths(opt.get("model"), base)
            validation, optimization = _intensity(opt, grid, seed, mat, micro)
        elif design == "units":
            if micro is None:
                raise ConfigError(
                    "optimization.start: a design of units starts from a morphology of "
                    "particles, fibres, struts or grains (the .json of a realization)"
                )
            if "cell_size" in opt:
                raise ConfigError(
                    "optimization.cell_size: the cell of a design of units is the box of its start"
                )
            optimization = UnitOptimization(
                micro, grid, opt.pop("volume_fraction", None), material=mat, **opt
            )
        else:
            for key in UNIT_SETTINGS:
                if key in opt:
                    raise ConfigError(f"optimization.{key}: for a design of units")
            default = 1.0 if micro is None else float(micro.domain.lengths[0])
            cell_size = _float("optimization.cell_size", opt.pop("cell_size", default))
            if not cell_size > 0:
                raise ConfigError("optimization.cell_size: must be positive")
            if micro is not None:
                opt.setdefault("initial", initial_density(micro, grid))
                opt.setdefault("volume_fraction", float(np.mean(opt["initial"])))
            if "volume_fraction" not in opt:
                raise ConfigError(
                    "optimization.volume_fraction: required (but for a design of units, or a "
                    "start that gives it)"
                )
            volume = opt.pop("volume_fraction")
            optimization = CellOptimization(
                grid, volume, material=mat, voxel_size=cell_size / grid[0], **opt
            )
    except ConfigError:
        raise
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"optimization: {exc}") from None
    out = _mapping("outputs", data.get("outputs"))
    _check_keys(
        "outputs", out, {"directory", "name", "image", "density", "geometry", "check_refinement"}
    )
    check = _natural("outputs.check_refinement", out.get("check_refinement", 2))
    directory = _folder(out, "morphogen_optimization", base)
    return OptimizationConfig(
        optimization=optimization,
        seed=seed,
        directory=directory,
        name=_name(out, "cell"),
        image=_list_of("outputs.image", out.get("image"), IMAGE_FORMATS),
        density=_list_of("outputs.density", out.get("density"), IMAGE_FORMATS),
        geometry=_list_of("outputs.geometry", out.get("geometry"), ("json",)),
        source=data,
        check_refinement=check,
        validation=validation,
        threads=_threads(data),
    )


def _intensity(opt: dict, grid, seed, material, start):
    """The design of intensity of a configuration and the number of realizations checked
    at the end."""
    from morphogen.domain import Domain

    if start is not None:
        raise ConfigError(
            "optimization.start: a design of intensity draws realizations of its model "
            "(optimization.model), not a morphology"
        )
    if not isinstance(opt.get("model"), dict):
        raise ConfigError(
            "optimization.model: a design of intensity needs a random model of units (a "
            "mapping with a 'type': Boolean or Cox spheres, fibres, a tessellation...)"
        )
    if "volume_fraction" not in opt:
        raise ConfigError("optimization.volume_fraction: the mean volume of the units kept")
    for key in UNIT_SETTINGS:
        if key in opt and key != "supersampling":
            raise ConfigError(f"optimization.{key}: for a design of units")
    validation = _natural("optimization.validation", opt.pop("validation", 8))
    cell_size = _float("optimization.cell_size", opt.pop("cell_size", 1.0))
    if not cell_size > 0:
        raise ConfigError("optimization.cell_size: must be positive")
    size = tuple(cell_size * n / grid[0] for n in grid)
    model = opt.pop("model")
    volume = opt.pop("volume_fraction")
    domain = Domain(size=size, periodic=True)
    optimization = IntensityOptimization(
        model, grid, volume, domain=domain, seed=0 if seed is None else seed,
        material=material, **opt,
    )  # fmt: skip
    return validation, optimization


def _compliances(design: CellDesign) -> dict:
    """The compliances ``S = C^-1`` of the elastic tensors of a design (of its densities and
    thresholded), in their notation; None where a tensor is singular or incomplete (the
    tensor of the densities of a planar cell has its in-plane entries only); none for the
    conductivity."""
    from morphogen.homogenization.postprocess import NOTATION, compliance

    if np.shape(design.tensor) != (6, 6):
        return {}
    out = {"notation": NOTATION}
    for key, tensor in (("compliance", design.tensor), ("binary_compliance", design.binary_tensor)):
        inverse = compliance(tensor)  # (NaN: a thresholded design that falls apart)
        out[key] = None if np.isnan(inverse).any() else inverse
    return out


def write_results(design: CellDesign, cfg: OptimizationConfig) -> Path:
    """Write ``optimization.json`` and ``history.csv``, then the files of the design."""
    from morphogen import pipeline

    outdir = cfg.directory
    outdir.mkdir(parents=True, exist_ok=True)
    micro = design.to_microstructure()
    if isinstance(design, (UnitDesign, IntensityDesign)):  # units, on the grid of the design
        image = micro.voxelize(shape=design.density.shape)
    else:
        image = micro.voxelize()
    extra = {}
    if isinstance(design, IntensityDesign):  # the model designed and its checks
        generate = {"model": design.model.to_config(), "domain": design.domain.to_dict()}
        (outdir / f"{cfg.name}_model.json").write_text(
            json.dumps(to_jsonable(generate), indent=2) + "\n", encoding="utf-8"
        )
        extra = {"model": generate["model"], **design.summary()}
    rows = [
        dict(zip(design.history, values, strict=True))
        for values in zip(*design.history.values(), strict=True)
    ]
    pipeline.write_rows(outdir / "history.csv", rows)
    data = {
        "versions": pipeline.versions(),
        "config": cfg.source,
        "settings": design.settings,
        "seed": cfg.seed,
        "iterations": design.iterations,
        "converged": design.converged,
        "objective": design.objective,
        "volume_fraction": design.volume_fraction,
        "binary_fraction": design.binary_fraction,
        "tensor": design.tensor,
        "binary_tensor": design.binary_tensor,
        **_compliances(design),
        "properties": design.properties(),
        "density_properties": design.properties(design.tensor),
        "hinges": design.hinges,
        "check": design.check,
        "time_s": design.time_s,
        **extra,
    }
    (outdir / "optimization.json").write_text(
        json.dumps(to_jsonable(data), indent=2) + "\n", encoding="utf-8"
    )
    fields = {"": image}  # the files of the design last: the results are kept if one fails
    if cfg.density:
        fields["_density"] = image.with_data(design.density.astype(np.float32), name="density")
    if cfg.density and isinstance(design, IntensityDesign):
        retention = design.retention_field().astype(np.float32)
        fields["_retention"] = image.with_data(retention, name="retention")
    for suffix, field in fields.items():
        for fmt in cfg.density if suffix else cfg.image:
            io.save_image(field, outdir / f"{cfg.name}{suffix}.{fmt}")
    for fmt in cfg.geometry:
        io.save_microstructure(micro, outdir / f"{cfg.name}.{fmt}")
    return outdir


def run_optimization(cfg: OptimizationConfig, callback=None) -> tuple[CellDesign, Path]:
    """The topology optimization of a configuration: the optimized cell (checked on a refined grid
    with ``check_refinement``) and the folder of its results; ``callback`` follows the
    iterations."""
    if cfg.threads is not None:
        set_num_threads(cfg.threads)
    t0 = time.time()
    design = cfg.optimization.run(np.random.default_rng(cfg.seed), callback=callback)
    if isinstance(design, IntensityDesign) and cfg.validation > 0:
        design.validation = design.validate(cfg.validation)
    design.time_s = time.time() - t0
    if cfg.check_refinement > 1:
        design.check = {
            "refinement": cfg.check_refinement,
            "properties": design.refined_properties(cfg.check_refinement),
        }
    return design, write_results(design, cfg)
