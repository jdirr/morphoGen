"""Configuration files of structures from CAD files (``morphogen structure``), and parts
filled with an architecture.

Example (a bracket of 316L steel made of a gyroid sheet at 30 % of solid)::

    structure:
      part: bracket.step               # STEP, IGES, BREP, STL, OBJ, PLY, 3MF, 3DM, CATPart...
      unit: millimeter                 # the unit of the analysis (default: the file's)
      mesh: {size: 3.0, order: 2}      # 10-node tetrahedra of 3 mm at most
      material:
        architecture:                  # the effective stiffness of a periodic cell
          model: {type: tpms, surface: gyroid, variant: sheet, cell_size: 5.0}
          volume_fraction: 0.3
          solid: stainless_316l        # a material of the library, or a mapping
          units: MPa mm t/mm^3         # the units of the values of the library
          voxels: 40
        rotation: {axis: [0, 0, 1], angle: 0}
      conditions:
        - {type: fixed, faces: [12, 13]}
        - {type: force, plane: {x: max}, value: [0, 0, -500]}
        - {type: gravity, value: [0, 0, -9810]}
      local: {points: 3}               # the stresses of the cell at the most loaded points
      fill: {shell: 0.8, resolution: 160, formats: [stl, 3mf]}
    outputs:
      directory: out/bracket
      fields: [vtu]                    # vtu, xdmf
      solvers: [abaqus, calculix, code_aster]
      run: [calculix]                  # solved by CalculiX too, its results for ParaView

``part`` may also describe a simple part, written as ``part.step`` in the output
directory (:func:`morphogen.io.cad.shape_step`): ``{box: {size: [120, 30, 20]}, holes:
[{center: [90, 15], radius: 6, axis: z}]}``. ``material`` gives one material to all the
solids (``materials``: one per solid, by name or index): an ``architecture``
(:func:`~morphogen.structures.material.effective_material`: ``model``,
``volume_fraction``, ``solid`` or ``materials``, ``units``, ``cell_size``, ``voxels``,
``method``, ``mesh_size``, ``seed``, ``tolerance``), a ``stiffness`` (6 x 6, Voigt order,
engineering shears), or a material of morphoGen (``young`` and ``poisson``, a ``library``
name...), with its ``density`` and the ``rotation`` of its axes in the part.

Results: ``structure.json`` (the part, its mesh, the materials, the conditions with their
reactions and resultants, the extreme displacement and stress, the compliance, the local
stresses of the architecture, the files), the fields (``structure.vtu``,
``structure.xdmf``), the inputs of the solvers (``structure_abaqus.inp``,
``structure_calculix.inp``, ``code_aster/``) and the filled part (``filled.stl``...).

``thermal`` conducts heat in the part first (:class:`~morphogen.structures.thermal.
ThermalProblem`): its ``conditions`` (``temperature``, ``flux``, ``heat``, ``convection``,
``source``; their values numbers or tables ``[[t, value]...]``), steady, or ``transient``
(``duration``, ``steps``, ``theta``, ``initial``, ``save``); the materials need their
conductivity (``conductivity`` of a material, ``thermal: true`` of an architecture) and,
transient, their heat ``capacity`` per unit volume (that of the library for its
materials). Its temperature then strains the part from the ``reference`` temperature at
which it is free of stress (the ``initial`` temperature of a transient by default; given in
a steady state), unless ``stresses: false``; without ``conditions`` the part only conducts
heat. Results: ``thermal`` in ``structure.json`` (the extreme temperatures, the heat
entering through each condition), the fields ``structure_thermal.vtu`` (the temperature,
its gradient and the heat flux), or of a transient ``structure_thermal/`` (a file per time
kept and the collection ``structure_thermal.pvd``), and the temperature among the fields of
the analysis. Example::

    structure:
      part: {box: {size: [100, 20, 10]}}
      unit: millimeter
      mesh: {size: 4.0, order: 2}
      material:
        architecture:
          model: {type: tpms, surface: gyroid, variant: sheet, cell_size: 5.0}
          volume_fraction: 0.3
          solid: stainless_316l
          units: {stress: MPa, length: mm, density: t/mm^3, specific_heat: mJ/(Mg K)}
          thermal: true
      thermal:
        conditions:
          - {type: temperature, plane: {x: min}, value: [[0, 20], [60, 220]]}
          - {type: convection, plane: {x: max}, value: 0.025, ambient: 20}
        transient: {duration: 600, steps: 120, initial: 20, save: 10}
      conditions:
        - {type: fixed, plane: {x: min}}

``run: [calculix]`` solves the analysis with CalculiX in ``calculix/``
(:func:`~morphogen.structures.exports.solve_with_calculix`: ``structure.inp``, its
results ``structure.frd`` and ``structure.dat``, ``structure.vtu`` and ``structure.pvd``
for ParaView and the script ``structure_paraview.py`` that shows them), and
``structure.json`` gives its largest displacement and von Mises stress, its reactions and
their differences with those of morphoGen (``calculix``).
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._utils import as_name, as_phase, check_keys, to_jsonable
from morphogen.config import ConfigError
from morphogen.config._checks import (
    _array,
    _by_phase,
    _check_keys,
    _file,
    _float,
    _floats,
    _folder,
    _given,
    _integer,
    _items,
    _list_of,
    _mapping,
    _name,
    _numbers,
    _optional,
    _positive_float,
    _positive_int,
    _switch,
    _threads,
)
from morphogen.config._files import _model_paths, _read_source
from morphogen.settings import set_num_threads

#: The keys of the section ``structure`` and of its parts
SECTION = {"part", "unit", "file_unit", "angle", "mesh", "material", "materials", "conditions",
           "solver", "local", "fill", "integration", "thermal"}  # fmt: skip
MESH = {"size", "order", "min_size", "curvature", "optimize"}
#: The keys of a material beside its ``architecture``
MATERIAL = {"architecture", "density", "rotation", "units", "name"}
#: Those of a material given by its stiffness
STIFFNESS = {"stiffness", "expansion", "conductivity", "capacity", "density", "rotation",
             "units", "name"}  # fmt: skip
ARCHITECTURE = {"model", "volume_fraction", "solid", "materials", "units", "cell_size",
                "voxels", "method", "mesh_size", "seed", "tolerance", "thermal",
                "capacity"}  # fmt: skip
#: The keys of the conduction of heat (``thermal``) and of its transient
THERMAL = {"conditions", "transient", "reference", "stresses"}
TRANSIENT = {"duration", "steps", "theta", "initial", "save"}
SOLVER = {"method", "tolerance"}
LOCAL = {"points", "candidates", "strength"}
FILL = {"model", "shell", "resolution", "formats"}
OUTPUTS = {"directory", "fields", "solvers", "name", "run"}
#: The solvers that a configuration runs on its analysis
RUNS = ("calculix",)
#: The formats of the filled part
FILL_FORMATS = ("stl", "3mf", "step", "3dm")


@dataclass
class StructureConfig:
    """A validated configuration (see the module)."""

    part: object
    unit: str | None
    file_unit: str | None
    angle: float
    mesh: dict
    material: dict | None
    materials: dict | None
    conditions: list
    solver: dict
    local: dict | None
    fill: dict | None
    integration: str
    directory: Path
    fields: list
    solvers: list
    name: str
    base: Path
    run: list = field(default_factory=list)
    source: dict = field(default_factory=dict)
    thermal: dict | None = None
    #: The number of threads (None: that of the program)
    threads: int | None = None


def _library_strength(spec, units) -> float | None:
    """The yield strength of a material of the library named by ``spec`` (in the unit of
    the stresses of ``units``), or None."""
    from morphogen import library as lib

    name = as_name(spec.get("library") if isinstance(spec, dict) else spec)
    if name is None:
        return None
    try:
        unit = dict((k, n) for k, n, _ in lib.Units.parse(units).chosen).get("stress", "Pa")
        return float(lib.entry(name).value("yield_strength", unit))
    except (ValueError, KeyError, TypeError):
        return None


def structure_material(spec):
    """The :class:`~morphogen.structures.material.EffectiveMaterial` of a ``material``
    mapping (see the module); an architecture is homogenized here."""
    from morphogen import library as lib
    from morphogen.homogenization.materials import Material
    from morphogen.structures.material import EffectiveMaterial, effective_material

    if isinstance(spec, EffectiveMaterial):
        return spec
    spec = dict(spec)
    if "architecture" in spec:
        check_keys("material (an architecture)", spec, MATERIAL)
    elif "stiffness" in spec:
        check_keys("material (a stiffness)", spec, STIFFNESS)
    rotation = spec.pop("rotation", None)
    rotation = rotation if _given(rotation) else None
    name = spec.pop("name", None)
    density = spec.pop("density", None)
    units = spec.pop("units", None)
    if "architecture" in spec:
        arch = spec.pop("architecture")
        out = effective_material(**_architecture(arch, units), rotation=rotation, name=name)
        if density is not None:
            out.density = float(density)
        return out
    capacity = spec.pop("capacity", None)
    if "stiffness" in spec:
        stiffness = spec.pop("stiffness")
        thermal = {k: spec.pop(k) for k in ("expansion", "conductivity") if k in spec}
        return EffectiveMaterial(stiffness, rotation=rotation,
                                 density=density, name=name or "stiffness", capacity=capacity,
                                 **thermal)  # fmt: skip
    if density is not None:
        spec["density"] = density
    named = spec if len(spec) != 1 or "library" not in spec else spec["library"]
    if capacity is None:
        from morphogen.structures.material import _library_capacity

        capacity = _library_capacity(named, lib.Units.parse(units))
    material = Material.from_config(named, units=lib.Units.parse(units))
    return EffectiveMaterial.from_material(material, rotation=rotation, capacity=capacity,
                                           name=name or "material")  # fmt: skip


def _architecture(spec: dict, units=None) -> dict:
    """The arguments of :func:`~morphogen.structures.material.effective_material` of an
    ``architecture`` (see the module), its model and its materials made; ``units``: those of
    the material that has it, unless the architecture, or its materials, give their own."""
    from morphogen import library as lib
    from morphogen.homogenization.materials import Material, materials_from_config
    from morphogen.structures.material import architecture_model

    arch = dict(spec)
    _check_keys("material.architecture", arch, ARCHITECTURE, {"model"})
    solid, materials = arch.pop("solid", None), arch.pop("materials", None)
    if (solid is None) == (materials is None):
        raise ValueError("material.architecture: solid (its phase 1) or materials")
    phases, options = lib.split_options(materials)
    given = (options.get("units"), arch.pop("units", None), units)
    chosen = lib.Units.parse(next((names for names in given if names is not None), None))
    if arch.get("thermal") and arch.get("capacity") is None:
        named = {1: solid} if materials is None else phases
        arch["capacity"] = _named_capacity(named, chosen, lib.options_library(options))
    if solid is not None:
        solid = Material.from_config(solid, units=chosen)
    else:
        materials = materials_from_config({**materials, "units": chosen})
    arch["model"] = architecture_model(arch["model"], arch.pop("volume_fraction", None))
    return {**arch, "solid": solid, "materials": materials}


def _named_capacity(phases: dict, units, library) -> dict | None:
    """The heat capacity per unit volume of the materials of an architecture (its ``phases``)
    that are named in the ``library``, None when one is not known."""
    from morphogen.structures.material import _library_capacity

    values = {}
    for phase, spec in phases.items():
        if spec == "void" or (isinstance(spec, dict) and spec.get("void")):
            continue
        value = _library_capacity(spec, units, library)
        if value is None:
            return None
        values[as_phase(phase)] = value
    return values or None


def _material_strength(spec) -> float | None:
    """The yield strength of the solid of an architecture named in the library."""
    if not isinstance(spec, dict) or "architecture" not in spec:
        return None
    arch = spec["architecture"]
    units = spec.get("units") if arch.get("units") is None else arch["units"]
    return _library_strength(arch.get("solid"), units)


def load_structure_config(source, *, base_dir=None) -> StructureConfig:
    """Validate a configuration (file path or mapping; see the module)."""
    from morphogen.homogenization.fe import integration_of
    from morphogen.homogenization.solvers import METHODS
    from morphogen.io.cad import check_shape, mesh_cad, unit_name
    from morphogen.models.base import model_from_config
    from morphogen.structures.conditions import Condition
    from morphogen.structures.exports import FIELD_FORMATS, SOLVERS
    from morphogen.structures.problem import StructuralProblem

    data, base = _read_source(source, base_dir, "structure")
    _check_keys("configuration", data, {"structure", "outputs", "version", "threads"},
                {"structure"})  # fmt: skip
    sec = _mapping("structure", data["structure"])
    _check_keys("structure", sec, SECTION, {"part"})
    part = sec["part"]
    if isinstance(part, dict):
        try:
            check_shape(part)
        except ValueError as exc:
            raise ConfigError(f"structure.{exc}") from None
    else:
        part = _file("structure.part", part, base)
    units = {}
    for key in ("unit", "file_unit"):
        try:
            units[key] = None if sec.get(key) is None else unit_name(sec[key])
        except ValueError as exc:
            raise ConfigError(f"structure.{key}: {str(exc).removeprefix('unit: ')}") from None
    mesh = _mapping("structure.mesh", sec.get("mesh"))
    _check_keys("structure.mesh", mesh, MESH)
    mesh = _numbers("structure.mesh", mesh, mesh_cad)
    if mesh.get("order", 1) not in (1, 2):
        raise ConfigError("structure.mesh.order: 1 or 2")
    if mesh.get("size"):  # (0: its default)
        _positive_float("structure.mesh.size", mesh["size"])
    if (sec.get("material") is None) == (sec.get("materials") is None):
        raise ConfigError("structure: material (all the solids) or materials (one per solid)")
    material = materials = None
    if sec.get("material") is not None:
        material = _checked_material(sec["material"], "structure.material", base)
    else:
        materials = {
            str(k): _checked_material(v, f"structure.materials.{k}", base)
            for k, v in _mapping("structure.materials", sec["materials"]).items()
        }
    conditions = _items("structure.conditions", sec.get("conditions") or [])
    thermal = _thermal_config(sec.get("thermal"), bool(conditions))
    if not conditions and thermal is None:
        raise ConfigError("structure.conditions: the supports and loads of the part (or "
                          "thermal: the conduction of heat in it)")  # fmt: skip
    try:
        for k, c in enumerate(conditions):
            Condition.from_config(c, k)
    except ValueError as exc:
        raise ConfigError(f"structure.{exc}") from None
    solver = _mapping("structure.solver", sec.get("solver"))
    _check_keys("structure.solver", solver, SOLVER)
    solver = _numbers("structure.solver", solver, StructuralProblem.solve)
    if solver.get("method", "auto") not in METHODS:
        raise ConfigError(f"structure.solver.method: one of {', '.join(METHODS)}")
    local = sec.get("local")
    local = _optional("structure.local", {} if local is None else local)  # (false: none)
    if local is not None:
        _check_keys("structure.local", local, LOCAL)
        local = _numbers("structure.local", local, StructuralProblem.solve)
        for key in local.keys() & {"points", "candidates"}:
            _positive_int(f"structure.local.{key}", local[key])
    fill = _optional("structure.fill", sec.get("fill"))
    if fill is not None:
        _check_keys("structure.fill", fill, FILL)
        fill = _numbers("structure.fill", fill, fill_part)
        if not 16 <= _integer("structure.fill.resolution", fill.get("resolution", 128)) <= 1024:
            raise ConfigError(
                "structure.fill.resolution: from 16 to 1024 nodes along the longest edge"
            )
        formats = _list_of("structure.fill.formats", fill.get("formats"), FILL_FORMATS, "stl")
        fill["formats"] = formats
        if fill.get("model") is None:
            solids = [material] if materials is None else materials.values()
            if not any("architecture" in spec for spec in solids):
                raise ConfigError("structure.fill.model: the model that fills the part (its "
                                  "material is not an architecture)")  # fmt: skip
        else:
            fill["model"] = _model_paths(_mapping("structure.fill.model", fill["model"]), base)
            try:
                model_from_config(fill["model"])
            except (TypeError, ValueError, KeyError) as exc:
                raise ConfigError(f"structure.fill.model: {exc}") from None
    try:
        integration = integration_of(sec.get("integration"))
    except ValueError as exc:
        raise ConfigError(f"structure.{exc}") from None
    out = _mapping("outputs", data.get("outputs"))
    _check_keys("outputs", out, OUTPUTS)
    directory = _folder(out, "morphogen_structure", base)
    fields = _list_of("outputs.fields", out.get("fields"), FIELD_FORMATS, "vtu")
    solvers = _list_of("outputs.solvers", out.get("solvers"), SOLVERS)
    runs = _list_of("outputs.run", out.get("run"), RUNS)
    return StructureConfig(part=part, **units,
                           angle=_float("structure.angle", sec.get("angle", 40.0)),
                           mesh=mesh, material=material,
                           materials=materials, conditions=conditions, solver=solver,
                           local=local, fill=fill, integration=integration,
                           directory=directory, fields=fields, solvers=solvers,
                           name=_name(out, "structure"), base=base,
                           source=data, run=runs, thermal=thermal,
                           threads=_threads(data))  # fmt: skip


def _thermal_config(spec, stressed: bool) -> dict | None:
    """The validated section ``thermal`` (see the module), or None."""
    from morphogen.structures.thermal import ThermalCondition, ThermalProblem

    spec = _optional("structure.thermal", spec)
    if spec is None:
        return None
    _check_keys("structure.thermal", spec, THERMAL, {"conditions"})
    conditions = _items("structure.thermal.conditions", spec["conditions"] or [])
    if not conditions:
        raise ConfigError("structure.thermal.conditions: the temperatures, fluxes, exchanges "
                          "and sources of the part")  # fmt: skip
    try:
        for k, c in enumerate(conditions):
            ThermalCondition.from_config(c, k)
    except ValueError as exc:
        raise ConfigError(f"structure.thermal.{exc}") from None
    where = "structure.thermal.transient"
    transient = _optional(where, spec.get("transient"))
    if transient is not None:
        _check_keys(where, transient, TRANSIENT, {"duration", "steps"})
        transient = {k: v for k, v in transient.items() if v is not None}  # (None: the default)
        nodal = not np.isscalar(transient.get("initial", 0.0))
        if nodal:  # (one per node)
            transient["initial"] = _floats(f"{where}.initial", transient["initial"])
        others = ["initial"] if nodal else []
        transient = _numbers(where, transient, ThermalProblem.transient, *others)
        if not (0 < transient["duration"] < math.inf and transient["steps"] >= 1):
            raise ConfigError(f"{where}: a finite positive duration, one step or more")
        if not 0.5 <= transient.get("theta", 1.0) <= 1.0:
            raise ConfigError(f"{where}.theta: between 0.5 (Crank-Nicolson) and 1 (backward Euler)")
    stresses = _switch("structure.thermal.stresses", spec, True)
    reference = spec.get("reference")
    if reference is None and transient is not None:
        initial = transient.get("initial", 0.0)
        reference = float(initial) if np.isscalar(initial) else None
    if stressed and stresses and reference is None:
        raise ConfigError("structure.thermal.reference: the temperature at which the part is "
                          "free of stress")  # fmt: skip
    return {"conditions": conditions, "transient": transient, "stresses": stresses,
            "reference": (None if reference is None
                          else _float("structure.thermal.reference", reference))}  # fmt: skip


def _checked_material(spec, where: str, base: Path) -> dict:
    """A material, its numbers read and its files taken from the folder ``base``; it is made as
    :func:`structure_material` does, but for the computation of the cell of an architecture:
    its model, its materials and its edges only."""
    from morphogen.homogenization.materials import files_from
    from morphogen.structures.material import _cell_size, effective_material, rotation_matrix

    spec = files_from({where: _mapping(where, spec)}, base)[where]
    if not spec:
        raise ConfigError(f"{where}: its properties, or its architecture")
    if "architecture" not in spec:
        try:
            structure_material(spec)
        except (TypeError, ValueError, KeyError) as exc:
            raise ConfigError(f"{where}: {exc}") from None
        return spec
    _check_keys(where, spec, MATERIAL)
    if spec.get("density") is not None:
        spec["density"] = _float(f"{where}.density", spec["density"])
    at = f"{where}.architecture"
    arch = _mapping(at, spec["architecture"])
    _check_keys(at, arch, ARCHITECTURE, {"model"})
    if ("solid" in arch) == ("materials" in arch):
        raise ConfigError(f"{at}: solid (its phase 1) or materials")
    arch["model"] = _model_paths(arch["model"], base)
    if "solid" in arch:
        arch["solid"] = files_from({1: arch["solid"]}, base)[1]
    else:
        arch["materials"] = files_from(_mapping(f"{at}.materials", arch["materials"]), base)
    if arch.get("method", "fft") not in ("fft", "fe"):
        raise ConfigError(f"{at}.method: fft or fe")
    arch = _numbers(at, arch, effective_material, "seed")
    if arch.get("seed") is not None:  # (null: another at each run)
        arch["seed"] = _integer(f"{at}.seed", arch["seed"])
    if arch.get("mesh_size"):
        _positive_float(f"{at}.mesh_size", arch["mesh_size"])
    if "voxels" in arch:
        _positive_int(f"{at}.voxels", arch["voxels"])
    if arch.get("cell_size") is not None:
        arch["cell_size"] = _array(f"{at}.cell_size", arch["cell_size"])
    capacity = arch.get("capacity")
    if isinstance(capacity, dict):
        arch["capacity"] = {p: _float(f"{at}.capacity.{p}", c)
                            for p, c in _by_phase(f"{at}.capacity", capacity).items()}  # fmt: skip
    elif capacity is not None:
        arch["capacity"] = _float(f"{at}.capacity", capacity)
    try:
        cell = _architecture(arch, spec.get("units"))
        _cell_size(cell["model"], cell.get("cell_size"))
    except ConfigError:
        raise
    except (TypeError, ValueError, KeyError) as exc:
        raise ConfigError(f"{at}: {exc}") from None
    try:
        if _given(spec.get("rotation")):
            rotation_matrix(spec["rotation"])
    except ValueError as exc:
        raise ConfigError(f"{where}.{exc}") from None
    return {**spec, "architecture": arch}


def fill_part(body, infill: dict, *, shell: float = 0.0, resolution: int = 128,
              formats=("stl",), directory=".", name: str = "filled") -> dict:  # fmt: skip
    """The envelope of a part (:class:`~morphogen.io.cad.CadBody`) filled with the model
    ``infill`` (a configuration) inside a ``shell``, on ``resolution`` nodes along the
    longest edge of its box (:func:`morphogen.interop.cad.fill`), written in ``directory``
    as ``<name>.<format>`` (STL, 3MF, STEP, 3DM in the unit of the part); the files, the
    volumes of the body and of the filled part, and their ratio (the filled fraction)."""
    from morphogen.interop.cad import fill
    from morphogen.io.meshes import write_stl
    from morphogen.io.printing import UNITS_3MF, UNITS_STEP, write_3mf, write_step

    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    filled = fill(body.surface, dict(infill), shell=float(shell), resolution=int(resolution),
                  folder=directory)  # fmt: skip
    files = {}
    for fmt in formats:
        target = directory / f"{name}.{fmt}"
        if fmt == "stl":
            write_stl(target, filled.part)
        elif fmt == "3mf":
            if body.unit not in UNITS_3MF:
                raise ValueError(f"3MF files: a unit among {', '.join(UNITS_3MF)}")
            write_3mf(target, [(name, filled.part)], unit=body.unit)
        elif fmt == "step":
            if body.unit not in UNITS_STEP:
                raise ValueError(f"STEP files: a unit among {', '.join(UNITS_STEP)}")
            write_step(target, [(name, filled.part)], unit=body.unit)
        elif fmt == "3dm":
            from morphogen.io.rhino import write_3dm

            write_3dm(target, [(name, filled.part)], unit=body.unit)
        else:
            raise ValueError(f"formats: among {', '.join(FILL_FORMATS)}, not {fmt!r}")
        files[fmt] = str(target)
    with_file = directory / "body_filled.stl"
    if with_file.exists():
        with_file.unlink()
    return {"files": files, "body_volume": filled.body_volume, "part_volume": filled.part_volume,
            "fraction": filled.volume_fraction, "model": dict(infill), "shell": float(shell),
            "resolution": int(resolution), "faces": len(filled.part.faces)}  # fmt: skip


def run_structure(cfg: StructureConfig, *, log=None) -> tuple[dict, Path]:
    """Run a configuration: the part read and meshed, its materials homogenized, the
    analysis solved and its results written (see the module); the summary and the output
    directory."""
    from morphogen import __version__
    from morphogen.io.cad import mesh_cad, read_cad, shape_step
    from morphogen.structures.exports import (
        solve_with_calculix,
        write_abaqus,
        write_code_aster,
        write_fields,
    )
    from morphogen.structures.problem import StructuralProblem

    if cfg.threads is not None:
        set_num_threads(cfg.threads)
    say = log or (lambda *args: None)
    if "calculix" in cfg.run:
        from morphogen.io.calculix import ccx_executable

        if ccx_executable() is None:
            raise RuntimeError("outputs.run: CalculiX not found (ccx on the PATH, or the "
                               "variable MORPHOGEN_CCX)")  # fmt: skip
    t0 = time.perf_counter()
    outdir = cfg.directory
    outdir.mkdir(parents=True, exist_ok=True)
    part, unit = cfg.part, cfg.unit
    if isinstance(part, dict):  # a simple part, in the unit of the analysis
        unit = unit or "millimeter"
        part = shape_step(outdir / "part.step", part, unit=unit)
    say(f"reading {Path(part).name}")
    body = read_cad(part, unit=unit, file_unit=cfg.file_unit, angle=cfg.angle)
    say(f"the part: {len(body.solids)} solid(s), {len(body.boundary_faces)} faces, volume "
        f"{body.volume:.6g} {body.unit}^3")  # fmt: skip
    mesh = mesh_cad(body, **cfg.mesh)
    say(f"the mesh: {mesh.mesh.n_elements} elements of order {mesh.order}, "
        f"{mesh.mesh.n_nodes} nodes")  # fmt: skip
    strength = None
    if cfg.material is not None:
        if "architecture" in cfg.material:
            say("homogenizing the architecture")
        materials = structure_material(cfg.material)
        strength = _material_strength(cfg.material)
    else:
        materials = {}
        for k, spec in cfg.materials.items():
            if "architecture" in spec:
                say(f"homogenizing the architecture of {k}")
            materials[str(k)] = structure_material(spec)
    files: dict = {}
    summary = {"morphogen": __version__, "part": body.summary(), "mesh": mesh.summary()}
    heat = None
    if cfg.thermal is not None:
        heat = _conduct(cfg, mesh, materials, outdir, files, say)
        summary["thermal"] = {"conditions": [c.to_dict() for c in heat.problem.conditions],
                              "transient": cfg.thermal["transient"],
                              "results": heat.summary()}  # fmt: skip
    if not cfg.conditions:
        from morphogen.structures.problem import solid_materials

        solids = solid_materials(mesh, materials)
        summary["materials"] = [m.summary() for m in solids]
        _fill(cfg, solids, body, outdir, files, summary, say)
        return _finish(cfg, summary, files, outdir, t0)
    stressed = heat is not None and cfg.thermal["stresses"]
    problem = StructuralProblem(
        mesh,
        materials,
        cfg.conditions,
        integration=cfg.integration,
        temperature=heat if stressed else None,
        reference=cfg.thermal["reference"] if stressed else 0.0,
    )
    options = dict(cfg.local or {})  # (points, candidates, strength)
    if options.get("strength") is None:
        options["strength"] = strength
    say("solving")
    result = problem.solve(solver=cfg.solver.get("method", "auto"),
                           tolerance=cfg.solver.get("tolerance", 1e-10),
                           local=cfg.local is not None, **options)  # fmt: skip
    for fmt in cfg.fields:
        files[fmt] = str(write_fields(outdir / f"{cfg.name}.{fmt}", result))
    for solver in cfg.solvers:
        if solver == "code_aster":
            written = write_code_aster(outdir / "code_aster", result, name=cfg.name)
            files[solver] = [str(p) for p in written]
        else:
            target = outdir / f"{cfg.name}_{solver}.inp"
            files[solver] = str(write_abaqus(target, result, flavour=solver))
    summary.update({
        "materials": [m.summary() for m in problem.materials],
        "conditions": [c.to_dict() for c in problem.conditions],
        "results": result.summary(),
    })  # fmt: skip
    if "calculix" in cfg.run:
        say("solving with CalculiX")
        check = solve_with_calculix(result, outdir / "calculix", name=cfg.name)
        summary["calculix"] = check.summary()
        files["calculix_run"] = {k: str(v) for k, v in check.files.items()}
    _fill(cfg, problem.materials, body, outdir, files, summary, say)
    return _finish(cfg, summary, files, outdir, t0)


def _fill(cfg: StructureConfig, materials: list, body, outdir: Path, files: dict,
          summary: dict, say) -> None:  # fmt: skip
    """The part filled with the architecture of its first material (``fill``)."""
    if cfg.fill is None:
        return
    infill = cfg.fill.get("model")
    if infill is None:
        model = materials[0].model
        if model is None:
            raise ValueError("structure.fill.model: the model that fills the part (the "
                             "material is not an architecture)")  # fmt: skip
        infill = dict(model)
    say("filling the part")
    options = {k: v for k, v in cfg.fill.items() if k != "model"}
    filled = fill_part(body, infill, **options, directory=outdir)
    filled["relative_density"] = materials[0].relative_density
    files["filled"] = filled["files"]
    summary["fill"] = filled


def _conduct(cfg: StructureConfig, mesh, materials, outdir: Path, files: dict, say):
    """The conduction of heat of a configuration, solved and its fields written."""
    from morphogen.structures.thermal import ThermalProblem

    spec = cfg.thermal
    problem = ThermalProblem(mesh, materials, spec["conditions"])
    method = cfg.solver.get("method", "auto")
    tolerance = cfg.solver.get("tolerance", 1e-10)
    transient = spec["transient"]
    if transient is None:
        say("conducting heat (steady)")
        heat = problem.solve(solver=method, tolerance=tolerance)
        if "vtu" in cfg.fields:
            files["thermal"] = str(heat.write_vtu(outdir / f"{cfg.name}_thermal.vtu"))
        return heat
    say(f"conducting heat ({transient['steps']} steps)")
    heat = problem.transient(**transient, solver="direct" if method == "auto" else method,
                             tolerance=tolerance)  # fmt: skip
    if "vtu" in cfg.fields:
        files["thermal"] = str(heat.write_series(outdir / f"{cfg.name}_thermal",
                                                 f"{cfg.name}_thermal"))  # fmt: skip
    return heat


def _finish(cfg: StructureConfig, summary: dict, files: dict, outdir: Path,
            t0: float) -> tuple[dict, Path]:  # fmt: skip
    """The summary completed and written (``<name>.json``)."""
    summary["files"] = files
    summary["time_s"] = round(time.perf_counter() - t0, 3)
    target = outdir / f"{cfg.name}.json"
    target.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return summary, outdir


__all__ = [
    "FILL_FORMATS",
    "RUNS",
    "THERMAL",
    "TRANSIENT",
    "StructureConfig",
    "fill_part",
    "load_structure_config",
    "run_structure",
    "structure_material",
]
