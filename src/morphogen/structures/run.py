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

**A part made of grains.** The ``polycrystal`` of a material has the elasticity of its
``crystal`` (a material of the library or a mapping) and its texture: uniform, or the
``orientations`` of a sample (a list of Euler angles in degrees, or a text file of three
columns); its effective behaviour is the self-consistent one. ``grains`` then draws the
grains in the part and gives the stress of each
(:mod:`morphogen.structures.grains`): their ``size`` (a mean diameter, or ``{surface, core,
depth}``: finer near the surface), ``seed``, ``hard_core``, the interactions of the
``neighbours`` (true by default), the ``measure`` ranked (``von_mises``, ``principal``, or the
resolved shear stress of a family of slip systems), and ``largest`` (true by default: the law
of the largest over the parts that one can draw). With ``resolved: true`` (or ``{per_diameter:
4}``, the elements across a grain) the mesh follows the grains and each has its crystal
(:mod:`morphogen.structures.resolved`). Results: ``grains`` in ``structure.json`` and
the table ``structure_grains.csv``. Example::

    structure:
      part: {box: {size: [20, 10, 4]}, holes: [{center: [10, 5], radius: 2, axis: z}]}
      unit: millimeter
      mesh: {size: 1.0, order: 2}
      material:
        polycrystal:
          crystal: {cubic: [259.6e3, 179.0e3, 109.6e3]}
        density: 8.2e-9
      grains: {size: 1.0, seed: 1, measure: octahedral}
      conditions:
        - {type: fixed, plane: {x: min}}
        - {type: centrifugal, value: {rpm: 26000, axis: z, center: [-100, 5, 2]}}

**Natural frequencies.** ``modes: 6`` computes the six lowest natural frequencies of the part
with the masses that it carries (:mod:`morphogen.structures.vibration`; the materials need
their density), beside the static analysis, or alone when no condition loads the part.
Results: ``modes`` in ``structure.json`` (the frequencies, in hertz in the units MPa, mm and
t/mm³, and the effective masses) and the shapes ``structure_modes.vtu``; the ``solvers``
abaqus and calculix get the file of the modes too (``structure_calculix_modes.inp``), and
``run: [calculix]`` compares the frequencies (``calculix_modes``). Example (a bracket on two
bolts that carries 0.5 kg, 40 mm above its plate)::

    structure:
      part: bracket.step
      unit: millimeter
      mesh: {size: 2.0, order: 2, curvature: 24}
      material: {library: aluminium_6061, units: MPa mm t/mm^3}
      modes: 6
      conditions:
        - {type: fixed, cylinder: {center: [5, 5, 0], axis: z, radius: 2.25}}
        - {type: fixed, cylinder: {center: [55, 5, 0], axis: z, radius: 2.25}}
        - {type: mass, value: 5.0e-4, at: [30, 20, 40], plane: {z: max}}
        - {type: gravity, value: [0, 0, -98100]}          # 10 g on the part and the mass

**Buckling.** ``buckling: 4`` computes the four factors nearest to zero by which the loads can
grow before the part gives way sideways (:mod:`morphogen.structures.buckling`), beside the static
analysis: a slender part may do so well before its solid yields. Results: ``buckling`` in
``structure.json`` (``factors``, a negative one for the loads reversed; ``critical``, the smallest
positive one, below 1 when the part buckles under its loads; ``places``, the point that moves the
most in each shape) and the shapes ``structure_buckling.vtu``; the ``solvers`` abaqus and
calculix get its file too (``structure_calculix_buckling.inp``), and ``run: [calculix]``
compares the smallest (``calculix_buckling``). Meshes of order 2, as above.

``solver: {method: feti}`` cuts the mesh into subdomains (:mod:`morphogen.structures.domains`):
``subdomains`` their number, ``directions`` (adaptive, single or all), ``threshold`` the test of
the adaptive ones, ``groups`` the directions of an iteration at most, and ``iterations``. With
``mpirun -n 32 morphogen structure part.yaml --mpi`` they are shared between the ranks.

``run: [calculix]`` solves the analysis with CalculiX in ``calculix/``
(:func:`~morphogen.structures.exports.solve_with_calculix`: ``structure.inp``, its
results ``structure.frd`` and ``structure.dat``, ``structure.vtu`` and ``structure.pvd``
for ParaView and the script ``structure_paraview.py`` that shows them), and
``structure.json`` gives its largest displacement and von Mises stress, its reactions and
their differences with those of morphoGen (``calculix``).
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from morphogen._utils import to_jsonable
from morphogen.config import ConfigError, _check_keys, read_config_file

#: The keys of the section ``structure`` and of its parts
SECTION = {"part", "unit", "file_unit", "angle", "mesh", "material", "materials", "conditions",
           "solver", "local", "fill", "integration", "thermal", "grains", "modes",
           "buckling"}  # fmt: skip
MESH = {"size", "order", "min_size", "curvature", "optimize"}
MATERIAL = {"architecture", "stiffness", "density", "rotation", "units", "name", "expansion",
            "conductivity", "capacity", "polycrystal"}  # fmt: skip
POLYCRYSTAL = {"crystal", "orientations", "weights", "aspect", "axis"}
GRAINS = {"size", "seed", "hard_core", "neighbours", "measure", "largest", "resolved", "count"}
ARCHITECTURE = {"model", "volume_fraction", "solid", "materials", "units", "cell_size",
                "voxels", "method", "mesh_size", "seed", "tolerance", "thermal",
                "capacity"}  # fmt: skip
#: The keys of the conduction of heat (``thermal``) and of its transient
THERMAL = {"conditions", "transient", "reference", "stresses"}
TRANSIENT = {"duration", "steps", "theta", "initial", "save"}
SOLVER = {"method", "tolerance", "subdomains", "directions", "threshold", "groups", "iterations"}
METHODS = ("auto", "direct", "amg", "cg", "feti")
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
    grains: dict | None = None
    modes: int | None = None
    buckling: int | None = None


def _library_strength(spec, units) -> float | None:
    """The yield strength of a material of the library named by ``spec`` (in the unit of
    the stresses of ``units``), or None."""
    from morphogen import library as lib

    name = spec if isinstance(spec, str) else (spec or {}).get("library")
    if not isinstance(name, str):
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
    from morphogen.homogenization.materials import Material, materials_from_config
    from morphogen.structures.material import EffectiveMaterial, effective_material

    if isinstance(spec, EffectiveMaterial):
        return spec
    spec = dict(spec)
    rotation = spec.pop("rotation", None)
    name = spec.pop("name", None)
    density = spec.pop("density", None)
    units = spec.pop("units", None)
    if "architecture" in spec:
        arch = dict(spec.pop("architecture"))
        if spec:
            raise ValueError(f"material: unknown keys {sorted(spec)} beside architecture")
        _check_keys("material.architecture", arch, ARCHITECTURE, {"model"})
        arch_units = arch.pop("units", units)
        solid, materials = arch.pop("solid", None), arch.pop("materials", None)
        if (solid is None) == (materials is None):
            raise ValueError("material.architecture: solid (its phase 1) or materials")
        given_solid, given_materials = solid, materials
        chosen = lib.Units.parse(arch_units)
        if solid is not None:
            solid = Material.from_config(solid, units=chosen)
        else:
            materials = materials_from_config({**dict(materials), "units": chosen})
        model = dict(arch.pop("model"))
        if arch.get("thermal") and arch.get("capacity") is None:
            arch["capacity"] = _named_capacity(given_solid, given_materials, chosen)
        out = effective_material(model, solid, materials=materials, rotation=rotation,
                                 name=name, **arch)  # fmt: skip
        if density is not None:
            out.density = float(density)
        return out
    if "polycrystal" in spec:
        poly = dict(spec.pop("polycrystal"))
        if spec:
            raise ValueError(f"material: unknown keys {sorted(spec)} beside polycrystal")
        _check_keys("material.polycrystal", poly, POLYCRYSTAL, {"crystal"})
        if rotation is not None:
            raise ValueError("material.polycrystal: its orientations in the axes of the part "
                             "(no rotation)")  # fmt: skip
        return _polycrystal(poly, density, name, lib.Units.parse(units))
    capacity = spec.pop("capacity", None)
    if "stiffness" in spec:
        stiffness = spec.pop("stiffness")
        thermal = {k: spec.pop(k) for k in ("expansion", "conductivity") if k in spec}
        if spec:
            raise ValueError(f"material: unknown keys {sorted(spec)} beside stiffness")
        return EffectiveMaterial(np.asarray(stiffness, dtype=float), rotation=rotation,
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


def _polycrystal(spec: dict, density, name, units):
    """The effective material of the ``polycrystal`` of a configuration."""
    from morphogen.homogenization.localization import Polycrystal
    from morphogen.homogenization.materials import Material

    angles = spec.get("orientations")
    if isinstance(angles, (str, Path)):
        angles = np.loadtxt(angles, usecols=(0, 1, 2), ndmin=2)
    options = {k: spec[k] for k in ("weights", "aspect", "axis") if k in spec}
    crystal = Material.from_config(spec["crystal"], units=units)
    return Polycrystal(crystal, angles, density=density, name=name or "polycrystal",
                       **options).effective()  # fmt: skip


def _named_capacity(solid, materials, units):
    """The heat capacity per unit volume of the materials of an architecture named in the
    library (one value for its solid, a mapping of its phases), or None."""
    from morphogen.structures.material import _library_capacity

    if solid is not None:
        return _library_capacity(solid, units)
    values = {}
    for phase, spec in dict(materials).items():
        if spec == "void" or (isinstance(spec, dict) and spec.get("void")):
            continue
        value = _library_capacity(spec, units)
        if value is None:
            return None
        values[int(phase)] = value
    return values or None


def _material_strength(spec) -> float | None:
    """The yield strength of the solid of an architecture named in the library."""
    if not isinstance(spec, dict) or "architecture" not in spec:
        return None
    arch = spec["architecture"]
    return _library_strength(arch.get("solid"), arch.get("units", spec.get("units")))


def load_structure_config(source, *, base_dir=None) -> StructureConfig:
    """Validate a configuration (file path or mapping; see the module)."""
    from morphogen.io.cad import unit_name
    from morphogen.structures.conditions import Condition
    from morphogen.structures.exports import FIELD_FORMATS, SOLVERS

    if isinstance(source, (str, Path)):
        path = Path(source)
        data = read_config_file(path)
        base = path.parent if base_dir is None else Path(base_dir)
    else:
        data = dict(source)
        base = Path.cwd() if base_dir is None else Path(base_dir)
    _check_keys("configuration", data, {"structure", "outputs", "version", "threads"},
                {"structure"})  # fmt: skip
    sec = dict(data["structure"] or {})
    _check_keys("structure", sec, SECTION, {"part"})
    part = sec["part"]
    if isinstance(part, dict):
        from morphogen.io.cad import SHAPES

        if not any(k in SHAPES for k in part):
            raise ConfigError(f"structure.part: a file, or a shape of {', '.join(SHAPES)}")
    else:
        part = Path(str(part))
        if not part.is_absolute():
            part = base / part
    try:
        unit = None if sec.get("unit") is None else unit_name(sec["unit"])
        file_unit = None if sec.get("file_unit") is None else unit_name(sec["file_unit"])
    except ValueError as exc:
        raise ConfigError(f"structure.{exc}") from None
    mesh = dict(sec.get("mesh") or {})
    _check_keys("structure.mesh", mesh, MESH)
    if mesh.get("order", 1) not in (1, 2):
        raise ConfigError("structure.mesh.order: 1 or 2")
    if ("material" in sec) == ("materials" in sec):
        raise ConfigError("structure: material (all the solids) or materials (one per solid)")
    material = materials = None
    if "material" in sec:
        material = dict(sec["material"])
        _check_material(material, "structure.material")
    else:
        materials = {str(k): dict(v) for k, v in dict(sec["materials"]).items()}
        for k, v in materials.items():
            _check_material(v, f"structure.materials.{k}")
    conditions = list(sec.get("conditions") or [])
    thermal = _thermal_config(sec.get("thermal"), _strained(conditions))
    modes = sec.get("modes")
    if modes is not None:
        if isinstance(modes, bool) or not isinstance(modes, int) or modes < 1:
            raise ConfigError("structure.modes: the number of natural frequencies")
    buckling = sec.get("buckling")
    if buckling is not None and (isinstance(buckling, bool) or not isinstance(buckling, int)
                                 or buckling < 1):  # fmt: skip
        raise ConfigError("structure.buckling: the number of buckling factors")
    if buckling is not None and not conditions:
        raise ConfigError("structure.buckling: with the supports and the loads of the part "
                          "(structure.conditions)")  # fmt: skip
    if not conditions and thermal is None and modes is None:
        raise ConfigError("structure.conditions: the supports and loads of the part (or "
                          "thermal: the conduction of heat in it)")  # fmt: skip
    try:
        for k, c in enumerate(conditions):
            Condition.from_config(c, k)
    except ValueError as exc:
        raise ConfigError(f"structure.{exc}") from None
    solver = dict(sec.get("solver") or {})
    _check_keys("structure.solver", solver, SOLVER)
    method = solver.get("method", "auto")
    if method not in METHODS:
        raise ConfigError(f"structure.solver.method: among {', '.join(METHODS)}, got {method!r}")
    own = sorted(set(solver) - {"method", "tolerance"})
    if own and method != "feti":
        raise ConfigError(f"structure.solver: {', '.join(own)} with the method feti")
    try:
        _domains(solver)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"structure.solver: {exc}") from None
    local = sec.get("local", {})
    if local is not False and local is not None:
        local = dict(local)
        _check_keys("structure.local", local, LOCAL)
    else:
        local = None
    grains = _grains_config(sec.get("grains"), conditions, material, materials)
    for spec in [material] if material is not None else list(materials.values()):
        _resolve_orientations(spec, base)
    fill = sec.get("fill")
    if fill is not None:
        fill = dict(fill)
        _check_keys("structure.fill", fill, FILL)
        formats = fill.get("formats", ["stl"])
        formats = [formats] if isinstance(formats, str) else list(formats)
        bad = [f for f in formats if f not in FILL_FORMATS]
        if bad:
            raise ConfigError(f"structure.fill.formats: among {', '.join(FILL_FORMATS)}, not {bad}")
        fill["formats"] = formats
    integration = str(sec.get("integration", "full"))
    out = dict(data.get("outputs") or {})
    _check_keys("outputs", out, OUTPUTS)
    directory = Path(out.get("directory", "morphogen_structure"))
    if not directory.is_absolute():
        directory = base / directory
    fields = out.get("fields", ["vtu"]) or []
    fields = [fields] if isinstance(fields, str) else list(fields)
    for f in fields:
        if f not in FIELD_FORMATS:
            raise ConfigError(f"outputs.fields: among {', '.join(FIELD_FORMATS)}, got {f!r}")
    solvers = out.get("solvers", []) or []
    solvers = [solvers] if isinstance(solvers, str) else list(solvers)
    for s in solvers:
        if s not in SOLVERS:
            raise ConfigError(f"outputs.solvers: among {', '.join(SOLVERS)}, got {s!r}")
    runs = out.get("run", []) or []
    runs = [runs] if isinstance(runs, str) else list(runs)
    for r in runs:
        if r not in RUNS:
            raise ConfigError(f"outputs.run: among {', '.join(RUNS)}, got {r!r}")
    return StructureConfig(part=part, unit=unit, file_unit=file_unit,
                           angle=float(sec.get("angle", 40.0)), mesh=mesh, material=material,
                           materials=materials, conditions=conditions, solver=solver,
                           local=local, fill=fill, integration=integration,
                           directory=directory, fields=fields, solvers=solvers,
                           name=str(out.get("name", "structure")), base=base,
                           source=data, run=runs, thermal=thermal, grains=grains,
                           modes=modes, buckling=buckling)  # fmt: skip


def _resolve_orientations(spec: dict, base: Path) -> None:
    """The path of the orientations of a polycrystal from the directory of the file."""
    poly = spec.get("polycrystal")
    if isinstance(poly, dict) and isinstance(poly.get("orientations"), str):
        path = Path(poly["orientations"])
        spec["polycrystal"] = {**poly, "orientations": path if path.is_absolute() else base / path}


def _grains_config(spec, conditions, material, materials) -> dict | None:
    """The validated section ``grains`` (see the module), or None."""
    if spec is None or spec is False:
        return None
    spec = dict(spec)
    _check_keys("structure.grains", spec, GRAINS, {"size"})
    if not conditions:
        raise ConfigError("structure.grains: with the conditions of an analysis")
    given = [material] if material is not None else list(materials.values())
    if sum("polycrystal" in m for m in given) != 1:
        raise ConfigError("structure.grains: one material with its polycrystal")
    size = spec["size"]
    if isinstance(size, dict):
        _check_keys("structure.grains.size", size, {"surface", "core", "depth"},
                    {"surface", "core", "depth"})  # fmt: skip
        values = [float(v) for v in size.values()]
    else:
        values = [float(size)]
    if not all(v > 0 for v in values):
        raise ConfigError("structure.grains.size: positive")
    resolved = spec.get("resolved", False)
    if isinstance(resolved, dict):
        _check_keys("structure.grains.resolved", resolved, {"per_diameter", "size", "curvature"})
    elif resolved:
        resolved = {}
    else:
        resolved = None
    return {**spec, "resolved": resolved, "measure": str(spec.get("measure", "von_mises"))}


def _strained(conditions) -> bool:
    """Whether the conditions of a configuration hold or load its part: the masses that it
    carries leave it free."""
    return any(c.get("type") != "mass" if isinstance(c, dict) else True for c in conditions)


def _thermal_config(spec, stressed: bool) -> dict | None:
    """The validated section ``thermal`` (see the module), or None."""
    from morphogen.structures.thermal import ThermalCondition

    if spec is None:
        return None
    spec = dict(spec)
    _check_keys("structure.thermal", spec, THERMAL, {"conditions"})
    conditions = list(spec["conditions"] or [])
    if not conditions:
        raise ConfigError("structure.thermal.conditions: the temperatures, fluxes, exchanges "
                          "and sources of the part")  # fmt: skip
    try:
        for k, c in enumerate(conditions):
            ThermalCondition.from_config(c, k)
    except ValueError as exc:
        raise ConfigError(f"structure.thermal.{exc}") from None
    transient = spec.get("transient")
    if transient is not None:
        transient = dict(transient)
        _check_keys("structure.thermal.transient", transient, TRANSIENT, {"duration", "steps"})
        if not float(transient["duration"]) > 0 or int(transient["steps"]) < 1:
            raise ConfigError("structure.thermal.transient: a positive duration, one step or more")
    stresses = bool(spec.get("stresses", True))
    reference = spec.get("reference")
    if reference is None and transient is not None:
        initial = transient.get("initial", 0.0)
        reference = float(initial) if np.ndim(initial) == 0 else None
    if stressed and stresses and reference is None:
        raise ConfigError("structure.thermal.reference: the temperature at which the part is "
                          "free of stress")  # fmt: skip
    return {"conditions": conditions, "transient": transient, "stresses": stresses,
            "reference": None if reference is None else float(reference)}  # fmt: skip


def _check_material(spec: dict, where: str) -> None:
    if "polycrystal" in spec:
        _check_keys(where, spec, MATERIAL)
        _check_keys(f"{where}.polycrystal", dict(spec["polycrystal"] or {}), POLYCRYSTAL,
                    {"crystal"})  # fmt: skip
    if "architecture" in spec:
        _check_keys(where, spec, MATERIAL)
        arch = dict(spec["architecture"] or {})
        _check_keys(f"{where}.architecture", arch, ARCHITECTURE, {"model"})
        if ("solid" in arch) == ("materials" in arch):
            raise ConfigError(f"{where}.architecture: solid (its phase 1) or materials")
        if arch.get("method", "fft") not in ("fft", "fe"):
            raise ConfigError(f"{where}.architecture.method: fft or fe")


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


def _domains(solver: dict, comm=None, threads: int | None = None):
    """The solver of a configuration: its method, or the subdomains of ``feti``
    (:class:`~morphogen.structures.domains.Domains`), which a communicator asks for."""
    from morphogen.structures.domains import Domains

    method = solver.get("method", "auto")
    if comm is not None and method not in ("auto", "feti"):
        raise ConfigError(f"structure.solver.method: feti on the ranks of MPI, not {method}")
    if comm is None and method != "feti":
        return method
    own = {k: solver[k] for k in ("directions", "threshold", "groups", "iterations")
           if k in solver}  # fmt: skip
    return Domains(count=solver.get("subdomains"), comm=comm, threads=threads, **own)


def run_structure(
    cfg: StructureConfig, *, log=None, comm=None, threads: int | None = None
) -> tuple[dict, Path]:
    """Run a configuration: the part read and meshed, its materials homogenized, the
    analysis solved and its results written (see the module); the summary and the output
    directory. ``comm``: the ranks that solve it together, this one the first
    (:func:`~morphogen.structures.domains.run_on_ranks`), each on ``threads`` threads."""
    from morphogen import __version__
    from morphogen.io.cad import mesh_cad, read_cad, shape_step
    from morphogen.structures.buckling import buckling_factors
    from morphogen.structures.exports import (
        buckling_with_calculix,
        modes_with_calculix,
        write_abaqus,
    )
    from morphogen.structures.problem import StructuralProblem
    from morphogen.structures.vibration import natural_modes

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
    if cfg.material is not None:
        if "architecture" in cfg.material:
            say("homogenizing the architecture")
        materials = structure_material(cfg.material)
    else:
        materials = {}
        for k, spec in cfg.materials.items():
            if "architecture" in spec:
                say(f"homogenizing the architecture of {k}")
            materials[int(k) if str(k).isdigit() else k] = structure_material(spec)
    files: dict = {}
    summary = {"morphogen": __version__, "part": body.summary(), "mesh": mesh.summary()}
    heat = None
    if cfg.thermal is not None:
        heat = _conduct(cfg, mesh, materials, outdir, files, say)
        summary["thermal"] = {"conditions": [c.to_dict() for c in heat.problem.conditions],
                              "transient": cfg.thermal["transient"],
                              "results": heat.summary()}  # fmt: skip
    if not cfg.conditions and cfg.modes is None:
        from morphogen.structures.problem import solid_materials

        solids = solid_materials(mesh, materials)
        summary["materials"] = [m.summary() for m in solids]
        _fill(cfg, solids, body, outdir, files, summary, say)
        return _finish(cfg, summary, files, outdir, t0)
    stressed = heat is not None and cfg.thermal["stresses"] and _strained(cfg.conditions)
    grains, kind = None, StructuralProblem
    if cfg.grains is not None:
        grains, mesh = _draw_grains(cfg, mesh, materials, say)
        if cfg.grains["resolved"] is not None:
            from morphogen.structures.resolved import GrainProblem

            if stressed:
                raise ValueError(
                    "structure.grains.resolved: without the thermal section (the "
                    "conduction is computed on the mesh of the part)"
                )
            kind = GrainProblem
            summary["mesh"] = mesh.summary()
    problem = kind(
        mesh,
        materials,
        cfg.conditions,
        integration=cfg.integration,
        temperature=heat if stressed else None,
        reference=cfg.thermal["reference"] if stressed else 0.0,
    )
    summary.update({
        "materials": [m.summary() for m in problem.materials],
        "conditions": [c.to_dict() for c in problem.conditions],
    })  # fmt: skip
    loaded = problem.loaded
    if cfg.modes is not None:
        if "code_aster" in cfg.solvers and not loaded:
            raise ValueError("outputs.solvers: code_aster takes the static analysis of a part "
                             "that is loaded (abaqus and calculix take its modes)")  # fmt: skip
        say("the natural frequencies")
        method = cfg.solver.get("method", "auto")
        modes = natural_modes(problem, cfg.modes, solver="auto" if method == "feti" else method)
        summary["modes"] = modes.summary()
        if "vtu" in cfg.fields:
            files["modes"] = str(modes.write_vtu(outdir / f"{cfg.name}_modes.vtu"))
        for solver in cfg.solvers:
            if solver != "code_aster":
                target = outdir / f"{cfg.name}_{solver}_modes.inp"
                # (the rigid motions of a part that is free count among the modes of these codes)
                files[f"{solver}_modes"] = str(write_abaqus(
                    target, problem, flavour=solver, modes=modes.rigid + cfg.modes))  # fmt: skip
        if "calculix" in cfg.run:
            say("the natural frequencies by CalculiX")
            theirs = modes_with_calculix(modes, outdir / "calculix", name=f"{cfg.name}_modes")
            summary["calculix_modes"] = theirs.summary()
    if cfg.buckling is not None:
        if not loaded:
            raise ValueError("structure.buckling: a part that is loaded")
        say("the buckling factors")
        method = cfg.solver.get("method", "auto")
        bent = buckling_factors(
            problem, cfg.buckling, solver="auto" if method == "feti" else method
        )
        summary["buckling"] = bent.summary()
        if "vtu" in cfg.fields:
            files["buckling"] = str(bent.write_vtu(outdir / f"{cfg.name}_buckling.vtu"))
        for solver in cfg.solvers:
            if solver != "code_aster":
                target = outdir / f"{cfg.name}_{solver}_buckling.inp"
                files[f"{solver}_buckling"] = str(write_abaqus(target, problem, flavour=solver,
                                                               buckling=cfg.buckling))  # fmt: skip
        if "calculix" in cfg.run and bent.critical is not None:
            say("the buckling factors by CalculiX")
            theirs = buckling_with_calculix(bent, outdir / "calculix", name=f"{cfg.name}_buckling")
            summary["calculix_buckling"] = theirs.summary()
    if loaded or cfg.modes is None:
        _solve(cfg, problem, comm, threads, grains, outdir, files, summary, say)
    _fill(cfg, problem.materials, body, outdir, files, summary, say)
    return _finish(cfg, summary, files, outdir, t0)


def _solve(cfg: StructureConfig, problem, comm, threads, grains, outdir: Path, files: dict,
           summary: dict, say) -> None:  # fmt: skip
    """The static analysis of a configuration, its results written."""
    from morphogen.structures.exports import (
        solve_with_calculix,
        write_abaqus,
        write_code_aster,
        write_fields,
    )
    from morphogen.structures.problem import StructuralProblem

    local = cfg.local or {}
    strength = None if cfg.material is None else _material_strength(cfg.material)
    if local.get("strength") is not None:
        strength = float(local["strength"])
    say("solving")
    options = {"solver": _domains(cfg.solver, comm, threads),
               "tolerance": float(cfg.solver.get("tolerance", 1e-10))}  # fmt: skip
    if type(problem) is StructuralProblem:
        options.update(local=cfg.local is not None, points=int(local.get("points", 3)),
                       candidates=int(local.get("candidates", 64)), strength=strength)  # fmt: skip
    result = problem.solve(**options)
    if grains is not None:
        summary["grains"] = _grain_results(cfg, result, grains, outdir, files, say)
    for fmt in cfg.fields:
        files[fmt] = str(write_fields(outdir / f"{cfg.name}.{fmt}", result))
    for solver in cfg.solvers:
        if solver == "code_aster":
            written = write_code_aster(outdir / "code_aster", result, name=cfg.name)
            files[solver] = [str(p) for p in written]
        else:
            target = outdir / f"{cfg.name}_{solver}.inp"
            files[solver] = str(write_abaqus(target, result, flavour=solver))
    summary["results"] = result.summary()
    if "calculix" in cfg.run:
        say("solving with CalculiX")
        check = solve_with_calculix(result, outdir / "calculix", name=cfg.name)
        summary["calculix"] = check.summary()
        files["calculix_run"] = {k: str(v) for k, v in check.files.items()}


def _draw_grains(cfg: StructureConfig, mesh, materials, say):
    """The grains of a configuration drawn in the part, and the mesh of the analysis (that of
    the part, or one that follows the grains)."""
    from morphogen.homogenization.localization import Polycrystal
    from morphogen.structures.grains import HARD_CORE, graded_size, part_grains
    from morphogen.structures.problem import solid_materials

    spec = cfg.grains
    solids = [k for k, m in enumerate(solid_materials(mesh, materials))
              if isinstance(m.cell, Polycrystal)]  # fmt: skip
    polycrystal = solid_materials(mesh, materials)[solids[0]].cell
    size = spec["size"]
    size = graded_size(mesh, **size) if isinstance(size, dict) else float(size)
    grains = part_grains(mesh, size, polycrystal=polycrystal, solids=solids,
                         hard_core=float(spec.get("hard_core", HARD_CORE)),
                         seed=spec.get("seed"))  # fmt: skip
    say(f"the grains: {len(grains)}, of mean diameter {grains.diameters.mean():.4g}")
    if spec["resolved"] is None:
        return grains, mesh
    from morphogen.mesh.grains import grain_mesh

    say("meshing the grains")
    made = grain_mesh(mesh, grains, order=int(cfg.mesh.get("order", 1)), **spec["resolved"])
    say(f"the mesh of the grains: {made.mesh.n_elements} elements, {made.mesh.n_nodes} nodes")
    return grains, made


def _grain_results(cfg: StructureConfig, result, grains, outdir: Path, files: dict, say) -> dict:
    """The stresses of the grains of a configuration, written as a table; their summary."""
    from morphogen.structures.grains import grain_stresses, largest_grain, neighbour_scatter
    from morphogen.structures.resolved import resolved_stresses

    spec = cfg.grains
    measure, count = spec["measure"], int(spec.get("count", 10))
    neighbours = bool(spec.get("neighbours", True))
    if spec["resolved"] is not None:
        stresses = resolved_stresses(result)
    else:
        say("the stresses of the grains")
        stresses = grain_stresses(result, grains, neighbours=neighbours)
    out = stresses.summary(count)
    out["measure"] = measure
    out["highest"] = stresses.highest(count, measure)
    if spec["resolved"] is None and spec.get("largest", True):
        # as the stresses above: with the scatter that the neighbours add, or without
        cells = [m.cell for m in result.problem.materials if hasattr(m.cell, "localize")]
        scatter = neighbour_scatter(cells[0]) if neighbours else 0.0
        law = largest_grain(result, grains, measure=measure, scatter=scatter)
        out["largest"] = {f"q{q}": float(law.quantile(q / 100)) for q in (5, 50, 95)}
        out["largest"]["scatter"] = scatter
    files["grains"] = str(stresses.write(outdir / f"{cfg.name}_grains.csv"))
    return out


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
    filled = fill_part(body, infill, shell=float(cfg.fill.get("shell", 0.0)),
                       resolution=int(cfg.fill.get("resolution", 128)),
                       formats=cfg.fill.get("formats", ["stl"]), directory=outdir)  # fmt: skip
    filled["relative_density"] = materials[0].relative_density
    files["filled"] = filled["files"]
    summary["fill"] = filled


def _conduct(cfg: StructureConfig, mesh, materials, outdir: Path, files: dict, say):
    """The conduction of heat of a configuration, solved and its fields written."""
    from morphogen.structures.thermal import ThermalProblem

    spec = cfg.thermal
    problem = ThermalProblem(mesh, materials, spec["conditions"])
    method = cfg.solver.get("method", "auto")
    method = "auto" if method == "feti" else method  # (one unknown per node)
    tolerance = float(cfg.solver.get("tolerance", 1e-10))
    transient = spec["transient"]
    if transient is None:
        say("conducting heat (steady)")
        heat = problem.solve(solver=method, tolerance=tolerance)
        if "vtu" in cfg.fields:
            files["thermal"] = str(heat.write_vtu(outdir / f"{cfg.name}_thermal.vtu"))
        return heat
    say(f"conducting heat ({int(transient['steps'])} steps)")
    heat = problem.transient(float(transient["duration"]), int(transient["steps"]),
                             theta=float(transient.get("theta", 1.0)),
                             initial=transient.get("initial", 0.0),
                             save=int(transient.get("save", 1)),
                             solver="direct" if method == "auto" else method,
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
    "GRAINS",
    "POLYCRYSTAL",
    "RUNS",
    "THERMAL",
    "TRANSIENT",
    "StructureConfig",
    "fill_part",
    "load_structure_config",
    "run_structure",
    "structure_material",
]
