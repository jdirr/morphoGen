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
           "solver", "local", "fill", "integration"}  # fmt: skip
MESH = {"size", "order", "min_size", "curvature", "optimize"}
MATERIAL = {"architecture", "stiffness", "density", "rotation", "units", "name"}
ARCHITECTURE = {"model", "volume_fraction", "solid", "materials", "units", "cell_size",
                "voxels", "method", "mesh_size", "seed", "tolerance"}  # fmt: skip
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
        chosen = lib.Units.parse(arch_units)
        if solid is not None:
            solid = Material.from_config(solid, units=chosen)
        else:
            materials = materials_from_config({**dict(materials), "units": chosen})
        model = dict(arch.pop("model"))
        out = effective_material(model, solid, materials=materials, rotation=rotation,
                                 name=name, **arch)  # fmt: skip
        if density is not None:
            out.density = float(density)
        return out
    if "stiffness" in spec:
        stiffness = spec.pop("stiffness")
        if spec:
            raise ValueError(f"material: unknown keys {sorted(spec)} beside stiffness")
        return EffectiveMaterial(np.asarray(stiffness, dtype=float), rotation=rotation,
                                 density=density, name=name or "stiffness")  # fmt: skip
    if density is not None:
        spec["density"] = density
    material = Material.from_config(spec if len(spec) != 1 or "library" not in spec
                                    else spec["library"], units=lib.Units.parse(units))  # fmt: skip
    return EffectiveMaterial.from_material(material, rotation=rotation, name=name or "material")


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
    _check_keys("structure", sec, SECTION, {"part", "conditions"})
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
    conditions = list(sec["conditions"] or [])
    if not conditions:
        raise ConfigError("structure.conditions: the supports and loads of the part")
    try:
        for k, c in enumerate(conditions):
            Condition.from_config(c, k)
    except ValueError as exc:
        raise ConfigError(f"structure.{exc}") from None
    solver = dict(sec.get("solver") or {})
    _check_keys("structure.solver", solver, SOLVER)
    local = sec.get("local", {})
    if local is not False and local is not None:
        local = dict(local)
        _check_keys("structure.local", local, LOCAL)
    else:
        local = None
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
                           source=data, run=runs)  # fmt: skip


def _check_material(spec: dict, where: str) -> None:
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
            materials[int(k) if str(k).isdigit() else k] = structure_material(spec)
    problem = StructuralProblem(mesh, materials, cfg.conditions, integration=cfg.integration)
    local = cfg.local or {}
    if local.get("strength") is not None:
        strength = float(local["strength"])
    say("solving")
    result = problem.solve(solver=cfg.solver.get("method", "auto"),
                           tolerance=float(cfg.solver.get("tolerance", 1e-10)),
                           local=cfg.local is not None, points=int(local.get("points", 3)),
                           candidates=int(local.get("candidates", 64)),
                           strength=strength)  # fmt: skip
    files: dict = {}
    for fmt in cfg.fields:
        files[fmt] = str(write_fields(outdir / f"{cfg.name}.{fmt}", result))
    for solver in cfg.solvers:
        if solver == "code_aster":
            written = write_code_aster(outdir / "code_aster", result, name=cfg.name)
            files[solver] = [str(p) for p in written]
        else:
            target = outdir / f"{cfg.name}_{solver}.inp"
            files[solver] = str(write_abaqus(target, result, flavour=solver))
    summary = {
        "morphogen": __version__,
        "part": body.summary(),
        "mesh": mesh.summary(),
        "materials": [m.summary() for m in problem.materials],
        "conditions": [c.to_dict() for c in problem.conditions],
        "results": result.summary(),
    }
    if "calculix" in cfg.run:
        say("solving with CalculiX")
        check = solve_with_calculix(result, outdir / "calculix", name=cfg.name)
        summary["calculix"] = check.summary()
        files["calculix_run"] = {k: str(v) for k, v in check.files.items()}
    if cfg.fill is not None:
        infill = cfg.fill.get("model")
        if infill is None:
            model = problem.materials[0].model
            if model is None:
                raise ValueError("structure.fill.model: the model that fills the part (the "
                                 "material is not an architecture)")  # fmt: skip
            infill = dict(model)
        say("filling the part")
        filled = fill_part(body, infill, shell=float(cfg.fill.get("shell", 0.0)),
                           resolution=int(cfg.fill.get("resolution", 128)),
                           formats=cfg.fill.get("formats", ["stl"]), directory=outdir)  # fmt: skip
        relative = problem.materials[0].relative_density
        filled["relative_density"] = relative
        files["filled"] = filled["files"]
        summary["fill"] = filled
    summary["files"] = files
    summary["time_s"] = round(time.perf_counter() - t0, 3)
    target = outdir / f"{cfg.name}.json"
    target.write_text(json.dumps(to_jsonable(summary), indent=2), encoding="utf-8")
    return summary, outdir


__all__ = [
    "FILL_FORMATS",
    "RUNS",
    "StructureConfig",
    "fill_part",
    "load_structure_config",
    "run_structure",
    "structure_material",
]
