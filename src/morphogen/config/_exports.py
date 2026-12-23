"""The section ``outputs``, with the studies of other codes."""

from __future__ import annotations

import logging
from pathlib import Path

from morphogen._utils import keyword_names
from morphogen.config._checks import (
    ConfigError,
    _check_keys,
    _file,
    _float,
    _folder,
    _given,
    _integer,
    _items,
    _list_of,
    _name,
    _numbers,
    _optional,
    _positive_float,
    _positive_int,
    _solid,
    _switch,
    _unit_given,
    _values,
)
from morphogen.config._specs import (
    AMITEX_OPTIONS,
    CODE_ASTER_OPTIONS,
    MESH_FORMATS,
    OPENFOAM_OPTIONS,
    SURFACE_FORMATS,
    TABLE_FORMATS,
    OutputSpec,
)
from morphogen.io import GEOMETRY_FORMATS, IMAGE_FORMATS
from morphogen.units import known_unit

log = logging.getLogger("morphogen")


def _toolpath(value) -> dict | None:
    """``outputs.toolpath``: true (the process of the section printability), the name of a
    process, or a mapping of the options of the toolpath (those of
    :func:`~morphogen.printing.toolpaths.toolpath` but its unit, that of the domain)."""
    if not _given(value):
        return None
    if value is True:
        return {}
    if isinstance(value, str):
        value = {"process": value}
    if not isinstance(value, dict):
        raise ConfigError("outputs.toolpath: true, the name of a process or a mapping")
    from morphogen.printing.processes import get_process
    from morphogen.printing.toolpaths import KINDS, _profiles, toolpath

    known = {"process", *keyword_names(toolpath)} - {"unit"}
    _check_keys("outputs.toolpath", value, known)
    out = _numbers("outputs.toolpath", _values(value), toolpath)
    if "solid" in out:
        out["solid"] = _solid("outputs.toolpath.solid", out["solid"])
    if out.get("kind") is not None and str(out["kind"]) not in KINDS:
        raise ConfigError(f"outputs.toolpath.kind: one of {', '.join(KINDS)}, got {out['kind']!r}")
    out["profiles"] = profiles = _optional("outputs.toolpath.profiles", out.get("profiles"))
    if profiles is not None:
        traced = [name for names in KINDS.values() for name in names]
        others = [str(name) for name in profiles if name not in traced]
        if others:  # (for the paths that another program adds)
            log.warning("outputs.toolpath.profiles: %s: written as given, but no path of the "
                        "toolpath has this profile (%s)", ", ".join(others),
                        ", ".join(traced))  # fmt: skip
    try:
        if out.get("process") is not None:
            get_process(out["process"])
        _profiles({}, profiles)
    except (TypeError, ValueError) as exc:
        raise ConfigError(f"outputs.toolpath.{exc}") from None
    return out


def _amitex(value) -> dict | None:
    """``outputs.amitex``: true (the default options), false, or a mapping of options."""
    if not _given(value):
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(f"outputs.amitex: true, or a mapping of options {list(AMITEX_OPTIONS)}")
    _check_keys("outputs.amitex", value, set(AMITEX_OPTIONS))
    value, out = _values(value), {}
    for key in ("fields", "elastic_only"):
        if key in value:
            out[key] = _switch(f"outputs.amitex.{key}", value)
    if "tolerance" in value:
        tol = _float("outputs.amitex.tolerance", value["tolerance"])
        if not 0.0 < tol < 1e-3:
            raise ConfigError("outputs.amitex.tolerance: a positive number below 1e-3 (AMITEX)")
        out["tolerance"] = tol
    if "processes" in value:
        n = _integer("outputs.amitex.processes", value["processes"])
        if n < 1:
            raise ConfigError("outputs.amitex.processes: a positive number of MPI processes")
        out["processes"] = n
    if "library" in value:
        out["library"] = str(value["library"])
    return out


def _code_aster(value) -> dict | None:
    """``outputs.code_aster``: true (the default options), false, or a mapping of options."""
    from morphogen.io.code_aster import CONDITIONS, MESH_FORMATS, PHYSICS

    if not _given(value):
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(
            f"outputs.code_aster: true, or a mapping of options {list(CODE_ASTER_OPTIONS)}"
        )
    _check_keys("outputs.code_aster", value, set(CODE_ASTER_OPTIONS))
    out = _values(value)
    if "physics" in out:
        out["physics"] = _list_of("outputs.code_aster.physics", out["physics"], PHYSICS)
        if not out["physics"]:
            raise ConfigError(f"outputs.code_aster.physics: some of {list(PHYSICS)}")
    if "conditions" in out and out["conditions"] not in CONDITIONS:
        raise ConfigError(f"outputs.code_aster.conditions: one of {list(CONDITIONS)}")
    if out.get("mesh_format", "aster") not in MESH_FORMATS:
        raise ConfigError(f"outputs.code_aster.mesh_format: one of {list(MESH_FORMATS)}")
    if "fields" in out:
        out["fields"] = _switch("outputs.code_aster.fields", out)
    for key in ("memory", "time_limit"):
        if key in out:
            out[key] = _positive_float(f"outputs.code_aster.{key}", out[key])
    if "threads" in out:
        out["threads"] = _positive_int("outputs.code_aster.threads", out["threads"])
    return out


def _openfoam(value) -> dict | None:
    """``outputs.openfoam``: true (the default options), false, or a mapping of options."""
    from morphogen.io.openfoam import CONVECTION, KINDS, LATERAL

    if not _given(value):
        return None
    if value is True:
        return {}
    if not isinstance(value, dict):
        raise ConfigError(
            f"outputs.openfoam: true, or a mapping of options {list(OPENFOAM_OPTIONS)}"
        )
    _check_keys("outputs.openfoam", value, set(OPENFOAM_OPTIONS))
    out = _values(value)
    if out.get("sample", "voxels") not in ("voxels", "mesh"):
        raise ConfigError("outputs.openfoam.sample: 'voxels' (the image) or 'mesh' (conforming)")
    if out.get("kind", "flow") not in KINDS:
        raise ConfigError(f"outputs.openfoam.kind: one of {list(KINDS)}")
    if "lateral" in out and out["lateral"] not in LATERAL:
        raise ConfigError(f"outputs.openfoam.lateral: one of {list(LATERAL)}")
    if "axis" in out:
        out["axis"] = _integer("outputs.openfoam.axis", out["axis"])
        if out["axis"] not in (0, 1, 2):
            raise ConfigError("outputs.openfoam.axis: 0, 1 or 2")
    if "phases" in out:
        phases = out["phases"] if isinstance(out["phases"], (list, tuple)) else [out["phases"]]
        if not phases:
            raise ConfigError("outputs.openfoam.phases: the phases of the cells")
        name = "outputs.openfoam.phases"
        out["phases"] = [_integer(name, p) for p in _items(name, phases)]
    for key in ("viscosity", "pressure_drop", "diffusivity", "difference", "tolerance"):
        if key in out:
            out[key] = _positive_float(f"outputs.openfoam.{key}", out[key])
    if "velocity" in out:  # the flow periodic along the axis, at this velocity
        if out.get("kind", "flow") != "flow":
            raise ConfigError("outputs.openfoam.velocity: the periodic flow (kind: flow)")
        out["velocity"] = _positive_float("outputs.openfoam.velocity", out["velocity"])
    if out.get("convection", "linear") not in tuple(CONVECTION):
        raise ConfigError(f"outputs.openfoam.convection: one of {list(CONVECTION)}")
    if "iterations" in out:
        out["iterations"] = _positive_int("outputs.openfoam.iterations", out["iterations"])
    for key in ("connected", "dual"):
        if key in out:
            out[key] = _switch(f"outputs.openfoam.{key}", out)
    return out


def _outputs(data, base: Path, domain_unit: str = "") -> OutputSpec:
    allowed = {
        "directory",
        "name",
        "geometry",
        "image",
        "labels",
        "level_set",
        "mesh",
        "conforming_mesh",
        "surface",
        "periodic_pairs",
        "periodic_equations",
        "damask",
        "neper",
        "database",
        "amitex",
        "code_aster",
        "openfoam",
        "tables",
        "shell_section",
        "beams",
        "toolpath",
    }
    _check_keys("outputs", data, allowed)
    surface = data.get("surface")
    surface_options, surface_phases, surface_unit = {}, None, "millimeter"
    if isinstance(surface, dict):
        _check_keys("outputs.surface", surface, {"formats", "phases", "unit"})
        surface_options = surface
        surface_phases = surface.get("phases")
        surface = _list_of(
            "outputs.surface.formats", surface.get("formats"), SURFACE_FORMATS, "stl"
        )
        if surface_phases is not None and surface_phases != "all":
            where, expected = "outputs.surface.phases", "'all' or a list of phases"
            surface_phases = [_integer(where, k) for k in _items(where, surface_phases, expected)]
            if not surface_phases or not all(0 <= k <= 255 for k in surface_phases):
                raise ConfigError(f"{where}: one phase or more, from 0 to 255")
    surface = _list_of("outputs.surface", surface, SURFACE_FORMATS)
    if "unit" in surface_options or set(surface) - {"stl"}:  # the files that name their unit
        from morphogen.io.printing import UNITS_3MF, UNITS_STEP

        known, files = (UNITS_STEP, "for STEP, ") if "step" in surface else (UNITS_3MF, "")
        surface_unit = _unit_given(surface_options, "outputs.surface.unit", domain_unit,
                                   surface_unit, known)  # fmt: skip
        if known_unit(surface_unit, known) is None:
            raise ConfigError(f"outputs.surface.unit: {files}one of {list(known)}")
    mesh = data.get("mesh")
    phases = None
    if isinstance(mesh, dict):
        _check_keys("outputs.mesh", mesh, {"formats", "phases"})
        phases = mesh.get("phases")
        mesh = _list_of("outputs.mesh.formats", mesh.get("formats"), MESH_FORMATS)
    if phases is not None:
        phases = [_integer("outputs.mesh.phases", p)
                  for p in _items("outputs.mesh.phases", phases)]  # fmt: skip
    directory = _folder(data, "morphogen_output", base)
    database = data.get("database")
    if database is not None:
        database = _file("outputs.database", database, base)
    return OutputSpec(
        amitex=_amitex(data.get("amitex")),
        code_aster=_code_aster(data.get("code_aster")),
        openfoam=_openfoam(data.get("openfoam")),
        directory=directory,
        name=_name(data, "sample"),
        geometry=_list_of("outputs.geometry", data.get("geometry"), GEOMETRY_FORMATS),
        image=_list_of("outputs.image", data.get("image"), IMAGE_FORMATS),
        labels=_list_of("outputs.labels", data.get("labels"), IMAGE_FORMATS),
        level_set=_list_of("outputs.level_set", data.get("level_set"), IMAGE_FORMATS),
        mesh=_list_of("outputs.mesh", mesh, MESH_FORMATS),
        mesh_phases=phases,
        conforming_mesh=_list_of(
            "outputs.conforming_mesh", data.get("conforming_mesh"), MESH_FORMATS
        ),
        periodic_pairs=_switch("outputs.periodic_pairs", data),
        periodic_equations=_switch("outputs.periodic_equations", data),
        damask=_switch("outputs.damask", data),
        neper=_switch("outputs.neper", data),
        surface=surface,
        surface_phases=surface_phases,
        surface_unit=surface_unit,
        database=database,
        tables=[
            t for t in _list_of("outputs.tables", data.get("tables"), TABLE_FORMATS) if t != "csv"
        ],
        shell_section=_switch("outputs.shell_section", data),
        beams=_switch("outputs.beams", data),
        toolpath=_toolpath(data.get("toolpath")),
    )
