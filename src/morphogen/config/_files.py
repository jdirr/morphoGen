"""The files of configurations: their kinds and commands, how they are read, the paths
that they name."""

from __future__ import annotations

import contextlib
import json
import tomllib
from pathlib import Path

import yaml

from morphogen._utils import read_yaml
from morphogen.config._checks import ConfigError, _items, _mapping
from morphogen.models.base import get_model

#: The kinds of configuration files: the section that tells each of them, what the file
#: describes and the command that runs it. The first of these sections that a file has
#: decides (a laser sheet and a lattice may have an ``optimization`` too).
FILE_KINDS = {
    "model": ("the generation of a microstructure", "run"),
    "laser_sheet": ("a laser-architectured sheet", "laser"),
    "lattice": ("a lattice structure", "lattice"),
    "fracture_design": ("the fracture design of a cell", "optimize"),
    "optimization": ("a topology optimization", "optimize"),
    "structure": ("the analysis of a structure", "structure"),
    "learning": ("the learning of a behaviour", "learn"),
}

#: The suffixes of the configuration files
SUFFIXES = (".yaml", ".yml", ".json", ".toml")


def file_kind(data: dict) -> str | None:
    """The kind of a configuration (its section in :data:`FILE_KINDS`), None if it is none
    of them."""
    return next((kind for kind in FILE_KINDS if kind in data), None)


def _check_kind(data: dict, kind: str) -> None:
    """The configuration of another command refused, with the name of that command, and what a
    run leaves: the geometry of a realization, its manifest."""
    if "kind" in data and "geometry" in data:
        raise ConfigError("this is the geometry of a realization, not a configuration: "
                          "'morphogen view', 'analyze' and 'homogenize' read it")  # fmt: skip
    if "versions" in data and "config" in data:
        raise ConfigError("this is what a run says of itself: its configuration is under 'config'")
    found = file_kind(data)
    if found not in (None, kind):
        what, command = FILE_KINDS[found]
        raise ConfigError(f"this is {what}: run it with 'morphogen {command}'")


def _file_content(path: Path):
    """What a file holds: JSON or TOML by its suffix, YAML for any other and for the JSON that
    only YAML reads (a comment, a comma after the last item, whole numbers as keys)."""
    read = {".json": json.loads, ".toml": tomllib.loads}.get(path.suffix.lower(), read_yaml)
    try:
        text = path.read_text(encoding="utf-8-sig")  # (the mark that some editors put first)
        try:
            return read(text)
        except json.JSONDecodeError:
            with contextlib.suppress(yaml.YAMLError):
                if isinstance(data := read_yaml(text), (dict, list)):
                    return data
            raise
    except UnicodeDecodeError:
        raise ConfigError(f"{path}: not a text file (.yaml, .yml, .json or .toml)") from None
    except (yaml.YAMLError, json.JSONDecodeError, tomllib.TOMLDecodeError) as exc:
        raise ConfigError(f"{path}: cannot parse the file ({exc})") from None


def read_config_file(path) -> dict:
    """The mapping of a configuration file (.yaml, .yml, .json or .toml), or of a file of
    materials, of loading paths...; :class:`ConfigError` if it cannot be read."""
    data = _file_content(Path(path))
    if not isinstance(data, dict):
        raise ConfigError(f"{path}: expected a mapping (key: value), got {str(data)[:40]!r}")
    return data


def _read_source(source, base_dir, kind: str) -> tuple[dict, Path]:
    """The mapping of a configuration of a kind of :data:`FILE_KINDS`, given as a file or as
    a mapping, and the folder of its relative paths: ``base_dir``, or by default that of the
    file (the current one for a mapping)."""
    if isinstance(source, (str, Path)):
        if Path(source).suffix.lower() not in SUFFIXES:
            raise ConfigError(f"{source}: configuration files must be .yaml, .yml, .json or .toml")
        data, base = read_config_file(source), Path(source).parent
    else:
        data, base = dict(source), Path.cwd()
    _check_kind(data, kind)
    return data, base if base_dir is None else Path(base_dir)


def _toolpath(value) -> dict | None:
    """``outputs.toolpath``: true (the process of the section printability), the name of a
    process, or a mapping of the options of the toolpath."""
    if value is None or value is False:
        return None
    if value is True:
        return {}
    if isinstance(value, str):
        return {"process": value}
    if not isinstance(value, dict):
        raise ConfigError("outputs.toolpath: true, the name of a process or a mapping")
    return dict(value)


def _mfront_paths(materials, base: Path):
    """The materials with the sources and libraries of their MFront behaviours, their Z-mat
    files and the files of their learned laws, relative to the directory of the
    configuration file."""
    if not isinstance(materials, dict):
        return materials
    out = {}
    for key, spec in materials.items():
        if key == "libraries":  # files of materials of one's own (morphogen.library)
            files = _items("materials.libraries", spec or [], "a list of files")
            out[key] = [f if Path(str(f)).is_absolute() else str(base / str(f)) for f in files]
            continue
        if key == "units":
            out[key] = spec
            continue
        zm = spec.get("zmat") if isinstance(spec, dict) else None
        if zm is not None:  # Z-mat files relative to the configuration
            zm = {"file": zm} if isinstance(zm, str) else _mapping(f"materials.{key}.zmat", zm)
            if "file" in zm and not Path(str(zm["file"])).is_absolute():
                zm["file"] = str(base / str(zm["file"]))
            spec = {**spec, "zmat": zm}
        mf = spec.get("mfront") if isinstance(spec, dict) else None
        if isinstance(mf, str):
            mf = {"source" if mf.endswith(".mfront") else "library": mf}
        if isinstance(mf, dict):
            mf = dict(mf)
            for name in ("source", "library"):
                if name in mf and not Path(str(mf[name])).is_absolute():
                    mf[name] = str(base / str(mf[name]))
            spec = {**spec, "mfront": mf}
        ln = spec.get("learned") if isinstance(spec, dict) else None
        model = ln.get("model") if isinstance(ln, dict) else ln
        if isinstance(model, str) and not Path(model).is_absolute():  # a learned law's file
            model = str(base / model)
            spec = {**spec, "learned": {**ln, "model": model} if isinstance(ln, dict) else model}
        out[key] = spec
    return out


def _model_paths(model, base: Path):
    """The model of a configuration with its files (the ``path_parameters`` of its
    class: parameters, or keys of parameters that are mappings, ``texture.file``) taken
    from the folder of the configuration; the models that it holds likewise."""
    if isinstance(model, (list, tuple)):
        return [_model_paths(item, base) for item in model]
    if not isinstance(model, dict):
        return model
    out = {key: _model_paths(value, base) for key, value in model.items()}
    try:
        names = get_model(str(model.get("type"))).path_parameters
    except ValueError:
        return out
    for name in names:
        *holders, key = name.split(".")
        target = out
        for holder in holders:
            target = target.get(holder) if isinstance(target, dict) else None
        value = target.get(key) if isinstance(target, dict) else None
        if isinstance(value, str) and value and not Path(value).expanduser().is_absolute():
            target[key] = str(base / value)
    return out
