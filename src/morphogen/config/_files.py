"""The files of configurations: their kinds and commands, how they are read, the paths
that they name."""

from __future__ import annotations

import contextlib
import json
import tomllib
from pathlib import Path

import yaml

from morphogen._utils import read_yaml, with_lists
from morphogen.config._checks import ConfigError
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
    a mapping (its lists of any sort as those of a file), and the folder of its relative paths:
    ``base_dir``, or by default that of the file (the current one for a mapping)."""
    if isinstance(source, (str, Path)):
        if Path(source).suffix.lower() not in SUFFIXES:
            raise ConfigError(f"{source}: configuration files must be .yaml, .yml, .json or .toml")
        data, base = read_config_file(source), Path(source).parent
    else:
        data, base = with_lists(dict(source)), Path.cwd()
    _check_kind(data, kind)
    return data, base if base_dir is None else Path(base_dir)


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
