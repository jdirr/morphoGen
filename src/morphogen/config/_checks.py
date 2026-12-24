"""The errors of a configuration, and the checks that name the entry at fault."""

from __future__ import annotations

import contextlib
import datetime
import logging
import math
import os
from pathlib import Path

from morphogen._utils import (
    as_integer,
    as_limit,
    as_number,
    as_numbers,
    as_switch,
    by_phase,
    check_keys,
    is_list,
    is_number,
    read_numbers,
)
from morphogen.units import SYMBOLS, UNITS, known_unit

log = logging.getLogger("morphogen")


class ConfigError(ValueError):
    """Invalid configuration (the message names the faulty entry)."""


def _check_keys(section: str, data: dict, allowed: set, required: set = frozenset()) -> None:
    if not isinstance(data, dict):
        raise ConfigError(f"{section}: expected a mapping, got {data!r}")
    try:
        check_keys(section, data, allowed)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None
    missing = sorted(k for k in required if data.get(k) is None)  # (or without a value)
    if missing:
        raise ConfigError(f"{section}: missing keys {missing}")


# A value of the user is converted by one of these functions: a value of another type (a
# number for a mapping, a text for a number) is then refused with the name of its key.


def _mapping(section: str, value) -> dict:
    """The mapping of a section, copied; empty for a section without a value."""
    if value and not isinstance(value, dict):
        raise ConfigError(f"{section}: expected a mapping, got {value!r}")
    return dict(value or {})


def _by_phase(section: str, value) -> dict:
    """A mapping by phase, with the numbers of the phases for its keys."""
    try:
        return by_phase(section, _mapping(section, value))
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _optional(section: str, value) -> dict | None:
    """The mapping of a section that does something when it is there (without a key: all its
    defaults); None without it, or when it is put off (``false``, 0)."""
    return _mapping(section, value) if value or isinstance(value, dict) else None


def _given(value) -> bool:
    """Whether a section is there: neither left out, nor empty, nor put off (``false``)."""
    return value is not None and value is not False


def _values(options: dict) -> dict:
    """The keys of a mapping that have a value: one left empty is not given."""
    return {key: value for key, value in options.items() if value is not None}


def _switch(option: str, options: dict, default: bool | None = False) -> bool | None:
    """An ``option`` that is on or off (its last name is its key in ``options``): ``default``
    where it is not given, or left empty."""
    value = options.get(option.rpartition(".")[2])
    try:
        return default if value is None else as_switch(value, option)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _items(section: str, value, expected: str = "a list") -> list:
    """The items of a list; a name alone is a list of one."""
    try:
        return [value] if isinstance(value, str) else list(value)
    except TypeError:
        raise ConfigError(f"{section}: expected {expected}, got {value!r}") from None


def _unit_given(options: dict, option: str, domain_unit: str, default, names=SYMBOLS):
    """The unit of length of ``option`` (its last name is its key in ``options``), by its
    name among ``names``: the one given there (as it is when it is not one of them), else
    that of the domain, else ``default``. The log says which unit was taken from the
    domain, or could not be."""
    given = options.get(option.rpartition(".")[2])
    if given is not None:
        return known_unit(given, names) or given
    unit = known_unit(domain_unit, names)
    if unit is not None:
        log.info("%s: %s, the unit of the domain", option, unit)
        return unit
    if known_unit(domain_unit) is not None:
        log.warning("%s: %s, for want of %s, the unit of the domain (one of %s)",
                    option, default, domain_unit, ", ".join(names))  # fmt: skip
    return default


def _list_of(section: str, value, allowed, default=()) -> list[str]:
    """Names among ``allowed``, one or a list of them: ``default`` where none is given, none for
    ``false``."""
    value = default if value is None else value
    if not value:
        return []
    items = _items(section, value, f"a list among {list(allowed)}")
    for item in items:
        if isinstance(item, (dict, list)) or item not in allowed:
            raise ConfigError(f"{section}: unknown value {item!r}; allowed: {list(allowed)}")
    return [str(v) for v in items]


def _float(section: str, value) -> float:
    try:
        return as_number(value, section)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _floats(section: str, value) -> list[float]:
    return [_float(section, v) for v in _items(section, value, "a list of numbers")]


def _array(section: str, value) -> float | list:
    """Numbers: one, or lists of them."""
    try:
        return as_numbers(value, section).tolist()
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _numbers(section: str, values: dict, function, *others: str, limits=()) -> dict:
    """The arguments of ``function`` that a section gives, with numbers where it takes numbers
    (:func:`~morphogen._utils.read_numbers`)."""
    try:
        return read_numbers(section, values, function, *others, limits=limits)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _integer(section: str, value) -> int:
    try:
        return as_integer(value, section)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _limit(section: str, value) -> float:
    """A whole number, or ``.inf`` for no limit."""
    try:
        return as_limit(value, section)
    except ValueError as exc:
        raise ConfigError(str(exc)) from None


def _positive_int(section: str, value) -> int:
    with contextlib.suppress(ValueError):
        if (number := as_integer(value, section)) >= 1:
            return number
    raise ConfigError(f"{section}: expected a positive integer, got {value!r}")


def _natural(section: str, value) -> int:
    """A whole number, 0 or more (a phase, a number of times)."""
    with contextlib.suppress(ValueError):
        if (number := as_integer(value, section)) >= 0:
            return number
    raise ConfigError(f"{section}: expected a non-negative integer, got {value!r}")


def _seed(data: dict) -> int | None:
    """The ``seed`` of a configuration, None without one."""
    return None if data.get("seed") is None else _natural("seed", data["seed"])


def _threads(data: dict) -> int | None:
    """The number of ``threads`` of a run, None without one (that of the program)."""
    return None if data.get("threads") is None else _positive_int("threads", data["threads"])


def _named(value) -> str | None:
    """The text of a name or of a path, None for what is none: JSON, TOML and Python may give a
    number (``2026``) or a date, which are texts in YAML."""
    if isinstance(value, (str, os.PathLike)):
        return os.fspath(value)
    dated = isinstance(value, (datetime.date, datetime.time))
    return str(value) if dated or is_number(value) else None


def _file(section: str, value, base: Path) -> Path:
    """A file or a folder, given from the folder ``base`` of the configuration."""
    name = _named(value)
    if name is None:
        raise ConfigError(f"{section}: expected a path, got {value!r}")
    return base / name


def _folder(outputs: dict, default: str, base: Path) -> Path:
    """The folder of the section ``outputs``, ``default`` where none is given."""
    given = outputs.get("directory")
    return _file("outputs.directory", default if given is None else given, base)


def _name(outputs: dict, default: str) -> str:
    """The name of the files of the section ``outputs``, ``default`` where none is given."""
    given = outputs.get("name")
    name = default if given is None else _named(given)
    if name is None:
        raise ConfigError(f"outputs.name: expected a name, got {given!r}")
    return name


def _positive_float(section: str, value, *, optional: bool = False) -> float | None:
    if value is None and optional:
        return None
    if isinstance(value, bool):
        raise ConfigError(f"{section}: expected a positive number, got {value!r}")
    try:
        x = float(value)
    except (TypeError, ValueError):
        raise ConfigError(f"{section}: expected a positive number, got {value!r}") from None
    if not x > 0 or x == float("inf"):
        raise ConfigError(f"{section}: expected a positive number, got {value!r}")
    return x


def _solid(section: str, value) -> list[int] | None:
    """The phase, or the phases, of the solid of a part (None: those of its structure)."""
    if value is None:
        return None
    return [_integer(section, k) for k in (value if is_list(value) else [value])]


#: the metres of the units of length and the pascals of the units of the moduli of the
#: sound of panels (homogenization.sound)
LENGTH_UNITS = {symbol: UNITS[symbol] for symbol in SYMBOLS}

STRESS_UNITS = {"Pa": 1.0, "kPa": 1e3, "MPa": 1e6, "GPa": 1e9}


def _unit(name: str, value, units: dict, si: str = "metres") -> float:
    """A unit by its name among ``units``, or as the positive number of ``si`` that it is."""
    if isinstance(value, str) and value in units:
        return units[value]
    try:
        out = float(value)
    except (TypeError, ValueError):
        out = -1.0
    if isinstance(value, bool) or not 0.0 < out < math.inf:
        names = f"one of {', '.join(units)}, or " if units else ""
        raise ConfigError(f"{name}: {names}the positive number of {si} of the unit, got {value!r}")
    return out


def _number(section: str, value, low: float, high: float) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        x = float("nan")
    if isinstance(value, bool) or not low < x <= high:
        raise ConfigError(f"{section}: a number in ({low:g}, {high:g}], got {value!r}")
    return x
