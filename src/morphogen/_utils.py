"""Small validation and conversion helpers shared by the package."""

from __future__ import annotations

import contextlib
import datetime
import decimal
import fractions
import functools
import inspect
import json
import logging
import math
import numbers
import os
import re
from collections.abc import Iterable, Iterator, KeysView, Mapping, ValuesView
from pathlib import Path

import numpy as np


@functools.lru_cache(maxsize=256)
def warn_once(message: str) -> None:
    """A warning in the log of the package, once for each message."""
    logging.getLogger("morphogen").warning(message)


def as_triplet(value, name: str, *, positive: bool = False, integer: bool = False) -> tuple:
    """Return ``value`` as a tuple of three numbers (a scalar is repeated)."""
    arr = np.empty(0)
    if not _holds(value, (bool, type(None))):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            arr = np.asarray(value, dtype=float)
    if arr.ndim == 0:
        arr = np.repeat(arr, 3)
    if arr.shape != (3,):
        raise ValueError(f"{name}: expected a number or a list of 3 numbers, got {value!r}")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{name}: values must be finite, got {value!r}")
    if positive and np.any(arr <= 0):
        raise ValueError(f"{name}: values must be positive, got {value!r}")
    if integer:
        if np.any(arr != np.round(arr)):
            raise ValueError(f"{name}: values must be integers, got {value!r}")
        return tuple(int(v) for v in arr)
    return tuple(float(v) for v in arr)


def is_number(value) -> bool:
    """Whether ``value`` is a number, of Python or of NumPy (true is none, nor is a text)."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value[()]
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def is_list(value) -> bool:
    """Whether ``value`` holds several values, whatever they are: a list, a tuple, an array, from
    Python any iterable (a text and a mapping are one value)."""
    if isinstance(value, np.ndarray):
        return value.ndim > 0
    return isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping))


def in_order(values) -> list:
    """The values of a set in their order (that of their texts, for want of one between them)."""
    try:
        return sorted(values)
    except TypeError:
        return sorted(values, key=str)


def _type_of_python(dtype: np.dtype) -> np.dtype:
    """The type of NumPy whose values ``tolist`` gives as those of Python: floats for long doubles
    (which it leaves), microseconds for finer dates (which it gives as integers), also in the
    columns of a table (a structured array)."""
    if dtype.names:
        return np.dtype([(name, _type_of_python(dtype[name])) for name in dtype.names])
    if dtype.subdtype:  # a column of arrays
        return np.dtype((_type_of_python(dtype.base), dtype.shape))
    if dtype.kind == "M" and dtype > np.dtype("datetime64[us]"):
        return np.dtype("datetime64[us]")
    return np.dtype(np.float64) if dtype.kind == "f" else dtype


def _of_python(value):
    """An array or a number of NumPy, a decimal or a fraction as Python has it: a long double as a
    float, a date to the microsecond, and a whole decimal or fraction that no float holds (beyond
    2**53, or too large for one) as an integer, to its last digit."""
    if isinstance(value, (np.ndarray, np.generic)):
        # (a copy: without it, a long double of the size of a double, as on Windows, stays one)
        return value.astype(_type_of_python(value.dtype)).tolist()
    try:
        number = float(value)
    except OverflowError:  # (too large a fraction; a decimal is infinite then)
        number = math.inf if value > 0 else -math.inf
    if number == value or math.isnan(number):
        return number
    whole = round(value)
    return whole if whole == value else number


def with_lists(value):
    """What is given from Python as a file would give it: the lists of any sort (a tuple, an array,
    a range, a set in its order, an iterator), with what they hold and what the mappings hold, as
    lists; the numbers and the dates of NumPy, a decimal or a fraction as those of Python. Anything
    else stays as it is."""
    if isinstance(value, Mapping):
        return {with_lists(k) if isinstance(k, np.generic) else k: with_lists(v)
                for k, v in value.items()}  # fmt: skip
    if isinstance(value, (np.ndarray, np.generic, decimal.Decimal, fractions.Fraction)):
        value = _of_python(value)
    elif isinstance(value, (set, frozenset)):
        value = in_order(value)
    if isinstance(value, (tuple, range, Iterator, KeysView, ValuesView)):  # (a row of a table too)
        value = list(value)
    if isinstance(value, list):
        return [v if type(v) in (int, float, str) else with_lists(v) for v in value]
    return value


def as_number(value, name: str) -> float:
    """``value`` as a number, or a ``ValueError`` that names it (true is none)."""
    if not isinstance(value, bool):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            return float(value)
    raise ValueError(f"{name}: expected a number, got {value!r}")


def as_integer(value, name: str) -> int:
    """``value`` as an integer (``2.0`` is one; ``2.5`` and true are none), or a ``ValueError``
    that names it."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    number = _number(value)
    if not math.isfinite(number) or number != round(number):
        raise ValueError(f"{name}: expected an integer, got {value!r}")
    with contextlib.suppress(TypeError, ValueError):
        return int(value)  # (a text or a decimal: exact beyond 2**53, as a float is not)
    return int(number)


def as_axis(value, name: str = "axis") -> int:
    """The index of an axis given as ``x``, ``y``, ``z`` or 0, 1, 2."""
    key = str(int(value)) if is_number(value) and value in (0, 1, 2) else str(value).lower()
    index = {"x": 0, "y": 1, "z": 2, "0": 0, "1": 1, "2": 2}.get(key)
    if index is None:
        raise ValueError(f"{name}: x, y or z (or 0, 1, 2), got {value!r}")
    return index


def as_switch(value, name: str) -> bool:
    """``value`` as an option that is on or off: true or false, 1 or 0 (a text is none of them:
    ``"no"`` is true for Python), or a ``ValueError`` that names it."""
    if isinstance(value, (bool, np.bool_, int, np.integer)) and value in (0, 1):
        return bool(value)
    raise ValueError(f"{name}: true or false, got {value!r}")


def as_name(value) -> str | None:
    """The text of a name, also of one that YAML reads as a number (``7162e57``); None if
    ``value`` is no name."""
    return str(value) if isinstance(value, (str, WrittenNumber)) else None


def as_phase(key) -> int | None:
    """The number of a phase that a key gives: a whole number, a text of one (``"1"``, ``1.0``,
    ``0x1``); None if it is none."""
    if isinstance(key, str):
        for read in (int, lambda text: int(text, 0)):
            with contextlib.suppress(ValueError):
                return read(key)
    number = _number(key)
    return int(number) if number.is_integer() else None


def by_phase(where: str, values: Mapping) -> dict:
    """``values``, a mapping by phase, with the numbers of the phases for its keys
    (:func:`as_phase`), or a ``ValueError`` that names the first that is none."""
    out = {}
    for key, value in values.items():
        phase = as_phase(key)
        if phase is None:
            raise ValueError(f"{where}: phases are integers, got {key!r}")
        out[phase] = value
    return out


def ending_in(path, suffix: str) -> Path:
    """``path`` with a ``suffix``, added to it unless it ends in it already: what follows the last
    dot of the name of a run (``steel_1.10``) is no suffix, that another would replace."""
    path = Path(path)
    return path if path.suffix == suffix else path.with_name(path.name + suffix)


def as_limit(value, name: str) -> float:
    """``value`` as an integer that limits something, infinite for no limit, or a
    ``ValueError`` that names it."""
    return math.inf if _number(value) == math.inf else as_integer(value, name)


def as_numbers(value, name: str, *, free: bool = False, mask: bool = False) -> np.ndarray:
    """``value`` as an array of numbers, or a ``ValueError`` that names it (true is none, nor
    None in a list; ``free``: None is a value that is not set, nan in the array; ``mask``: true
    and false are 1 and 0)."""
    refused = (() if mask else (bool,)) + (() if free else (type(None),))
    if not _holds(value, refused):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            return np.asarray(value, dtype=float)
    raise ValueError(f"{name}: expected numbers, got {value!r}")


def check_keys(where: str, given, allowed) -> None:
    """The keys of a mapping are among those ``allowed`` (ValueError otherwise, which says which
    are)."""
    unknown = sorted(str(key) for key in given if key not in allowed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed: {sorted(map(str, allowed))}")


def _holds(value, kinds) -> bool:
    """Whether a value, or one of those of its lists, is of some kinds."""
    if isinstance(value, (list, tuple)):
        return any(_holds(v, kinds) for v in value)
    return isinstance(value, kinds)


def as_bounds(value, name: str) -> tuple[float | None, float | None]:
    """The bounds ``[low, high]`` of a quantity, None for one that it does not have, or a
    ``ValueError`` that names it."""
    try:
        low, high = value
    except (TypeError, ValueError):
        raise ValueError(f"{name}: expected [low, high], got {value!r}") from None
    return tuple(None if b is None else as_number(b, name) for b in (low, high))


def _number(value) -> float:
    """A number; nan for what is none (nothing, true, a text, a list), which no check accepts."""
    try:
        return math.nan if isinstance(value, bool) else float(value)
    except (TypeError, ValueError):
        return math.nan


def check_fraction(value: float, name: str, *, open_interval: bool = True) -> float:
    """Check that ``value`` lies in (0, 1) (or [0, 1])."""
    v = _number(value)
    ok = 0.0 < v < 1.0 if open_interval else 0.0 <= v <= 1.0
    if not ok:
        bounds = "(0, 1)" if open_interval else "[0, 1]"
        raise ValueError(f"{name}: must lie in {bounds}, got {value!r}")
    return v


def check_positive(value: float, name: str, *, allow_zero: bool = False) -> float:
    v = _number(value)
    if not math.isfinite(v) or v < 0 or (v == 0 and not allow_zero):
        sign = "non-negative" if allow_zero else "positive"
        raise ValueError(f"{name}: must be a finite {sign} number, got {value!r}")
    return v


def exactly_one(name_a: str, a, name_b: str, b) -> None:
    """Raise unless exactly one of two alternative parameters is given (two ways of setting
    the same quantity); the message says whether both or neither were given."""
    if a is not None and b is not None:
        raise ValueError(
            f"give exactly one of '{name_a}' and '{name_b}', not both: they set the same "
            f"quantity in two ways (got {name_a}={a!r} and {name_b}={b!r})"
        )
    if a is None and b is None:
        raise ValueError(f"give exactly one of '{name_a}' and '{name_b}' (neither is given)")


class WrittenNumber(float):
    """A number of a file that keeps its text, which ``str`` gives: it may be that of a name (a
    path ``1e-2``, a folder ``7162e57``)."""

    def __new__(cls, text: str):
        number = super().__new__(cls, text.replace("_", ""))
        number.text = text
        return number

    def __str__(self) -> str:
        return self.text

    def __reduce__(self):
        return type(self), (self.text,)


#: The keys of a file whose value is a name, that of a file, of a material or of a loading path
#: included, or several
NAMING = frozenset(("alias", "aliases", "database", "directory", "file", "files", "libraries",
                    "library", "material", "name", "names", "output", "path", "sample",
                    "save_data", "sources", "title"))  # fmt: skip

#: The keys of a file whose value is a mapping by names; ``materials`` is one by names or by
#: phases (whole numbers), and what it gives to them may be a name too
NAMED = frozenset(("compare", "loadings", "materials", "paths", "sources"))

#: What names something in the mapping of one key only, the word being a number elsewhere
NAMING_IN = {"architecture": ("solid",), "ntfa": ("save", "training"),
             "unidirectional": ("fibre", "matrix")}  # fmt: skip


@functools.lru_cache(maxsize=1)
def _yaml_classes() -> tuple[type, type]:
    """The loader and the dumper of PyYAML, which knows the numbers of YAML 1.1, with those of
    YAML 1.2: an exponent needs neither a point nor a sign (``2e-2``, ``70e9``, ``1.5e6``). Such
    a number keeps its text, and is that text as the key of a mapping. What names something
    (under one of :data:`NAMING` or :data:`NAMING_IN`, a key of one of :data:`NAMED`, the material
    of a phase) is its text, whatever it looks like: a number (``1.10``, ``007``), a date
    (``2026-12-23``), a time (``12:30``)."""
    import yaml

    number, of_yaml = "!number", "tag:yaml.org,2002:"
    others = {number, *(of_yaml + kind for kind in ("int", "float", "timestamp"))}
    written = re.compile(r"[-+]?(?:[0-9][0-9_]*\.?[0-9_]*|\.[0-9][0-9_]*)[eE][-+]?[0-9]+$")
    phase = re.compile(r"(?:0|[1-9][0-9]*)$")

    def text(node):
        # (a new node: that of an anchor stands for a number too, where another key refers to it)
        if node.tag not in others:
            return node
        return yaml.ScalarNode(of_yaml + "str", node.value, node.start_mark, node.end_mark)

    def holding(node, held):
        return type(node)(node.tag, held, node.start_mark, node.end_mark, node.flow_style)

    class Loader(yaml.SafeLoader):
        def flatten_mapping(self, node):
            super().flatten_mapping(node)
            node.value = [(text(key) if key.tag == number else key, self._names(key.value, value))
                          for key, value in node.value]  # fmt: skip

        def _texts(self, node):
            """A name, the names of a list or the keys of a mapping by names, as texts."""
            if isinstance(node, yaml.ScalarNode):
                return text(node)
            if isinstance(node, yaml.SequenceNode):
                return holding(node, [text(v) for v in node.value])
            self.flatten_mapping(node)
            return holding(node, [(text(k), v) for k, v in node.value])

        def _names(self, key, node):
            """The value of a key, with the names that it holds as texts."""
            if not isinstance(key, str):
                return node
            if not isinstance(node, yaml.MappingNode):
                return self._texts(node) if key in NAMING else node
            if key in NAMING_IN:
                self.flatten_mapping(node)
                return holding(node, [(k, self._texts(v) if k.value in NAMING_IN[key] else v)
                                      for k, v in node.value])  # fmt: skip
            if key == "materials":  # (a phase stays a number)
                self.flatten_mapping(node)
                return holding(node, [(k if phase.match(str(k.value)) else text(k), text(v))
                                      for k, v in node.value])  # fmt: skip
            return self._texts(node) if key in NAMED else node

    class Dumper(yaml.SafeDumper):
        pass

    for kind in (Loader, Dumper):
        kind.add_implicit_resolver(number, written, list("-+.0123456789"))
    Loader.add_constructor(number, lambda loader, node: WrittenNumber(node.value))
    Dumper.add_representer(WrittenNumber, lambda to, value: to.represent_scalar(number, str(value)))
    # (for the programs that write with PyYAML what a configuration holds; two are of LibYAML)
    for name in ("SafeDumper", "Dumper", "CSafeDumper", "CDumper"):
        if kind := getattr(yaml, name, None):
            kind.add_representer(WrittenNumber, kind.represent_float)
    return Loader, Dumper


def read_yaml(text: str):
    """What a text of YAML holds; ``2e-2`` and ``70e9`` are numbers, as in JSON and TOML, which
    keep their text (:class:`WrittenNumber`)."""
    import yaml

    return yaml.load(text, Loader=_yaml_classes()[0])


def write_yaml(data, **options) -> str:
    """The text of YAML of ``data``, their keys in their order, which :func:`read_yaml` reads
    back (a name such as ``1e5`` is written between quotes); ``options`` of ``yaml.dump``."""
    import yaml

    return yaml.dump(data, Dumper=_yaml_classes()[1], sort_keys=False, **options)


def keyword_names(function) -> list[str]:
    """The names of the parameters of a function that are given by their name only."""
    parameters = inspect.signature(function).parameters.values()
    return [p.name for p in parameters if p.kind is inspect.Parameter.KEYWORD_ONLY]


def read_numbers(where: str, values: dict, function, *others: str, limits=()) -> dict:
    """``values``, the arguments of ``function`` that a mapping gives, with those that are
    numbers read as such: a text (``"0.02"``), an integer written ``2.0``; and those that are on
    or off (:func:`as_switch`). A ``ValueError`` names the first that is none (``where.name``),
    before the computations that come ahead of the call. The numbers are the arguments that are
    annotated so, or of which the default is one. An argument of any type given as None has its
    default, if there is one, unless the annotation allows None, which then has a meaning of its
    own (``fine: float | None = 0.25``). ``others``: the arguments that may be something else;
    ``limits``: the integers that may be infinite, for no limit."""
    out = dict(values)
    kinds = {"int": int, "float": float, "bool": bool}
    for name, parameter in inspect.signature(function).parameters.items():
        default = parameter.default
        annotation = "" if parameter.annotation is parameter.empty else str(parameter.annotation)
        kind = kinds.get(annotation.removesuffix(" | None"))
        if kind is None and not (annotation and isinstance(default, bool)):  # (``bool | str``)
            kind = type(default)
        if name not in out:
            continue
        value, at = out[name], f"{where}.{name}"
        if value is None and default is not parameter.empty:
            if not (annotation.endswith("| None") or default is None or name in others):
                del out[name]
            continue
        if name in others or kind not in (int, float, bool):
            continue
        if kind is not float:
            read = as_switch if kind is bool else as_limit if name in limits else as_integer
            out[name] = read(value, at)
            continue
        number = as_number(value, at)
        if isinstance(value, WrittenNumber) or not is_number(value):  # (a number stays as given)
            out[name] = number
    return out


def read_options(where: str, options, function, *left_out: str) -> dict:
    """The options of a call of ``function`` that a mapping gives: their names checked, their
    numbers read (:func:`read_numbers`), none of those needed left out or empty; ``left_out``:
    the arguments that are no options."""
    if not isinstance(options, dict):
        raise ValueError(f"{where}: a mapping of its options, got {options!r}")
    parameters = inspect.signature(function).parameters.values()
    needed = {p.name: p.default is p.empty for p in parameters if p.name not in left_out}
    check_keys(where, options, needed)
    out = read_numbers(where, options, function)
    missing = [name for name in needed if needed[name] and out.get(name) is None]
    if missing:
        raise ValueError(f"{where}: {', '.join(missing)} missing")
    return out


def box_aspect(lo, hi) -> tuple[float, ...]:
    """The sides of the box of a figure in space, from its corners, in any unit: those of a flat
    structure are a billionth of the longest at least."""
    size = np.subtract(hi, lo)
    return tuple(np.maximum(size, 1e-9 * (np.max(size) or 1.0)))


def unit_vector(v: Iterable[float], name: str) -> np.ndarray:
    arr = as_numbers(v, name)
    if arr.shape != (3,):
        raise ValueError(f"{name}: expected 3 components, got {v!r}")
    norm = np.linalg.norm(arr)
    if not norm > 0:
        raise ValueError(f"{name}: must be a non-zero vector, got {v!r}")
    return arr / norm


def as_tensor(
    value, name: str, *, sign: str | None = None, symmetric: bool = True, d: int = 3
) -> np.ndarray:
    """The ``d`` x ``d`` tensor of a property (a conductivity, a permittivity, an expansion)
    given as one value, that of an isotropic medium, as its ``d`` principal values along the
    axes, or whole: symmetric, unless ``symmetric`` is false, to 1e-5 of its largest
    component (the mean of the two halves replaces them; not if they differ by round-off
    alone: the tensor stays as given). ``sign``: ``"non-negative"`` or ``"positive
    definite"``. Anything else is a ``ValueError`` that says what is allowed."""
    try:
        t = as_numbers(value, name)
    except ValueError:
        t = np.array(math.nan)
    valid = t.shape in ((), (d,), (d, d)) and bool(np.all(np.isfinite(t)))
    if valid:
        t = float(t) * np.eye(d) if t.ndim == 0 else np.diag(t) if t.ndim == 1 else t.copy()
        size, gap = float(np.abs(t).max()), float(np.abs(t - t.T).max())
        if symmetric and gap > 1e-10 * size:
            valid = gap <= 1e-5 * size
            t = 0.5 * (t + t.T)
        if valid and sign is not None:
            least = float(np.linalg.eigvalsh(t)[0])  # exact when the tensor is diagonal
            floor = 1e-15 * size if np.any(t - np.diag(np.diag(t))) else 0.0
            valid = least >= -1e-12 * size if sign == "non-negative" else least > floor
    if not valid:
        raise ValueError(
            f"{name}: one value, {d} principal values or a {'symmetric ' if symmetric else ''}"
            f"{d} x {d} tensor, finite{' and ' + sign if sign else ''}, got {value!r}"
        )
    return t


def to_jsonable(value, *, infinite=str):
    """A value as JSON has them, with what it holds: the keys as texts; arrays, tuples, ranges and
    sets (in their order) as lists; the numbers of NumPy, a fraction or a decimal as those of
    Python; a path or a date as a text; an object made from a configuration, a material or its law,
    as that one (its ``to_config``). A number that is not finite is a text (``infinite``: what is
    made of it), but in an array, whose numbers stay as they are."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v, infinite=infinite) for k, v in value.items()}
    if isinstance(value, (set, frozenset)):
        value = in_order(value)
    if isinstance(value, (list, tuple, range)):
        return [to_jsonable(v, infinite=infinite) for v in value]
    if isinstance(value, (np.ndarray, np.generic)):
        held = _of_python(value)  # (its dates and its objects are converted in their turn)
        return to_jsonable(held, infinite=float) if value.dtype.kind in "MOV" else held
    if isinstance(value, (fractions.Fraction, decimal.Decimal)):
        value = _of_python(value)
    if isinstance(value, float) and not math.isfinite(value):
        return infinite(value)
    if isinstance(value, os.PathLike):  # (a folder, a file given from Python)
        return os.fspath(value)
    if isinstance(value, (datetime.date, datetime.time)):
        return str(value)
    if hasattr(value, "to_config") and not isinstance(value, type):
        return to_jsonable(value.to_config(), infinite=infinite)
    return value


def json_text(value) -> str:
    """The text of JSON of a value (:func:`to_jsonable`; TypeError for what has none), in which a
    number that is not finite stays one (``NaN``), as :func:`json.loads` reads it back."""
    return json.dumps(to_jsonable(value, infinite=float))
