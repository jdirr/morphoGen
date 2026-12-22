"""Small validation and conversion helpers shared by the package."""

from __future__ import annotations

import contextlib
import functools
import inspect
import math
import re
from collections.abc import Iterable

import numpy as np


def as_triplet(value, name: str, *, positive: bool = False, integer: bool = False) -> tuple:
    """Return ``value`` as a tuple of three numbers (a scalar is repeated)."""
    try:
        arr = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(
            f"{name}: expected a number or a list of 3 numbers, got {value!r}"
        ) from None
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


def as_number(value, name: str, kind=float):
    """``value`` as a number (of ``kind``), or a ``ValueError`` that names it (true is none)."""
    try:
        if not isinstance(value, bool):
            return kind(value)
    except (TypeError, ValueError, OverflowError):
        pass
    raise ValueError(f"{name}: expected a number, got {value!r}")


def as_integer(value, name: str) -> int:
    """``value`` as an integer (``2.0`` is one; ``2.5`` and true are none), or a ``ValueError``
    that names it."""
    if isinstance(value, (int, np.integer)) and not isinstance(value, bool):
        return int(value)
    number = math.nan if isinstance(value, bool) else _number(value)
    if not math.isfinite(number) or number != round(number):
        raise ValueError(f"{name}: expected an integer, got {value!r}")
    return int(number)


def as_limit(value, name: str) -> float:
    """``value`` as an integer that limits something, infinite for no limit, or a
    ``ValueError`` that names it."""
    return math.inf if _number(value) == math.inf else as_integer(value, name)


def as_numbers(value, name: str, *, free: bool = False) -> np.ndarray:
    """``value`` as an array of numbers, or a ``ValueError`` that names it (true is none, nor
    None in a list; ``free``: None is a value that is not set, nan in the array)."""
    if not _holds(value, bool if free else (bool, type(None))):
        with contextlib.suppress(TypeError, ValueError, OverflowError):
            return np.asarray(value, dtype=float)
    raise ValueError(f"{name}: expected numbers, got {value!r}")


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
    """A number; nan for what is none (nothing, a text, a list), which no check accepts."""
    try:
        return float(value)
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


@functools.lru_cache(maxsize=1)
def _yaml_classes() -> tuple[type, type]:
    """The loader and the dumper of PyYAML, which knows the numbers of YAML 1.1, with those of
    YAML 1.2: an exponent needs neither a point nor a sign (``2e-2``, ``70e9``, ``1.5e6``)."""
    import yaml

    class Loader(yaml.SafeLoader):
        pass

    class Dumper(yaml.SafeDumper):
        pass

    number = re.compile(r"[-+]?(?:[0-9][0-9_]*\.?[0-9_]*|\.[0-9][0-9_]*)[eE][-+]?[0-9]+$")
    for kind in (Loader, Dumper):
        kind.add_implicit_resolver("tag:yaml.org,2002:float", number, list("-+.0123456789"))
    return Loader, Dumper


def read_yaml(text: str):
    """What a text of YAML holds; ``2e-2`` and ``70e9`` are numbers, as in JSON and TOML."""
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
    numbers read as such: a text (``"0.02"``), an integer written ``2.0``. A ``ValueError``
    names the first that is none (``where.name``), before the computations that come ahead of
    the call. The numbers are the arguments of which the default is one, or that are annotated
    so; one given as None has its default, unless the annotation allows None, which then has a
    meaning of its own (``fine: float | None = 0.25``). ``others``: the arguments that may be
    something else; ``limits``: the integers that may be infinite, for no limit."""
    out = dict(values)
    kinds = {"int": int, "float": float}
    for name, parameter in inspect.signature(function).parameters.items():
        kind, annotation = type(parameter.default), str(parameter.annotation)
        if kind not in (int, float):
            kind = kinds.get(annotation.removesuffix(" | None"))
        if name not in out or name in others or kind is None:
            continue
        value, at = out[name], f"{where}.{name}"
        if value is None:
            if parameter.default is not None and not annotation.endswith("| None"):
                del out[name]
            continue
        if kind is int:
            out[name] = (as_limit if name in limits else as_integer)(value, at)
            continue
        number = as_number(value, at)
        if isinstance(value, str):  # (a number stays as it is given)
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
    unknown = sorted(str(key) for key in options if key not in needed)
    if unknown:
        raise ValueError(f"{where}: unknown keys {unknown}; allowed {sorted(needed)}")
    out = read_numbers(where, options, function)
    missing = [name for name in needed if needed[name] and out.get(name) is None]
    if missing:
        raise ValueError(f"{where}: {', '.join(missing)} missing")
    return out


def unit_vector(v: Iterable[float], name: str) -> np.ndarray:
    arr = np.asarray(v, dtype=float)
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
        t = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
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


def to_jsonable(value):
    """Convert numpy scalars/arrays (recursively) to plain Python types."""
    if isinstance(value, dict):
        return {str(k): to_jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [to_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value
