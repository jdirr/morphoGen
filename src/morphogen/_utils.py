"""Small validation and conversion helpers shared by the package."""

from __future__ import annotations

import inspect
import math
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
    """``value`` as a number (of ``kind``), or a ``ValueError`` that names it."""
    try:
        return kind(value)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name}: expected a number, got {value!r}") from None


def as_numbers(value, name: str) -> np.ndarray:
    """``value`` as an array of numbers, or a ``ValueError`` that names it."""
    try:
        return np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name}: expected numbers, got {value!r}") from None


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


def keyword_names(function) -> list[str]:
    """The names of the parameters of a function that are given by their name only."""
    parameters = inspect.signature(function).parameters.values()
    return [p.name for p in parameters if p.kind is inspect.Parameter.KEYWORD_ONLY]


def check_numbers(where: str, values: dict, function, *others: str) -> None:
    """The ``values`` of a mapping that are arguments of ``function`` whose default is a number
    are numbers too (integers where it is one), or a ``ValueError`` that names the first that
    is not (``where.name``), before the computations that come ahead of the call; ``others``:
    the arguments that may be something else."""
    for name, parameter in inspect.signature(function).parameters.items():
        kind = type(parameter.default)
        if name in values and kind in (int, float) and name not in others:
            as_number(values[name], f"{where}.{name}", kind)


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
