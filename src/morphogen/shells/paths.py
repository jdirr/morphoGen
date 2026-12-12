"""Fields over panels and shells: the angles of plies of variable angle (tow-steered
fibres), the thickness of tows sheared or spread, and any field a function gives.

A field is a number (uniform), a function of the points, or a :class:`Field`, which also
knows the lines where its slope jumps (its ``breaks``), so that the quadratures of panels
and shells split their intervals there. A function of the points takes their coordinates:
``f(x, y)`` over a panel (its corner at the origin), ``f(x, y, z)`` over a shell (the
points of its reference surface); :func:`parametric` makes it a function of the parameters
``(ξ1, ξ2)`` of the reference surface of a shell, each in ``[-1, 1]``.

* :func:`linear_angle`: the fibre angle varying linearly with the distance from a line,
  ``θ = base + sign (T0 + (T1 - T0) |d| / (length / 2))``, the path of Gürdal and Olmedo
  (1993): ``T0`` on the line, ``T1`` at ``length / 2`` from it; the plies ``φ ± ⟨T0|T1⟩``
  of a laminate are a pair of these, ``sign`` 1 and -1.
* :func:`sheared_thickness`: the thickness of a ply laid by continuous tow shearing, ``t =
  t0 / cos(θ - base)`` (Kim, Potter and Weaver 2012): a tow sheared to steer its fibres
  keeps its volume of fibres and thickens.
* :func:`fitted_angle`: the angle of the fibres given at points of a surface, fitted by
  polynomials of its parameters (collocation, or least squares beyond it).
"""

from __future__ import annotations

import inspect
from collections.abc import Callable

import numpy as np
from numpy.polynomial import legendre

__all__ = ["Field", "fitted_angle", "linear_angle", "parametric", "sheared_thickness"]


def _arity(function) -> int:
    """The number of positional arguments a function takes (3 for ``*args``)."""
    try:
        signature = inspect.signature(function)
    except (TypeError, ValueError):
        return 3
    count = 0
    for parameter in signature.parameters.values():
        if parameter.kind == parameter.VAR_POSITIONAL:
            return 3
        if parameter.kind in (parameter.POSITIONAL_ONLY, parameter.POSITIONAL_OR_KEYWORD):
            count += 1
    return count


class Field:
    """A scalar field over a panel or the reference surface of a shell: ``function`` of the
    coordinates of its points (``(x, y)`` or ``(x, y, z)``), or of its parameters
    ``(ξ1, ξ2)`` if ``parametric``; ``breaks``: the lines where its slope may jump, as a
    mapping of an axis (``"x"``, ``"y"``, ``"z"``, or ``"xi1"``, ``"xi2"`` for a parametric
    field) to the values of the coordinate there."""

    def __init__(self, function: Callable, *, parametric: bool = False, breaks=None) -> None:
        if not callable(function):
            raise ValueError("Field: a function of the points")
        self.function = function
        self.parametric = bool(parametric)
        self.breaks = {str(k): tuple(float(v) for v in vs) for k, vs in dict(breaks or {}).items()}
        self._arity = _arity(function)

    def __call__(self, x, y, z=None, *, xi=None) -> np.ndarray:
        if self.parametric:
            if xi is None:
                raise ValueError("a parametric field is a field of a shell (its parameters ξ)")
            return np.asarray(self.function(xi[0], xi[1]), dtype=float)
        if self._arity >= 3:
            z = np.zeros_like(np.asarray(x, dtype=float)) if z is None else z
            return np.asarray(self.function(x, y, z), dtype=float)
        return np.asarray(self.function(x, y), dtype=float)


def parametric(function: Callable, *, breaks=None) -> Field:
    """A field of a shell given as a function of the parameters ``(ξ1, ξ2)`` of its
    reference surface (each in ``[-1, 1]``); ``breaks``: ``{"xi1": [...], "xi2": [...]}``,
    the parameters where its slope may jump."""
    return Field(function, parametric=True, breaks=breaks)


def evaluate(value, x, y, z=None, *, xi=None) -> np.ndarray:
    """The values of a field (a number, a function or a :class:`Field`) at points."""
    shape = np.shape(x)
    if isinstance(value, Field):
        out = value(x, y, z, xi=xi)
    elif callable(value):
        out = Field(value)(x, y, z, xi=xi)
    else:
        out = np.asarray(value, dtype=float)
    return np.broadcast_to(np.asarray(out, dtype=float), shape).astype(float)


def breaks_of(*values) -> dict[str, tuple[float, ...]]:
    """The union of the breaks of fields (those of :class:`Field` only)."""
    out: dict[str, set] = {}
    for value in values:
        if isinstance(value, Field):
            for axis, places in value.breaks.items():
                out.setdefault(axis, set()).update(places)
    return {axis: tuple(sorted(places)) for axis, places in out.items()}


def linear_angle(centre: float, edge: float, *, length: float, base: float = 0.0,
                 sign: float = 1.0, axis=(1.0, 0.0, 0.0),
                 origin=(0.0, 0.0, 0.0)) -> Field:  # fmt: skip
    """The angle (degrees) of the fibres of a ply steered along a line: ``base + sign (T0 +
    (T1 - T0) |d| / (length / 2))``, ``T0 = centre`` on the line through ``origin`` normal
    to ``axis``, ``T1 = edge`` at the distance ``length / 2`` from it (``d`` the distance
    along ``axis``; Gürdal and Olmedo 1993). The plies ``φ ± ⟨T0|T1⟩`` are the pair of
    ``sign`` 1 and -1 with ``base = φ``. The slope jumps on the line: its ``breaks``,
    along ``x`` or ``y`` when ``axis`` is one of them."""
    half = 0.5 * float(length)
    if not half > 0.0:
        raise ValueError("linear_angle: a positive length")
    direction = np.asarray(axis, dtype=float).reshape(-1)
    direction = np.concatenate([direction, np.zeros(3 - direction.size)])[:3]
    norm = np.linalg.norm(direction)
    if norm == 0.0:
        raise ValueError("linear_angle: a direction (axis)")
    direction = direction / norm
    o = np.asarray(origin, dtype=float).reshape(-1)
    o = np.concatenate([o, np.zeros(3 - o.size)])[:3]
    t0, t1, phi, s = float(centre), float(edge), float(base), float(sign)

    def angle(x, y, z=None):
        x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
        z = np.zeros_like(x) if z is None else np.asarray(z, dtype=float)
        d = (x - o[0]) * direction[0] + (y - o[1]) * direction[1] + (z - o[2]) * direction[2]
        return phi + s * (t0 + (t1 - t0) * np.abs(d) / half)

    breaks = {}
    for k, name in enumerate("xyz"):
        if abs(abs(direction[k]) - 1.0) < 1e-12:
            breaks[name] = (float(o[k]),)
    return Field(angle, breaks=breaks)


def sheared_thickness(nominal: float, angle, base: float = 0.0) -> Field:
    """The thickness of a ply laid by continuous tow shearing, ``t0 / cos(θ - base)``: the
    tows of the ``nominal`` thickness ``t0`` laid along ``base`` (degrees) and sheared to
    the angle ``θ`` (``angle``: a number, a function or a :class:`Field`) keep their
    volume of fibres (Kim, Potter and Weaver 2012); the breaks of the angle."""
    t0, phi = float(nominal), float(base)
    if not t0 > 0.0:
        raise ValueError("sheared_thickness: a positive nominal thickness")

    def law(theta):
        c = np.cos(np.radians(np.asarray(theta, dtype=float) - phi))
        if np.any(c <= 0.05):
            raise ValueError("sheared_thickness: a shear of the tows beyond 87 degrees")
        return t0 / c

    if isinstance(angle, Field) and angle.parametric:
        return Field(lambda a, b: law(angle(None, None, xi=(a, b))), parametric=True,
                     breaks=angle.breaks)  # fmt: skip
    if callable(angle):
        field = angle if isinstance(angle, Field) else Field(angle)
        return Field(lambda x, y, z=None: law(field(x, y, z)), breaks=field.breaks)
    value = float(law(float(angle)))
    return Field(lambda x, y, z=None: np.full(np.shape(x), value))


def fitted_angle(points, angles, degree=2) -> Field:
    """The angle of the fibres of a ply of a shell given at points of its reference surface
    (``points``: their parameters ``(ξ1, ξ2)``, one row each; ``angles`` in degrees),
    fitted by the products of Legendre polynomials of the parameters up to ``degree``
    along each (one value, or one per parameter): by collocation when there are as many
    points as polynomials, by least squares when there are more."""
    xi = np.asarray(points, dtype=float).reshape(-1, 2)
    theta = np.asarray(angles, dtype=float).reshape(-1)
    if len(theta) != len(xi):
        raise ValueError("fitted_angle: one angle per point")
    d1, d2 = np.broadcast_to(np.asarray(degree, dtype=int), (2,))
    terms = [(i, j) for i in range(int(d1) + 1) for j in range(int(d2) + 1)]
    if len(xi) < len(terms):
        raise ValueError(f"fitted_angle: {len(terms)} points at least for these degrees")

    def design(a, b):
        a, b = np.asarray(a, dtype=float).reshape(-1), np.asarray(b, dtype=float).reshape(-1)
        return np.stack([legendre.legval(a, np.eye(i + 1)[i]) * legendre.legval(b, np.eye(j + 1)[j])
                         for i, j in terms], axis=1)  # fmt: skip

    coefficients, *_ = np.linalg.lstsq(design(xi[:, 0], xi[:, 1]), theta, rcond=None)

    def angle(a, b):
        shape = np.shape(a)
        return (design(a, b) @ coefficients).reshape(shape)

    return Field(angle, parametric=True)
