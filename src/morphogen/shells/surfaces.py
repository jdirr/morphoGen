"""The reference surfaces of shells: a point ``r(ξ1, ξ2)`` of two parameters, each in
``[-1, 1]``, with its first and second derivatives.

* :class:`Plane`: the rectangle ``a × b`` of a flat panel, its corner at ``origin``.
* :class:`Cylinder`: a circular cylindrical panel of a ``radius``, its straight edges of
  the ``length`` along ``x`` (``ξ1``), its arc of the opening ``angle`` (``ξ2``), its crown
  on ``z``.
* :class:`Annulus`: a flat ring (or a sector of it) between two radii, ``ξ1`` along the
  radius and ``ξ2`` around it; a ring cut along a radius (a slit) when the angle is a whole
  turn.
* :class:`Nurbs`: a rational B-spline surface (the bases of :mod:`morphogen.iga.basis`),
  its control points, weights, knot vectors and degrees; :func:`bezier`, a rational Bézier
  patch, the special case without inner knots (circles and other conics exact through
  their weights). Its inner knots are breaks of the quadrature.
* :class:`Mapped`: any function of the parameters, its derivatives by central differences.

The derivatives of a rational surface follow from those of its numerator ``A = Σ w P N``
and denominator ``W = Σ w N`` (Piegl and Tiller 1997, §4.5): ``r_u = (A_u - W_u r) / W``,
``r_uv = (A_uv - W_u r_v - W_v r_u - W_uv r) / W``.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np

__all__ = ["Annulus", "Cylinder", "Mapped", "Nurbs", "Plane", "Surface", "bezier"]


class Surface:
    """A reference surface (see the module): :meth:`evaluate` gives its points and their
    derivatives; ``breaks``: the parameters where its derivatives may jump."""

    breaks: dict = {}  # noqa: RUF012

    def evaluate(self, xi1, xi2) -> tuple[np.ndarray, ...]:  # pragma: no cover - overridden
        """The points ``r`` and the derivatives ``r_1``, ``r_2``, ``r_11``, ``r_12``,
        ``r_22`` by the parameters (arrays ``(n, 3)``) at the parameters ``(ξ1, ξ2)``."""
        raise NotImplementedError

    def points(self, xi1, xi2) -> np.ndarray:
        """The points of the surface at the parameters."""
        return self.evaluate(xi1, xi2)[0]

    def parameters(self, x, y) -> tuple[np.ndarray, np.ndarray] | None:
        """The parameters of the points ``(x, y)`` when the surface maps them simply (a
        plane), else None."""
        return None


def _arrays(xi1, xi2) -> tuple[np.ndarray, np.ndarray]:
    a = np.asarray(xi1, dtype=float).reshape(-1)
    b = np.asarray(xi2, dtype=float).reshape(-1)
    a, b = np.broadcast_arrays(a, b)
    return a.astype(float), b.astype(float)


class Plane(Surface):
    """The rectangle ``a × b`` (``size``) of a flat panel in the plane ``z = 0`` (shifted
    to ``origin``): ``x = x0 + a (ξ1 + 1) / 2``, ``y = y0 + b (ξ2 + 1) / 2``."""

    def __init__(self, size, origin=(0.0, 0.0, 0.0)) -> None:
        ab = np.asarray(size, dtype=float).reshape(-1)
        if ab.size != 2 or not np.all(ab > 0.0):
            raise ValueError("Plane: the edges a and b, positive")
        self.a, self.b = float(ab[0]), float(ab[1])
        o = np.asarray(origin, dtype=float).reshape(-1)
        self.origin = np.concatenate([o, np.zeros(3 - o.size)])[:3]
        self.breaks = {}

    def evaluate(self, xi1, xi2):
        a, b = _arrays(xi1, xi2)
        n = a.size
        r = np.zeros((n, 3)) + self.origin
        r[:, 0] += 0.5 * self.a * (a + 1.0)
        r[:, 1] += 0.5 * self.b * (b + 1.0)
        d1 = np.tile([0.5 * self.a, 0.0, 0.0], (n, 1))
        d2 = np.tile([0.0, 0.5 * self.b, 0.0], (n, 1))
        zero = np.zeros((n, 3))
        return r, d1, d2, zero, zero.copy(), zero.copy()

    def parameters(self, x, y):
        x = np.asarray(x, dtype=float)
        y = np.asarray(y, dtype=float)
        return (
            2.0 * (x - self.origin[0]) / self.a - 1.0,
            2.0 * (y - self.origin[1]) / self.b - 1.0,
        )


class Cylinder(Surface):
    """A circular cylindrical panel of the ``radius``: its straight edges of the ``length``
    along ``x`` (``x = length ξ1 / 2``), its arc of the opening ``angle`` (radians, ``φ =
    angle ξ2 / 2``), the point ``(x, R sin φ, R cos φ)``: its crown on ``z``, its axis
    along ``x``."""

    def __init__(self, radius: float, length: float, angle: float) -> None:
        self.radius, self.length, self.angle = float(radius), float(length), float(angle)
        if not (self.radius > 0.0 and self.length > 0.0 and 0.0 < self.angle <= 2 * math.pi):
            raise ValueError("Cylinder: a positive radius and length, an angle in (0, 2π]")
        self.breaks = {}

    def evaluate(self, xi1, xi2):
        a, b = _arrays(xi1, xi2)
        n, rad, half = a.size, self.radius, 0.5 * self.angle
        phi = half * b
        s, c = np.sin(phi), np.cos(phi)
        r = np.stack([0.5 * self.length * a, rad * s, rad * c], axis=1)
        d1 = np.tile([0.5 * self.length, 0.0, 0.0], (n, 1))
        d2 = np.stack([np.zeros(n), rad * half * c, -rad * half * s], axis=1)
        d22 = np.stack([np.zeros(n), -rad * half**2 * s, -rad * half**2 * c], axis=1)
        zero = np.zeros((n, 3))
        return r, d1, d2, zero, zero.copy(), d22


class Annulus(Surface):
    """A flat ring between the radii ``inner`` and ``outer`` in the plane ``z = 0``, or its
    sector from the angle ``start`` over ``angle`` (radians; a whole turn, ``2π``, makes the
    ring cut along the radius at ``start``): ``ρ = inner + (outer - inner) (ξ1 + 1) / 2``,
    ``φ = start + angle (ξ2 + 1) / 2``."""

    def __init__(self, inner: float, outer: float, angle: float = 2 * math.pi,
                 start: float = 0.0) -> None:  # fmt: skip
        self.inner, self.outer = float(inner), float(outer)
        self.angle, self.start = float(angle), float(start)
        if not (0.0 <= self.inner < self.outer and 0.0 < self.angle <= 2 * math.pi):
            raise ValueError("Annulus: 0 <= inner < outer, an angle in (0, 2π]")
        if self.inner == 0.0:
            raise ValueError("Annulus: a positive inner radius (the centre is singular)")
        self.breaks = {}

    def evaluate(self, xi1, xi2):
        a, b = _arrays(xi1, xi2)
        n = a.size
        dr = 0.5 * (self.outer - self.inner)
        dp = 0.5 * self.angle
        rho = self.inner + dr * (a + 1.0)
        phi = self.start + dp * (b + 1.0)
        c, s = np.cos(phi), np.sin(phi)
        zero = np.zeros(n)
        r = np.stack([rho * c, rho * s, zero], axis=1)
        d1 = np.stack([dr * c, dr * s, zero], axis=1)
        d2 = np.stack([-rho * dp * s, rho * dp * c, zero], axis=1)
        d11 = np.zeros((n, 3))
        d12 = np.stack([-dr * dp * s, dr * dp * c, zero], axis=1)
        d22 = np.stack([-rho * dp**2 * c, -rho * dp**2 * s, zero], axis=1)
        return r, d1, d2, d11, d12, d22


class Nurbs(Surface):
    """A rational B-spline surface: its control ``points`` (``(n1, n2, 3)``, the first index
    along ``ξ1``; kept as ``control``), their positive ``weights`` (``(n1, n2)``, ones by
    default), the open
    ``knots`` along each parameter (by default those of a Bézier patch: no inner knots) and
    the ``degrees`` (by default ``n - 1``: Bézier). The parameters ``[-1, 1]`` map onto the
    whole knot vectors."""

    def __init__(self, points, weights=None, knots=None, degrees=None) -> None:
        from morphogen.iga import basis as bs

        p = np.asarray(points, dtype=float)
        if p.ndim != 3 or p.shape[2] not in (2, 3) or min(p.shape[:2]) < 2:
            raise ValueError("Nurbs: control points (n1, n2, 3), two along each parameter at least")
        if p.shape[2] == 2:
            p = np.concatenate([p, np.zeros((*p.shape[:2], 1))], axis=2)
        w = np.ones(p.shape[:2]) if weights is None else np.asarray(weights, dtype=float)
        if w.shape != p.shape[:2] or np.any(w <= 0.0):
            raise ValueError("Nurbs: positive weights, one per control point")
        n1, n2 = p.shape[:2]
        degrees = (n1 - 1, n2 - 1) if degrees is None else tuple(int(d) for d in degrees)
        if knots is None:
            knots = (bs.open_knots(n1, degrees[0]), bs.open_knots(n2, degrees[1]))
        knots = tuple(bs.check_knots(k, d) for k, d in zip(knots, degrees, strict=True))
        for k, d, n in zip(knots, degrees, (n1, n2), strict=True):
            if bs.n_functions(k, d) != n:
                raise ValueError("Nurbs: the knots and degrees give as many functions as points")
        self.control, self.weights, self.knots, self.degrees = p, w, knots, degrees
        self._bs = bs
        self.breaks = {}
        for name, k in zip(("xi1", "xi2"), knots, strict=True):
            inner = bs.breakpoints(k)[1:-1]
            if len(inner):
                self.breaks[name] = tuple(float(2.0 * (u - k[0]) / (k[-1] - k[0]) - 1.0)
                                          for u in inner)  # fmt: skip

    def evaluate(self, xi1, xi2):
        a, b = _arrays(xi1, xi2)
        bs, (u_knots, v_knots), (p, q) = self._bs, self.knots, self.degrees
        su = 0.5 * (u_knots[-1] - u_knots[0])
        sv = 0.5 * (v_knots[-1] - v_knots[0])
        u = u_knots[0] + su * (a + 1.0)
        v = v_knots[0] + sv * (b + 1.0)
        nu = [bs.collocation(u_knots, p, u, k) * su**k for k in range(3)]
        nv = [bs.collocation(v_knots, q, v, k) * sv**k for k in range(3)]
        wp = self.weights[..., None] * self.control  # (the homogeneous points)

        def product(i, j):  # (the derivatives of order i along ξ1 and j along ξ2)
            num = np.einsum("pa,pb,abk->pk", nu[i], nv[j], wp)
            den = np.einsum("pa,pb,ab->p", nu[i], nv[j], self.weights)
            return num, den

        a00, w00 = product(0, 0)
        a10, w10 = product(1, 0)
        a01, w01 = product(0, 1)
        a20, w20 = product(2, 0)
        a11, w11 = product(1, 1)
        a02, w02 = product(0, 2)
        r = a00 / w00[:, None]
        r1 = (a10 - w10[:, None] * r) / w00[:, None]
        r2 = (a01 - w01[:, None] * r) / w00[:, None]
        r11 = (a20 - 2 * w10[:, None] * r1 - w20[:, None] * r) / w00[:, None]
        r22 = (a02 - 2 * w01[:, None] * r2 - w02[:, None] * r) / w00[:, None]
        r12 = (a11 - w10[:, None] * r2 - w01[:, None] * r1 - w11[:, None] * r) / w00[:, None]
        return r, r1, r2, r11, r12, r22


def bezier(points, weights=None) -> Nurbs:
    """A rational Bézier patch of the control ``points`` (``(n1, n2, 3)``) and ``weights``:
    its degrees ``n1 - 1`` and ``n2 - 1``."""
    return Nurbs(points, weights)


class Mapped(Surface):
    """A surface given by a ``function`` of the parameters, ``function(ξ1, ξ2)`` returning
    the points ``(n, 3)``; its derivatives by central differences of the ``step`` in the
    parameters, unless ``derivatives(ξ1, ξ2)`` gives them (``r_1, r_2, r_11, r_12,
    r_22``); ``breaks``: ``{"xi1": [...], "xi2": [...]}``."""

    def __init__(self, function: Callable, *, derivatives: Callable | None = None,
                 step: float = 1e-4, breaks=None) -> None:  # fmt: skip
        if not callable(function):
            raise ValueError("Mapped: a function of the parameters")
        self.function, self.derivatives, self.step = function, derivatives, float(step)
        self.breaks = {str(k): tuple(float(v) for v in vs) for k, vs in dict(breaks or {}).items()}

    def _at(self, a, b) -> np.ndarray:
        out = np.asarray(self.function(a, b), dtype=float).reshape(-1, 3)
        if out.shape[0] != a.size:
            raise ValueError("Mapped: the function returns one point (x, y, z) per parameter pair")
        return out

    def evaluate(self, xi1, xi2):
        a, b = _arrays(xi1, xi2)
        r = self._at(a, b)
        if self.derivatives is not None:
            d = [np.asarray(v, dtype=float).reshape(-1, 3) for v in self.derivatives(a, b)]
            return (r, *d)
        h = self.step
        f = {(i, j): self._at(a + i * h, b + j * h) for i in (-1, 0, 1) for j in (-1, 0, 1)}
        r1 = (f[1, 0] - f[-1, 0]) / (2 * h)
        r2 = (f[0, 1] - f[0, -1]) / (2 * h)
        r11 = (f[1, 0] - 2 * r + f[-1, 0]) / h**2
        r22 = (f[0, 1] - 2 * r + f[0, -1]) / h**2
        r12 = (f[1, 1] - f[1, -1] - f[-1, 1] + f[-1, -1]) / (4 * h * h)
        return r, r1, r2, r11, r12, r22
