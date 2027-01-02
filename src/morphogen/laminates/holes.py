"""Holes in laminates: the stresses around a round or elliptical hole and the strength that it
leaves (theory notes, §486).

*The field.* A laminate of membrane stiffness ``A``, held flat, with an open hole far from its
edges, under the resultants ``N`` at a distance. Lekhnitskii's and Savin's solution: the roots
``μ_k`` of

    ``a11 μ⁴ - 2 a16 μ³ + (2 a12 + a66) μ² - 2 a26 μ + a22 = 0``,  ``a = A⁻¹``,

and two functions of ``z_k = x + μ_k y`` that cancel the forces on the edge of the hole
(:meth:`HoledPlate.resultants`). Any laminate, any load: the resultants are exact, and each ply
takes its share of them (:meth:`~morphogen.laminates.clt.Laminate.response`).

*The concentration.* Under a pull along an axis of orthotropy, at the edge of a round hole,
``K = 1 + sqrt(2 (sqrt(Ex / Ey) - ν_xy) + Ex / Gxy)``: 3 for an isotropic plate, 6 to 9 for plies
of carbon fibres all along the pull (:meth:`HoledPlate.concentration`).

*The strength.* The plies redistribute the peak: small holes weaken a laminate less than large
ones of the same concentration. Whitney and Nuismer (1974) compare the strength of the laminate
with the stress at a characteristic distance ``d0`` from the hole (``point``), or with its mean
over a distance ``a0`` (``average``); the distance comes from one test with a hole
(:func:`characteristic_distance`) and serves the other diameters. :meth:`HoledPlate.
ply_failure` looks for the first failure of a ply on the curve at that distance around the
hole, for any load.

*The width.* In a strip of finite width, the stresses are those of the wide plate over the factor
of Tan (1988), :func:`width_factor` (Heywood's for an isotropic plate): within 3 % of shell
elements up to a hole of 0.4 of the width where ``K ≥ 3``, but 9 to 13 % too mild for plies at
45 degrees with holes of 0.25 to 0.4 of it (§486).

References: S. G. Lekhnitskii, *Anisotropic plates* (Gordon and Breach, 1968); G. N. Savin,
*Stress concentration around holes* (Pergamon, 1961); J. M. Whitney, R. J. Nuismer, J. Compos.
Mater. 8 (1974) 253; S. C. Tan, J. Compos. Mater. 22 (1988) 1080."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "HoleFailure",
    "HoledPlate",
    "characteristic_distance",
    "orthotropic_concentration",
    "width_factor",
]

#: How far apart the two roots of an isotropic plate, which are one, are taken (over ``a66``)
SPLIT = 1e-9


def orthotropic_concentration(ex: float, ey: float, gxy: float, nuxy: float) -> float:
    """The concentration at a round hole in a wide orthotropic plate pulled along ``x`` (see the
    module)."""
    return 1.0 + math.sqrt(2.0 * (math.sqrt(ex / ey) - nuxy) + ex / gxy)


def width_factor(ratio: float, concentration: float = 3.0) -> float:
    """``K∞ / K``: the concentration at a round hole in a wide plate over that, over the stress
    far from the hole, in a strip where the diameter is ``ratio`` of the width; below 1, the
    factor of the strength. For orthotropic plates whose wide-plate ``concentration`` is known
    (Tan 1988)."""
    q = float(ratio)
    if not 0.0 <= q < 1.0:
        raise ValueError("width_factor: a diameter from 0 to less than the width")
    if q == 0.0:
        return 1.0
    plain = 3.0 * (1.0 - q) / (2.0 + (1.0 - q) ** 3)  # Heywood
    m2 = (math.sqrt(1.0 - 8.0 * (plain - 1.0)) - 1.0) / (2.0 * q * q)
    x = q * q * m2
    return plain + 0.5 * x**3 * (float(concentration) - 3.0) * (1.0 - x)


@dataclass
class HoleFailure:
    """The first failure of a ply around a hole: the ``load_factor`` of the loads, the ``angle``
    (degrees from ``x``) and the ``place`` on the curve checked, the ``layer`` and the
    ``mode``."""

    load_factor: float
    angle: float
    place: np.ndarray
    layer: int
    mode: str


class HoledPlate:
    """A wide ``plate`` with a hole at its origin: a laminate (any object with ``A``, its membrane
    stiffness: :class:`~morphogen.laminates.clt.Laminate`) or a membrane stiffness (3 x 3),
    held flat. ``diameter``: of the round hole, or the axis along ``x`` of an elliptical one
    whose axis along ``y`` is ``across``."""

    def __init__(self, plate, diameter: float, across: float | None = None) -> None:
        self.plate = plate
        a = np.asarray(getattr(plate, "A", plate), dtype=float)
        if a.shape != (3, 3) or not np.linalg.eigvalsh(0.5 * (a + a.T)).min() > 0:
            raise ValueError("a plate: a laminate or its membrane stiffness, 3 x 3 and positive")
        self.diameter = float(diameter)
        self.across = self.diameter if across is None else float(across)
        if not (self.diameter > 0 and self.across > 0):
            raise ValueError("a hole: positive axes")
        #: the membrane compliance
        self.compliance = np.linalg.inv(a)
        self.roots = self._roots()

    def _roots(self) -> np.ndarray:
        s = self.compliance
        scale = s[2, 2]

        def solve(a66):
            p = [s[0, 0], -2 * s[0, 2], 2 * s[0, 1] + a66, -2 * s[1, 2], s[1, 1]]
            r = np.roots(p)
            return r[np.argsort(-r.imag)][:2]

        mu = solve(scale)
        if abs(mu[0] - mu[1]) < math.sqrt(SPLIT) * abs(mu[0]):  # one double root: isotropic
            mu = solve(scale * (1.0 + SPLIT))
        return mu

    # -- the field -------------------------------------------------------------------------

    def _potentials(self, points, load):
        """The two functions and their derivatives at points, and the remote ``load``."""
        n = np.asarray(load, dtype=float)
        if n.shape != (3,):
            raise ValueError("a load: the resultants (Nx, Ny, Nxy) far from the hole")
        p = np.asarray(points, dtype=float).reshape(-1, 2)
        a, b = 0.5 * self.diameter, 0.5 * self.across
        inside = (p[:, 0] / a) ** 2 + (p[:, 1] / b) ** 2 < 1.0 - 1e-9
        m1, m2 = self.roots
        alpha = -0.5 * (n[1] * a - 1j * n[2] * b)
        beta = 0.5 * (n[2] * a - 1j * n[0] * b)
        c = ((beta - m2 * alpha) / (m1 - m2), -(beta - m1 * alpha) / (m1 - m2))
        value, slope = [], []
        for mu, ck in zip((m1, m2), c, strict=True):
            z = p[:, 0] + mu * p[:, 1]
            root = np.sqrt(z * z - a * a - mu * mu * b * b + 0j)
            d = a - 1j * mu * b
            root = np.where(np.abs(z + root) >= np.abs(z - root), root, -root)
            w = (z + root) / d  # outside the unit circle
            value.append(ck / w)
            with np.errstate(divide="ignore", invalid="ignore"):
                slope.append(-ck / (w * root))
        return np.array(value), np.array(slope), n, inside

    def resultants(self, points, load) -> np.ndarray:
        """The resultants ``(Nx, Ny, Nxy)`` at ``points`` (k x 2) under the ``load`` ``(Nx, Ny,
        Nxy)`` far from the hole; NaN in the hole."""
        _, slope, n, inside = self._potentials(points, load)
        mu = self.roots[:, None]
        out = np.stack([n[0] + 2 * (mu**2 * slope).sum(axis=0).real,
                        n[1] + 2 * slope.sum(axis=0).real,
                        n[2] - 2 * (mu * slope).sum(axis=0).real], axis=1)  # fmt: skip
        out[inside] = np.nan
        return out

    def curve(self, angles, distance: float = 0.0) -> np.ndarray:
        """The points at a ``distance`` from the edge of the hole along its normal, at the
        ``angles`` of its parameter (degrees: ``(a cos, b sin)``)."""
        t = np.radians(np.asarray(angles, dtype=float))
        a, b = 0.5 * self.diameter, 0.5 * self.across
        edge = np.column_stack([a * np.cos(t), b * np.sin(t)])
        normal = np.column_stack([b * np.cos(t), a * np.sin(t)])
        return edge + distance * normal / np.linalg.norm(normal, axis=1)[:, None]

    def hoop(self, angles, load) -> np.ndarray:
        """The resultant along the edge of the hole at the ``angles`` (see :meth:`curve`): the
        only one there."""
        n = self.resultants(self.curve(angles), load)
        return n[:, 0] + n[:, 1]  # the trace: the other principal one is zero

    def concentration(self, load=(1.0, 0.0, 0.0)) -> tuple[float, float]:
        """The largest resultant along the edge of the hole, in absolute value, over the largest
        principal one of the ``load``, and its angle (degrees)."""
        angles = np.linspace(0.0, 180.0, 1441)
        value = np.abs(self.hoop(angles, load))
        k = int(np.argmax(value))
        nx, ny, nxy = (float(x) for x in load)
        m, r = 0.5 * (nx + ny), math.hypot(0.5 * (nx - ny), nxy)
        return float(value[k]) / max(abs(m + r), abs(m - r)), float(angles[k])

    # -- the strength ----------------------------------------------------------------------

    def peak(self, distance: float, method: str = "point") -> float:
        """The resultant ``Nx`` beside the hole, over the one applied along ``x``, at a
        ``distance`` from its edge along ``y`` (``point``) or in the mean over it
        (``average``)."""
        d = float(distance)
        b = 0.5 * self.across
        if method not in ("point", "average") or not d >= 0:
            raise ValueError("a method: point or average, and a distance of 0 or more")
        if method == "point" or d == 0:
            return float(self.resultants([[0.0, b + d]], (1.0, 0.0, 0.0))[0, 0])
        value, _, _, _ = self._potentials([[0.0, b], [0.0, b + d]], (1.0, 0.0, 0.0))
        force = 2.0 * (self.roots[:, None] * value).sum(axis=0).real  # ∫ Nx dy, beyond its mean
        return 1.0 + float(force[1] - force[0]) / d

    def strength(self, plain: float, distance: float, method: str = "point", *,
                 width: float | None = None) -> float:  # fmt: skip
        """The strength along ``x``, over the whole section, of the laminate with its hole, from
        that without one, ``plain``, by Whitney and Nuismer (see the module), in a strip of
        finite ``width`` along ``y`` (None: wide). Turn the laminate for another direction."""
        out = float(plain) / self.peak(distance, method)
        if width is not None:
            if self.across != self.diameter:
                raise ValueError("width: for round holes")
            s = self.compliance
            k = orthotropic_concentration(1 / s[0, 0], 1 / s[1, 1], 1 / s[2, 2],
                                          -s[0, 1] / s[0, 0])  # fmt: skip
            out *= width_factor(self.diameter / float(width), k)
        return out

    def ply_failure(self, load, distance: float = 0.0, *, criterion: str | None = None,
                    modes=None, angles: int = 180) -> HoleFailure:  # fmt: skip
        """The first failure of a ply under the ``load``, on the curve at ``distance`` from the
        hole (0: its edge), its curvatures held at zero; ``modes``: only those whose name
        contains one of these words (``"fibre"``)."""
        from morphogen.laminates.failure import mode_ratios

        words = None if modes is None else ((modes,) if isinstance(modes, str) else tuple(modes))
        turn = np.arange(int(angles)) * (360.0 / int(angles))
        points = self.curve(turn, distance)
        strain = self.resultants(points, load) @ self.compliance.T
        best = HoleFailure(math.inf, math.nan, np.full(2, math.nan), -1, "")
        lam = self.plate
        for j, layer in enumerate(lam.layers):
            stress = strain @ lam._qstack[j].T @ lam._rotations[0][j].T
            for mode, ratio in mode_ratios(layer.ply, stress, criterion).items():
                if words is not None and not any(w in mode for w in words):
                    continue
                k = int(np.argmin(ratio))
                if ratio[k] < best.load_factor:
                    best = HoleFailure(float(ratio[k]), float(turn[k]), points[k], j, mode)
        return best


def characteristic_distance(plate, diameter: float, ratio: float, method: str = "point", *,
                            width: float | None = None) -> float:  # fmt: skip
    """The characteristic distance at which a laminate with a hole of ``diameter``, pulled along
    ``x``, keeps the ``ratio`` of its strength that a test gives (see
    :meth:`HoledPlate.strength`)."""
    hole = HoledPlate(plate, diameter)
    least = hole.strength(1.0, 0.0, method, width=width)
    most = hole.strength(1.0, 1e3 * diameter, method, width=width)
    if not least < ratio < most:
        raise ValueError(f"characteristic_distance: a ratio between {least:.3f}, a brittle plate, "
                         f"and {most:.3f}")  # fmt: skip
    return brentq(lambda d: hole.strength(1.0, d, method, width=width) - ratio, 0.0,
                  1e3 * diameter, xtol=1e-12 * diameter)  # fmt: skip
