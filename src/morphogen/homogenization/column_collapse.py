"""How a crushed column collapses: layer after layer, or folded sideways by plastic hinges (theory
notes, §522).

A tube of cells pressed along its axis crushes layer after layer under a nearly constant force, and
absorbs much; or it folds in two, and its force falls. Three checks tell which, from three things
that are known of it: what its section carries, the force under which its layers crush, and the
load at which it buckles (:mod:`~morphogen.homogenization.beam_buckling`).

**The section.** :class:`AxialBending` is the plastic domain of a section: the bending moment
``M(P)`` that it still carries under a compression ``P``, from nothing at its squash load ``P_y`` to
all of its plastic moment without a force. :meth:`AxialBending.of_tube` integrates the strength of a
wall of equal cells, the same around the tube; :meth:`AxialBending.of_domain` takes the domain
computed by the limit analysis of a beam (:class:`~morphogen.homogenization.limit_analysis.
LimitAnalysis`, kind ``"beam"``).

**Folding.** The column becomes a mechanism of stiff arms between hinges (:data:`HINGES`): three
hinges when it is clamped at both ends, one at its middle when it is hinged there, one at its foot
when its top is free. With the sideways offset ``w`` of the hinges, its equilibrium is ::

    P w = m M(P),        w = w0 + a H sin(θ),

``a H`` the length of the arms and ``m`` the number of hinges that share the moment. A hinge turns
about a point of its section that is its centre only without a force: it shortens by ``- dM/dP`` per
radian (the flow rule of the domain), so that the top of the column comes down by ::

    δ = H (1 - cos θ) + n ∫ (- dM/dP) dθ,

``n`` the turns of all the hinges per turn of the arms. The work of the force is then that of the
hinges, ``P dδ = n (M - P dM/dP) dθ``. :func:`folding_path` follows it.

**Folding or crushing.**

* *An offset that is too large.* Under the crushing force ``P_m`` the hinges hold an offset ``w ≤ m
  M(P_m) / P_m`` (:func:`held_offset`): a column whose layers crush askew drifts sideways, and folds
  when it has drifted that far.
* *A column that is too tall.* Of two ways to shorten, the one of less work. Folding takes much
  work at first, when the hinges form, and little afterwards. Two heights follow
  (:func:`folding_height`): over the whole crush, a column lower than the first folds with more work
  than it crushes, and it crushes; over the crush of one layer, a column taller than the second
  folds with less, and it folds at once. Between them it starts to crush and either way can follow:
  a drift, a layer weaker than the others decides.
* *A column that gives way before.* With an elastic offset ``w0 / (1 - P / P_cr)``, its strength is
  that of its hinges under it (:func:`column_strength`), from the lesser of ``P_y`` and ``P_cr``
  for a straight column down to the folding force for a crooked one.

:func:`column_collapse` gathers them for one column.

*Limits.* Hinges of no length, whose section keeps its strength: those of a crushed column are as
long as a layer or two, soften as their cells collapse and stiffen once these are closed. The two
heights are estimates, for a first choice of the proportions. Abramowicz and Jones (1997) studied
the same passage in tubes of plain walls."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq

__all__ = [
    "HINGES",
    "AxialBending",
    "ColumnCollapse",
    "FoldingPath",
    "column_collapse",
    "column_strength",
    "folding_height",
    "folding_path",
    "held_offset",
]

#: The mechanism of a column by its ends: the length of its arms over its height, the hinges that
#: share the moment of the force, and the turns of all its hinges for one of its arms
HINGES = {"clamped": (0.5, 2.0, 4.0), "pinned": (0.5, 1.0, 2.0), "free": (1.0, 1.0, 1.0)}


def _hinges(ends: str) -> tuple[float, float, float]:
    if ends not in HINGES:
        raise ValueError(f"ends: one of {list(HINGES)}, got {ends!r}")
    return HINGES[ends]


def _positive(value, name: str) -> float:
    value = float(value)
    if not (math.isfinite(value) and value > 0.0):
        raise ValueError(f"{name}: a positive number")
    return value


# -- the section -------------------------------------------------------------------------------


def _segment(radius: float, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The area of the part of a disc beyond the line at ``y`` from its centre, and its first moment
    about the parallel to that line through the centre."""
    y = np.clip(y, -radius, radius)
    chord = np.sqrt(np.maximum(radius**2 - y**2, 0.0))
    return radius**2 * np.arccos(y / radius) - y * chord, 2.0 / 3.0 * chord**3


@dataclass(frozen=True)
class AxialBending:
    """What a section carries in compression and bending, perfectly plastic: the ``forces``
    (compression positive, increasing from the largest tension, negative or zero, to the squash
    load) and the largest bending ``moments`` that it carries with each, zero at the squash load
    (a convex domain: a concave curve)."""

    forces: np.ndarray
    moments: np.ndarray

    def __post_init__(self) -> None:
        p = np.asarray(self.forces, dtype=float).reshape(-1)
        m = np.asarray(self.moments, dtype=float).reshape(-1)
        if p.size != m.size or p.size < 3 or not np.all(np.isfinite(np.r_[p, m])):
            raise ValueError("AxialBending: as many moments as forces, three points at least")
        if np.any(np.diff(p) <= 0.0) or not p[0] <= 0.0 < p[-1]:
            raise ValueError("forces: increasing, from a tension (or 0) to the squash load")
        if np.any(m < -1e-9 * m.max()) or abs(m[-1]) > 1e-6 * m.max():
            raise ValueError("moments: positive, and zero at the squash load")
        slopes = np.diff(m) / np.diff(p)
        if np.any(np.diff(slopes) > 1e-6 * np.abs(slopes).max()):
            raise ValueError("moments: those of a convex domain (a concave curve)")
        object.__setattr__(self, "forces", p)
        object.__setattr__(self, "moments", np.maximum(m, 0.0))

    @classmethod
    def of_tube(cls, radius: float, inner_radius: float, strength: float,
                tension: float | None = None, *, points: int = 801) -> AxialBending:  # fmt: skip
        """The section of a round tube whose wall carries the same axial stress all around:
        ``strength`` in compression, ``tension`` in tension (the same by default), per unit area of
        the wall, its voids included (the strength of its cell, or the plateau of its crush). For a
        thin wall of equal strengths, ``M = M_p cos(π P / 2 P_y)``."""
        outer, inner = _positive(radius, "radius"), float(inner_radius)
        if not 0.0 <= inner < outer:
            raise ValueError("inner_radius: from 0 to the radius")
        sc = _positive(strength, "strength")
        st = sc if tension is None else _positive(tension, "tension")
        if int(points) < 5:
            raise ValueError("points: five at least")
        # the line that parts the crushed fibres, beyond it, from the stretched ones
        y = outer * np.cos(np.linspace(0.0, math.pi, int(points)))
        area, first = _segment(outer, y)
        if inner > 0.0:
            hole, moment = _segment(inner, y)
            area, first = area - hole, first - moment
        whole = math.pi * (outer**2 - inner**2)
        return cls(sc * area - st * (whole - area), (sc + st) * first)

    @classmethod
    def of_domain(cls, domain, *, bound: str = "lower") -> AxialBending:
        """The section whose domain is the :class:`~morphogen.homogenization.limit_analysis.
        StrengthDomain` of an axial force ``N`` (positive in tension) and a bending moment ``M2`` or
        ``M3`` (``names[0]`` the force), from its static (``"lower"``) or kinematic
        (``"upper"``) points: those of positive moments and, with them, of no moment."""
        if domain.names[0] != "N" or domain.names[1] not in ("M2", "M3"):
            raise ValueError(f"domain: that of N and of M2 or M3, got {domain.names}")
        if bound not in ("lower", "upper"):
            raise ValueError("bound: 'lower' or 'upper'")
        points = np.asarray(getattr(domain, bound), dtype=float)
        p, m = -points[:, 0], points[:, 1]
        kept = np.isfinite(p) & (m >= -1e-9 * np.nanmax(np.abs(m)))
        p, m = p[kept], np.maximum(m[kept], 0.0)
        order = np.argsort(p)
        p, m = p[order], m[order]
        if p.size < 3 or m[-1] > 1e-6 * m.max():
            raise ValueError("domain: rays of positive moments, and the one of a compression alone")
        return cls(*_hull(p, m))

    # -- what it carries ------------------------------------------------------------------------

    @property
    def squash(self) -> float:
        """The compression under which the whole section yields."""
        return float(self.forces[-1])

    @property
    def bending(self) -> float:
        """The bending moment carried without a force."""
        return float(self.moment(0.0))

    def moment(self, force) -> np.ndarray | float:
        """The largest bending moment carried with a compression ``force`` (zero beyond the
        squash load)."""
        out = np.interp(force, self.forces, self.moments, right=0.0)
        return float(out) if np.ndim(force) == 0 else out

    def scaled(self, ratio: float) -> AxialBending:
        """The same section, ``ratio`` times as strong."""
        ratio = _positive(ratio, "ratio")
        return AxialBending(ratio * self.forces, ratio * self.moments)

    def _under(self, lever: float) -> float:
        """The compression ``P`` with ``M(P) = lever P``."""
        if lever <= 0.0:
            return self.squash
        p, m = np.r_[0.0, self.forces[self.forces > 0.0]], None
        m = np.asarray(self.moment(p))
        gap = m - lever * p  # from M(0) > 0 down to - lever P_y < 0, concave: one zero
        j = int(np.flatnonzero(gap > 0.0)[-1]) if gap[0] > 0.0 else 0
        t = gap[j] / (gap[j] - gap[j + 1]) if gap[j] > 0.0 else 0.0
        return float(p[j] + t * (p[j + 1] - p[j]))


def _hull(p: np.ndarray, m: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The upper convex hull of points sorted along ``p``."""
    kept: list[int] = []
    for i in range(len(p)):
        if kept and p[i] - p[kept[-1]] <= 1e-12 * np.ptp(p):
            if m[i] <= m[kept[-1]]:
                continue
            kept.pop()
        while len(kept) > 1:
            a, b = kept[-2], kept[-1]
            if (m[b] - m[a]) * (p[i] - p[a]) > (m[i] - m[a]) * (p[b] - p[a]):
                break
            kept.pop()
        kept.append(i)
    return p[kept], m[kept]


# -- folding -----------------------------------------------------------------------------------


@dataclass(frozen=True)
class FoldingPath:
    """A column that folds (:func:`folding_path`): the turn of its arms (``angles``, radians), the
    ``forces``, the ``shortening`` of the column and the sideways ``offsets`` of its hinges, and the
    ``work`` done since the straight column; its ``height`` and its ``ends``."""

    angles: np.ndarray
    forces: np.ndarray
    shortening: np.ndarray
    offsets: np.ndarray
    work: np.ndarray
    height: float
    ends: str

    def force_at(self, shortening) -> np.ndarray | float:
        """The force at a shortening."""
        out = np.interp(shortening, self.shortening, self.forces, right=np.nan)
        return float(out) if np.ndim(shortening) == 0 else out

    def mean_force(self, shortening: float) -> float:
        """The mean force up to a shortening: the work over it."""
        d = _positive(shortening, "shortening")
        if d > self.shortening[-1] * (1.0 + 1e-12):
            raise ValueError(f"shortening: {self.shortening[-1]:.4g} at most on this path")
        return float(np.interp(d, self.shortening, self.work)) / d


def folding_path(section: AxialBending, height: float, *, ends: str = "clamped",
                 offset: float = 0.0, angle: float = 0.5 * math.pi,
                 points: int = 400) -> FoldingPath:  # fmt: skip
    """The path of a column of ``height`` that folds between its ``ends`` (of :data:`HINGES`) by
    plastic hinges of its ``section`` (see the module), its hinges ``offset`` sideways at first, up
    to an ``angle`` of its arms: a right angle, where the two halves of a folded column touch."""
    arm, share, turns = _hinges(ends)
    h, w0 = _positive(height, "height"), float(offset)
    if not (math.isfinite(w0) and w0 >= 0.0):
        raise ValueError("offset: zero or a positive length")
    if not 0.0 < float(angle) <= 0.5 * math.pi * (1.0 + 1e-12):
        raise ValueError("angle: up to a right angle")
    if int(points) < 10:
        raise ValueError("points: ten at least")
    # finer where the force falls the most
    theta = float(angle) * np.linspace(0.0, 1.0, int(points)) ** 2
    w = w0 + arm * h * np.sin(theta)
    force = np.array([section._under(one / share) for one in w])
    moment = w * force / share
    # the hinges turn about a point of their section: - dM/dP, by the work of the force on the
    # path, exact on a domain of straight sides: P d(shortening) = turns (M dθ + P (- dM / dP) dθ)
    with np.errstate(divide="ignore", invalid="ignore"):
        centre = np.where(np.diff(force) < 0.0, -np.diff(moment) / np.diff(force), np.nan)
    centre = _filled(centre, section, force)
    hinges = turns * np.r_[0.0, np.cumsum(centre * np.diff(theta))]
    down = h * (1.0 - np.cos(theta)) + hinges
    work = np.r_[0.0, np.cumsum(0.5 * (force[1:] + force[:-1]) * np.diff(down))]
    return FoldingPath(theta, force, down, w, work, h, ends)


def _filled(centre: np.ndarray, section: AxialBending, force: np.ndarray) -> np.ndarray:
    """The steps of a path on which the force does not fall, with the slope of the domain there."""
    missing = ~np.isfinite(centre)
    if missing.any():
        p, m = section.forces, section.moments
        slope = -np.diff(m) / np.diff(p)
        middle = 0.5 * (force[1:] + force[:-1])
        j = np.clip(np.searchsorted(p, middle[missing]) - 1, 0, slope.size - 1)
        centre = centre.copy()
        centre[missing] = slope[j]
    return centre


def held_offset(section: AxialBending, force: float, *, ends: str = "clamped") -> float:
    """The largest sideways offset that the hinges of a column hold under a compression ``force``:
    ``m M(P) / P``. Pushed farther, it folds."""
    _, share, _ = _hinges(ends)
    p = _positive(force, "force")
    return share * section.moment(p) / p


def folding_height(section: AxialBending, crushing_force: float, stroke: float | None = None, *,
                   compression: float | None = None, ends: str = "clamped") -> float:  # fmt: skip
    """The height from which a column folds with less work than it crushes under the mean
    ``crushing_force``, either over a given ``stroke`` (that of one layer: taller, the column folds
    at once) or over a ``compression``, a share of its height (that of its whole crush: lower, it
    crushes). It is zero for a force above the squash load of the section. For a moment ``M_p`` that
    does not depend on the force, and hinges that turn about their centre, it is ``32 M_p² / (P_m²
    δ)`` over a stroke ``δ`` that is small before the height, between clamped ends."""
    _hinges(ends)
    force = _positive(crushing_force, "crushing_force")
    if (stroke is None) == (compression is None):
        raise ValueError("folding_height: a stroke or a compression")
    if stroke is None:
        share = float(compression)
        if not 0.0 < share < 1.0:
            raise ValueError("compression: between 0 and 1")
        size = float(section.bending) / section.squash  # about the radius of the section
    else:
        share, size = None, _positive(stroke, "stroke")
    if force >= section.squash:
        return 0.0

    def excess(log_height: float) -> float:
        h = math.exp(log_height)
        d = size if share is None else share * h
        # the turn at which the arms alone shorten by the stroke (all of it: folded flat before)
        angle = math.acos(1.0 - d / h) if d < h else 0.5 * math.pi
        path = folding_path(section, h, ends=ends, angle=max(angle, 1e-9))
        return path.mean_force(min(d, float(path.shortening[-1]))) - force

    low = high = math.log(size)
    while excess(low) <= 0.0:
        low -= 1.0
        if low < math.log(size) - 20.0:  # pragma: no cover - the force starts from the squash load
            return 0.0
    while excess(high) > 0.0:
        high += 1.0
        if high > math.log(size) + 40.0:  # pragma: no cover - a path falls as 1 / sqrt(H)
            return math.inf
    return math.exp(brentq(excess, low, high, xtol=1e-6))


def column_strength(section: AxialBending, critical: float, offset: float, *,
                    ends: str = "clamped") -> float:  # fmt: skip
    """The largest compression of an imperfect column: its ``offset``, grown to ``w0 / (1 - P /
    P_cr)`` by the elastic bending under the ``critical`` load of the straight column, reaches what
    its hinges hold (:func:`held_offset`). The lesser of the squash load and of the critical load
    without an offset."""
    _, share, _ = _hinges(ends)
    cr, w0 = float(critical), float(offset)
    if not cr > 0.0:
        raise ValueError("critical: a positive load (inf: a column that does not buckle)")
    if not (math.isfinite(w0) and w0 >= 0.0):
        raise ValueError("offset: zero or a positive length")
    top = min(section.squash, cr)
    if w0 == 0.0:
        return top

    def excess(p: float) -> float:
        return p * w0 - share * section.moment(p) * (1.0 - p / cr)

    return float(brentq(excess, 0.0, top, xtol=1e-12 * top))


# -- one column --------------------------------------------------------------------------------


@dataclass(frozen=True)
class ColumnCollapse:
    """How a column collapses (:func:`column_collapse`): its ``height`` and ``ends``; the ``squash``
    load of its section, its ``critical`` load, its ``strength`` with its ``offset``; the
    ``crushing_force`` of its layers and the sideways ``held`` offset under it; the height
    ``crushes_below`` and the one it ``folds_above`` (None without the height of a layer; see
    :func:`folding_height`). ``mode``: ``"buckling"`` when it buckles before its section yields;
    ``"folding"`` when it is taller than the second height, more offset than its hinges hold, or too
    weak to reach the crushing force; ``"crushing"`` below the first height; ``"either"`` between
    the two."""

    height: float
    ends: str
    squash: float
    critical: float
    strength: float
    offset: float
    crushing_force: float
    held: float
    crushes_below: float
    folds_above: float | None
    mode: str

    def summary(self) -> dict:
        """Its values by name, for a table or a file."""
        out = {
            "height": self.height,
            "ends": self.ends,
            "squash load": self.squash,
            "critical load": self.critical,
            "offset": self.offset,
            "strength": self.strength,
            "crushing force": self.crushing_force,
            "offset held": self.held,
            "crushes below": self.crushes_below,
            "folds above": self.folds_above,
            "mode": self.mode,
        }
        return {name: value for name, value in out.items() if value is not None}


def column_collapse(height: float, section: AxialBending, crushing_force: float,
                    compression: float, *, layer_height: float | None = None,
                    critical=math.inf, offset: float = 0.0,
                    ends: str = "clamped") -> ColumnCollapse:  # fmt: skip
    """How a column of ``height`` collapses between its ``ends``: the plastic ``section`` of its
    uncrushed layers, the mean ``crushing_force`` under which they crush one by one and the
    ``compression`` at which each is closed (``1 - φ`` at most, ``φ`` the solid fraction of the
    wall), with the ``layer_height``; the ``critical`` load of its elastic buckling, or its
    :class:`~morphogen.homogenization.beam_buckling.BeamBuckling` under a unit compression (none:
    it does not buckle); the sideways ``offset`` of its axis."""
    h = _positive(height, "height")
    force = _positive(crushing_force, "crushing_force")
    if hasattr(critical, "critical"):
        critical = critical.critical(h, ends)
    critical = float(critical)
    strength = column_strength(section, critical, offset, ends=ends)
    held = held_offset(section, force, ends=ends)
    low = folding_height(section, force, compression=compression, ends=ends)
    tall = None
    if layer_height is not None:
        stroke = float(compression) * _positive(layer_height, "layer_height")
        tall = folding_height(section, force, stroke, ends=ends)
    if critical < section.squash:
        mode = "buckling"
    elif strength < force or offset > held or (tall is not None and h > tall):
        mode = "folding"
    else:
        mode = "crushing" if h <= low else "either"
    return ColumnCollapse(h, ends, section.squash, critical, strength, float(offset), force, held,
                          low, tall, mode)  # fmt: skip
