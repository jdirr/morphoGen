"""The infill patterns of extruded parts: the lines and curves that fill the layers, as
families of parallel lines whose directions, pitches and shifts follow the height.

A pattern of density ``rho`` printed with beads of width ``w`` lays a length of ``rho / w``
of bead per unit area of layer: its *spacing* ``s = w / rho`` is the distance between the
lines of a single family that lays this length. A pattern of ``m`` families in each layer
spaces the lines of each by ``p = m s`` (:data:`MULTIPLES`), so that all of them lay the
same length of bead at the same density; the crossings are laid twice, as slicers do. The
patterns (:data:`PATTERNS`):

=================  ============================================================================
``zigzag``         one family per layer, turned from a layer to the next, the lines joined
                   into a zig-zag where the paths are traced (:func:`~morphogen.printing.
                   toolpaths.toolpath`)
``lines``          the same lines, each its own path
``grid``           two families at 90 degrees in every layer: square cells
``triangles``      three families at 60 degrees, three lines through every crossing:
                   triangular cells
``trihexagon``     the same with one family shifted by half its pitch, two lines through every
                   crossing: triangles and hexagons (the kagome tiling)
``cubic``          the cubes of a cubic lattice standing on a corner: its three families of
                   planes, each cut by a layer along lines at 60 degrees that shift by
                   ``z / sqrt(2)`` with the height
``octet``          the octahedra and tetrahedra between the four families of planes ``{111}``
                   of a cubic lattice standing on a square section: two pairs of lines at 90
                   degrees, those of a pair shifting by ``z / sqrt(2)`` one towards the other
``quarter_cubic``  the same planes with one family shifted by half its pitch: tetrahedra and
                   truncated tetrahedra (the quarter cubic honeycomb)
``gyroid``         the sections of the gyroid ``sin X cos Y + sin Y cos Z + sin Z cos X = 0``
``concentric``     the outline of the part repeated inwards (toolpaths only)
=================  ============================================================================

Four planes of ``octet`` meet at a vertex when the offsets of their families, along normals
that sum to zero, sum to a whole pitch; half a pitch gives ``quarter_cubic``, as the three
lines of ``triangles`` against those of ``trihexagon``. Where the two lines of a pair
would come closer than a bead, they are held a bead apart.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

#: The patterns of infill (see the module)
PATTERNS = ("zigzag", "lines", "grid", "triangles", "trihexagon", "cubic", "quarter_cubic",
            "octet", "gyroid", "concentric")  # fmt: skip
#: The number of families of straight lines of each layer: the pitch of their lines is this
#: number of spacings
MULTIPLES = {"zigzag": 1, "lines": 1, "grid": 2, "triangles": 3, "trihexagon": 3, "cubic": 3,
             "quarter_cubic": 4, "octet": 4}  # fmt: skip
#: The patterns whose lines shift with the height, all by ``z / sqrt(2)``
RISING = ("cubic", "quarter_cubic", "octet")
#: The mean length of the sections of a gyroid of period 1 by planes across an axis of its
#: cell, per unit area of the planes
GYROID_LENGTH = 2.4588


def check_pattern(pattern) -> str:
    """The name of a pattern, checked."""
    name = str(pattern)
    if name not in PATTERNS:
        raise ValueError(f"infill pattern: one of {', '.join(PATTERNS)}, got {pattern!r}")
    return name


@dataclass(frozen=True)
class Family:
    """A family of parallel lines: their direction (``angle``, degrees from x), their
    ``pitch`` and the ``shift`` of the first from the origin along the normal
    ``(-sin angle, cos angle)``, as a fraction of the pitch."""

    angle: float
    pitch: float
    shift: float

    @property
    def normal(self) -> np.ndarray:
        t = math.radians(self.angle)
        return np.array([-math.sin(t), math.cos(t)])


def rise(pattern: str, spacing: float) -> float | None:
    """The height over which a pattern that follows the height repeats: ``sqrt(2) p`` for
    the patterns of planes (:data:`RISING`), the period of the gyroid; None for the others."""
    if pattern in RISING:
        return math.sqrt(2.0) * MULTIPLES[pattern] * float(spacing)
    if pattern == "gyroid":
        return gyroid_period(spacing)
    return None


def gyroid_period(spacing: float) -> float:
    """The period of the gyroid whose sections lay, on the average of the heights, one line
    per ``spacing``."""
    return GYROID_LENGTH * float(spacing)


def line_families(
    pattern: str,
    spacing: float,
    phase: float = 0.0,
    *,
    direction: float = 45.0,
    width: float = 0.0,
) -> tuple[Family, ...]:
    """The families of lines of a layer of a pattern of straight lines, of spacing
    ``spacing`` (see the module), the first at ``direction`` degrees; ``phase``: the
    height of the middle of the layer over that of :func:`rise` (the patterns of planes);
    ``width``: that of the beads, the least distance between the two lines of a pair of
    ``octet`` and ``quarter_cubic``."""
    if pattern not in MULTIPLES:
        raise ValueError(f"{pattern!r} is not a pattern of straight lines")
    p = MULTIPLES[pattern] * float(spacing)
    if not p > 0.0:
        raise ValueError("infill: the spacing must be positive")
    d = float(direction)
    if pattern in ("zigzag", "lines"):
        return (Family(d, p, 0.5),)
    if pattern == "grid":
        return (Family(d, p, 0.5), Family(d + 90.0, p, 0.5))
    if pattern in ("triangles", "trihexagon"):
        # the normal of the second is the sum of those of the others: three lines meet when
        # the shift of the second is the sum of the others'
        half = 0.5 if pattern == "trihexagon" else 0.0
        return (Family(d, p, 0.0), Family(d + 60.0, p, half), Family(d + 120.0, p, 0.0))
    if pattern == "cubic":  # normals at 120 degrees, of sum zero, all the shifts alike
        return tuple(Family(d + 120.0 * k, p, -phase % 1.0) for k in range(3))
    out = []
    least = 0.5 * float(width) / p
    for angle, shift in ((d, phase), (d + 90.0, phase + (0.25 if pattern != "octet" else 0.0))):
        u = shift % 1.0
        u = min(u, 1.0 - u)  # the two lines at +u and -u: the pair is even in u
        u = min(max(u, least), 0.5 - least) if least < 0.25 else 0.25
        out += [Family(angle, p, u), Family(angle, p, -u % 1.0)]
    return tuple(out)


def gyroid_function(x, y, phase: float, period: float) -> np.ndarray:
    """The function of the gyroid of period ``period`` at the points ``x``, ``y`` of the
    height ``phase * period``."""
    k = 2.0 * math.pi / float(period)
    z = 2.0 * math.pi * float(phase)
    x, y = k * np.asarray(x, dtype=float), k * np.asarray(y, dtype=float)
    return np.sin(x) * np.cos(y) + np.sin(y) * math.cos(z) + math.sin(z) * np.cos(x)


def clip_segments(start, end, lower, upper) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Segments of the plane clipped to a box: the starts and the ends of the parts inside,
    and the index of the segment of each (Liang and Barsky)."""
    a = np.asarray(start, dtype=float).reshape(-1, 2)
    b = np.asarray(end, dtype=float).reshape(-1, 2)
    d = b - a
    lo, hi = np.zeros(len(a)), np.ones(len(a))
    for axis in range(2):
        for sign, bound in ((-1.0, -float(lower[axis])), (1.0, float(upper[axis]))):
            slope = sign * d[:, axis]
            room = bound - sign * a[:, axis]  # inside: t slope <= room
            with np.errstate(divide="ignore", invalid="ignore"):
                t = room / slope
            hi = np.where(slope > 0.0, np.minimum(hi, t), hi)
            lo = np.where(slope < 0.0, np.maximum(lo, t), lo)
            hi = np.where((slope == 0.0) & (room < 0.0), -1.0, hi)
    keep = np.flatnonzero(hi > lo)
    a, d = a[keep], d[keep]
    return a + lo[keep, None] * d, a + hi[keep, None] * d, keep


def level_segments(values: np.ndarray, x: np.ndarray, y: np.ndarray):
    """The segments of the line ``values = 0`` of a function given at the nodes ``(x[i],
    y[j])`` of a grid (marching squares, the saddles resolved by the mean of the corners):
    their starts and their ends, in no order."""
    f = np.where(values == 0.0, 1e-300, np.asarray(values, dtype=float))
    corners = [f[:-1, :-1], f[1:, :-1], f[1:, 1:], f[:-1, 1:]]
    gx, gy = np.meshgrid(np.arange(len(x) - 1), np.arange(len(y) - 1), indexing="ij")
    px = [x[gx], x[gx + 1], x[gx + 1], x[gx]]
    py = [y[gy], y[gy], y[gy + 1], y[gy + 1]]
    points, crossed = [], []
    for k in range(4):  # the crossing of each edge, from corner k to corner k + 1
        a, b = corners[k], corners[(k + 1) % 4]
        cut = (a < 0.0) != (b < 0.0)
        t = np.where(cut, a / np.where(cut, a - b, 1.0), 0.0)
        n = (k + 1) % 4
        points.append(np.stack([px[k] + t * (px[n] - px[k]), py[k] + t * (py[n] - py[k])], axis=-1))
        crossed.append(cut)
    count = sum(c.astype(int) for c in crossed)
    starts, ends = [], []
    for i in range(4):
        for j in range(i + 1, 4):
            both = (count == 2) & crossed[i] & crossed[j]
            starts.append(points[i][both])
            ends.append(points[j][both])
    saddle = count == 4
    if saddle.any():
        # the corners of the sign of the middle are joined through it: each line cuts off a
        # corner k of the other sign, between the edges k - 1 and k
        middle = sum(corners) < 0.0
        for k in range(4):
            off = saddle & ((corners[k] < 0.0) != middle)
            starts.append(points[(k - 1) % 4][off])
            ends.append(points[k][off])
    return np.concatenate(starts), np.concatenate(ends)
