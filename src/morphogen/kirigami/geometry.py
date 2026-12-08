"""The plane geometry of cut patterns: distances between segments, points in polygons, and
the pixels of a sheet (its material on a grid, the cuts drawn as lines).

The material of a pattern is the rectangle of the sheet less its holes and the slots of
its cuts with a kerf, with its solids added back (within the sheet); its cuts of zero
width are lines across it, of no area, that only separate the material on their two sides
(:func:`material_mask` draws them one pixel wide, so that pixels joined across them only
by a corner are not neighbours).
"""

from __future__ import annotations

import math

import numpy as np

from morphogen.kirigami.notation import OVERCUT, Pattern

_EPS = 1e-12


def polygon_area(points: np.ndarray) -> float:
    """The signed area of a polygon (positive counterclockwise)."""
    x, y = points[:, 0], points[:, 1]
    return 0.5 * float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1)))


def edges_of(polygon: np.ndarray) -> np.ndarray:
    """The edges (``k x 2 x 2``) of a closed polygon."""
    return np.stack([polygon, np.roll(polygon, -1, axis=0)], axis=1)


def in_polygon(points: np.ndarray, polygon: np.ndarray) -> np.ndarray:
    """Whether points lie in a polygon (even-odd rule; the boundary is either way)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    x, y = points[:, 0][:, None], points[:, 1][:, None]
    a, b = polygon, np.roll(polygon, -1, axis=0)
    xa, ya, xb, yb = a[:, 0][None], a[:, 1][None], b[:, 0][None], b[:, 1][None]
    crosses = (ya > y) != (yb > y)
    with np.errstate(divide="ignore", invalid="ignore"):
        xs = xa + (y - ya) * (xb - xa) / (yb - ya)
    return (np.count_nonzero(crosses & (x < xs), axis=1) % 2) == 1


def point_segments(points: np.ndarray, a: np.ndarray, b: np.ndarray):
    """The distances (``n x m``) from points to segments ``a -> b`` and the closest points
    of the segments (``n x m x 2``)."""
    p = np.asarray(points, dtype=float)[:, None, :]
    d = (b - a)[None]
    ll = np.maximum(np.einsum("...i,...i->...", d, d), _EPS)
    t = np.clip(np.einsum("...i,...i->...", p - a[None], d) / ll, 0.0, 1.0)
    q = a[None] + t[..., None] * d
    return np.linalg.norm(p - q, axis=-1), q


def segments_cross(a0, a1, b0, b1, tol: float = 0.0) -> np.ndarray:
    """Whether segments ``a0 -> a1`` and ``b0 -> b1`` (arrays of the same shape) meet:
    cross, or touch within ``tol``."""
    a0, a1, b0, b1 = (np.asarray(v, dtype=float) for v in (a0, a1, b0, b1))

    def orient(p, q, r):
        return (q[..., 0] - p[..., 0]) * (r[..., 1] - p[..., 1]) - (q[..., 1] - p[..., 1]) * (
            r[..., 0] - p[..., 0]
        )

    d1, d2 = orient(b0, b1, a0), orient(b0, b1, a1)
    d3, d4 = orient(a0, a1, b0), orient(a0, a1, b1)
    proper = (d1 * d2 < 0) & (d3 * d4 < 0)
    if tol <= 0.0:
        return proper
    return proper | (segment_distances(a0, a1, b0, b1)[0] <= tol)


def segment_distances(a0, a1, b0, b1):
    """The distances between segments ``a0 -> a1`` and ``b0 -> b1`` (arrays of the same
    shape ``... x 2``; zero where they cross) and the middles of their closest points."""
    a0, a1, b0, b1 = (np.asarray(v, dtype=float) for v in (a0, a1, b0, b1))
    shape = a0.shape[:-1]
    a0, a1, b0, b1 = (v.reshape(-1, 2) for v in (a0, a1, b0, b1))
    best = np.full(len(a0), np.inf)
    where = np.zeros((len(a0), 2))
    for p, s0, s1 in ((a0, b0, b1), (a1, b0, b1), (b0, a0, a1), (b1, a0, a1)):
        d = s1 - s0
        ll = np.maximum(np.einsum("ij,ij->i", d, d), _EPS)
        t = np.clip(np.einsum("ij,ij->i", p - s0, d) / ll, 0.0, 1.0)
        q = s0 + t[:, None] * d
        dist = np.linalg.norm(p - q, axis=1)
        closer = dist < best
        best[closer] = dist[closer]
        where[closer] = 0.5 * (p[closer] + q[closer])
    cross = segments_cross(a0, a1, b0, b1)
    if cross.any():
        da, db = a1 - a0, b1 - b0
        den = da[:, 0] * db[:, 1] - da[:, 1] * db[:, 0]
        t = ((b0 - a0)[:, 0] * db[:, 1] - (b0 - a0)[:, 1] * db[:, 0]) / np.where(den == 0, 1.0, den)
        best[cross] = 0.0
        where[cross] = (a0 + t[:, None] * da)[cross]
    return best.reshape(shape), where.reshape(*shape, 2)


def polygon_crossing(points, tol: float = 1e-6) -> np.ndarray | None:
    """Where two sides of a closed polygon meet other than at the vertex they share (they
    cross, touch within ``tol``, or fold back along each other), or None: a simple
    polygon has no such point. A closing vertex equal to the first is ignored."""
    p = np.asarray(points, dtype=float).reshape(-1, 2)
    if len(p) > 1 and np.linalg.norm(p[0] - p[-1]) <= tol:
        p = p[:-1]
    n = len(p)
    if n < 3:
        return None
    a, b = p, np.roll(p, -1, axis=0)
    u, v = b - a, np.roll(b - a, -1, axis=0)  # a side and the next one
    cross = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
    norms = np.linalg.norm(u, axis=1) * np.linalg.norm(v, axis=1)
    back = (np.einsum("ij,ij->i", u, v) < 0.0) & (np.abs(cross) <= 1e-9 * norms)
    if back.any():
        return b[int(np.flatnonzero(back)[0])].copy()
    for i in range(n - 2):
        j = np.arange(i + 2, n - 1 if i == 0 else n)  # not the sides next to side i
        if not len(j):
            continue
        d, where = segment_distances(np.broadcast_to(a[i], (len(j), 2)),
                                     np.broadcast_to(b[i], (len(j), 2)), a[j], b[j])  # fmt: skip
        hit = np.flatnonzero(d <= tol)
        if len(hit):
            return where[hit[0]].copy()
    return None


# -- the pieces as sets of segments ---------------------------------------------------------


def slot_polygons(pattern: Pattern, overcut: float = OVERCUT) -> list[tuple[int, np.ndarray]]:
    """The rectangles of the slots of the cuts with a kerf, each with the index of its
    cut."""
    out = []
    for i, cut in enumerate(pattern.cuts):
        if cut.kerf > 0.0:
            single = Pattern(pattern.length, pattern.width, (cut,))
            out.extend((i, r) for r in single.slots(overcut))
    return out


def removed_polygons(pattern: Pattern, overcut: float = OVERCUT) -> list[tuple[str, np.ndarray]]:
    """The polygons removed from the sheet: the holes and the rectangles of the slots,
    each with the name of its piece (``holes[i]``, ``cuts[i]``)."""
    out = [(f"holes[{i}]", np.asarray(h.points, dtype=float)) for i, h in enumerate(pattern.holes)]
    out += [(f"cuts[{i}]", r) for i, r in slot_polygons(pattern, overcut)]
    return out


def line_segments(pattern: Pattern, kerf: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """The segments (``m x 2 x 2``) of the cuts of zero width (with ``kerf``: of all the
    cuts) and the index of the cut of each."""
    segs, owner = [], []
    for i, cut in enumerate(pattern.cuts):
        if cut.kerf > 0.0 and not kerf:
            continue
        p = np.asarray(cut.points, dtype=float)
        segs.append(np.stack([p[:-1], p[1:]], axis=1))
        owner.append(np.full(len(p) - 1, i))
    if not segs:
        return np.zeros((0, 2, 2)), np.zeros(0, dtype=int)
    return np.concatenate(segs), np.concatenate(owner)


# -- pixels ------------------------------------------------------------------------------------


class PixelGrid:
    """A grid of pixels over the sheet: ``nx x ny`` pixels of ``dx x dy`` (as close to a
    square of ``pixel`` as the sheet allows), indexed ``[row (y), column (x)]``."""

    def __init__(self, length: float, width: float, pixel: float):
        self.length, self.width = float(length), float(width)
        self.nx = max(1, math.ceil(self.length / pixel - 1e-9))
        self.ny = max(1, math.ceil(self.width / pixel - 1e-9))
        self.dx = self.length / self.nx
        self.dy = self.width / self.ny

    @property
    def shape(self) -> tuple[int, int]:
        return self.ny, self.nx

    def centre(self, row, col) -> np.ndarray:
        return np.column_stack(
            [(np.asarray(col) + 0.5) * self.dx, (np.asarray(row) + 0.5) * self.dy]
        )

    def fill(self, mask: np.ndarray, polygon: np.ndarray, value: bool) -> None:
        """Sets the pixels whose centres lie in a polygon (even-odd) to ``value``."""
        poly = np.asarray(polygon, dtype=float)
        a, b = poly, np.roll(poly, -1, axis=0)
        ys_all = []
        xs_all = []
        for (xa, ya), (xb, yb) in zip(a, b, strict=True):
            if ya == yb:
                continue
            lo, hi = min(ya, yb), max(ya, yb)
            r0 = max(math.ceil(lo / self.dy - 0.5), 0)
            r1 = min(math.ceil(hi / self.dy - 0.5) - 1, self.ny - 1)  # centres in [lo, hi)
            if r1 < r0:
                continue
            rows = np.arange(r0, r1 + 1)
            yc = (rows + 0.5) * self.dy
            xs_all.append(xa + (yc - ya) * (xb - xa) / (yb - ya))
            ys_all.append(rows)
        if not ys_all:
            return
        rows = np.concatenate(ys_all)
        xs = np.concatenate(xs_all)
        order = np.lexsort((xs, rows))
        rows, xs = rows[order], xs[order]
        # pairs of crossings on each row: even-odd
        start = np.ones(len(rows), dtype=bool)
        start[1:] = rows[1:] != rows[:-1]
        rank = np.arange(len(rows)) - np.maximum.accumulate(
            np.where(start, np.arange(len(rows)), 0)
        )
        left = np.flatnonzero(rank % 2 == 0)
        left = left[left + 1 < len(rows)]
        left = left[rows[left + 1] == rows[left]]
        right = left + 1
        c0 = np.clip(np.ceil(xs[left] / self.dx - 0.5).astype(int), 0, self.nx)
        c1 = np.clip(np.ceil(xs[right] / self.dx - 0.5).astype(int), 0, self.nx)  # exclusive
        for r, i0, i1 in zip(rows[left], c0, c1, strict=True):
            if i1 > i0:
                mask[r, i0:i1] = value

    def draw(self, mask: np.ndarray, segments: np.ndarray, value: bool) -> None:
        """Sets the pixels traversed by segments (``m x 2 x 2``) to ``value``."""
        if len(segments) == 0:
            return
        step = 0.25 * min(self.dx, self.dy)
        a, b = segments[:, 0], segments[:, 1]
        n = np.maximum(np.ceil(np.linalg.norm(b - a, axis=1) / step).astype(int), 1)
        seg = np.repeat(np.arange(len(segments)), n + 1)
        t = np.concatenate([np.linspace(0.0, 1.0, k + 1) for k in n])
        p = a[seg] + t[:, None] * (b - a)[seg]
        col = np.clip(np.floor(p[:, 0] / self.dx).astype(int), 0, self.nx - 1)
        row = np.clip(np.floor(p[:, 1] / self.dy).astype(int), 0, self.ny - 1)
        inside = (
            (p[:, 0] >= 0) & (p[:, 0] <= self.length) & (p[:, 1] >= 0) & (p[:, 1] <= self.width)
        )
        mask[row[inside], col[inside]] = value


def material_mask(
    pattern: Pattern, pixel: float, overcut: float = OVERCUT
) -> tuple[np.ndarray, PixelGrid]:
    """The material of a pattern on a grid of pixels (True: material): the holes and the
    slots removed (their centres in them, and the middle lines of the slots, so that a slot
    narrower than a pixel still parts the material), the solids added back, the cuts of
    zero width drawn as lines one pixel wide."""
    grid = PixelGrid(pattern.length, pattern.width, pixel)
    mask = np.ones(grid.shape, dtype=bool)
    for _, polygon in removed_polygons(pattern, overcut):
        grid.fill(mask, polygon, False)
    grid.draw(mask, line_segments(pattern, kerf=True)[0][_slot_rows(pattern)], False)
    for solid in pattern.solids:
        grid.fill(mask, np.asarray(solid.points, dtype=float), True)
    grid.draw(mask, line_segments(pattern)[0], False)
    return mask, grid


def _slot_rows(pattern: Pattern) -> np.ndarray:
    _, owner = line_segments(pattern, kerf=True)
    kerfs = np.array([c.kerf for c in pattern.cuts]) if pattern.cuts else np.zeros(0)
    return kerfs[owner] > 0.0 if len(owner) else np.zeros(0, dtype=bool)


def classify(pattern: Pattern, points: np.ndarray, overcut: float = OVERCUT) -> np.ndarray:
    """Whether points lie in the material of a pattern (the sheet less its holes and slots,
    with its solids added back; the cuts of zero width have no area)."""
    points = np.asarray(points, dtype=float).reshape(-1, 2)
    inside = (
        (points[:, 0] >= 0.0)
        & (points[:, 0] <= pattern.length)
        & (points[:, 1] >= 0.0)
        & (points[:, 1] <= pattern.width)
    )
    removed = np.zeros(len(points), dtype=bool)
    for _, polygon in removed_polygons(pattern, overcut):
        lo, hi = polygon.min(axis=0), polygon.max(axis=0)
        near = np.flatnonzero(~removed & np.all((points >= lo) & (points <= hi), axis=1))
        if len(near):
            removed[near] |= in_polygon(points[near], polygon)
    added = np.zeros(len(points), dtype=bool)
    for solid in pattern.solids:
        polygon = np.asarray(solid.points, dtype=float)
        lo, hi = polygon.min(axis=0), polygon.max(axis=0)
        near = np.flatnonzero(removed & ~added & np.all((points >= lo) & (points <= hi), axis=1))
        if len(near):
            added[near] |= in_polygon(points[near], polygon)
    return inside & (~removed | added)
