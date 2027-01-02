"""The folds of a triangulated surface ironed out.

A closed surface of triangles whose corners lie on a smooth one still folds along some edges: two
long triangles across a narrow valley meet at a sharp angle in its bottom, where the exact surface
is round. Such a fold holds no more material than the round valley, but a finite element analysis
of the triangles finds a stress there that the part does not have, and that grows with the finesse
of the mesh.

:func:`ironed` takes them away, one edge after the other, the sharpest first. Around a fold it tries
to flip the edge, to move one of the four corners (towards the middle of its neighbours), to split
one of the five edges and to collapse the fold, each new or moved corner put back on the exact
surface, which a function ``level`` gives (negative inside). It keeps the change that lowers the
``cost`` the most, if one does:

- the squares of the angles of the edges beyond :data:`INNER` degrees at an inner corner, where the
  stresses concentrate, and, for half as much, beyond :data:`OUTER` at an outer one;
- the squares of what misses for each triangle to have a shape of :data:`SHAPE` (1 for an
  equilateral one, 0 for a flat one).

No change may turn a triangle away from the normal of the exact surface, nor take it farther from
it. Triangles that cross one another afterwards, or did before, lose their shortest edges until
none does (:func:`crossings`): a solid needs a surface that does not.
"""

from __future__ import annotations

import logging
from typing import NamedTuple

import numpy as np
from numba import njit

from morphogen.mesh.surface import SurfaceMesh

__all__ = ["Folds", "crossings", "folds", "ironed"]

log = logging.getLogger("morphogen")

#: The angles (degrees) between two triangles that count as no fold, at inner and outer corners
INNER, OUTER = 22.0, 45.0
#: The least shape of a triangle that costs nothing
SHAPE = 0.35
#: The edges longer than this, in sizes, belong to flat faces: their corners stay
LONG = 4.0


class Folds(NamedTuple):
    """The edges of a closed surface between two triangles: their ends ``edges`` (n, 2), the
    corners ``tips`` of the two triangles in front of them (n, 2), the ``angles`` between the two
    normals (degrees) and whether the corner is an ``inner`` one, a valley."""

    edges: np.ndarray
    tips: np.ndarray
    angles: np.ndarray
    inner: np.ndarray

    def excess(self) -> np.ndarray:
        """What the angles have beyond those allowed (:data:`INNER`, :data:`OUTER`)."""
        return np.maximum(self.angles - np.where(self.inner, INNER, OUTER), 0.0)


def folds(surface: SurfaceMesh) -> Folds:
    """The :class:`Folds` of a closed ``surface``."""
    return _folds(np.asarray(surface.vertices, dtype=float), np.asarray(surface.faces))[0]


def _folds(x, faces) -> tuple[Folds, np.ndarray, np.ndarray]:
    """The folds, and the corners and twice the areas of the triangles."""
    ends = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    own = np.tile(np.arange(len(faces)), 3)
    tip = np.concatenate([faces[:, 2], faces[:, 0], faces[:, 1]])
    key = np.sort(ends, axis=1).astype(np.int64)
    code = (key[:, 0] << 32) + key[:, 1]
    order = np.argsort(code, kind="stable")
    same = np.flatnonzero(code[order][1:] == code[order][:-1])
    a, b = order[same], order[same + 1]
    corners = x[faces]
    normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
    areas = np.sqrt((normals**2).sum(axis=1))
    normals = normals / (areas[:, None] + 1e-300)
    m, n = normals[own[a]], normals[own[b]]
    angles = np.degrees(np.arccos(np.clip((m * n).sum(axis=1), -1.0, 1.0)))
    inner = ((x[tip[b]] - x[ends[a, 0]]) * m).sum(axis=1) > 0.0
    return Folds(key[a], np.stack([tip[a], tip[b]], axis=1), angles, inner), corners, areas


def _cost(x, faces, size: float) -> float:
    """The cost of some triangles (see the module), for a surface of a ``size``."""
    found, corners, areas = _folds(x, faces)
    ends = x[found.edges]
    length = np.linalg.norm(ends[:, 0] - ends[:, 1], axis=1)
    weight = np.where(found.inner, 1.0, 0.5) * np.minimum(length / size, 1.0)
    squares = ((corners - corners[:, [1, 2, 0]]) ** 2).sum(axis=(1, 2))
    shape = 2.0 * np.sqrt(3.0) * areas / (squares + 1e-300)
    return float((weight * (0.1 * found.excess()) ** 2).sum()
                 + 80.0 * (np.maximum(SHAPE - shape, 0.0) ** 2).sum())  # fmt: skip


@njit(cache=True)
def _patch_cost(x, faces, size):  # pragma: no cover - compiled
    """:func:`_cost` of a few triangles, whose edges are compared one by one."""
    count = len(faces)
    normals, areas, cost = np.empty((count, 3)), np.empty(count), 0.0
    for i in range(count):
        a, b, c = x[faces[i, 0]], x[faces[i, 1]], x[faces[i, 2]]
        n = np.cross(b - a, c - a)
        areas[i] = np.sqrt((n * n).sum())
        normals[i] = n / (areas[i] + 1e-300)
        squares = ((a - b) ** 2).sum() + ((b - c) ** 2).sum() + ((c - a) ** 2).sum()
        shape = 2.0 * np.sqrt(3.0) * areas[i] / (squares + 1e-300)
        cost += 80.0 * max(SHAPE - shape, 0.0) ** 2
    for i in range(count):
        for j in range(i + 1, count):
            for k in range(3):
                p, q = faces[i, k], faces[i, (k + 1) % 3]
                for m in range(3):
                    r, s = faces[j, m], faces[j, (m + 1) % 3]
                    if not ((p == s and q == r) or (p == r and q == s)):
                        continue
                    cosine = min(max((normals[i] * normals[j]).sum(), -1.0), 1.0)
                    tip = x[faces[j, (m + 2) % 3]]
                    inner = ((tip - x[p]) * normals[i]).sum() > 0.0
                    over = np.degrees(np.arccos(cosine)) - (INNER if inner else OUTER)
                    if over > 0.0:
                        length = np.sqrt(((x[p] - x[q]) ** 2).sum())
                        weight = (1.0 if inner else 0.5) * min(length / size, 1.0)
                        cost += weight * (0.1 * over) ** 2
    return cost


@njit(cache=True)
def _pierces(x, a, b):  # pragma: no cover - compiled
    """Whether an edge of the triangle ``a`` passes through the triangle ``b``."""
    o = x[b[0]]
    u, v = x[b[1]] - o, x[b[2]] - o
    n = np.cross(u, v)
    for i in range(3):
        p, q = a[i], a[(i + 1) % 3]
        if (b == p).any() or (b == q).any():  # they touch there
            continue
        dp, dq = ((x[p] - o) * n).sum(), ((x[q] - o) * n).sum()
        if dp * dq >= 0.0:
            continue
        at = x[p] + dp / (dp - dq) * (x[q] - x[p])
        within = True
        for k in range(3):
            e = x[b[(k + 1) % 3]] - x[b[k]]
            if (np.cross(e, at - x[b[k]]) * n).sum() < 0.0:
                within = False
                break
        if within:
            return True
    return False


@njit(cache=True)
def _crossing_pairs(x, faces, order, low, high):  # pragma: no cover - compiled
    out = [(0, 0) for _ in range(0)]
    for i in range(len(order)):
        a = order[i]
        for j in range(i + 1, len(order)):
            b = order[j]
            if low[b, 0] > high[a, 0]:
                break
            if (low[b, 1] > high[a, 1] or low[a, 1] > high[b, 1]
                    or low[b, 2] > high[a, 2] or low[a, 2] > high[b, 2]):  # fmt: skip
                continue
            if _pierces(x, faces[a], faces[b]) or _pierces(x, faces[b], faces[a]):
                out.append((a, b))
    return out


def crossings(surface: SurfaceMesh) -> np.ndarray:
    """The pairs (n, 2) of triangles of a ``surface`` that cross each other."""
    x = np.ascontiguousarray(surface.vertices, dtype=float)
    faces = np.ascontiguousarray(surface.faces, dtype=np.int64)
    low, high = x[faces].min(axis=1), x[faces].max(axis=1)
    found = _crossing_pairs(x, faces, np.argsort(low[:, 0]), low, high)
    return np.array(found, dtype=np.int64).reshape(-1, 2)


class _Ironing:
    """A surface on the way (see the module), its triangles by their corners and its corners by
    their triangles; ``size``: that of its small triangles, in which its lengths are measured."""

    def __init__(self, surface: SurfaceMesh, level, size: float):
        self.level, self.size = level, float(size)
        x = np.asarray(surface.vertices, dtype=float)
        faces = np.asarray(surface.faces)
        self.count, self.x = len(x), np.vstack([x, np.zeros_like(x)])
        self.faces: list = [tuple(f) for f in faces.tolist()]
        self.around: list[set] = [set() for _ in range(len(x))]
        for i, face in enumerate(self.faces):
            for v in face:
                self.around[v].add(i)
        corners = x[faces]
        longest = np.linalg.norm(corners - corners[:, [1, 2, 0]], axis=2).max(axis=1)
        self.fixed = set(np.unique(faces[longest > LONG * size]).tolist())
        self.steps = np.vstack([np.eye(3), -np.eye(3)]) * 0.08 * self.size
        self.around_points = np.vstack([np.zeros(3), self.steps])

    def arrays(self) -> tuple[np.ndarray, np.ndarray]:
        return self.x[: self.count], np.array([f for f in self.faces if f is not None])

    def surface(self) -> SurfaceMesh:
        x, faces = self.arrays()
        used, corners = np.unique(faces, return_inverse=True)
        return SurfaceMesh(x[used], corners.reshape(-1, 3))

    # -- corners and triangles ---------------------------------------------------------------

    def onto(self, points) -> np.ndarray:
        """Points (n, 3) brought onto the exact surface; not a number where it is not near by."""
        x = np.array(points, dtype=float).reshape(-1, 3)
        found, left = np.full(len(x), np.nan), np.arange(len(x))
        for _ in range(5):
            here = x[left]
            values = self.level((here[:, None] + self.around_points).reshape(-1, 3))
            values = values.reshape(-1, 7)
            gradient = (values[:, 1:4] - values[:, 4:]) / (0.16 * self.size)
            square = (gradient**2).sum(axis=1)
            steep = square >= 1e-3
            found[left] = np.where(steep, np.abs(values[:, 0]), np.nan)
            move = np.clip(values[:, 0] / np.maximum(square, 1e-3), -0.2 * self.size,
                           0.2 * self.size)  # fmt: skip
            x[left] = here - move[:, None] * gradient
            left = left[steep & (np.abs(values[:, 0]) >= 2e-3 * self.size)]
            if not len(left):
                break
        x[~(found < 2e-2 * self.size)] = np.nan
        return x

    def length(self, a: int, b: int) -> float:
        return float(np.linalg.norm(self.x[a] - self.x[b]))

    def added(self, point) -> int:
        if self.count == len(self.x):
            self.x = np.vstack([self.x, np.zeros_like(self.x)])
        self.x[self.count] = point
        self.around.append(set())
        self.count += 1
        return self.count - 1

    def neighbours(self, corner: int) -> set:
        return {v for i in self.around[corner] for v in self.faces[i]} - {corner}

    def sides(self, a: int, b: int) -> tuple | None:
        """The two triangles of an edge and their other corners: the first goes from a to b."""
        both = self.around[a] & self.around[b]
        if len(both) != 2:
            return None
        i, j = both
        face = self.faces[i]
        if face[(face.index(a) + 1) % 3] != b:
            i, j = j, i
        (c,), (d,) = (set(self.faces[k]) - {a, b} for k in (i, j))
        return i, j, c, d

    def split(self, a: int, b: int, c: int, d: int, p: int) -> list:
        return [(a, p, c), (p, b, c), (b, p, d), (p, a, d)]

    def fit(self, faces) -> tuple[float, float] | None:
        """How well some triangles follow the exact surface: the least cosine of their normals with
        its own, and the largest distance of their centres to it; None for one without area."""
        corners = self.x[np.array(faces)]
        normals = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
        length = np.linalg.norm(normals, axis=1)
        if length.min() < 3e-3 * self.size**2:
            return None
        centres = corners.mean(axis=1)
        points = np.concatenate([centres, *(centres + s for s in self.steps)])
        values = self.level(points).reshape(7, -1)
        gradient = (values[1:4] - values[4:]).T
        gradient /= np.linalg.norm(gradient, axis=1)[:, None] + 1e-300
        cosine = np.einsum("ij,ij->i", normals / length[:, None], gradient)
        return float(cosine.min()), float(np.abs(values[0]).max())

    # -- the changes -------------------------------------------------------------------------

    def gain(self, corners, gone, new, moved: dict) -> float:
        """What a change lowers the cost by (negative), or infinity for one that is refused: the
        triangles ``gone`` and ``new`` and the corners ``moved`` ({corner: point}) around some
        ``corners``."""
        near = set().union(*(self.around[v] for v in corners))
        ring = {v for i in near for v in self.faces[i]}
        region = set().union(*(self.around[v] for v in ring))
        before = [self.faces[i] for i in region]
        kept = [self.faces[i] for i in region if i not in gone]
        cost = _patch_cost(self.x, np.array(before), self.size)
        old = {v: self.x[v].copy() for v in moved}
        self.x[list(moved)] = np.array(list(moved.values())).reshape(-1, 3)
        try:
            change = _patch_cost(self.x, np.array([*kept, *new]), self.size) - cost
            if change > -0.02 * max(cost, 0.2):
                return np.inf
            after = self.fit([*(f for f in kept if any(v in moved for v in f)), *new])
        finally:
            for v, point in old.items():
                self.x[v] = point
        if after is None:
            return np.inf
        if after[0] < 0.25 or after[1] > 0.2 * self.size:  # no worse than what it replaces
            was = self.fit([self.faces[i] for i in region
                            if i in gone or any(v in moved for v in self.faces[i])])  # fmt: skip
            if was is not None and (after[0] < min(0.25, was[0])
                                    or after[1] > max(0.2 * self.size, was[1])):  # fmt: skip
                return np.inf
        return change

    def apply(self, gone, new, moved: dict) -> None:
        for i in gone:
            for v in self.faces[i]:
                self.around[v].discard(i)
            self.faces[i] = None
        for face in new:
            self.faces.append(face)
            for v in face:
                self.around[v].add(len(self.faces) - 1)
        for v, point in moved.items():
            self.x[v] = point

    def collapsed(self, a: int, b: int) -> tuple[set, list] | None:
        """The triangles gone and new once the corner ``b`` is ``a``; None when the surface would
        not stay closed."""
        if len(self.neighbours(a) & self.neighbours(b)) != 2:
            return None
        both = self.around[a] & self.around[b]
        new = [tuple(a if v == b else v for v in self.faces[i]) for i in self.around[b] - both]
        return set(self.around[b]), new

    def _changes(self, a: int, b: int):
        """The changes to try around an edge: the corners they touch, the triangles that go and
        those that come, and the corners that move."""
        found = self.sides(a, b)
        if found is None:
            return
        i, j, c, d = found
        if d not in self.neighbours(c) and not {a, b} <= self.fixed:
            yield (a, b, c, d), {i, j}, [(a, d, c), (d, b, c)], {}
        free = [v for v in (a, b, c, d) if v not in self.fixed]
        edges = [
            (p, q)
            for p, q in ((a, b), (a, c), (b, c), (a, d), (b, d))  # and those beside it
            if self.length(p, q) >= 0.5 * self.size and not {p, q} <= self.fixed
        ]
        merged = None
        if self.length(a, b) < 1.2 * self.size and not {a, b} & self.fixed:
            merged = self.collapsed(a, b)
        points = []
        for v in free:
            middle = self.x[list(self.neighbours(v))].mean(axis=0)
            points += [0.5 * (self.x[v] + middle), middle]
        points += [0.5 * (self.x[p] + self.x[q]) for p, q in [*edges, (a, b)]]
        points = self.onto(points)
        good = ~np.isnan(points[:, 0])
        for n, v in enumerate(free):
            for k in (2 * n, 2 * n + 1):
                if good[k]:
                    yield (v,), set(), [], {v: points[k]}
        for k, (p, q) in enumerate(edges, 2 * len(free)):
            sides = self.sides(p, q)
            if sides is not None and good[k]:
                new = self.split(p, q, *sides[2:], self.added(points[k]))
                yield (p, q, *sides[2:]), set(sides[:2]), new, {}
        if merged is not None:
            for k, point in enumerate((points[-1], self.x[a].copy(), self.x[b].copy())):
                if k or good[-1]:
                    yield (a, b), *merged, {a: point}

    def ironed(self, a: int, b: int) -> bool:
        """The best change around a fold made, if one lowers the cost."""
        best, change, count = 0.0, None, self.count
        for corners, gone, new, moved in self._changes(a, b):
            gain = self.gain(corners, gone, new, moved)
            if gain < best - 1e-9:
                best, change = gain, (gone, new, moved)
        if change is None:
            del self.around[count:]  # the corners that were only tried
            self.count = count
        else:
            self.apply(*change)
        return change is not None

    def halved(self, found: Folds) -> int:
        """The edges around the sharpest folds split where their triangles are large: those of a
        fold that the surface does not have are too coarse for it."""
        count = 0
        for k in np.flatnonzero(found.angles > np.where(found.inner, 52.0, 100.0)):
            (a, b), (c, d) = found.edges[k].tolist(), found.tips[k].tolist()
            for p, q in ((a, b), (a, c), (b, c), (a, d), (b, d)):
                if self.length(p, q) < self.size or {p, q} <= self.fixed:
                    continue
                sides, middle = self.sides(p, q), 0.5 * (self.x[p] + self.x[q])
                (point,) = self.onto(middle)
                if sides is None or not np.linalg.norm(point - middle) <= 0.5 * self.size:
                    continue
                new = self.split(p, q, *sides[2:], self.added(point))
                after = self.fit(new)
                before = self.fit([self.faces[i] for i in sides[:2]])
                if after is None or (before is not None and after[0] < min(0.1, before[0])):
                    continue
                self.apply(set(sides[:2]), new, {})
                count += 1
        return count

    def run(self, rounds: int) -> None:
        last = np.inf
        for k in range(rounds):
            x, faces = self.arrays()
            found, cost = _folds(x, faces)[0], _cost(x, faces, self.size)
            excess = found.excess()
            log.debug(
                "folds, round %d: %d triangles, %d folds, %.0f degrees at most, cost %.4g",
                k,
                len(faces),
                int((excess > 0).sum()),
                excess.max(initial=0.0),
                cost,
            )
            if k > 4 and cost > 0.985 * last:
                break
            last, done = cost, 0
            if k < 4:
                done += self.halved(found)
            hot = np.flatnonzero(excess > 0.0)
            for a, b in found.edges[hot[np.argsort(-excess[hot])]].tolist():
                if not {a, b} <= self.fixed:
                    done += self.ironed(a, b)
            if not done:
                break

    def uncrossed(self, rounds: int = 60) -> int:
        """The triangles that cross lose their shortest edges, until none does; how many pairs are
        left."""
        wider = False  # whether the triangles around them count as well
        for k in range(rounds):
            numbers = np.array([i for i, f in enumerate(self.faces) if f is not None])
            x, faces = self.arrays()
            pairs = crossings(SurfaceMesh(x, faces))
            if not len(pairs):
                return 0
            bad = set(numbers[np.unique(pairs)].tolist())
            count = max(1, len(bad) // 6)
            if wider or k % 4 == 3:
                bad |= {i for j in list(bad) for v in self.faces[j] for i in self.around[v]}
            edges = {tuple(sorted((f[n], f[(n + 1) % 3]))) for i in bad for f in [self.faces[i]]
                     for n in range(3)}  # fmt: skip
            touched, done = set(), 0
            for a, b in sorted(edges, key=lambda e: self.length(*e)):
                if done >= count:
                    break
                merged = self.collapsed(a, b) if self.around[b] and self.around[a] else None
                ring = {a, b} | self.neighbours(a) | self.neighbours(b)
                if merged is None or ring & touched:
                    continue
                middle = 0.5 * (self.x[a] + self.x[b])
                (point,) = self.onto(middle)
                old = self.x[a].copy()
                self.x[a] = middle if np.isnan(point).any() else point
                after = {i for i in self.around[a] if i not in merged[0]}
                corners = self.x[np.array([self.faces[i] for i in after] + merged[1])]
                areas = np.cross(corners[:, 1] - corners[:, 0], corners[:, 2] - corners[:, 0])
                if np.linalg.norm(areas, axis=1).min() < 1e-6 * self.size**2:
                    self.x[a] = old
                    continue
                self.apply(*merged, {})
                touched |= ring
                done += 1
            if not done and wider:
                break
            wider = not done
        return len(pairs)


def _closed(surface: SurfaceMesh) -> bool:
    f = surface.faces
    ends = np.sort(np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]]), axis=1)
    return bool((np.unique(ends, axis=0, return_counts=True)[1] == 2).all())


def ironed(surface: SurfaceMesh, level, size: float, *, rounds: int = 9) -> SurfaceMesh:
    """A closed ``surface`` without its folds (see the module): ``level(points)``, the function of
    the exact surface, negative inside and close to a distance near it; ``size``: the edges of its
    small triangles; ``rounds``: how often all its folds are gone over, at most. The surface as it
    was, if its triangles cannot be kept from crossing."""
    left = 0
    work = _Ironing(surface, level, size)
    for turn in (rounds, 3, 2):
        work.run(turn)
        left = work.uncrossed()
        if not left:
            break
    out = work.surface()
    if left or not _closed(out):
        log.warning("the folds of the surface are left: %d pairs of triangles would cross", left)
        return surface
    return out
