"""The onset of a crack in any plane body, by finite elements: a specimen or a porous cell.

The coupled criterion of :mod:`morphogen.fracture.onset` needs the normal stress along the line
where the crack appears, and the energy that cracks of every length along it release. Here they
come from the finite elements of a body meshed in its plane (:class:`~morphogen.mesh.triangles.
TriMesh`), isotropic or not, of one phase or of several:

* the mesh is refined by bisection about the line, its triangles growing with the distance to the
  start, then cut along it; the nodes on the line are doubled. A periodic cell is first cut anew
  away from there, so that the crack may cross the sides of its rectangle;
* one factorization, of the body whose whole path is open, gives the cracks of all the lengths.
  With ``S`` the stiffness of the body condensed on the openings of the nodes of the path (the
  inverse of their compliance) and ``t`` the forces that hold it closed, the crack that opens the
  first ``m`` of them releases ``1/2 t_m' (S_mm)^-1 t_m = 1/2 sum_(i <= m) y_i^2``, where ``S = L
  L'`` and ``L y = t``: the first ``m`` rows of the Cholesky factor of ``S`` are the factor of its
  leading block. Both modes count: the crack may slip as it opens. The forces ``t`` give the
  stress before the crack appears.

:func:`body_path` returns the :class:`~morphogen.fracture.onset.CrackPath` of a start and a
direction, or of several cracks that appear together. A crack that reaches the next pore cuts the
ligament through, and goes on beyond it. In a periodic cell every cell cracks alike; a crack that
cuts it in two under a given stress, or a specimen, releases an infinite energy. Where the first
crack of a body appears: :mod:`morphogen.fracture.onset_search`.
"""

from __future__ import annotations

import math
from bisect import bisect_left
from itertools import pairwise

import numpy as np
from scipy import linalg, sparse
from scipy.sparse.linalg import splu

from morphogen.fracture.onset import CrackPath, _positive
from morphogen.homogenization.materials import Material, material_table
from morphogen.homogenization.plane import _gradients
from morphogen.mesh.triangles import (
    TRI6_NODES,
    TRI_GAUSS,
    TriMesh,
    corner_gradients,
    jacobian_ratios,
)

#: The plane problems of the finite elements
PLANES = ("strain", "stress")
#: The size of the elements along the path over their distance to its start, once above that of
#: the first ones
GROWTH = 0.2
#: What the elements around the tip of a crack miss of the energy that it released, in units of
#: the energy release rate times the square root of their mean area: 0.186 +- 0.033 for the
#: six-node triangles of :class:`_Mesh`, whatever their size (cracks at a straight edge, exact)
TIP = 0.186
#: The elements of the shortest cracks of a path
FEWEST = 4
#: The size of the elements away from the path, by unit of distance to it
SPREAD = 0.4
#: What the longest path of a periodic cell leaves of a period, half of it at each of its ends
REST = 0.02
#: The stiffness that holds the loose parts of a body (islands in its pores), over the own one of
#: each of its unknowns: in a stocky body a hundred times more changes the energies by 3e-5, a
#: hundred times less leaves 1e-3 to the round-off of those of a crack that cuts the body in two
TRACE = 1e-11
#: The share of the work of the load that this trace may do. A slender body, a beam a hundred times
#: as long as thick or a cell of thin walls, bends under so little that it would do more: a trace
#: ten thousand times smaller holds it then (one that is loose lets the trace do all of it, always)
SLACK = 1e-3
#: The edges of a triangle
_EDGES = np.array([[0, 1], [1, 2], [2, 0]])


# --- a mesh refined about a line and cut along it -----------------------------------------------


class _Mesh:
    """The triangles of a mesh of the plane whose edges may be parabolas (those of its curved
    six-node elements), bisected and split along lines: ``points``, ``tri`` (their corners),
    ``source`` (the elements that they come from), and for each edge its middle point.

    The vertices of a periodic cell that are images of each other have the same ``master``,
    ``turns`` periods apart, and the edges of the cut of the cell their ``partner``; this cut is
    its rectangle, or once :meth:`recut` some of its edges. A mesh marked periodic is not always a
    cell: under forces it is a specimen (``periodic``, that of its load: :func:`_worked`)."""

    def __init__(self, mesh: TriMesh, periodic: bool | None = None):
        self.mesh = mesh
        self.size = np.asarray(mesh.size, dtype=float)
        self.periodic = bool(mesh.periodic if periodic is None else periodic)
        corners = mesh.elements[:, :3]
        master = np.arange(mesh.n_nodes)
        if self.periodic:
            for axis in (0, 1):
                pairs = mesh.periodic_pairs(axis)
                master[pairs[:, 1]] = pairs[:, 0]
            for _ in range(4):
                master = master[master]
        at, own = mesh.nodes[corners], master[corners]
        turns = np.round((at - mesh.nodes[own]) / self.size).astype(int)
        if not self.periodic:
            turns[:] = 0
        self.source = np.arange(len(corners))
        self._gather(at, own, turns, mesh.nodes[mesh.elements[:, 3:]] if mesh.order == 2 else None)

    def _gather(self, at, own, turns, middles) -> None:
        """The vertices of triangles whose corners are ``at`` some points, images of their masters
        ``own`` so many ``turns`` away, and the ``middles`` of their edges (none: straight)."""
        keys = np.concatenate([own[..., None], turns], axis=2).reshape(-1, 3)
        known, first, inverse = np.unique(keys, axis=0, return_index=True, return_inverse=True)
        self.points = at.reshape(-1, 2)[first]
        self.master, self.turns = known[:, 0], known[:, 1:]
        self.tri = inverse.reshape(-1, 3)
        self._table()
        self.middle = self.points[self.edges].mean(axis=1)
        if middles is not None:
            self.middle[self.index.ravel()] = middles.reshape(-1, 2)

    def recut(self, centre) -> None:
        """Moves the elements of a periodic cell by its periods to lie about ``centre``."""
        at = self.points[self.tri]
        turns = -np.round((at.mean(axis=1) - centre) / self.size).astype(int)[:, None]
        self._gather(at + turns * self.size, self.master[self.tri], self.turns[self.tri] + turns,
                     self.middle[self.index] + turns * self.size)  # fmt: skip

    def _table(self) -> None:
        """The edges: ``edges`` (sorted pairs), ``index`` (those of each triangle)."""
        pairs = np.sort(self.tri[:, _EDGES], axis=2)
        n = len(self.points)
        key, index = np.unique(pairs[..., 0] * n + pairs[..., 1], return_inverse=True)
        self.key = key
        self.edges = np.column_stack([key // n, key % n])
        self.index = index.reshape(-1, 3)

    def lengths(self) -> np.ndarray:
        a, b = self.points[self.edges[:, 0]], self.points[self.edges[:, 1]]
        return np.linalg.norm(b - a, axis=1)

    def single(self) -> np.ndarray:
        """Whether each edge belongs to one triangle: on the boundary or on the cut of the cell."""
        return np.bincount(self.index.ravel(), minlength=len(self.edges)) == 1

    def partners(self) -> np.ndarray:
        """The image of each edge of the cut of a periodic cell (itself elsewhere)."""
        out = np.arange(len(self.edges))
        if not self.periodic:
            return out
        mine = np.flatnonzero(self.single())
        ends = self.edges[mine]
        own = self.master[ends]
        flip = own[:, 0] > own[:, 1]
        ends[flip] = ends[flip][:, ::-1]
        apart = self.turns[ends[:, 1]] - self.turns[ends[:, 0]]
        same = self.master[ends[:, 0]] == self.master[ends[:, 1]]  # (one period long)
        apart[same] = np.abs(apart[same])
        keys = np.column_stack([self.master[ends], apart])
        order = np.lexsort(keys.T[::-1])
        twin = np.flatnonzero(np.all(keys[order[1:]] == keys[order[:-1]], axis=1))
        i, j = mine[order[twin]], mine[order[twin + 1]]
        out[i], out[j] = j, i
        return out

    def boundary(self) -> np.ndarray:
        """Whether each edge is on the boundary of the body."""
        return self.single() & (self.partners() == np.arange(len(self.edges)))

    def held(self) -> np.ndarray:
        """Whether each vertex must stay: on the boundary, on the cut of the cell, on an interface
        between phases or grains."""
        kinds = self.mesh.phase[self.source]
        if self.mesh.cell is not None:
            kinds = np.unique(np.column_stack([kinds, self.mesh.cell[self.source]]), axis=0,
                              return_inverse=True)[1].ravel()  # fmt: skip
        low, high = np.full(len(self.edges), np.inf), np.full(len(self.edges), -np.inf)
        each = np.repeat(kinds, 3).astype(float)
        np.minimum.at(low, self.index.ravel(), each)
        np.maximum.at(high, self.index.ravel(), each)
        return self.touched(self.single() | (low != high))

    def touched(self, edges: np.ndarray) -> np.ndarray:
        """The vertices of some of the edges (masks)."""
        out = np.zeros(len(self.points), dtype=bool)
        out[self.edges[edges].ravel()] = True
        return out

    def refine(self, size, rounds: int = 80) -> None:
        """Bisects the longest edges of the triangles longer than ``size(centroids)``, and those
        that the conformity asks for (Rivara 1984)."""
        for _ in range(rounds):
            length = self.lengths()
            own = length[self.index]
            longest = self.index[np.arange(len(self.tri)), own.argmax(axis=1)]
            want = own.max(axis=1) > size(self.points[self.tri].mean(axis=1))
            if not want.any():
                return
            marks = np.zeros(len(self.edges), dtype=bool)
            marks[longest[want]] = True
            partner = self.partners()
            while True:
                more = marks | marks[partner]
                more[longest[more[self.index].any(axis=1)]] = True
                if np.array_equal(more, marks):
                    break
                marks = more
            self.split(marks, np.full(len(self.edges), 0.5))

    def _on_edge(self, edges, t):
        """The points of the parabolas ``edges`` at their parameters ``t``."""
        a, b = self.points[self.edges[edges, 0]], self.points[self.edges[edges, 1]]
        t = t[:, None]
        return ((1 - t) * (1 - 2 * t) * a + 4 * t * (1 - t) * self.middle[edges]
                + t * (2 * t - 1) * b)  # fmt: skip

    def split(self, marks: np.ndarray, t: np.ndarray) -> None:
        """Splits the edges ``marks`` at their parameters ``t``, and the triangles with them."""
        n, cut = len(self.points), np.flatnonzero(marks)
        new = np.full(len(self.edges), -1)
        new[cut] = n + np.arange(len(cut))
        added = self._on_edge(cut, t[cut])
        partner = np.minimum(self.partners(), np.arange(len(self.edges)))[cut]
        heads = np.searchsorted(cut, partner)  # (the images of an edge are split together)
        turns = np.round((added - added[heads]) / self.size).astype(int)
        top = self.master.max() + 1
        firsts, seconds = self._on_edge(cut, t[cut] / 2), self._on_edge(cut, (1 + t[cut]) / 2)
        points = np.concatenate([self.points, added])
        mids = new[self.index]
        count = (mids >= 0).sum(axis=1)
        children, parents = [self.tri[count == 0]], [np.flatnonzero(count == 0)]
        a, b, c = (self.tri[:, k] for k in range(3))
        ends = np.stack([a, b, c], axis=1)

        def quality(tri):
            p = points[tri]
            u, v, w = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 2] - p[:, 1]
            area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            return area / (np.sum(u * u, axis=1) + np.sum(v * v, axis=1) + np.sum(w * w, axis=1))

        for k in range(3):  # one edge split: two triangles
            one = np.flatnonzero((count == 1) & (mids[:, k] >= 0))
            i, j, o = ends[one, k], ends[one, (k + 1) % 3], ends[one, (k + 2) % 3]
            m = mids[one, k]
            children += [np.stack([i, m, o], axis=1), np.stack([m, j, o], axis=1)]
            parents += [one, one]
            # two edges split, not this one: the triangle at their corner, a quadrangle
            two = np.flatnonzero((count == 2) & (mids[:, k] < 0))
            i, j, o = ends[two, k], ends[two, (k + 1) % 3], ends[two, (k + 2) % 3]
            p, q = mids[two, (k + 1) % 3], mids[two, (k + 2) % 3]
            first = (np.stack([i, j, p], axis=1), np.stack([i, p, q], axis=1))
            other = (np.stack([i, j, q], axis=1), np.stack([j, p, q], axis=1))
            better = np.minimum(*map(quality, first)) >= np.minimum(*map(quality, other))
            children += [np.stack([q, p, o], axis=1)]
            children += [np.where(better[:, None], x, y) for x, y in zip(first, other, strict=True)]
            parents += [two, two, two]
        three = np.flatnonzero(count == 3)
        p, q, r = (mids[three, k] for k in range(3))
        for tri in ((a[three], p, r), (p, b[three], q), (r, q, c[three]), (p, q, r)):
            children.append(np.stack(tri, axis=1))
            parents.append(three)
        old_edges, old_middle, size = self.edges, self.middle, len(points)
        self.master = np.concatenate([self.master, top + heads])
        self.turns = np.concatenate([self.turns, turns])
        self.source = self.source[np.concatenate(parents)]
        self.points, self.tri = points, np.concatenate(children)
        self._table()
        self.middle = points[self.edges].mean(axis=1)
        whole = np.flatnonzero(~marks)
        pairs = np.concatenate([old_edges[whole], np.column_stack([old_edges[cut, 0], new[cut]]),
                                np.column_stack([old_edges[cut, 1], new[cut]])])  # fmt: skip
        known = np.concatenate([old_middle[whole], firsts, seconds])
        key = pairs.min(axis=1) * size + pairs.max(axis=1)
        self.middle[np.searchsorted(self.key, key)] = known

    def cut(self, start: int, direction: np.ndarray, reach: float) -> tuple[list, bool]:
        """Makes the line from the vertex ``start`` along ``direction``, up to ``reach``, chains
        of edges: the vertices close to it are moved onto it, the edges that it crosses split.
        The vertices of each of its segments in the body, from pore to pore, and whether the last
        one ends on the boundary."""
        d = direction
        n = np.array([-d[1], d[0]])
        origin = self.points[start].copy()

        def frame():
            v = self.points - origin
            return v @ d, v @ n

        along, off = frame()
        length = self.lengths()
        near = np.full(len(self.points), np.inf)
        for k in (0, 1):
            np.minimum.at(near, self.edges[:, k], length)
        ahead = (along > 0) & (along < reach + near)
        move = ~self.held() & (np.abs(off) < 0.22 * near) & ahead
        old = self.points.copy()
        self.points[move] -= off[move][:, None] * n
        for _ in range(20):  # those that would turn a triangle over stay where they were
            p = self.points[self.tri]
            u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
            area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
            bad = area < 0.1 * length[self.index].min(axis=1) ** 2
            back = np.zeros(len(self.points), dtype=bool)
            back[self.tri[bad].ravel()] = True
            back &= move
            if not back.any():
                break
            self.points[back] = old[back]
            move &= ~back
        moved = move[self.edges].any(axis=1)
        self.middle[moved] = self.points[self.edges[moved]].mean(axis=1)
        along, off = frame()
        on = move | (np.abs(off) < 0.1 * near) & ahead  # (those held: the line bends to them)
        on[start] = True
        off[on] = 0.0
        i, j = self.edges.T
        cross = (off[i] * off[j] < 0) & (self.boundary() | ~self.single())
        cross &= np.maximum(along[i], along[j]) > 0
        t = np.full(len(self.edges), 0.5)
        with np.errstate(divide="ignore", invalid="ignore"):
            t[cross] = (off[i] / (off[i] - off[j]))[cross]
        mid = (self.middle - origin) @ n
        for _ in range(4):  # on the parabolas
            shape = (1 - t) * (1 - 2 * t), 4 * t * (1 - t), t * (2 * t - 1)
            value = shape[0] * off[i] + shape[1] * mid + shape[2] * off[j]
            slope = (4 * t - 3) * off[i] + 4 * (1 - 2 * t) * mid + (4 * t - 1) * off[j]
            step = np.where(cross & (slope != 0), value / np.where(slope == 0, 1.0, slope), 0.0)
            t = np.clip(t - step, 1e-4, 1 - 1e-4)
        place = (1 - t) * along[i] + t * along[j]
        cross &= (place > 0) & (place < reach)
        self.split(cross, t)
        along, _ = frame()
        line = np.concatenate([np.flatnonzero(on), np.arange(len(on), len(self.points))])
        line = line[along[line] > 0]
        line = [start, *line[np.argsort(along[line])]]
        single = self.single()
        edge, cut = self.touched(self.boundary()), self.touched(single)
        segments, chain = [], [start]
        for a, b in pairwise(line):
            key = min(a, b) * len(self.points) + max(a, b)
            at = np.searchsorted(self.key, key)
            if at == len(self.key) or self.key[at] != key or single[at]:  # through a pore
                if len(chain) > 1 or not segments or not (edge[a] and edge[b]):
                    break
                chain = [b]
                continue
            if cut[b] and not edge[b]:  # the end of the cell
                break
            chain.append(b)
            if edge[b]:
                segments.append(np.array(chain))
                chain = [b]
        if len(chain) > 1:
            segments.append(np.array(chain))
        return segments, len(chain) == 1

    def _quality(self) -> np.ndarray:
        """1 for an equilateral triangle, 0 for a flat one, negative for one turned over."""
        p = self.points[self.tri]
        u, v, w = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0], p[:, 2] - p[:, 1]
        area = u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0]
        return 2 * math.sqrt(3) * area / (np.sum(u * u, axis=1) + np.sum(v * v, axis=1)
                                          + np.sum(w * w, axis=1))  # fmt: skip

    def relax(self, chains, ways, near, rounds: int = 12) -> None:
        """Moves the vertices ``near`` (a mask) towards the mean of their neighbours, those of the
        chains along their lines, where no triangle becomes worse than it may (0.4, or what it
        was), so that the elements around the tips of the cracks look alike."""
        free = near & ~self.held()
        lines = np.zeros((len(self.points), 2))
        for chain, way in zip(chains, ways, strict=True):
            free[chain[[0, -1]]] = False
            lines[chain] = way
        on = lines.any(axis=1)
        i, j = self.edges.T
        count = np.bincount(np.concatenate([i, j]), minlength=len(self.points))
        for _ in range(rounds):
            old, before = self.points.copy(), self._quality()
            total = np.zeros_like(old)
            np.add.at(total, i, old[j])
            np.add.at(total, j, old[i])
            step = 0.7 * (total / np.maximum(count, 1)[:, None] - old)
            step[on] = np.sum(step * lines, axis=1)[on, None] * lines[on]
            step[~free] = 0.0
            self.points = old + step
            for _ in range(10):
                bad = self._quality() < np.minimum(before, 0.4)
                if not bad.any():
                    break
                back = np.unique(self.tri[bad])
                self.points[back] = old[back]
            else:
                self.points = old
        moved = free[self.edges].any(axis=1)
        self.middle[moved] = self.points[self.edges[moved]].mean(axis=1)

    def unbend(self, least: float = 0.3, rounds: int = 8) -> None:
        """Halves the curvature of the edges of the triangles that it would turn over (their area
        elements below ``least`` times those of the straight triangle): thin ones, that a line
        leaves between it and a pore that it grazes."""
        straight = self.points[self.edges].mean(axis=1)
        bend = self.middle - straight
        bent = np.flatnonzero((np.abs(bend).max(axis=1) > 0)[self.index].any(axis=1))
        gradients = corner_gradients(self.points, self.tri[bent])
        points = np.vstack([TRI6_NODES, TRI_GAUSS])
        for k in range(rounds):
            ratio = jacobian_ratios(gradients, bend[self.index[bent]], points).min(axis=1)
            if not np.any(ratio < least):
                break
            edges = np.unique(self.index[bent[ratio < least]])
            edges = np.union1d(edges, self.partners()[edges])
            bend[edges] *= 0.5 if k < rounds - 1 else 0.0
        self.middle = straight + bend

    def sizes(self, chain: np.ndarray) -> np.ndarray:
        """The square root of the mean area of the triangles about each vertex of a chain."""
        p = self.points[self.tri]
        u, v = p[:, 1] - p[:, 0], p[:, 2] - p[:, 0]
        area = 0.5 * (u[:, 0] * v[:, 1] - u[:, 1] * v[:, 0])
        total, count = np.zeros(len(self.points)), np.zeros(len(self.points))
        np.add.at(total, self.tri.ravel(), np.repeat(area, 3))
        np.add.at(count, self.tri.ravel(), 1)
        return np.sqrt(total[chain] / count[chain])

    def opened(self, chains=()) -> tuple[TriMesh, np.ndarray, list]:
        """The six-node mesh whose nodes along the ``chains`` of vertices are doubled, the
        ``master`` of each of its nodes (the same for the images of a node of a periodic cell),
        and for each chain the nodes of its two lips: corner, middle, corner..., the last one
        common unless it is on the boundary."""
        from morphogen.kirigami.mesh import _duplicated

        n = len(self.points)
        links = np.concatenate([np.zeros((0, 2), dtype=int),
                                *(np.column_stack([c[:-1], c[1:]]) for c in chains)])  # fmt: skip
        nodes, tri, origin = _duplicated(self.points, self.tri, np.sort(links, axis=1))
        pairs = np.sort(tri[:, _EDGES], axis=2)
        key, index = np.unique(pairs[..., 0] * len(nodes) + pairs[..., 1], return_inverse=True)
        index = index.reshape(-1, 3)
        ends = np.column_stack([key // len(nodes), key % len(nodes)])
        old = np.sort(origin[ends], axis=1)
        old = np.searchsorted(self.key, old[:, 0] * n + old[:, 1])
        # the copies of a node: one, but on the chains
        doubled = np.zeros(n, dtype=bool)
        doubled[links.ravel()] = True
        master = np.where(doubled[origin], self.master.max() + 1 + np.arange(len(nodes)),
                          self.master[origin])  # fmt: skip
        heads = np.minimum(self.partners(), np.arange(len(self.edges)))[old]
        lip = np.isin(old, np.searchsorted(self.key, links.min(axis=1) * n + links.max(axis=1)))
        middle = np.where(lip, len(self.edges) + np.arange(len(old)), heads)
        m = self.mesh
        out = TriMesh(np.concatenate([nodes, self.middle[old]]),
                      np.hstack([tri, len(nodes) + index]), m.phase[self.source], m.lower, m.upper,
                      False, {}, None if m.cell is None else m.cell[self.source], m.orientations,
                      m.z, m.thickness)  # fmt: skip
        lips = []
        where = np.sort(self.tri[:, _EDGES], axis=2)
        where = where[..., 0] * n + where[..., 1]
        for chain in chains:
            side = np.zeros((2, 2 * len(chain) - 1), dtype=int)
            for k in range(len(chain) - 1):
                u, v = chain[k], chain[k + 1]
                a, d = self.points[u], self.points[v] - self.points[u]
                for element, e in np.argwhere(where == min(u, v) * n + max(u, v)):
                    centre = self.points[self.tri[element]].mean(axis=0) - a
                    # (against this edge, not the whole chain, which bends to the vertices held)
                    one = side[0 if d[0] * centre[1] - d[1] * centre[0] > 0 else 1]
                    corners = tri[element]
                    one[2 * k] = corners[origin[corners] == u][0]
                    one[2 * k + 1] = len(nodes) + index[element, e]
                    one[2 * k + 2] = corners[origin[corners] == v][0]
            lips.append(side)
        return out, np.concatenate([master, master.max() + 1 + middle]), lips


# --- the elastic body ---------------------------------------------------------------------------


#: The axis and the side of each side of the rectangle, by its name
_SIDES = {"left": (0, 0), "right": (0, 1), "bottom": (1, 0), "top": (1, 1)}


def _plane_moduli(table, plane: str) -> np.ndarray:
    """The stiffnesses of the plane (11, 22, 12) of the materials, from those of space."""
    c = np.asarray(table.matrices, dtype=float)
    inside, across = [0, 1, 5], [2, 3, 4]
    d = c[:, inside][:, :, inside]
    if plane == "stress":  # no stress across the plane
        b = c[:, inside][:, :, across]
        d = d - b @ np.linalg.solve(c[:, across][:, :, across], np.swapaxes(b, 1, 2))
    return d


class _Body:
    """The finite elements of a plane body: its stiffness matrix under its supports or its
    periodicity (with the macroscopic strain, unknown), and the loads."""

    def __init__(self, mesh: TriMesh, master: np.ndarray, materials, plane: str, loads: dict):
        self.mesh = mesh
        heads, self.master = np.unique(master, return_inverse=True)
        n_nodes = mesh.n_nodes
        nodes = sparse.csr_matrix((np.ones(n_nodes), (np.arange(n_nodes), self.master)),
                                  shape=(n_nodes, len(heads)))  # fmt: skip
        self.nodes = sparse.kron(nodes, sparse.identity(2), format="csr")
        table = material_table(mesh.phase, materials, "elastic", grains=mesh.cell,
                               orientations=mesh.orientations)  # fmt: skip
        self.moduli = _plane_moduli(table, plane)
        self.group = table.mat
        grads, weights = _gradients(mesh)
        m, q, n, _ = grads.shape
        b = np.zeros((m, q, 3, 2 * n))
        b[:, :, 0, 0::2], b[:, :, 1, 1::2] = grads[..., 0], grads[..., 1]
        b[:, :, 2, 0::2], b[:, :, 2, 1::2] = grads[..., 1], grads[..., 0]
        self.strain, self.weights = b, weights
        self.dofs = (mesh.elements[:, :, None] * 2 + np.arange(2)).reshape(m, 2 * n)
        size = 2 * mesh.n_nodes
        d = self.moduli[self.group]
        db = np.einsum("mab,mqbj,mq->mqaj", d, b, weights, optimize=True)
        k = np.einsum("mqai,mqaj->mij", b, db, optimize=True)
        rows, cols = np.repeat(self.dofs, 2 * n, axis=1).ravel(), np.tile(self.dofs, 2 * n).ravel()
        stiffness = sparse.csr_matrix((k.ravel(), (rows, cols)), shape=(size, size))
        self.periodic = loads["periodic"]
        if self.periodic:
            self._cell(stiffness, db, d, loads)
        else:
            self._specimen(stiffness, loads)
        #: What holds the loose parts of the body, if any (:data:`TRACE`)
        self.trace = TRACE * np.abs(self.matrix.diagonal())
        self.eased, self.by_force = False, loads["forces"] is not None

    def _cell(self, stiffness, db, d, loads) -> None:
        """The periodic fluctuations and the macroscopic strain, given or conjugate to the
        macroscopic stress."""
        size, t = stiffness.shape[0], self.nodes[:, 2:]  # (one node held)
        side = np.zeros((size, 3))
        np.add.at(side, self.dofs.ravel(), np.swapaxes(db.sum(axis=1), 1, 2).reshape(-1, 3))
        reduced, across = t.T @ stiffness @ t, t.T @ side
        if loads["strain"] is not None:
            strain = np.asarray(loads["strain"], dtype=float)
            self.matrix, self.load = reduced, -across @ strain
            self.reduction, self.macro = t, strain
        else:
            mean = np.einsum("mab,mq->ab", d, self.weights)
            self.matrix = sparse.bmat([[reduced, sparse.csr_matrix(across)],
                                       [sparse.csr_matrix(across.T), mean]])  # fmt: skip
            stress = np.asarray(loads["stress"], dtype=float) * self.mesh.box_area()
            self.load = np.concatenate([np.zeros(reduced.shape[0]), stress])
            self.reduction = sparse.hstack([t, sparse.csr_matrix((size, 3))]).tocsr()
            self.macro = None

    def _specimen(self, stiffness, loads) -> None:
        """The forces on the nodes or the uniform tractions of the sides, the supports or the
        rigid motions held."""
        mesh, size = self.mesh, stiffness.shape[0]
        load, fixed = np.zeros((mesh.n_nodes, 2)), np.zeros(size, dtype=bool)

        def nearest(point, name: str = "") -> int:
            away = np.linalg.norm(mesh.nodes - np.asarray(point, dtype=float), axis=1)
            if name and away.min() > 0.1 * mesh.size.max():
                raise ValueError(f"{name}: {tuple(map(float, point))} is not on the body (at "
                                 f"{away.min():.3g} from its nearest node)")  # fmt: skip
            return int(np.argmin(away))

        if loads["forces"] is not None:
            for point, force in loads["forces"]:
                load[nearest(point, "forces")] += np.asarray(force, dtype=float)
        else:
            s = np.asarray(loads["stress"], dtype=float)
            for axis, side in _SIDES.values():
                normal = (1.0 if side else -1.0) * np.eye(2)[axis]
                traction = np.array([s[0] * normal[0] + s[2] * normal[1],
                                     s[2] * normal[0] + s[1] * normal[1]])  # fmt: skip
                edges = mesh.side_edges(axis, side)
                length = np.linalg.norm(mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]], axis=1)
                for column, share in ((0, 1 / 6), (1, 1 / 6), (2, 2 / 3)):  # (Simpson)
                    np.add.at(load, edges[:, column], (share * length)[:, None] * traction)
            total, x = np.linalg.norm(load, axis=1).sum(), mesh.nodes - mesh.nodes.mean(axis=0)
            if total == 0 and s.any():
                raise ValueError("stress: the body does not reach the sides of its rectangle where "
                                 "this stress acts (forces and supports instead)")  # fmt: skip
            turn = float((x[:, 0] * load[:, 1] - x[:, 1] * load[:, 0]).sum())
            if max(np.abs(load.sum(axis=0)).max(), abs(turn) / mesh.size.max()) > 1e-6 * total:
                raise ValueError("stress: pores cross the loaded sides of the specimen, and the "
                                 "tractions left on them are not in balance (a periodic cell, or "
                                 "forces and supports)")  # fmt: skip
        supports = loads["supports"]
        if supports is None:  # the rigid motions
            corner = np.array([mesh.upper[0], mesh.lower[1]])
            a, b = nearest(mesh.lower), nearest(corner)
            fixed[[2 * a, 2 * a + 1, 2 * b + 1]] = True
        else:
            for place, axes in supports:
                side = isinstance(place, str)
                where = mesh.side_nodes(*_SIDES[place]) if side else nearest(place, "supports")
                for axis in axes:
                    fixed[2 * np.atleast_1d(where) + "xy".index(axis)] = True
        held = np.asarray(self.nodes.T @ fixed.astype(float)).ravel() > 0
        self.reduction = self.nodes[:, np.flatnonzero(~held)]
        self.matrix = self.reduction.T @ stiffness @ self.reduction
        self.load, self.macro = self.reduction.T @ load.ravel(), None

    def solve(self, right: np.ndarray) -> np.ndarray:
        matrix = (self.matrix + sparse.diags(self.trace)).tocsc()
        factor = splu(matrix, permc_spec="MMD_AT_PLUS_A", diag_pivot_thresh=0.0,
                      options={"SymmetricMode": True})  # fmt: skip
        return factor.solve(right)

    def slack(self, x: np.ndarray) -> float:
        """The share of the work of the load that the trace of stiffness does, ``x`` the unknowns
        of the body under it: next to none, some of it in a slender body, all of it where a part of
        the body on which the load pulls is loose."""
        return float((self.trace * x) @ x) / max(abs(float(self.load @ x)), 1e-300)

    def ease(self, x: np.ndarray) -> bool:
        """Makes the trace of stiffness ten thousand times smaller if it does too much of the work
        (:data:`SLACK`), once: whether the unknowns are to be solved again."""
        if self.eased or self.slack(x) <= SLACK:
            return False
        self.trace, self.eased = 1e-4 * self.trace, True
        return True

    def holds(self, x: np.ndarray) -> bool:
        """Whether the body holds its load, ``x`` its unknowns under it."""
        return self.slack(x) <= 0.5

    def stress_at_nodes(self, x: np.ndarray) -> np.ndarray:
        """The stresses (11, 22, 12) at the nodes, ``x`` the unknowns of the body: the mean of
        those of the elements about each, weighted by their areas."""
        u = self.reduction @ x
        strain = np.einsum("mqai,mi->mqa", self.strain, u[self.dofs], optimize=True)
        if self.periodic:
            strain = strain + (x[-3:] if self.macro is None else self.macro)
        stress = np.einsum("mab,mqb->mqa", self.moduli[self.group], strain)
        corners = self.mesh.elements[:, :3]
        if stress.shape[1] == 3:  # to the corners from the points (2/3, 1/6, 1/6), linearly
            out = 2 * stress - stress.sum(axis=1, keepdims=True) / 3
        else:
            out = np.repeat(stress, 3, axis=1)
        area = np.repeat(self.weights.sum(axis=1), 3)
        own, count = self.master[corners.ravel()], self.master.max() + 1
        total, share = np.zeros((count, 3)), np.zeros(count)
        np.add.at(total, own, area[:, None] * out.reshape(-1, 3))
        np.add.at(share, own, area)
        return (total / np.where(share > 0, share, 1.0)[:, None])[self.master]


def _loads(mesh: TriMesh, stress, strain, forces, supports) -> dict:
    """The unit load of a body, checked."""
    given = [name for name, value in (("stress", stress), ("strain", strain), ("forces", forces))
             if value is not None]  # fmt: skip
    if len(given) != 1:
        raise ValueError("the unit load: a stress, a strain (periodic cells) or forces, one of "
                         f"them, got {given or 'none'}")  # fmt: skip
    if strain is not None and not mesh.periodic:
        raise ValueError("strain: the macroscopic strain of a periodic cell")
    if supports is not None and forces is None:
        raise ValueError("supports: those of a specimen under forces")
    if forces is not None and supports is None:
        raise ValueError("forces: they need supports")
    for name, value in (("stress", stress), ("strain", strain)):
        if value is not None:
            value = np.asarray(value, dtype=float)
            if value.shape != (3,) or not np.all(np.isfinite(value)):
                raise ValueError(f"{name}: three components, xx, yy, xy")
    return {"stress": stress, "strain": strain, "forces": forces, "supports": supports,
            "periodic": forces is None and bool(mesh.periodic)}  # fmt: skip


def _worked(mesh: TriMesh, loads: dict) -> _Mesh:
    """The mesh of a body, a periodic cell or a specimen as its load says."""
    if loads["periodic"] and not _matched(mesh):
        raise ValueError("the sides of the periodic cell must match (a mesh made periodic)")
    return _Mesh(mesh, loads["periodic"])


def _matched(mesh: TriMesh) -> bool:
    """Whether the opposite sides of a cell have the same nodes, but where a pore lies against one
    of them: a node without its image is then in front of no element."""
    for axis, other in ((0, 1), (1, 0)):
        pairs, tol = mesh.periodic_pairs(axis), 1e3 * mesh.tolerance
        for side in (0, 1):
            alone = np.setdiff1d(mesh.side_nodes(axis, side), pairs[:, side])
            ends = mesh.nodes[mesh.side_edges(axis, 1 - side)[:, :2], other]
            at = mesh.nodes[alone, other][:, None]
            if np.any((at > ends.min(axis=1) + tol) & (at < ends.max(axis=1) - tol)):
                return False
    return True


def _solid(mesh: TriMesh, materials) -> tuple[TriMesh, dict]:
    """The mesh without its voids, and its materials."""
    if not isinstance(mesh, TriMesh):
        raise TypeError("a mesh of the plane (morphogen.mesh.triangles.TriMesh)")
    if isinstance(materials, Material):
        materials = dict.fromkeys(np.unique(mesh.phase).tolist(), materials)
    phases = [int(p) for p in np.unique(mesh.phase)]
    missing = [p for p in phases if p not in materials]
    if missing:
        raise ValueError(f"no material for phase(s) {missing}; phases present: {phases}")
    solid = [p for p in phases if not materials[p].inert("elastic")]
    if not solid:
        raise ValueError("no solid in the mesh")
    if len(solid) < len(phases):
        mesh = mesh.subset(solid)
    return mesh, {p: materials[p] for p in solid}


def _projected(forces: np.ndarray, x: np.ndarray) -> np.ndarray:
    """The traction (quadratic on each edge) whose consistent nodal forces are ``forces``, at the
    nodes ``x`` of a chain (corner, middle, corner...); if the last force is not known (the last
    node is not doubled), the traction there continues that of the two nodes before."""
    n = len(x)
    band = np.zeros((n, n))
    for k in range(0, n - 1, 2):
        h = x[k + 2] - x[k]
        band[k : k + 3, k : k + 3] += h / 30 * np.array([[4, 2, -1], [2, 16, 2], [-1, 2, 4]])
    if len(forces) < n:
        band[-1] = 0.0
        band[-1, -3:] = 1.0, -2.0, 1.0
        forces = np.append(forces, 0.0)
    return np.linalg.solve(band, forces)


def _period(mesh: TriMesh, ways: np.ndarray) -> float:
    """The longest path of a cell along the directions: a period of it, but for a trace."""
    with np.errstate(divide="ignore"):
        return (1 - REST) * float((np.asarray(mesh.size) / np.abs(ways)).min())


def body_path(mesh: TriMesh, materials, start, direction, *, stress=None, strain=None,
              forces=None, supports=None, plane: str = "strain", length: float | None = None,
              smallest: float | None = None, growth: float = GROWTH) -> CrackPath:  # fmt: skip
    """The path of a crack in a plane body, by finite elements (see the module).

    ``mesh``: a :class:`~morphogen.mesh.triangles.TriMesh`, periodic for a cell; ``materials``:
    those of its phases (or one for all; the voids are left out); ``start``: a point of its
    boundary (the vertex nearest to it is taken: a corner is met exactly), ``direction``: that of
    the crack, into the body; lists of them for cracks that appear together.

    The unit load: ``stress`` ``(xx, yy, xy)``, the macroscopic stress of a periodic cell, or the
    uniform tractions on the sides of the rectangle of a specimen; ``strain``, the macroscopic
    strain of a cell (engineering shear); or ``forces``, pairs ``(point, (fx, fy))`` (by unit
    thickness), with ``supports``, pairs ``(point or side, "x", "y" or "xy")``, the sides
    ``"left"``, ``"right"``, ``"bottom"``, ``"top"``; a point stands for the node nearest to it.
    ``plane``: ``"strain"`` or ``"stress"``.

    ``length``: the longest crack, through the pores that it meets (default: a period of a cell
    along the direction, a quarter of the smaller side of the rectangle of a specimen);
    ``smallest``: the size of the elements at its start, a tenth of the shortest crack that the
    criterion is to find at most (default: a thousandth of ``length``); ``growth``: that of the
    next ones over their distance to it. The energies, corrected for what the elements around the
    tips miss (:data:`TIP`), are within some 0.5 %."""
    mesh, materials = _solid(mesh, materials)
    if plane not in PLANES:
        raise ValueError(f"plane: one of {PLANES}, got {plane!r}")
    loads = _loads(mesh, stress, strain, forces, supports)
    starts = np.atleast_2d(np.asarray(start, dtype=float))
    ways = np.atleast_2d(np.asarray(direction, dtype=float))
    norms = np.linalg.norm(ways, axis=1)
    if starts.shape != ways.shape or starts.shape[1] != 2 or not np.all(norms > 0):
        raise ValueError("start, direction: a point of the plane and a vector for each crack")
    ways = ways / norms[:, None]
    longest = _period(mesh, ways) if loads["periodic"] else math.inf
    if length is None:
        length = longest if loads["periodic"] else 0.25 * float(mesh.size.min())
    length = min(float(length), longest)
    smallest = 1e-3 * length if smallest is None else float(smallest)
    _positive(length=length, smallest=smallest, growth=growth)
    if smallest > 0.2 * length:
        raise ValueError("smallest: the size of the first elements, a fifth of the length at most")
    work = _worked(mesh, loads)
    if loads["periodic"]:  # cut anew away from the paths, whose ends are near the cut: first small
        ends = np.concatenate([starts, starts + length * ways])  # elements there, not to be moved

        def about(at):
            gap = at[:, None] - ends
            gap = gap - work.size * np.round(gap / work.size)
            return 0.25 * REST * work.size.min() + SPREAD * np.linalg.norm(gap, axis=2).min(axis=1)

        work.refine(about)
        work.recut((starts + 0.5 * length * ways).mean(axis=0))

    def size(at):
        out = np.full(len(at), np.inf)
        for s, d in zip(starts, ways, strict=True):
            t = np.clip((at - s) @ d, 0.0, length)
            off = np.linalg.norm(at - s - t[:, None] * d, axis=1)
            out = np.minimum(out, np.maximum(smallest, growth * t) + SPREAD * off)
        return out

    def nearest(point) -> tuple[int, float]:
        edge = np.flatnonzero(work.touched(work.boundary()))
        if not len(edge):
            raise ValueError("start: the body has no boundary (no pore in the cell)")
        away = np.linalg.norm(work.points[edge] - point, axis=1)
        return int(edge[np.argmin(away)]), float(away.min())

    first = [nearest(s) for s in starts]  # the corners are met exactly
    work.refine(size)
    chains, owner = [], []
    for p, ((vertex, away), s, d) in enumerate(zip(first, starts, ways, strict=True)):
        if away > 1e-6 * float(mesh.size.max()):  # elsewhere, a vertex once refined
            vertex, away = nearest(s)
            if away > 2 * smallest:
                raise ValueError(f"start: {tuple(map(float, s))} is not on the boundary of the "
                                 f"body (at {away:.3g} from it)")  # fmt: skip
        segments, _ = work.cut(vertex, d, length)
        if not segments or len(segments[0]) < FEWEST + 1:
            raise ValueError(f"no path in the body from {tuple(map(float, s))} along "
                             f"{tuple(map(float, d))}")  # fmt: skip
        chains += segments
        owner += [p] * len(segments)
    work.relax(chains, ways[owner], size(work.points) < 0.25 * length)
    work.unbend()
    opened, master, lips = work.opened(chains)
    body = _Body(opened, master, materials, plane, loads)
    return _path(body, lips, chains, np.array(owner), work, ways)


def _path(body: _Body, lips, chains, owner, work: _Mesh, ways) -> CrackPath:
    """The stress along the paths, and the energies of the cracks of every length. ``chains``: the
    segments of the paths in the solid, ``lips`` their nodes on both sides, ``owner`` the path of
    each."""
    mesh, count = body.mesh, len(ways)
    edge = work.touched(work.boundary())
    origins = [mesh.nodes[lips[int(np.argmax(owner == p))][0, 0]] for p in range(count)]
    ended = [bool(edge[chain[-1]]) for chain in chains]
    advances, positions, offsets, opens, total = [], [], [], [], 0
    for c, side in enumerate(lips):
        x = (mesh.nodes[side[0]] - origins[owner[c]]) @ ways[owner[c]]
        positions.append(x)
        offsets.append(total)
        opens.append(len(x) if ended[c] else len(x) - 1)  # the nodes that open
        advances += [(x[2 * k + 2], c, k) for k in range((len(x) - 1) // 2)]
        total += opens[c]
    advances.sort()
    rows, cols, values = [], [], []
    for c, side in enumerate(lips):  # the openings: normal and along the path, node by node
        d = ways[owner[c]]
        for k in range(opens[c]):
            for m, axis in enumerate((np.array([-d[1], d[0]]), d)):
                for node, sign in ((side[0, k], 1.0), (side[1, k], -1.0)):
                    rows += [2 * node, 2 * node + 1]
                    cols += [2 * (offsets[c] + k) + m] * 2
                    values += [sign * axis[0], sign * axis[1]]
    pairs = sparse.csr_matrix((values, (rows, cols)), shape=(2 * mesh.n_nodes, 2 * total))
    right = (body.reduction.T @ pairs).toarray()
    while True:
        solved = body.solve(np.column_stack([right, body.load]))
        compliance, opening = right.T @ solved[:, :-1], right.T @ solved[:, -1]
        stiffness = linalg.inv(0.5 * (compliance + compliance.T))
        ties = stiffness @ opening
        closed = solved[:, -1] - solved[:, :-1] @ ties
        if not body.ease(closed):
            break
    if not body.holds(closed):
        raise ValueError("nothing holds the body under its unit load: its pores cut it in two, or "
                         "its supports are too few")  # fmt: skip
    # the cracks of every length: the openings in the order in which they are released
    order, ends = [], []
    for _, c, k in advances:
        nodes = [2 * k, 2 * k + 1] + ([2 * k + 2] if 2 * k + 2 == opens[c] - 1 else [])
        order += [2 * (offsets[c] + i) + m for i in nodes for m in (0, 1)]
        ends.append(len(order))
    whole = (0.5 * (stiffness + stiffness.T))[np.ix_(order, order)]
    lower = linalg.cholesky(whole, lower=True)
    y = linalg.solve_triangular(lower, ties[order], lower=True)
    energies = 0.5 * np.cumsum(y**2)[np.array(ends) - 1]
    n = len(advances)
    opened, shapes = np.full((n, total), np.nan), []
    for j, m in enumerate(ends):
        shapes.append(linalg.solve_triangular(lower[:m, :m], y[:m], lower=True, trans=1))
        opened[j, np.array(order[:m:2]) // 2] = shapes[j][::2]

    def parted(j) -> bool:
        """Whether the crack number ``j`` cuts the body in two: nothing holds it any more."""
        m, left = ends[j], ties[order]  # (the forces on what is not yet open)
        left[m:] -= whole[m:, :m] @ shapes[j]
        left[:m] = 0.0
        return not body.holds(solved[:, -1] - solved[:, order] @ left)

    if not body.holds(solved[:, -1]):
        first = bisect_left(range(n), True, key=parted)
        energies[first:], opened[first:] = np.inf, np.inf
    phase_of, stresses, sizes = [], [], []
    for c, chain in enumerate(chains):
        forces = ties[2 * offsets[c] : 2 * (offsets[c] + opens[c]) : 2]
        stresses.append(_projected(forces, positions[c]))
        phase_of.append(_phases_along(work, chain))
        sizes.append(np.where(edge[chain], 0.0, work.sizes(chain)))  # (no tip in a pore)
    phases = tuple(sorted({p for found in phase_of for p in found}, key=_order))
    crossed, pull = np.zeros((n, count, len(phases))), np.zeros((n, count))
    least, length = np.full((n, len(phases)), np.inf), np.zeros(n)
    missed, held = np.zeros((n, count)), np.zeros((n, count), dtype=int)
    for j, (tip, c, k) in enumerate(advances):
        for table in (crossed, pull, least, missed, held):
            table[j] = table[max(j - 1, 0)]
        h, s = positions[c][2 * k + 2] - positions[c][2 * k], stresses[c][2 * k : 2 * k + 3]
        p, q = owner[c], phases.index(phase_of[c][k])
        crossed[j, p, q] += h
        pull[j, p] += h * (s[0] + 4 * s[1] + s[2]) / 6
        least[j, q] = min(least[j, q], s.min())
        missed[j, p] = sizes[c][k + 1]
        held[j, p] += 1
        length[j] = tip
    # the lengths at which every crack has its elements
    last = [j for j in range(n) if (j == n - 1 or length[j + 1] > length[j] * (1 + 1e-9))
            and np.all(held[j] >= FEWEST)]  # fmt: skip
    energies = energies[last]
    some = np.isfinite(energies)  # (the cracks before the one that cuts the body in two)
    if some.sum() < 3:
        raise ValueError("the path is too short for its first elements: a longer one, or smaller "
                         "elements")  # fmt: skip
    # what the elements at the tips miss (near a pore, the last ligament may hold nothing)
    spent = crossed[last].sum(axis=(1, 2))[some]
    grown, slope = np.diff(energies[some]), np.gradient(energies[some], spent)
    slope[1:] = np.minimum(slope[1:], 1.5 * grown / np.diff(spent))
    bound = np.maximum(0.5 * np.append(grown, grown[-1]), 0.0)
    more = TIP * missed[last].sum(axis=1)[some] * slope / count
    energies[some] += np.clip(more, 0.0, bound)
    main = int(owner[np.argmax([abs(s[0]) for s in stresses])])
    mine = [c for c in range(len(chains)) if owner[c] == main]
    pores = {float(positions[c][-1]) for c in range(len(chains)) if ended[c]}
    moduli = body.moduli[body.group[0]]
    return CrackPath(
        length[last], energies, crossed[last], least[last], pull[last],
        float(stresses[mine[0]][0]), phases, float(1 / np.linalg.inv(moduli)[0, 0]),
        np.concatenate([positions[c] for c in mine]), np.concatenate([stresses[c] for c in mine]),
        tuple(map(float, origins[main])), tuple(map(float, ways[main])), opened[last],
        tuple(sorted(pores)), phases.index(phase_of[mine[0]][0]), body.by_force,
    )  # fmt: skip


def _order(phase) -> tuple:
    """The rank of the phases of a path: their numbers, then the pairs of the interfaces."""
    return phase if isinstance(phase, tuple) else (-1, phase)


def _phases_along(work: _Mesh, chain: np.ndarray) -> list:
    """The phase about each edge of a chain, or the pair of those that it separates."""
    a, b = np.minimum(chain[:-1], chain[1:]), np.maximum(chain[:-1], chain[1:])
    edges = np.searchsorted(work.key, a * len(work.points) + b)
    return [int(p) if p == q else (int(p), int(q)) for p, q in _phase_pairs(work)[edges]]


def _phase_pairs(work: _Mesh) -> np.ndarray:
    """The phases on both sides of each edge, the lesser first (one phase, twice, but on the
    interfaces)."""
    phase = np.repeat(work.mesh.phase[work.source].astype(int), 3)
    low, high = np.full(len(work.edges), phase.max()), np.full(len(work.edges), phase.min())
    np.minimum.at(low, work.index.ravel(), phase)
    np.maximum.at(high, work.index.ravel(), phase)
    return np.column_stack([low, high])
