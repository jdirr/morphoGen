"""The lines along which the first crack of a body may run, ranked by what the uncracked body tells.

The energies of the cracks along one line cost a computation by finite elements
(:mod:`morphogen.fracture.onset_body`), and a porous cell has hundreds of lines: from each place
where its stress peaks, in each direction. Around large pores the most stressed place decides. Pores
finer than the length ``E' toughness / strength^2`` of the material share a crack that cuts through
several ligaments, and the line counts more than its first point: two directions from the same
place, 5 degrees apart, may differ by 40 % in their loads. :class:`CrackLines` estimates the load of
the coupled criterion (:mod:`morphogen.fracture.onset`) along every line, for a hundredth of the
cost of its finite elements:

* **strength**: the traction of the uncracked body on the line, that of its finite elements,
  triangle after triangle;
* **energy**: that of a crack in the body homogenized, from the back of its first pore to its tip,
  of the length ``l + D``, in a medium of period ``p`` where it leaves a ligament ``g`` between
  itself (with the pores that it met) and its nearest image::

      W = pi / 4 (p t)^2 / E [c(l + D) - c(D)] (1 + p / 10 g),
      c(x) = (x/p)^2 (1 + 0.55 (x/p)^2 + 0.75 (x/p)^8),

  ``t`` the macroscopic traction on the line, ``E`` the modulus of the cell across it (a third at
  least of its modulus under its own load: the pores may cut the cell into strips that bear this
  load and have next to no stiffness across them). A crack that comes back to the image of its own
  pore (``g = 0``) releases as much as is asked: it cuts the cell through. A crack shorter than a
  third of its pore releases what it would at a straight edge under the traction that it finds. In a
  specimen there is no image, ``c(x) = (x/p)^2``, and ``t`` is the mean traction about the crack,
  away from its pore.

The numbers of ``c`` were fitted to the finite elements of 1248 lines in four cells of 9 to 16
circular pores (20 %), whose energies are for most of them between a half and three times these. The
estimate only chooses the lines that are worth the finite elements: these give the loads
(:class:`~morphogen.fracture.onset_search.CrackOnsetProblem`, and how good the choice is).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import breadth_first_order, connected_components

from morphogen.fracture.onset_body import (
    _EDGES,
    _Body,
    _loads,
    _period,
    _plane_moduli,
    _worked,
)
from morphogen.homogenization.materials import material_table
from morphogen.mesh.triangles import TriMesh

#: ``K / (sigma sqrt(pi l))`` of a short crack at a straight edge
_EDGE_CRACK = 1.1215
#: The points kept on the edge of a pore, and on a line, to measure the ligaments between them
_ROUND, _ALONG = 20, 48
#: The pieces of the first triangle of a line, each half the next one, for the shorter cracks
_FIRST = 5


def _turned_by(way, degrees: float) -> np.ndarray:
    """A direction of the plane turned by an angle."""
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([c * way[0] - s * way[1], s * way[0] + c * way[1]])


class _BodyState:
    """A body before any crack: its elements and the stresses at their nodes under the unit load;
    ``size(centroids)``: the size to which its elements are refined."""

    def __init__(self, mesh: TriMesh, materials, plane: str, loads: dict, size=None):
        self.materials, self.plane, self.loads = materials, plane, loads
        self.work = _worked(mesh, loads)
        if size is not None:
            self.work.refine(size)
        self.mesh, self.master, _ = self.work.opened()
        self.body = _Body(self.mesh, self.master, materials, plane, loads)
        x = self.body.solve(self.body.load)
        #: Whether anything holds the body: its pores may cut it in two
        self.held = self.body.holds(x)
        self.stress = self.body.stress_at_nodes(x)

    def macroscopic(self) -> tuple[np.ndarray, np.ndarray]:
        """The macroscopic stress of a periodic cell under its unit load, and its compliance."""
        body = self.body
        if self.loads["strain"] is not None:
            loads = _loads(self.work.mesh, (1.0, 0.0, 0.0), None, None, None)
            body = _Body(self.mesh, self.master, self.materials, self.plane, loads)
        right = np.zeros((len(body.load), 3))
        right[-3:] = self.work.mesh.box_area() * np.eye(3)
        compliance = body.solve(right)[-3:]
        if self.loads["strain"] is not None:
            strain = np.asarray(self.loads["strain"], dtype=float)
            return np.linalg.solve(compliance, strain), compliance
        return np.asarray(self.loads["stress"], dtype=float), compliance


@dataclass(frozen=True)
class _Line:
    """What a line meets: the ``length`` of the cracks that end at the sides of its triangles; the
    solid that they cut in each phase (``crossed``), the integral of the normal traction (``pull``)
    and its least value in each phase (``least``); the ``energy`` that they release."""

    length: np.ndarray
    crossed: np.ndarray
    pull: np.ndarray
    least: np.ndarray
    energy: np.ndarray


class CrackLines:
    """The lines from the ``starts`` of a body (pairs of a point and a direction), turned by the
    ``angles`` (degrees), up to ``length`` (default: a period of a cell); ``state``: the body before
    any crack."""

    def __init__(self, state: _BodyState, starts, angles, length: float | None = None):
        self.state = state
        work = state.work
        self.corners = work.points[work.tri]
        self.centres = self.corners.mean(axis=1)
        self.radii = np.linalg.norm(self.corners - self.centres[:, None], axis=2).max(axis=1)
        self.stress = state.stress[state.mesh.elements[:, :3]]
        phases = work.mesh.phase[work.source]
        self.phases, self.column = np.unique(phases, return_inverse=True)
        table = material_table(phases, state.materials, "elastic")
        moduli = _plane_moduli(table, state.plane)[table.mat]
        #: The modulus of the solid, in the mean over it
        area = 0.5 * np.abs(np.linalg.det(self.corners[:, 1:] - self.corners[:, :1]))
        self.modulus = float(area @ (1 / np.linalg.inv(moduli)[:, 0, 0]) / area.sum())
        self.periodic = bool(state.loads["periodic"])
        self.size = np.asarray(work.size, dtype=float)
        if self.periodic:
            self.macro, self.compliance = s, c = state.macroscopic()
            #: The modulus of the cell under its own load
            self.along = float(s @ s) / max(float(s @ c @ s), 1e-300)
        self._pores()
        self.lines = {}
        for k, (at, way) in enumerate(starts):
            for degrees in angles:
                turned = _turned_by(way, degrees)
                reach = math.inf if length is None else float(length)
                if self.periodic:
                    reach = min(reach, _period(work.mesh, turned[None]))
                line = self._line(np.asarray(at, dtype=float), turned, reach)
                if line is not None:
                    self.lines[k, float(degrees)] = line

    def loads(self, strength, toughness, size: float = 1.0, stress: str = "mean") -> dict:
        """The estimate of the load of each line (the number of its start, its angle) for the body
        ``size`` times as large; the options as for
        :meth:`~morphogen.fracture.onset_search.CrackOnsetProblem.first`."""
        limit, cost = (np.array([float(v[int(p)] if isinstance(v, Mapping) else v)
                                 for p in self.phases]) for v in (strength, toughness))  # fmt: skip
        out = {}
        for key, line in self.lines.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                if stress == "point":
                    ask = np.where(line.least > 0, limit / line.least, np.inf)
                    ask = np.where(line.crossed > 0, ask, 0.0).max(axis=1)
                else:
                    ask = np.where(line.pull > 0, line.crossed @ limit / line.pull, np.inf)
                supply = np.where(line.energy > 0, line.crossed @ cost / line.energy, np.inf)
            out[key] = float(np.maximum(ask, np.sqrt(supply / size)).min())
        return out

    # -- the pores --

    def _pores(self) -> None:
        """The edge of each pore: some points of it, in one piece whatever the cut of the cell, and
        for each edge of the mesh the pore on which it lies and where it stands in that piece."""
        work = self.state.work
        n = len(work.points)
        edges = np.flatnonzero(work.boundary())
        ends = work.edges[edges]
        own = work.master[ends]
        count = int(work.master.max()) + 1
        graph = coo_matrix((np.ones(len(edges)), (own[:, 0], own[:, 1])), shape=(count, count))
        _, label = connected_components(graph, directed=False)
        graph = graph.tocsr()
        self.pore = np.full(len(work.edges), -1)
        self.moved = np.zeros((len(work.edges), 2))
        self.edge_of = np.full(n, -1)  # a boundary edge about each vertex
        self.edge_of[ends[:, 0]] = self.edge_of[ends[:, 1]] = edges
        step = work.points[ends[:, 1]] - work.points[ends[:, 0]]
        between = {}
        for (a, b), d in zip(own.tolist(), step, strict=True):
            between[a, b], between[b, a] = d, -d
        at = np.zeros((count, 2))
        self.rounds, self.outer = [], []
        side = np.zeros(n, dtype=bool)
        if not self.periodic:
            low, high = work.points.min(axis=0), work.points.max(axis=0)
            side = np.any(np.isclose(work.points, low) | np.isclose(work.points, high), axis=1)
        for name in np.unique(label[own[:, 0]]):
            mine = np.flatnonzero(label[own[:, 0]] == name)
            root = own[mine[0], 0]
            order, before = breadth_first_order(graph, root, directed=False)
            at[root] = work.points[ends[mine[0], 0]]
            for v in order[1:]:
                at[v] = at[before[v]] + between[before[v], v]
            self.pore[edges[mine]] = len(self.rounds)
            self.moved[edges[mine]] = work.points[ends[mine, 0]] - at[own[mine, 0]]
            self.rounds.append(at[order[:: max(1, math.ceil(len(order) / _ROUND))]])
            self.outer.append(bool(side[ends[mine]].any()))

    # -- a line --

    def _line(self, at: np.ndarray, way: np.ndarray, reach: float) -> _Line | None:
        """What the line from the point ``at`` along ``way`` meets up to ``reach``, None if it
        leaves the body at once."""
        work, normal = self.state.work, np.array([-way[1], way[0]])
        off, along = (self.centres - at) @ normal, (self.centres - at) @ way
        middle, half = work.points.mean(axis=0), 0.6 * float(np.linalg.norm(self.size))
        i, j = _EDGES.T
        found = []
        for turn in np.ndindex(5, 5) if self.periodic else ((2, 2),):
            shift = (np.array(turn) - 2.0) * self.size
            far = middle + shift - at
            if abs(far @ normal) > half or not -half < far @ way < reach + half:
                continue  # (an image of the cell that it does not go through)
            o, a = off + shift @ normal, along + shift @ way
            near = np.flatnonzero((np.abs(o) < self.radii) & (a > -self.radii)
                                  & (a < reach + self.radii))  # fmt: skip
            x = self.corners[near] + shift - at
            o, a = x @ normal, x @ way
            o = np.where(np.abs(o) < 1e-10 * half, 1e-10 * half, o)  # (beside the vertices)
            met = np.flatnonzero((o.min(axis=1) < 0) & (o.max(axis=1) > 0))
            near, oi, oj = near[met], o[met][:, i], o[met][:, j]
            cut = oi * oj < 0  # (two sides of each triangle)
            share = np.where(cut, oi / np.where(cut, oi - oj, 1.0), 0.0)
            place = a[met][:, i] + share * (a[met][:, j] - a[met][:, i])
            s = self.stress[near]
            s = s[:, i] + share[..., None] * (s[:, j] - s[:, i])
            first = np.where(cut, place, np.inf).argmin(axis=1)
            last = np.where(cut, place, -np.inf).argmax(axis=1)
            row = np.arange(len(near))
            found.append((place[row, first], place[row, last], s[row, first], s[row, last],
                          self.column[near], work.index[near, last],
                          np.tile(shift, (len(near), 1))))  # fmt: skip
        if not found:
            return None
        met = [np.concatenate(v) for v in zip(*found, strict=True)]
        keep = np.flatnonzero((met[1] > 1e-9 * reach) & (met[0] < reach))
        keep = keep[np.argsort(met[0][keep])]
        enter, leave, s0, s1, column, edge, shift = (v[keep] for v in met)
        if not len(enter) or enter[0] > 0.02 * reach:
            return None
        pores = [(float(leave[k]), int(self.pore[edge[k]]), shift[k] + self.moved[edge[k]])
                 for k in np.flatnonzero((self.pore[edge] >= 0) & (leave < reach))]  # fmt: skip
        voigt = np.array([[normal[0], 0.0, normal[1]], [0.0, normal[1], normal[0]]])
        t0, t1 = s0 @ voigt.T, s1 @ voigt.T  # the tractions at both ends of each chord
        # the first one in pieces, for the cracks that are shorter than it
        begin, length = np.maximum(enter, 0.0), np.minimum(leave, reach)
        ends = length[0] * 2.0 ** np.arange(-_FIRST, 1)
        share = ((ends - enter[0]) / (leave[0] - enter[0]))[:, None]
        inner = t0[0] + share * (t1[0] - t0[0])
        begin = np.concatenate([[0.0], ends[:-1], begin[1:]])
        length = np.concatenate([ends, length[1:]])
        t0 = np.concatenate([t0[:1], inner[:-1], t0[1:]])
        t1 = np.concatenate([inner, t1[1:]])
        column = np.concatenate([np.full(_FIRST, column[0]), column])
        row, step = np.arange(len(length)), length - begin
        crossed = np.zeros((len(step), len(self.phases)))
        crossed[row, column] = step
        least = np.full_like(crossed, np.inf)
        least[row, column] = np.minimum(t0 @ normal, t1 @ normal)
        force = np.cumsum(0.5 * step[:, None] * (t0 + t1), axis=0)
        energy = self._energy(at, way, normal, length, force, pores)
        return _Line(length, np.cumsum(crossed, axis=0), force @ normal,
                     np.minimum.accumulate(least, axis=0), energy)  # fmt: skip

    def _energy(self, at, way, normal, length, force, pores) -> np.ndarray:
        """The energy released by the cracks of each ``length`` (see the module)."""
        work = self.state.work
        vertex = int(np.argmin(np.where(self.edge_of >= 0,
                                        self._away(work.points - at), np.inf)))  # fmt: skip
        edge = self.edge_of[vertex]
        mine = self.pore[edge]
        image = at - work.points[vertex]
        image = image if not self.periodic else self.size * np.round(image / self.size)
        origin = self.rounds[mine] + self.moved[edge] + image
        behind = max(0.0, -float(((origin - at) @ way).min()))
        rate = np.append(0.0, np.maximum(force @ normal, 0.0) ** 2 / length)
        local = 0.5 * np.diff(length, prepend=0.0) * (rate[1:] + rate[:-1])
        local = _EDGE_CRACK**2 * math.pi / self.modulus * np.cumsum(local)
        if not self.periodic:  # (the traction about the crack, but near its pore)
            x, y = np.append(0.0, length), np.vstack([np.zeros(2), force])
            end = np.minimum(length + behind, length[-1])
            begin = np.minimum(np.minimum(length, behind), 0.5 * end)
            pull = np.column_stack([np.interp(end, x, v) - np.interp(begin, x, v) for v in y.T])
            pull /= (end - begin)[:, None]
            factor = 2 * _EDGE_CRACK**2 if self.outer[mine] else 1.0
            long = factor * math.pi / 4 * (pull**2).sum(axis=1) / self.modulus
            long = long * ((length + behind) ** 2 - behind**2)
            opened = pull @ normal > 0
        else:
            s = self.macro
            traction = np.array([s[0] * normal[0] + s[2] * normal[1],
                                 s[2] * normal[0] + s[1] * normal[1]])  # fmt: skip
            voigt = np.array([normal[0] ** 2, normal[1] ** 2, normal[0] * normal[1]])
            modulus = 1.0 / float(voigt @ self.compliance @ voigt)
            modulus = max(modulus, self.along / 3)  # (pores that cut the cell along the load)
            turns = np.array([t for t in np.ndindex(3, 3) if t != (1, 1)]) - 1.0
            turns = turns * self.size
            periods = np.linalg.norm(turns, axis=1)
            period = float(periods[np.argmax(turns @ way / periods)])

            def grown(x):
                x = x / period
                return x**2 * (1 + 0.55 * x**2 + 0.75 * x**8)

            left = self._ligament(at, way, length, origin, pores)
            long = (math.pi / 4 * period**2 * float(traction @ traction) / modulus
                    * (grown(length + behind) - grown(behind))
                    * (1 + period / (10 * np.maximum(left, 1e-9 * period))))  # fmt: skip
            opened = np.full(len(length), float(traction @ normal) > 0)
        short = length < 0.3 * behind
        return np.where(opened, np.where(short, np.minimum(local, long), long), local)

    def _away(self, gap: np.ndarray) -> np.ndarray:
        if self.periodic:
            gap = gap - self.size * np.round(gap / self.size)
        return np.linalg.norm(gap, axis=1)

    def _ligament(self, at, way, length, origin, pores) -> np.ndarray:
        """The least distance between a crack of each ``length``, with the pores that it met, and
        its images."""
        along = np.linspace(0.0, length[-1], _ALONG)
        points, since = [origin, at + along[:, None] * way], [np.zeros(len(origin)), along]
        for reached, k, shift in pores:
            points.append(self.rounds[k] + shift)
            since.append(np.full(len(self.rounds[k]), reached))
        points, since = np.concatenate(points), np.concatenate(since)
        both = np.maximum(since[:, None], since[None])
        rank = np.searchsorted(length, both.ravel() - 1e-9 * length[-1])
        rank = np.minimum(rank, len(length) - 1)
        least = np.full(len(length), np.inf)
        for turn in ((1, 0), (0, 1), (1, 1), (1, -1)):
            gap = points[:, None] - points[None] - np.array(turn) * self.size
            np.minimum.at(least, rank, np.hypot(gap[..., 0], gap[..., 1]).ravel())
        return np.minimum.accumulate(least)
