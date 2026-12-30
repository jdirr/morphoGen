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
  triangle after triangle; at a sharp corner, where it has no limit, ``x^(lambda - 1)`` over the
  first of them (``lambda`` that of the notch of its opening: :mod:`~morphogen.fracture.onset`);
* **energy**: that of a crack in the body homogenized, from the back of its first pore to its tip,
  of the length ``l + D``, in a medium of period ``p`` where it leaves a ligament ``g`` between
  itself (with the pores that it met) and its nearest image::

      W = pi / 4 (p t)^2 / E [c(l + D) - c(D)] (1 + p / 10 g),
      c(x) = (x/p)^2 (1 + 0.55 (x/p)^2 + 0.75 (x/p)^8),

  ``t`` the macroscopic traction on the line, ``E`` the modulus of the cell across it (a third at
  least of its modulus under its own load: the pores may cut the cell into strips that bear this
  load and have next to no stiffness across them). A crack that comes back to the image of its own
  pore (``g = 0``) releases as much as is asked: it cuts the cell through. Until it is a quarter of
  its pore long, a crack releases what it would at a straight edge, or at the sharp corner where it
  starts, under the traction that it finds; or, if this is more, across a strip as wide as the
  ligament before the next pore, ``w``, under the force ``N`` and the moment ``M`` that it bears::

      K = sqrt(pi l) (N F_n + 6 M / w F_b) / w,    b = pi l / 2 w,
      F_n = 1.1215 sqrt(tan b / b),    F_b = sqrt(tan b / b) (0.923 + 0.199 (1 - sin b)^4) / cos b

  (the force on a ligament that may not turn, the moment on one that turns freely: Tada, Paris &
  Irwin 2000), until it releases what the crack that has broken this ligament does. In a specimen
  there is no image, ``c(x) = (x/p)^2``, and ``t`` is the mean traction about the crack, away from
  its pore.

The numbers of ``c`` were fitted to the finite elements of 1248 lines in four cells of 9 to 16
circular pores (20 %), whose energies are for most of them between a half and three times these. The
estimate only chooses the lines that are worth the finite elements: these give the loads
(:class:`~morphogen.fracture.onset_search.CrackOnsetProblem`, and how good the choice is).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import cached_property

import numpy as np

from morphogen.fracture.bending import notch_exponent
from morphogen.fracture.onset import _by_phase, notch_factor
from morphogen.fracture.onset_body import (
    _EDGES,
    _Body,
    _loads,
    _period,
    _phase_pairs,
    _plane_moduli,
    _worked,
)
from morphogen.homogenization.materials import material_table
from morphogen.mesh.triangles import TriMesh

#: ``K / (sigma sqrt(pi l))`` of a short crack at a straight edge
_EDGE_CRACK = 1.1215
#: The angle by which the edge of a body turns into its material at a sharp corner, at least, in
#: degrees: less at the vertices of a circle of ten edges
CORNER = 40.0
#: The points kept on the edge of a pore, and on a line, to measure the ligaments between them
_ROUND, _ALONG = 20, 48
#: The first pieces of a line, each half the next one, for the cracks shorter than the triangles:
#: their number, and the distance that they cover in units of the longest edge at its start; and
#: from a sharp corner, where the stress has no limit, and is taken at this distance
_FIRST, _DEEP = (5, 0.3), (25, 2.0)


def _spread(points: np.ndarray, count: int) -> np.ndarray:
    """Some of the points of a closed line, ``count`` at most, at even distances along it."""
    gone, whole = _gone(points)
    wanted = np.linspace(0.0, whole, count, endpoint=False)
    return points[np.unique(np.abs(gone[:, None] - wanted).argmin(axis=0))]


def _gone(points: np.ndarray) -> tuple[np.ndarray, float]:
    """How far each point of a closed line is from the first one along it, and its length."""
    step = np.linalg.norm(np.diff(points, axis=0, append=points[:1]), axis=1)
    return np.cumsum(step) - step, float(step.sum())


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
        if self.body.ease(x):
            x = self.body.solve(self.body.load)
        #: Whether anything holds the body (its pores may cut it in two)
        self.held = self.body.holds(x)
        self.stress = self.body.stress_at_nodes(x)
        self._corners()

    def _corners(self) -> None:
        """The edges of the body and its corners: ``edges``, the pairs of nodes, the material on
        their left; for each node on them ``turn``, the angle in degrees by which the edge turns
        there into the material (90 at a corner of a square pore, 180 at the tip of a slit, negative
        at the corners of the material, 0 elsewhere), and ``inwards``, the unit vector into the
        middle of the material."""
        work, master = self.work, self.master
        element, k = np.nonzero(work.boundary()[work.index])
        self.edges = self.mesh.elements[element[:, None], _EDGES[k]]
        a, b = self.mesh.nodes[self.edges[:, 0]], self.mesh.nodes[self.edges[:, 1]]
        middle = work.middle[work.index[element, k]]
        count = int(master.max()) + 1
        ways, met = np.zeros((2, count, 2)), np.zeros((2, count), dtype=int)
        inwards = np.zeros((count, 2))
        for c, way in enumerate((4 * middle - 3 * a - b, 3 * b + a - 4 * middle)):  # (parabolas)
            way = way / np.linalg.norm(way, axis=1)[:, None]
            own = master[self.edges[:, c]]
            np.add.at(ways[c], own, way)
            np.add.at(met[c], own, 1)
            np.add.at(inwards, own, np.column_stack([-way[:, 1], way[:, 0]]))
        after, before = ways
        cross = before[:, 0] * after[:, 1] - before[:, 1] * after[:, 0]
        turn = -np.degrees(np.arctan2(cross, np.sum(before * after, axis=1)))
        turn[np.abs(turn) > 179] = 180.0
        turn[np.any(met != 1, axis=0)] = 0.0  # (inside, or where two pores touch)
        slit = turn == 180  # (the normals of its lips cancel)
        inwards[slit] = before[slit]
        inwards /= np.maximum(np.linalg.norm(inwards, axis=1), 1e-300)[:, None]
        self.turn, self.inwards = turn[master], inwards[master]

    @cached_property
    def pores(self) -> tuple[np.ndarray, np.ndarray, list]:
        """The edge of each pore (and the outside of a specimen) in one piece, whatever the cut of
        the cell: for each master of the vertices the number of its pore (-1 inside) and its place
        in that piece; for each pore its masters, in the order of a walk along it."""
        work = self.work
        ends = work.edges[work.boundary()]
        own, step = work.master[ends], work.points[ends[:, 1]] - work.points[ends[:, 0]]
        beside: dict = {}
        for (a, b), d in zip(own.tolist(), step, strict=True):
            beside.setdefault(a, {})[b] = d
            beside.setdefault(b, {})[a] = -d
        count = int(work.master.max()) + 1
        pore, place, walks = np.full(count, -1), np.zeros((count, 2)), []
        for root, at in zip(own[:, 0].tolist(), work.points[ends[:, 0]], strict=True):
            walk, ahead = [], [(root, at)]
            while ahead:  # (depth first: around the pore, and not both ways at a time)
                vertex, at = ahead.pop()
                if pore[vertex] < 0:
                    pore[vertex], place[vertex] = len(walks), at
                    walk.append(vertex)
                    ahead += [(other, at + d) for other, d in beside[vertex].items()]
            if walk:
                walks.append(np.array(walk))
        return pore, place, walks

    def away(self, gap: np.ndarray) -> np.ndarray:
        """The lengths of some vectors, between the nearest images of their ends in a cell."""
        if self.loads["periodic"]:
            gap = gap - self.work.size * np.round(gap / self.work.size)
        return np.linalg.norm(gap, axis=-1)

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
    and its least value in each phase (``least``); the ``energy`` that they release; how far the
    first pore ahead is (``wide``)."""

    length: np.ndarray
    crossed: np.ndarray
    pull: np.ndarray
    least: np.ndarray
    energy: np.ndarray
    wide: float


def _strip(length: np.ndarray, force: np.ndarray, wide: float) -> np.ndarray:
    """``K^2`` of the edge cracks of each ``length`` across a strip of the width ``wide``, from the
    normal ``force`` on the first ``length`` of its section, whole (see the module)."""
    x, f = np.append(0.0, length), np.append(0.0, force)
    mean = f[-1] / wide
    bent = 6 * (float((0.5 * np.diff(x) * (f[1:] + f[:-1])).sum()) / wide - 0.5 * f[-1]) / wide
    b = 0.5 * math.pi * np.minimum(length / wide, 0.995)
    shape = np.sqrt(np.tan(b) / b)
    turned = (0.923 + 0.199 * (1 - np.sin(b)) ** 4) / np.cos(b)
    return math.pi * length * np.maximum(shape * (_EDGE_CRACK * mean + turned * bent), 0.0) ** 2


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
        known, self.column = np.unique(phases, return_inverse=True)
        pairs = _phase_pairs(work)  # (the interfaces that a line may follow)
        between, which = np.unique(pairs[pairs[:, 0] != pairs[:, 1]], axis=0, return_inverse=True)
        #: The phases that the lines cross, and the pairs of them whose interface they follow
        self.phases = [int(p) for p in known] + [tuple(map(int, pair)) for pair in between]
        self.joint = np.full(len(work.edges), -1)
        self.joint[pairs[:, 0] != pairs[:, 1]] = len(known) + which.ravel()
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
        #: The starts of the lines, first those given, and for each the one from which it was slid
        self.starts = list(starts)
        self.places = list(range(len(self.starts)))
        self.length = length
        self.lines, self._none, self._corners = {}, set(), {}
        for k in range(len(self.starts)):
            for degrees in angles:
                self.add(k, degrees)

    def add(self, start: int, degrees: float) -> None:
        """The line from the start number ``start``, turned by ``degrees``, one more to rank."""
        key = (int(start), float(degrees))
        if key in self.lines or key in self._none:
            return
        at, way = self.starts[key[0]]
        turned = _turned_by(way, key[1])
        reach = math.inf if self.length is None else float(self.length)
        if self.periodic:
            reach = min(reach, _period(self.state.work.mesh, turned[None]))
        if key[0] not in self._corners:
            self._corners[key[0]] = self._corner(at)
        line = self._line(np.asarray(at, dtype=float), turned, reach, self._corners[key[0]])
        if line is None:
            self._none.add(key)
        else:
            self.lines[key] = line

    def aside(self, start: int, gap: float) -> tuple[int, float] | None:
        """A start ``gap`` away from another one along the edge of its pore, an eighth of this edge
        at most, at the nearest vertex of the mesh: its number, one more unless it is known, and how
        far it is; None if there is no other vertex there. Its lines are parallel to those of the
        other one."""
        _, place, walks = self.state.pores
        at, way = self.starts[start]
        vertex, edge = self._vertex(at)
        walk = walks[self.pore[edge]]
        own = int(np.flatnonzero(walk == self.state.work.master[vertex])[0])
        gone, whole = _gone(place[walk])
        gap = math.copysign(min(abs(gap), whole / 8), gap)
        away = (gone - gone[own] + 0.5 * whole) % whole - 0.5 * whole
        other = int(np.argmin(np.abs(away - gap)))
        if other == own or away[other] * gap < 0:
            return None
        there = np.asarray(at) + place[walk[other]] - place[walk[own]]
        for known, root in enumerate(self.places):
            if root == self.places[start]:
                gaps = self.starts[known][0] - there
                if np.abs(gaps).max() < 1e-9 * float(self.size.max()):
                    return known, float(away[other])
        self.starts.append((there, way))
        self.places.append(self.places[start])
        return len(self.starts) - 1, float(away[other])

    def loads(self, strength, toughness, size: float = 1.0, stress: str = "mean") -> dict:
        """The estimate of the load of each line (the number of its start, its angle) for the body
        ``size`` times as large; the options as for
        :meth:`~morphogen.fracture.onset_search.CrackOnsetProblem.first`."""
        limit = _by_phase(strength, self.phases, "strength")
        cost = _by_phase(toughness, self.phases, "toughness")
        wide = size if self.state.body.by_force else 1.0  # (the same forces: less stress)
        out = {}
        for key, line in self.lines.items():
            with np.errstate(divide="ignore", invalid="ignore"):
                if stress == "point":
                    ask = np.where(line.least > 0, limit / line.least, np.inf)
                    ask = np.where(line.crossed > 0, ask, 0.0).max(axis=1)
                else:
                    ask = np.where(line.pull > 0, line.crossed @ limit / line.pull, np.inf)
                supply = np.where(line.energy > 0, line.crossed @ cost / line.energy, np.inf)
            out[key] = float(wide * np.maximum(ask, np.sqrt(supply / size)).min())
        return out

    def follows(self, pair) -> bool:
        """Whether one of the lines runs along the interface of two phases."""
        pair = tuple(sorted(pair))
        if pair not in self.phases:
            return False
        column = self.phases.index(pair)
        return any(line.crossed[-1, column] > 0 for line in self.lines.values())

    def _corner(self, at) -> tuple[float, float]:
        """The opening of the sharp corner of the body at a point of its edge, in degrees (180: a
        smooth edge), and the length of the longest side of the triangles there."""
        state = self.state
        nodes = np.unique(state.edges)
        away = state.away(state.mesh.nodes[nodes] - np.asarray(at, dtype=float))
        node = nodes[int(np.argmin(away))]
        about = np.any(state.master[state.mesh.elements[:, :3]] == state.master[node], axis=1)
        longest = float(state.work.lengths()[state.work.index[about]].max())
        if away.min() > 1e-6 * float(self.size.max()) or state.turn[node] < CORNER:
            return 180.0, longest
        return float(round(180.0 - state.turn[node])), longest

    # -- the pores --

    def _pores(self) -> None:
        """The edge of each pore: some points of it, in one piece whatever the cut of the cell, and
        for each edge of the mesh the pore on which it lies and where it stands in that piece."""
        work, (pore, place, walks) = self.state.work, self.state.pores
        edges = np.flatnonzero(work.boundary())
        ends = work.edges[edges]
        first = work.master[ends[:, 0]]
        self.pore = np.full(len(work.edges), -1)
        self.moved = np.zeros((len(work.edges), 2))
        self.pore[edges], self.moved[edges] = pore[first], work.points[ends[:, 0]] - place[first]
        self.edge_of = np.full(len(work.points), -1)  # a boundary edge about each vertex
        self.edge_of[ends[:, 0]] = self.edge_of[ends[:, 1]] = edges
        self.rounds = [_spread(place[w], _ROUND) for w in walks]
        low, high = work.points.min(axis=0), work.points.max(axis=0)
        self.outer = [not self.periodic and bool(np.any(np.isclose(place[w], low)
                                                        | np.isclose(place[w], high)))
                      for w in walks]  # fmt: skip

    def _vertex(self, at) -> tuple[int, int]:
        """The vertex on the edges of the pores that is the nearest to a point, and one of them."""
        away = self.state.away(self.state.work.points - np.asarray(at, dtype=float))
        vertex = int(np.argmin(np.where(self.edge_of >= 0, away, np.inf)))
        return vertex, int(self.edge_of[vertex])

    # -- a line --

    def _line(self, at: np.ndarray, way: np.ndarray, reach: float, corner: tuple) -> _Line | None:
        """What the line from the point ``at`` along ``way`` meets up to ``reach``, None if it
        leaves the body at once; ``corner``: the :meth:`_corner` where it starts."""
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
            # (whether each side of the triangles is on the line, as body_path bends it)
            long = np.abs(a[:, i] - a[:, j])
            on = np.maximum(np.abs(o[:, i]), np.abs(o[:, j])) < 0.1 * long
            on &= np.abs(o[:, i] - o[:, j]) < 0.01 * long
            o = np.where(np.abs(o) < 1e-10 * half, 1e-10 * half, o)  # (beside the vertices)
            met = np.flatnonzero((o.min(axis=1) < 0) & (o.max(axis=1) > 0))
            near, on, oi, oj = near[met], on[met], o[met][:, i], o[met][:, j]
            cut = oi * oj < 0  # (two sides of each triangle)
            share = np.where(cut, oi / np.where(cut, oi - oj, 1.0), 0.0)
            place = a[met][:, i] + share * (a[met][:, j] - a[met][:, i])
            s = self.stress[near]
            s = s[:, i] + share[..., None] * (s[:, j] - s[:, i])
            first = np.where(cut, place, np.inf).argmin(axis=1)
            last = np.where(cut, place, -np.inf).argmax(axis=1)
            row, side = np.arange(len(near)), work.index[near]
            joint = np.where(on, self.joint[side], -1).max(axis=1)  # (an interface followed)
            graze = np.where(on & (self.pore[side] >= 0), side, -1).max(axis=1)  # (a free edge)
            found.append((place[row, first], place[row, last], s[row, first], s[row, last],
                          np.where(joint >= 0, joint, self.column[near]), side[row, last],
                          np.tile(shift, (len(near), 1)), graze))  # fmt: skip
        if not found:
            return None
        met = [np.concatenate(v) for v in zip(*found, strict=True)]
        keep = np.flatnonzero((met[1] > 1e-9 * reach) & (met[0] < reach))
        keep = keep[np.argsort(met[0][keep])]
        enter, leave, s0, s1, column, edge, shift, graze = (v[keep] for v in met)
        if not len(enter) or enter[0] > 0.02 * reach or graze[0] >= 0:
            return None
        edge, at_edge = np.where(graze >= 0, graze, edge), np.where(graze >= 0, enter, leave)
        pores = [(float(at_edge[k]), int(self.pore[edge[k]]), shift[k] + self.moved[edge[k]])
                 for k in np.flatnonzero((self.pore[edge] >= 0) & (at_edge < reach))]  # fmt: skip
        solid = graze < 0  # (a crack along the edge of a pore is in the pore)
        enter, leave, s0, s1, column = (v[solid] for v in (enter, leave, s0, s1, column))
        voigt = np.array([[normal[0], 0.0, normal[1]], [0.0, normal[1], normal[0]]])
        t0, t1 = s0 @ voigt.T, s1 @ voigt.T  # the tractions at both ends of each chord
        # the first ones in other pieces, for the cracks that are shorter than them
        begin, length = np.maximum(enter, 0.0), np.minimum(leave, reach)
        power = notch_exponent(corner[0])
        pieces, clear = _FIRST if power == 1 else _DEEP
        inside = int((length <= (pores[0][0] if pores else reach) * (1 + 1e-9)).sum())
        last = max(min(int(np.searchsorted(length, clear * corner[1])), inside - 1), 0)
        ends = length[last] * 2.0 ** np.arange(-pieces, 1)
        own = np.minimum(np.searchsorted(length, (1 - 1e-12) * ends), last)
        share = ((ends - enter[own]) / (leave[own] - enter[own]))[:, None]
        inner = t0[own] + share * (t1[own] - t0[own])
        if power < 1:  # the stress of a sharp corner, from that at the last of them
            inner = inner[-1] * ((ends / ends[-1]) ** (power - 1))[:, None]
        begin = np.concatenate([[0.0], ends[:-1], begin[last + 1 :]])
        length = np.concatenate([ends, length[last + 1 :]])
        t0 = np.concatenate([t0[:1] if power == 1 else inner[:1], inner[:-1], t0[last + 1 :]])
        t1 = np.concatenate([inner, t1[last + 1 :]])
        column = np.concatenate([column[own], column[last + 1 :]])
        row, step = np.arange(len(length)), length - begin
        push = 0.5 * step[:, None] * (t0 + t1)
        if power < 1:
            whole = (ends / ends[-1]) ** power * ends[-1] / power
            push[: pieces + 1] = inner[-1] * np.diff(whole, prepend=0.0)[:, None]
        crossed = np.zeros((len(step), len(self.phases)))
        crossed[row, column] = step
        least = np.full_like(crossed, np.inf)
        least[row, column] = np.minimum(t0 @ normal, t1 @ normal)
        force = np.cumsum(push, axis=0)
        sharp = (power * notch_factor(corner[0])) ** 2
        energy = self._energy(at, way, normal, length, force, pores, sharp)
        return _Line(length, np.cumsum(crossed, axis=0), force @ normal,
                     np.minimum.accumulate(least, axis=0), energy,
                     pores[0][0] if pores else math.inf)  # fmt: skip

    def _energy(self, at, way, normal, length, force, pores, sharp) -> np.ndarray:
        """The energy released by the cracks of each ``length`` (see the module); ``sharp``: ``K^2 l
        / force^2`` of the short ones, that of the edge or of the corner where they start."""
        vertex, edge = self._vertex(at)
        mine = self.pore[edge]
        image = at - self.state.work.points[vertex]
        image = image if not self.periodic else self.size * np.round(image / self.size)
        origin = self.rounds[mine] + self.moved[edge] + image
        behind = max(0.0, -float(((origin - at) @ way).min()))
        wide = pores[0][0] if pores else 0.0
        within = length <= wide * (1 + 1e-9)  # (the first ligament, before a pore)
        rate = np.append(0.0, sharp * np.maximum(force @ normal, 0.0) ** 2 / length)
        if within.any():
            strip = _strip(length[within], (force @ normal)[within], wide)
            rate[1:][within] = np.maximum(rate[1:][within], strip)
        local = 0.5 * np.diff(length, prepend=0.0) * (rate[1:] + rate[:-1]) / self.modulus
        local = np.cumsum(local)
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
        broken = long[~within][0] if within.any() and np.any(~within) else math.inf
        local = np.where(opened, np.minimum(local, np.maximum(long, broken)), local)
        far = opened & (length >= 0.25 * behind)
        return np.where(far, np.where(within, np.maximum(local, long), long), local)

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
