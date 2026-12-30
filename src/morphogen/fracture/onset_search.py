"""The first crack of a porous cell or of a specimen under a load that grows.

A body that is brittle breaks from the places where its stress peaks, but not from the most
stressed of them always, nor when the stress there reaches the strength: a crack of finite length
appears where the coupled criterion of strength and energy (:mod:`morphogen.fracture.onset`) asks
for the least load. :class:`CrackOnsetProblem` looks for it on the mesh of any body of the plane:
the places are the peaks of the tension on the edges of the pores (:func:`hot_spots`), their sharp
corners and the ends of the interfaces between phases, from each of which it ranks the lines of
every direction by the state of the uncracked body (:mod:`morphogen.fracture.onset_lines`); it
computes the paths of the first ones by finite elements
(:func:`~morphogen.fracture.onset_body.body_path`), turns the best ones, and slides their starts
along the edges of the pores, until their loads are the least. Around a pore much larger than the
length ``E' toughness / strength^2`` of the material, the stress peaks count in full; around a much
smaller one they hardly do, and the cell is stronger: :meth:`CrackOnsetProblem.size_effect` tells
the strength of the same cell at any size.

The property ``crack_onset`` of the homogenization (:func:`run_crack_onset`) gives, for the
periodic mesh of a cell in its plane, the macroscopic stresses under which the first crack appears.
The first crack is not always the failure of the body: it may stop
(:attr:`~morphogen.fracture.onset.Onset.arrest`). No crack appears where nothing pulls on the edges
of the pores (an infinite load), and a body that its pores already cut in two bears nothing (zero).
A solid without a pore has no such edge: what breaks it first, inside, is not looked for.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

import numpy as np

from morphogen.fracture.onset import STRESSES, CrackPath, Onset, _by_phase, _phase_map, _positive
from morphogen.fracture.onset_body import (
    _SIDES,
    PLANES,
    SPREAD,
    _loads,
    _phase_pairs,
    _plane_moduli,
    _solid,
    body_path,
)
from morphogen.fracture.onset_lines import CORNER, CrackLines, _BodyState, _turned_by
from morphogen.homogenization.materials import material_table
from morphogen.mesh.triangles import TriMesh
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The crack that appears, in units of the first elements of its path, at least
RESOLVED = 10
#: The angle between two of the lines that are ranked from the same place, in degrees
TURN = 5.0
#: The places from which lines are ranked, for each line that the finite elements compute (as many
#: peaks of the tension at most, and as many sharp corners)
PLACES = 6
#: How many times smaller than those of the mesh given the elements at a sharp corner are (the
#: stress about it has the error of the smallest ones, and they are few)
FINER = 100
#: The next lines of the ranking are computed too, up to three times as many as asked, while their
#: estimates are within this factor of the least load found
NEAR = 1.2
#: The lines computed whose loads are within this factor of the least one are turned and slid too,
#: three at most: the best one of the first round is not always the best in the end
CLOSE = 1.05
#: The least distance between two of the peaks of the tension along the edge of a pore, over the
#: smaller side of the body
APART = 0.05
#: The first lines of the ranking, for each line asked, about which it goes on by the degree and
#: along the edges of their pores
FIRST = 2
#: A path that another size had computed takes the place of a line less than 5 degrees aside, whose
#: estimate is that of the path or more within this factor
SAME = 1.02
#: The smaller step by which the best line is turned, in degrees, and the factor of its load that it
#: must ask for 5 degrees aside to be: a valley of the loads as narrow as that
FINE, STEEP = 2.0, 1.1
#: The least sine of the angle between a crack and the edge where it starts (15 degrees). Below it
#: the tension that would open the crack is the one across a free edge, zero but for the errors of
#: the finite elements
LEAN = 0.26


@dataclass(frozen=True)
class FirstCrack:
    """The first crack of a body: its ``onset`` (its load the factor of the unit load), the
    ``path`` along which it appears, and the onsets of the ``others`` tried, by increasing
    loads; ``size``: that of the body, in units of the one meshed (the path is that of the body
    of this size). Without a path, None: under an infinite load where nothing pulls on the edges of
    the body, under none where its pores already cut it in two."""

    onset: Onset
    path: CrackPath | None
    others: tuple = ()
    size: float = 1.0

    @property
    def load(self) -> float:
        return self.onset.load

    @property
    def angle(self) -> float:
        """The direction of the crack, in degrees from the axis x."""
        if self.path is None:
            return math.nan
        return math.degrees(math.atan2(self.path.direction[1], self.path.direction[0]))

    def to_dict(self) -> dict:
        x, y = (math.nan, math.nan) if self.path is None else self.path.start
        return {"size": self.size, **self.onset.to_dict(), "x": x, "y": y, "angle": self.angle}


def _edges(state: _BodyState) -> np.ndarray:
    """The edges of the pores and of the notches of a body (pairs of nodes, the material on their
    left): not the sides of a specimen, where its loads are."""
    if state.loads["periodic"]:
        return state.edges
    side = _sides(state)[state.edges]
    return state.edges[~side.all(axis=1).any(axis=1)]


def _sides(state: _BodyState) -> np.ndarray:
    """Whether each node of a specimen is on each side of its rectangle."""
    on = np.zeros((state.mesh.n_nodes, len(_SIDES)), dtype=bool)
    for k, (axis, end) in enumerate(_SIDES.values()):
        on[state.mesh.side_nodes(axis, end), k] = True
    return on


def _tense(state: _BodyState) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The nodes on the edges of the pores and of the notches where something pulls, by decreasing
    tension; the directions normal to this tension, into the body; the tensions."""
    nodes = np.unique(_edges(state))
    if not state.loads["periodic"]:  # (the ends of the notches are corners of the material)
        nodes = nodes[~_sides(state)[nodes].any(axis=1)]
    nodes = nodes[np.unique(state.body.master[nodes], return_index=True)[1]]
    s, body = state.stress[nodes], state.body
    mean, half = 0.5 * (s[:, 0] + s[:, 1]), 0.5 * (s[:, 0] - s[:, 1])
    tension, angle = mean + np.hypot(half, s[:, 2]), 0.5 * np.arctan2(s[:, 2], half)
    ways = np.column_stack([-np.sin(angle), np.cos(angle)])
    lean = np.sum(ways * state.inwards[nodes], axis=1)
    ways = np.where(lean[:, None] < 0, -ways, ways)
    given = state.loads["strain"] is not None  # (a cell cut in two may bear nothing)
    unit = np.abs(body.moduli).max() * np.abs(body.macro).max() if given else 0.0
    pulled = tension > 1e-6 * max(float(np.abs(state.stress).max(initial=0.0)), float(unit))
    kept = np.flatnonzero(pulled & ((np.abs(lean) >= LEAN) | (state.turn[nodes] >= CORNER)))
    kept = kept[np.argsort(-tension[kept], kind="stable")]
    return nodes[kept], ways[kept], tension[kept]


def _peaks(state: _BodyState, count: int, apart: float):
    """The points of the boundary where the largest tension peaks (:func:`hot_spots`), at the
    vertices of a mesh."""
    nodes, ways, tension = _tense(state)
    at, kept = state.mesh.nodes[nodes], []
    for k in range(len(nodes)):
        if len(kept) == count:
            break
        if state.away(at[kept] - at[k]).min(initial=math.inf) >= apart:
            kept.append(k)
    return at[kept], ways[kept], tension[kept]


def hot_spots(mesh: TriMesh, materials, *, stress=None, strain=None, forces=None, supports=None,
              plane: str = "strain", count: int = 4, apart: float | None = None):  # fmt: skip
    """The points of the boundary of a body where its largest tension peaks, by decreasing
    tension: ``(points, directions, tensions)``, the directions normal to that tension, into the
    body: where, and along which line, its first cracks may appear. The mesh is refined about the
    first ones found, and they are sought again. The materials, the unit load and ``plane``: as for
    :func:`body_path`; ``count``: how many at most; ``apart``: the least distance between two of
    them (default: a twentieth of the smaller side of the rectangle)."""
    mesh, materials = _solid(mesh, materials)
    if plane not in PLANES:
        raise ValueError(f"plane: one of {PLANES}, got {plane!r}")
    loads = _loads(mesh, stress, strain, forces, supports)
    apart = APART * float(mesh.size.min()) if apart is None else float(apart)
    _positive(apart=apart, count=count)
    state = _BodyState(mesh, materials, plane, loads)
    if not state.held:
        raise ValueError("nothing holds the body under its unit load: its pores cut it in two, or "
                         "its supports are too few")  # fmt: skip
    return _refined(state, int(count), apart)


def _refined(state: _BodyState, count: int, apart: float):
    """The :func:`hot_spots` of a body."""
    points, *_ = _peaks(state, 2 * count, apart)
    if not len(points):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)
    fine = _BodyState(state.work.mesh, state.materials, state.plane, state.loads,
                      lambda at: _size_about(state, at, points, apart))  # fmt: skip
    return _peaks(fine, count, apart)


def _size_about(state: _BodyState, at: np.ndarray, points: np.ndarray, apart: float):
    """The size of the elements at the points ``at`` of a mesh refined about the peaks of the
    tension, ``points``."""
    away = state.away(at[:, None] - points).min(axis=1, initial=math.inf)
    return 0.12 * apart + SPREAD * np.maximum(away - 0.5 * apart, 0.0)


def _places(state: _BodyState, count: int) -> tuple[_BodyState, list, np.ndarray]:
    """The places from which the lines are ranked, the most stressed first, and their directions;
    whether each is a sharp corner; the body refined about them, on which they are ranked. They are
    the peaks of the tension (``count`` at most, some way apart along the edge of each pore), the
    sharp corners (as many at most, all of them however near) and the ends of the interfaces at the
    pores, along them (as many again)."""
    apart = APART * float(state.work.mesh.size.min())
    nodes, *_ = _tense(state)
    corners = nodes[state.turn[nodes] >= CORNER][:count]
    points, sharp = _peaks(state, 4, apart)[0], state.mesh.nodes[corners]
    own = state.mesh.elements[:, :3]
    sides = np.linalg.norm(state.mesh.nodes[own] - state.mesh.nodes[own[:, [1, 2, 0]]], axis=2)
    near = np.full(state.mesh.n_nodes, np.inf)  # the shortest edge about each node
    np.minimum.at(near, own, np.minimum(sides, sides[:, [2, 0, 1]]))

    def size(at):
        out = _size_about(state, at, points, apart)
        if len(sharp):
            away = state.away(at[:, None] - sharp)
            out = np.minimum(out, np.maximum(near[corners] / FINER, 0.6 * away).min(axis=1))
        return out

    fine = _BodyState(state.work.mesh, state.materials, state.plane, state.loads, size)
    nodes, ways, _ = _tense(fine)
    at, sharp = fine.mesh.nodes[nodes], fine.turn[nodes] >= CORNER
    pore, place, walks = fine.pores
    pore, place = pore[fine.master[nodes]], place[fine.master[nodes]]
    wide = np.array([np.ptp(fine.pores[1][w], axis=0).max() for w in walks])
    kept = np.flatnonzero(sharp)[:count].tolist()
    found = len(kept)
    for k in np.flatnonzero(~sharp):
        if len(kept) == found + count:
            break
        same = np.array(kept, dtype=int)[pore[kept] == pore[k]]
        gap = np.linalg.norm(place[same] - place[k], axis=1)
        if not np.any(gap < min(apart, 0.7 * wide[pore[k]])):
            kept.append(int(k))
    kept = sorted(kept)
    ends = _interfaces(fine)[:count]
    starts = list(zip(at[kept], ways[kept], strict=True)) + ends
    return fine, starts, np.append(sharp[kept], np.zeros(len(ends), dtype=bool))


def _interfaces(state: _BodyState) -> list:
    """The ends of the interfaces between two phases at the edges of the pores, and the directions
    along them."""
    work = state.work
    pairs = _phase_pairs(work)
    edges = np.flatnonzero(pairs[:, 0] != pairs[:, 1])
    ends, out = work.touched(work.boundary()), {}
    for k in (0, 1):
        mine = edges[ends[work.edges[edges, k]]]
        a, b = work.edges[mine, k], work.edges[mine, 1 - k]
        for vertex, way in zip(a, 4 * work.middle[mine] - 3 * work.points[a] - work.points[b],
                               strict=True):  # fmt: skip
            way = way / np.linalg.norm(way)
            out.setdefault((int(work.master[vertex]), *np.round(way, 6).tolist()),
                           (work.points[vertex], way))  # fmt: skip
    return list(out.values())


class CrackOnsetProblem:
    """Where, and at which load, the first crack of a body appears under a load that grows: the
    least load of the coupled criterion over the places where it may start, and its direction.

    ``mesh``, ``materials``, the unit load and ``plane``: as for :func:`body_path`. The places: the
    first :func:`hot_spots`, six times as many as the ``lines`` (:data:`PLACES`), as many sharp
    corners, where the edge turns by 40 degrees or more into the material, and the ends of the
    interfaces between phases at the edges of the pores, along them; or the ``starts`` given (pairs
    ``(point, direction)``, the most dangerous first). The lines from each of them, turned by up to
    ``turn`` degrees to both sides (0: normal to the largest tension; twice as much at the corners),
    are ranked by an estimate of their loads
    (:class:`~morphogen.fracture.onset_lines.CrackLines`), the first ones among them by the degree
    and from the points about their places too. The finite elements then compute ``lines`` of them:
    straight from the two most stressed places, and the first ones of the ranking; the next ones
    too, up to three times as many in all, while their estimates are within 20 % of the least load
    found (:data:`NEAR`). They turn the best one until its load is the least, and slide it along the
    edge of its pore if it cuts the ligament ahead (not from the ``starts`` given); then up to two
    others whose loads are close to the least (:data:`CLOSE`). ``length``: the longest crack,
    through the pores that it meets (default: a period of a cell, a quarter of the smaller side of
    the rectangle of a specimen).

    The paths (:attr:`paths`) are of the elastic body alone: once computed they serve all the
    strengths, the toughnesses and the sizes (:meth:`first`, :meth:`size_effect`). Around large
    pores the most stressed place breaks first. Pores finer than the length ``E' toughness /
    strength^2`` share a crack that cuts through several ligaments: the line counts more than its
    first point, and the straight lines from the most stressed places may ask for several times the
    load of the weakest one. In fourteen cells of 1 to 17 round pores (8 to 38 % of them, tensions
    and shears, radii from 17 times that length to a 600th of it), the load found was within 0.5 %
    of the least one known in 68 cases of 70, 0.9 and 1.9 % above it in the two others: that of some
    300 lines of each cell, and of lines from everywhere along the edges of its pores. It is an
    upper bound: a line that was not tried may break a little sooner."""

    def __init__(self, mesh: TriMesh, materials, *, stress=None, strain=None, forces=None,
                 supports=None, plane: str = "strain", starts: Iterable | None = None,
                 lines: int = 8, turn: float = 30.0, length: float | None = None):  # fmt: skip
        self.mesh, self.materials = _solid(mesh, materials)
        if plane not in PLANES:
            raise ValueError(f"plane: one of {PLANES}, got {plane!r}")
        self.unit = {"stress": stress, "strain": strain, "forces": forces, "supports": supports,
                     "plane": plane}  # fmt: skip
        self.count, self.turn = int(lines), abs(float(turn))
        self.length = None if length is None else float(length)
        _positive(lines=self.count, length=1.0 if length is None else self.length)
        loads = _loads(self.mesh, stress, strain, forces, supports)
        state = _BodyState(self.mesh, self.materials, plane, loads)
        if not (state.work.boundary().any() if starts is not None else len(_edges(state))):
            raise ValueError("the first crack is looked for at the edges of the pores and of the "
                             "notches, and the body has none")  # fmt: skip
        #: Whether anything holds the body under its unit load (its pores may cut it in two)
        self.held = state.held
        if not self.held and forces is not None:
            raise ValueError("forces: the supports do not hold the body, or its pores cut it in "
                             "two")  # fmt: skip
        #: Whether the best lines are slid along the edges of the pores (not from the starts given)
        self._slides = starts is None
        #: The least distance between two places along the edge of a pore
        self._apart = APART * float(self.mesh.size.min())
        sharp = np.zeros(0, dtype=bool)
        if starts is None:
            starts = []
            if self.held:
                state, starts, sharp = _places(state, PLACES * self.count)
        starts = [(np.asarray(at, dtype=float), np.asarray(way, dtype=float)) for at, way in starts]
        steps = round(self.turn / TURN)
        #: The angles of the lines that are ranked from each place, but from the sharp corners
        self.angles = np.linspace(-self.turn, self.turn, 2 * steps + 1) if steps else np.zeros(1)
        #: The largest angle between a line and the direction of its place
        self.turns = np.full(len(starts), self.turn)
        self.turns[np.flatnonzero(sharp)] *= 2
        reach = self.length
        if reach is None and not loads["periodic"]:
            reach = 0.25 * float(self.mesh.size.min())
        #: The lines and the estimates of their loads
        self.ranked = CrackLines(state, starts, self.angles, reach)
        if steps:
            for start in np.flatnonzero(sharp).tolist():
                for degrees in self.angles:
                    self.ranked.add(start, degrees + math.copysign(self.turn, degrees))
        #: The scale of the sizes of the first elements
        self.scale = float(self.mesh.size.min()) if length is None else self.length
        #: The paths computed, by the number of their start and their angle from its direction
        #: (in degrees), each with the size of its first elements
        self.paths: dict = {}
        self._told: set = set()

    @property
    def starts(self) -> list:
        """The places where the first crack may appear and its directions there (none: nothing pulls
        on the edges of the body), then the points beside them to which :meth:`first` slid it."""
        return self.ranked.starts

    def _most(self, start: int) -> float:
        """The largest angle between a line from the start number ``start`` and its direction."""
        return float(self.turns[self.ranked.places[start]])

    def path(self, start: int, degrees: float = 0.0, smallest: float | None = None):
        """The path from the start number ``start``, turned by ``degrees`` from its direction,
        None if the body does not hold it; its first elements of the size ``smallest`` at most
        (default: a thousandth of :attr:`scale`), smaller where the pore ahead is too near for
        them."""
        key = (int(start), round(float(degrees), 1))
        size = 1e-3 * self.scale if smallest is None else float(smallest)
        size = min(max(size, 1e-7 * self.scale), 0.02 * self.scale)
        known = self.paths.get(key)
        if known is None or known[1] > size * (1 + 1e-9):
            at, way = self.starts[key[0]]
            path = None
            for finer in (size, size / 8, size / 64):  # (a thin ligament takes small elements)
                checkpoint()
                try:
                    path = body_path(self.mesh, self.materials, at, _turned_by(way, key[1]),
                                     length=self.length, smallest=finer, **self.unit)  # fmt: skip
                except np.linalg.LinAlgError:  # (a ValueError too, and never a matter of size)
                    raise
                except ValueError as err:
                    log.debug("no path by first elements of %.3g: %s", finer, err)
                else:
                    size = finer
                    break
            known = self.paths[key] = (path, size)
        return known[0]

    def first(self, strength, toughness, *, size: float = 1.0, stress: str = "mean"):
        """The first crack (:class:`FirstCrack`) of the body ``size`` times as large. ``strength``
        and ``toughness``: those of the phases, numbers or maps; ``stress``: how the stress is
        compared with the strength (:data:`~morphogen.fracture.onset.STRESSES`), by its mean over
        the crack unless told otherwise: the closer to the tests around holes, and the only one of
        the two whose load has a limit when the pores are fine, the strength over the section that
        is left (``"point"`` is the closer at sharp notches)."""
        _positive(size=size)
        least = _least_length(self.materials, self.unit["plane"], strength, toughness)
        if stress not in STRESSES:
            raise ValueError(f"stress: one of {STRESSES}, got {stress!r}")
        if not self.held:
            log.warning("crack onset: the pores cut the body in two, it bears nothing")
            return FirstCrack(Onset(*[0.0] * 4, math.inf, math.inf, 0.0), None, (), float(size))
        if not self.starts:
            log.info("crack onset: nothing pulls on the edges of the pores, no crack appears")
            none = Onset(math.inf, math.nan, math.inf, math.inf, 0.0, math.nan, math.inf, False)
            return FirstCrack(none, None, (), float(size))

        for pair in _joints(strength, toughness, self.materials):
            if pair not in self._told and not self.ranked.follows(pair):
                self._told.add(pair)
                log.warning("crack onset: no line follows the interface %d-%d, whose strength and "
                            "toughness are not used (lines start at the edges of the pores, along "
                            "the straight interfaces that end there)", *pair)  # fmt: skip
        search = _Search(self, strength, toughness, float(size), stress, least)
        search.choose()
        if not search.found:
            raise ValueError("no path into the body from its hot spots")
        if len(self.angles) > 1:
            search.refine()
        ranked = [search.found[key] for key in sorted(search.found, key=search.load)]
        others = tuple(r[0] for r in ranked[1:])
        return FirstCrack(ranked[0][0], ranked[0][1], others, float(size))

    def size_effect(self, sizes, strength, toughness, *, stress: str = "mean") -> list:
        """The first cracks of the bodies ``sizes`` times as large. The lines that one of them
        makes compute serve the others. The smaller the body, the higher the stress that it holds;
        ``forces`` (by unit thickness) make stresses that are the higher the smaller it is."""
        sizes = np.atleast_1d(np.asarray(sizes, dtype=float)).tolist()
        for _ in range(min(len(sizes), 2)):
            out = [self.first(strength, toughness, size=c, stress=stress) for c in sizes]
        return out


class _Search:
    """The search of the first crack of a :class:`CrackOnsetProblem` of one size, for one strength
    and one toughness: ``found``, the onset and the path of each line computed by finite elements
    (the number of its start, its angle)."""

    def __init__(self, problem: CrackOnsetProblem, strength, toughness, size, stress, least):
        self.problem, self.size = problem, size
        self.asked = (strength, toughness)
        self.stress = stress
        self.finest = least / size / 50  # (the first elements, of the body as meshed)
        self.found: dict = {}

    def load(self, key) -> float:
        return self.found[key][0].load

    @property
    def best(self) -> tuple[int, float]:
        return min(self.found, key=self.load)

    def add(self, start: int, degrees: float) -> bool:
        """Computes one more line; whether it is a new one, that the body holds."""
        key = (int(start), round(float(degrees), 1))
        problem, finest = self.problem, self.finest
        if key in self.found or abs(key[1]) > problem._most(key[0]) + 1e-9:
            return False
        for _ in range(4):
            path = problem.path(*key, finest)
            if path is None:
                return False
            path = path.scaled(self.size)
            onset = path.onset(*self.asked, stress=self.stress)
            if onset.length >= RESOLVED * self.size * problem.paths[key][1]:
                break
            finest = 0.5 * onset.length / self.size / RESOLVED
        self.found[key] = onset, path
        return True

    def choose(self) -> None:
        """Computes the lines of the most stressed places, the first ones of the ranking, and those
        that other sizes had computed if they break sooner."""
        problem = self.problem
        places, paths = problem.ranked.places, problem.paths
        for start in range(min(2, problem.count, len(problem.starts))):
            self.add(start, 0.0)
        guess, own = self.ranking(), {}
        for start, degrees in sorted(guess, key=guess.get):
            estimate = guess[start, degrees]
            most = NEAR * min(map(self.load, self.found), default=math.inf)
            if not math.isfinite(estimate) or len(self.found) >= 3 * problem.count:
                break
            if len(self.found) >= problem.count and estimate > most:
                break
            mine = own.setdefault(places[start], [])  # (two at most from a place, and not alike)
            if len(mine) < 2 and all(abs(a - degrees) >= 2 * TURN for a in mine):
                known = [(k, a) for k, a in paths
                         if places[k] == places[start] and abs(a - degrees) < TURN
                         and guess.get((k, a), math.inf) <= SAME * estimate]  # fmt: skip
                key = min(known, key=guess.get, default=(start, degrees))
                if self.add(*key) or key in self.found:
                    mine.append(degrees)
        least = min(map(self.load, self.found), default=math.inf)
        for key, (path, _) in list(paths.items()):
            if path is not None and key not in self.found:
                path = path.scaled(self.size)
                if path.onset(*self.asked, stress=self.stress).load < least:
                    self.add(*key)

    def ranking(self) -> dict:
        """The estimates of the loads of the lines, the first ones among them turned by the degree
        and slid along the edges of their pores."""
        problem, ranked = self.problem, self.problem.ranked
        near = range(-int(TURN / 2), int(TURN / 2) + 1)
        for share in (0.5, 0.25) if len(problem.angles) > 1 else ():
            guess, own = ranked.loads(*self.asked, self.size, self.stress), {}
            for start, degrees in sorted(guess, key=guess.get):
                mine = own.setdefault(ranked.places[start], [])
                if len(mine) == 2 or any(abs(a - degrees) < 2 * TURN for a in mine):
                    continue
                mine.append(degrees)
                if sum(map(len, own.values())) > FIRST * problem.count:
                    break
                for a in near:
                    if abs(degrees + a) <= problem._most(start):
                        ranked.add(start, degrees + a)
                step = share * min(ranked.lines[start, degrees].wide, problem._apart)
                for gap in (-step, step) if problem._slides else ():
                    other = ranked.aside(start, gap)
                    if other is not None:
                        ranked.add(other[0], degrees)
        return ranked.loads(*self.asked, self.size, self.stress)

    def refine(self) -> None:
        """Turns the best line and slides it until its load is the least, then those of other places
        or directions whose loads are close to the least one found, three in all."""
        places, done = self.problem.ranked.places, []
        for _ in range(3):
            rest = [(k, a) for k, a in self.found
                    if all(places[k] != places[i] or abs(a - b) >= 2 * TURN
                           for i, b in done)]  # fmt: skip
            line = min(rest, key=self.load, default=self.best)
            if line in done or self.load(line) > CLOSE * self.load(self.best):
                break
            known = set(self.found)
            best = self.turn(line, TURN, FINE)
            for _ in range(3 if self.problem._slides else 0):
                slid = self.slide(best)
                if self.load(slid) >= 0.998 * self.load(best):
                    break
                best = self.turn(slid, FINE)
            done += [line, *(key for key in self.found if key not in known)]

    def turn(self, line, *steps: float) -> tuple[int, float]:
        """Turns a line by the first of the ``steps`` (degrees) as long as it breaks sooner, then by
        the next one if its load has a narrow valley: the best line on the way."""
        for step in steps:
            while True:
                sides = [(line[0], self.beside(line, a)) for a in (-step, step)]
                for key in sides:
                    self.add(*key)
                best = min([line, *(key for key in sides if key in self.found)], key=self.load)
                if best == line:
                    break
                line = best
            if not all(key in self.found for key in sides) or not math.isfinite(self.load(line)):
                break
            least, rise = self.least(line, [key[1] - line[1] for key in sides], sides)
            if least is not None:
                key = (line[0], round(line[1] + round(least, 0), 1))
                if self.add(*key) or key in self.found:
                    line = min(line, key, key=self.load)
            if rise < STEEP - 1:
                break
        return line

    def slide(self, line) -> tuple[int, float]:
        """Slides the start of a line along the edge of its pore as long as it breaks sooner, if its
        crack cuts the first ligament ahead (one that does not starts where the stress peaks): the
        thinnest section of a ligament is not always at its peak. The best line on the way."""
        onset, path = self.found[line]
        if not (path.pores and onset.length >= (1 - 1e-6) * path.pores[0]):
            return line
        step = 0.5 * min(path.pores[0] / self.size, self.problem._apart)
        tried = {0.0: line}

        def go(gap):
            """Tries the line ``gap`` away; whether it is a new one."""
            ranked = self.problem.ranked
            other = ranked.aside(line[0], gap)
            if other is None or other[1] in tried:
                return False
            key = (other[0], line[1])
            ranked.add(*key)
            if key in ranked.lines:  # (it enters the body)
                self.add(*key)
            if key in self.found:
                tried[other[1]] = key
            return key in self.found

        go(-step), go(step)
        for _ in range(3):
            gaps = sorted(tried)
            k = gaps.index(min(tried, key=lambda gap: self.load(tried[gap])))
            if 0 < k < len(gaps) - 1:  # (between two others: the least of a parabola)
                sides = [gaps[k - 1] - gaps[k], gaps[k + 1] - gaps[k]]
                least, _ = self.least(tried[gaps[k]], sides, [tried[gaps[k + i]] for i in (-1, 1)])
                if least is not None:
                    go(gaps[k] + least)
                break
            step *= 2
            if len(gaps) == 1 or not go(gaps[k] + math.copysign(step, gaps[k])):
                break
        return min(tried.values(), key=self.load)

    def least(self, best, steps, sides) -> tuple[float | None, float]:
        """Where the load would be the least if it followed a parabola through that of ``best`` and
        those of the lines on both ``sides``, some ``steps`` away (None if it would gain less than a
        thousandth); by how much, relatively, the higher of these two exceeds the first."""
        (x, y), (u, v) = steps, (self.load(key) / self.load(best) - 1 for key in sides)
        bend = (v / y - u / x) / (y - x)
        if 0 < bend < math.inf:
            slope = u / x - bend * x
            if slope**2 > 4e-3 * bend:
                return -0.5 * slope / bend, max(u, v)
        return None, max(u, v)

    def beside(self, key, step) -> float:
        """The angle of the line turned by ``step`` from another, or of one near it whose path is
        known."""
        want = key[1] + step
        known = [a for k, a in self.problem.paths if k == key[0]]
        near = min(known, key=lambda a: abs(a - want), default=want)
        return round(near if abs(near - want) <= 0.3 * abs(step) else want, 1)


def first_crack(mesh: TriMesh, materials, strength, toughness, *, criterion: str = "mean",
                **options) -> FirstCrack:  # fmt: skip
    """The first crack of a body under a load that grows: that of a :class:`CrackOnsetProblem`,
    of which it takes the ``options``. ``strength`` and ``toughness``: those of the phases,
    numbers or maps; ``criterion``: how the stress is compared with the strength, by its ``mean``
    over the crack or at every ``point`` of it (:meth:`CrackOnsetProblem.first`)."""
    problem = CrackOnsetProblem(mesh, materials, **options)
    return problem.first(strength, toughness, stress=criterion)


def _least_length(materials, plane, strength, toughness) -> float:
    """The least of ``E' toughness / strength^2`` over the phases and the interfaces that have a
    strength or a toughness of their own."""
    phases = [*materials, *_joints(strength, toughness, materials)]
    limit = _by_phase(strength, phases, "strength")
    cost = _by_phase(toughness, phases, "toughness")
    moduli = {}
    for phase, material in materials.items():
        table = material_table(np.array([phase]), {phase: material}, "elastic")
        moduli[phase] = 1 / np.linalg.inv(_plane_moduli(table, plane)[0])[0, 0]
    least = np.array([min(moduli[p] for p in np.atleast_1d(phase)) for phase in phases])
    return float((least * cost / limit**2).min())


def _joints(strength, toughness, phases) -> list:
    """The interfaces, pairs of the ``phases``, that have a strength or a toughness of their own."""
    maps = [_phase_map(value, name) for name, value in (("strength", strength),
                                                        ("toughness", toughness))
            if isinstance(value, Mapping)]  # fmt: skip
    pairs = {pair for known in maps for pair in known if isinstance(pair, tuple)}
    return sorted(pair for pair in pairs if all(p in phases for p in pair))


# --- the property of the homogenization ----------------------------------------------------

#: The options of the property ``crack_onset`` (:func:`crack_onset_options`)
OPTIONS = ("strength", "toughness", "stresses", "sizes", "criterion", "plane", "lines", "turn",
           "length")  # fmt: skip


def crack_onset_options(options) -> dict:
    """The options of the property ``crack_onset`` of the homogenization, checked: the ``strength``
    and the ``toughness`` of the solid phases (numbers, or maps of the phases, and of the
    interfaces that have their own, ``"0-2"``: a stress, and an energy by unit area in the same
    units, a stress times a length); the unit macroscopic
    ``stresses``, by their names (``[xx, yy, xy]``; default ``x`` and ``y``, the two tensions); the
    ``sizes`` of the cell, in units of its own (default ``[1]``); the ``criterion``, how the stress
    over the crack is compared with the strength, by its ``mean`` (default) or at every ``point`` of
    it; ``plane``, ``strain`` (default) or ``stress``; the number of ``lines`` that the finite
    elements compute (default 8, and more if their estimates are close), the largest angle ``turn``
    between them and the normal to the tension where they start (default 30 degrees) and the longest
    ``length`` of a crack, as :class:`CrackOnsetProblem` takes them."""
    if not isinstance(options, Mapping):
        raise TypeError("crack_onset: a mapping of options (strength, toughness...)")
    unknown = sorted(set(options) - set(OPTIONS))
    if unknown:
        raise ValueError(f"crack_onset: unknown options {unknown}; available: {list(OPTIONS)}")
    out: dict = {}
    for name in ("strength", "toughness"):
        value = options.get(name)
        if value is None:
            raise ValueError(f"crack_onset.{name}: that of the solid phases")
        if isinstance(value, Mapping):
            value = _phase_map(value, f"crack_onset.{name}")
        every = list(value.values()) if isinstance(value, dict) else [float(value)]
        if not every or not all(math.isfinite(v) and v > 0 for v in every):
            raise ValueError(f"crack_onset.{name}: positive numbers")
        out[name] = value if isinstance(value, dict) else float(value)
    stresses = options.get("stresses") or {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0)}
    if not isinstance(stresses, Mapping):
        raise ValueError("crack_onset.stresses: a map of names to unit stresses [xx, yy, xy]")
    out["stresses"] = {}
    for name, value in stresses.items():
        value = np.asarray(value, dtype=float)
        if value.shape != (3,) or not np.all(np.isfinite(value)) or not value.any():
            raise ValueError(f"crack_onset.stresses.{name}: three components, xx, yy and xy")
        out["stresses"][str(name)] = tuple(value.tolist())
    sizes = np.atleast_1d(np.asarray(options.get("sizes", 1.0), dtype=float))
    if sizes.ndim != 1 or not len(sizes) or not np.all(np.isfinite(sizes) & (sizes > 0)):
        raise ValueError("crack_onset.sizes: positive numbers, in units of the cell")
    out["sizes"] = sizes.tolist()
    for name, choices, default in (("criterion", STRESSES, "mean"), ("plane", PLANES, "strain")):
        out[name] = options.get(name, default)
        if out[name] not in choices:
            raise ValueError(f"crack_onset.{name}: one of {choices}, got {out[name]!r}")
    lines = options.get("lines", 8)
    if isinstance(lines, bool) or int(lines) != lines or lines < 1:
        raise ValueError(f"crack_onset.lines: a positive integer, got {lines!r}")
    out["lines"], out["turn"] = int(lines), float(options.get("turn", 30.0))
    if not 0 <= out["turn"] <= 60:
        raise ValueError("crack_onset.turn: an angle between 0 and 60 degrees")
    out["length"] = None if options.get("length") is None else float(options["length"])
    if out["length"] is not None and not out["length"] > 0:
        raise ValueError("crack_onset.length: positive")
    return out


def onset_entry_names(options) -> tuple[str, ...]:
    """The names of the scalar results of :func:`run_crack_onset` with these options: ``load_x``,
    ``length_x``..."""
    chosen = crack_onset_options(options)
    return tuple(f"{entry}_{name}" for name in chosen["stresses"] for entry in ("load", "length"))


def run_crack_onset(mesh, materials, options) -> dict:
    """The property ``crack_onset`` of the periodic mesh of a cell in its plane, with its
    ``options`` (:func:`crack_onset_options`): for each of the unit macroscopic stresses, the
    factor ``load_<name>`` under which the first crack appears and its ``length_<name>``, for the
    first of the ``sizes``; ``cracks``: the :class:`FirstCrack` of each stress and size."""
    if not isinstance(mesh, TriMesh) or not mesh.periodic:
        raise ValueError("crack_onset: the periodic mesh of a cell in its plane")
    chosen = crack_onset_options(options)
    out: dict = {}
    cracks: dict = {}
    for name, stress in chosen["stresses"].items():
        problem = CrackOnsetProblem(mesh, materials, stress=stress, plane=chosen["plane"],
                                    lines=chosen["lines"], turn=chosen["turn"],
                                    length=chosen["length"])  # fmt: skip
        found = problem.size_effect(chosen["sizes"], chosen["strength"], chosen["toughness"],
                                    stress=chosen["criterion"])  # fmt: skip
        cracks[name] = found
        out[f"load_{name}"] = float(found[0].onset.load)
        out[f"length_{name}"] = float(found[0].onset.length)
    out["cracks"] = cracks
    return out
