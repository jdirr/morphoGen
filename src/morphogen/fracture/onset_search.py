"""The first crack of a porous cell or of a specimen under a load that grows.

A body that is brittle breaks from the places where its stress peaks, but not from the most
stressed of them always, nor when the stress there reaches the strength: a crack of finite length
appears where the coupled criterion of strength and energy (:mod:`morphogen.fracture.onset`) asks
for the least load. :class:`CrackOnsetProblem` looks for it on the mesh of any body of the plane:
the places are the peaks of the tension on the edges of the pores (:func:`hot_spots`), from each of
which it ranks the lines of every direction by the state of the uncracked body
(:mod:`morphogen.fracture.onset_lines`), and computes the paths of the first ones by finite elements
(:func:`~morphogen.fracture.onset_body.body_path`). Around a pore much larger than the length ``E'
toughness / strength^2`` of the material, the stress peaks count in full; around a much smaller one
they hardly do, and the cell is stronger: :meth:`CrackOnsetProblem.size_effect` tells the strength
of the same cell at any size.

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

from morphogen.fracture.onset import STRESSES, CrackPath, Onset, _positive
from morphogen.fracture.onset_body import (
    _EDGES,
    _SIDES,
    PLANES,
    SPREAD,
    _loads,
    _plane_moduli,
    _solid,
    body_path,
)
from morphogen.fracture.onset_lines import CrackLines, _BodyState, _turned_by
from morphogen.homogenization.materials import material_table
from morphogen.mesh.triangles import TriMesh
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The crack that appears, in units of the first elements of its path, at least
RESOLVED = 10
#: The angle between two of the lines that are ranked from the same place, in degrees
TURN = 5.0
#: The places from which lines are ranked, for each line that the finite elements compute
PLACES = 6
#: The next lines of the ranking are computed too, up to three times as many as asked, while their
#: estimates are within this factor of the least load found
NEAR = 1.1
#: The least sine of the angle between a crack and the edge where it starts: below it (15 degrees)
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
    element, k = np.nonzero(state.work.boundary()[state.work.index])
    edges = state.mesh.elements[element[:, None], _EDGES[k]]
    if not state.loads["periodic"]:
        side = np.zeros(state.mesh.n_nodes, dtype=bool)
        for axis, end in _SIDES.values():
            side[state.mesh.side_nodes(axis, end)] = True
        edges = edges[~side[edges].any(axis=1)]
    return edges


def _peaks(state: _BodyState, count: int, apart: float):
    """The points of the boundary where the largest tension peaks (:func:`hot_spots`), at the
    vertices of a mesh."""
    work, mesh, body, loads, s = state.work, state.mesh, state.body, state.loads, state.stress
    mean, half = 0.5 * (s[:, 0] + s[:, 1]), 0.5 * (s[:, 0] - s[:, 1])
    tension = mean + np.hypot(half, s[:, 2])
    angle = 0.5 * np.arctan2(s[:, 2], half)  # that of the largest tension
    edges = _edges(state)
    v = mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]]
    v = v / np.linalg.norm(v, axis=1)[:, None]
    inwards, ahead = np.zeros((2, body.master.max() + 1, 2))
    for c, sign in ((0, -1.0), (1, 1.0)):
        np.add.at(inwards, body.master[edges[:, c]], np.column_stack([-v[:, 1], v[:, 0]]))
        np.add.at(ahead, body.master[edges[:, c]], sign * v)
    slit = np.linalg.norm(inwards, axis=1) < 0.1  # (at its tip the normals of its lips cancel)
    inwards[slit] = ahead[slit]
    inwards /= np.maximum(np.linalg.norm(inwards, axis=1), 1e-300)[:, None]
    unit = 0.0 if loads["strain"] is None else np.abs(body.moduli).max() * np.abs(body.macro).max()
    floor = 1e-6 * max(float(np.abs(s).max(initial=0.0)), float(unit))  # (a cell cut in two)
    nodes = np.unique(edges)
    points, directions, values = [], [], []
    for node in nodes[np.argsort(-tension[nodes], kind="stable")]:
        if tension[node] <= floor or len(points) == count:
            break
        way = np.array([-math.sin(angle[node]), math.cos(angle[node])])
        lean = float(way @ inwards[body.master[node]])
        if abs(lean) < LEAN:
            continue
        at = mesh.nodes[node]
        gap = np.array(points).reshape(-1, 2) - at
        if loads["periodic"]:
            gap = gap - work.size * np.round(gap / work.size)
        if len(points) and np.linalg.norm(gap, axis=1).min() < apart:
            continue
        points.append(at)
        directions.append(way if lean > 0 else -way)
        values.append(float(tension[node]))
    return np.array(points).reshape(-1, 2), np.array(directions).reshape(-1, 2), np.array(values)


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
    apart = 0.05 * float(mesh.size.min()) if apart is None else float(apart)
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

    def size(at):
        gap = at[:, None] - points
        if state.loads["periodic"]:
            gap = gap - state.work.size * np.round(gap / state.work.size)
        away = np.linalg.norm(gap, axis=2).min(axis=1)
        return 0.12 * apart + SPREAD * np.maximum(away - 0.5 * apart, 0.0)

    fine = _BodyState(state.work.mesh, state.materials, state.plane, state.loads, size)
    return _peaks(fine, count, apart)


class CrackOnsetProblem:
    """Where, and at which load, the first crack of a body appears under a load that grows: the
    least load of the coupled criterion over the places where it may start, and its direction.

    ``mesh``, ``materials``, the unit load and ``plane``: as for :func:`body_path`. The places: the
    first :func:`hot_spots`, six times as many as the ``lines`` (:data:`PLACES`), or the ``starts``
    given (pairs ``(point, direction)``, the most dangerous first). The lines from each of them,
    turned by up to ``turn`` degrees to both sides (0: normal to the largest tension), are ranked by
    an estimate of their loads (:class:`~morphogen.fracture.onset_lines.CrackLines`). The finite
    elements then compute ``lines`` of them: straight from the two most stressed places, and the
    first ones of the ranking; the next ones too, up to three times as many in all, while their
    estimates are within 10 % of the least load found (:data:`NEAR`); and they turn the best one
    until its load is the least. ``length``: the longest crack, through the pores that it meets
    (default: a period of a cell, a quarter of the smaller side of the rectangle of a specimen).

    The paths (:attr:`paths`) are of the elastic body alone: once computed they serve all the
    strengths, the toughnesses and the sizes (:meth:`first`, :meth:`size_effect`). Around large
    pores the most stressed place breaks first. Pores finer than the length ``E' toughness /
    strength^2`` share a crack that cuts through several ligaments: the line counts more than its
    first point, and the straight lines from the most stressed places may ask for several times the
    load of the weakest one. In fourteen cells of 1 to 17 pores (8 to 38 % of them, tensions and
    shears, radii from 17 times that length to a 600th of it), the load found was that of the
    weakest of 300 lines, or less, to 0.4 % in 68 cases of 70, and 1.3 and 3.6 % above it in the two
    others; three times as many ``lines`` found nothing weaker, but for 0.5 % in one case."""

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
        #: Whether anything holds the body under its unit load: its pores may cut it in two
        self.held = state.held
        if not self.held and forces is not None:
            raise ValueError("forces: the supports do not hold the body, or its pores cut it in "
                             "two")  # fmt: skip
        if starts is None:
            starts = _places(state, PLACES * self.count) if self.held else []
        #: The places where the first crack may appear and its directions there (none: nothing
        #: pulls on the edges of the body)
        self.starts = [(np.asarray(at, dtype=float), np.asarray(way, dtype=float))
                       for at, way in starts]  # fmt: skip
        steps = round(self.turn / TURN)
        #: The angles of the lines that are ranked
        self.angles = np.linspace(-self.turn, self.turn, 2 * steps + 1) if steps else np.zeros(1)
        reach = self.length
        if reach is None and not loads["periodic"]:
            reach = 0.25 * float(self.mesh.size.min())
        #: The lines and the estimates of their loads
        self.ranked = CrackLines(state, self.starts, self.angles, reach)
        #: The scale of the sizes of the first elements
        self.scale = float(self.mesh.size.min()) if length is None else self.length
        #: The paths computed, by the number of their start and their angle from its direction
        #: (in degrees), each with the size of its first elements
        self.paths: dict = {}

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

        def tried(start, degrees):
            finest = least / size / 50  # of the elements of the body as meshed
            for _ in range(4):
                path = self.path(start, degrees, finest)
                if path is None:
                    return None
                path = path.scaled(size)
                found = path.onset(strength, toughness, stress=stress)
                if found.length >= RESOLVED * size * self.paths[start, round(degrees, 1)][1]:
                    break
                finest = 0.5 * found.length / size / RESOLVED
            return found, path, start, degrees

        found: dict = {}

        def add(start, degrees) -> bool:
            key = (start, round(float(degrees), 1))
            if key not in found and abs(key[1]) <= self.turn + 1e-9:
                result = tried(*key)
                if result is not None:
                    found[key] = result
                    return True
            return False

        def load(key):
            return found[key][0].load

        for start in range(min(2, self.count, len(self.starts))):  # the most stressed places
            add(start, 0.0)
        guess, own = self.ranked.loads(strength, toughness, size, stress), {}
        for start, degrees in sorted(guess, key=guess.get):  # the first ones of the ranking
            estimate, most = guess[start, degrees], NEAR * min(map(load, found), default=math.inf)
            if not math.isfinite(estimate) or len(found) >= 3 * self.count:
                break
            if len(found) >= self.count and estimate > most:
                break
            mine = own.setdefault(start, [])  # (two at most from a place, and not side by side)
            if len(mine) < 2 and all(abs(a - degrees) > 1.5 * TURN for a in mine):
                if add(start, degrees):
                    mine.append(degrees)
        if not found:
            raise ValueError("no path into the body from its hot spots")
        for _ in range(3 if len(self.angles) > 1 else 0):  # turned as long as it breaks sooner
            best = min(found, key=load)
            if not any([add(best[0], best[1] + a) for a in (-TURN, TURN)]):
                break
        best = min(found, key=load)
        sides = [(best[0], round(best[1] + a, 1)) for a in (-TURN, TURN)]
        if all(s in found for s in sides) and math.isfinite(load(best)):
            low, high = map(load, sides)
            bend = low + high - 2 * load(best)
            if 0 < bend < math.inf:  # (the least of a parabola)
                add(best[0], best[1] + round(-0.5 * TURN * (high - low) / bend, 0))
        least = min(map(load, found))
        for key, (path, _) in list(self.paths.items()):  # those that other sizes had computed
            if path is not None and key not in found:
                if path.scaled(size).onset(strength, toughness, stress=stress).load < least:
                    add(*key)
        ranked = [found[key] for key in sorted(found, key=load)]
        others = tuple(r[0] for r in ranked[1:])
        return FirstCrack(ranked[0][0], ranked[0][1], others, float(size))

    def size_effect(self, sizes, strength, toughness, *, stress: str = "mean") -> list:
        """The first cracks of the bodies ``sizes`` times as large. The lines that one of them
        makes compute serve the others: the smaller the body, the higher the load."""
        sizes = np.atleast_1d(np.asarray(sizes, dtype=float)).tolist()
        for _ in range(min(len(sizes), 2)):
            out = [self.first(strength, toughness, size=c, stress=stress) for c in sizes]
        return out


def first_crack(mesh: TriMesh, materials, strength, toughness, *, criterion: str = "mean",
                **options) -> FirstCrack:  # fmt: skip
    """The first crack of a body under a load that grows: that of a :class:`CrackOnsetProblem`,
    of which it takes the ``options``. ``strength`` and ``toughness``: those of the phases,
    numbers or maps; ``criterion``: how the stress is compared with the strength, by its ``mean``
    over the crack or at every ``point`` of it (:meth:`CrackOnsetProblem.first`)."""
    problem = CrackOnsetProblem(mesh, materials, **options)
    return problem.first(strength, toughness, stress=criterion)


def _places(state: _BodyState, count: int) -> list:
    """The places from which the lines are ranked: the two most stressed (:func:`hot_spots`), and
    the next peaks of the tension on the mesh as it is; none where nothing pulls."""
    apart = 0.05 * float(state.work.mesh.size.min())
    points, ways, _ = _refined(state, min(2, count), apart)
    out = list(zip(points, ways, strict=True))
    for at, way in zip(*_peaks(state, count, apart)[:2], strict=True):
        gap = np.array([p for p, _ in out]).reshape(-1, 2) - at
        if state.loads["periodic"]:
            gap = gap - state.work.size * np.round(gap / state.work.size)
        if len(out) < count and np.linalg.norm(gap, axis=1).min(initial=math.inf) >= apart:
            out.append((at, way))
    return out


def _least_length(materials, plane, strength, toughness) -> float:
    """The least of ``E' toughness / strength^2`` over the phases."""
    out = math.inf
    for phase, material in materials.items():
        table = material_table(np.array([phase]), {phase: material}, "elastic")
        pair = {}
        for name, value in (("strength", strength), ("toughness", toughness)):
            if isinstance(value, Mapping) and phase not in value:
                raise ValueError(f"{name}: none for phase {phase}")
            pair[name] = float(value[phase] if isinstance(value, Mapping) else value)
        _positive(**pair)
        modulus = 1 / np.linalg.inv(_plane_moduli(table, plane)[0])[0, 0]
        out = min(out, modulus * pair["toughness"] / pair["strength"] ** 2)
    return float(out)


# --- the property of the homogenization ----------------------------------------------------

#: The options of the property ``crack_onset`` (:func:`crack_onset_options`)
OPTIONS = ("strength", "toughness", "stresses", "sizes", "criterion", "plane", "lines", "turn",
           "length")  # fmt: skip


def crack_onset_options(options) -> dict:
    """The options of the property ``crack_onset`` of the homogenization, checked: the ``strength``
    and the ``toughness`` of the solid phases (numbers, or maps of the phases: a stress, and an
    energy by unit area in the same units, a stress times a length); the unit macroscopic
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
            value = {int(p): float(v) for p, v in value.items()}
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
