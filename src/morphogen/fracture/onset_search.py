"""The first crack of a porous cell or of a specimen under a load that grows.

A body that is brittle breaks from the places where its stress peaks, but not from the most
stressed of them always, nor when the stress there reaches the strength: a crack of finite length
appears where the coupled criterion of strength and energy (:mod:`morphogen.fracture.onset`) asks
for the least load. :class:`CrackOnsetProblem` looks for it on the mesh of any body of the plane:
the places are the peaks of the tension on the edges of the pores (:func:`hot_spots`), the paths
those of :func:`~morphogen.fracture.onset_body.body_path`, turned to the direction that asks for
the least load. Around a pore large before the length ``E' toughness / strength^2`` of the
material, the stress peaks count in full; around a small one they hardly do, and the cell is
stronger: :meth:`CrackOnsetProblem.size_effect` tells the strength of the same cell at any size.

The property ``crack_onset`` of the homogenization (:func:`run_crack_onset`) gives, for the
periodic mesh of a cell in its plane, the macroscopic stresses under which the first crack appears.
The first crack is not always the failure of the body: it may stop
(:attr:`~morphogen.fracture.onset.Onset.arrest`).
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
    _Body,
    _loads,
    _Mesh,
    _plane_moduli,
    _solid,
    body_path,
)
from morphogen.homogenization.materials import material_table
from morphogen.mesh.triangles import TriMesh
from morphogen.stopping import checkpoint

log = logging.getLogger("morphogen")

#: The crack that appears, in units of the first elements of its path, at least
RESOLVED = 10


@dataclass(frozen=True)
class FirstCrack:
    """The first crack of a body: its ``onset`` (its load the factor of the unit load), the
    ``path`` along which it appears, and the onsets of the ``others`` tried, by increasing
    loads; ``size``: that of the body, in units of the one meshed (the path is that of the body
    of this size)."""

    onset: Onset
    path: CrackPath
    others: tuple = ()
    size: float = 1.0

    @property
    def load(self) -> float:
        return self.onset.load

    @property
    def angle(self) -> float:
        """The direction of the crack, in degrees from the axis x."""
        return math.degrees(math.atan2(self.path.direction[1], self.path.direction[0]))

    def to_dict(self) -> dict:
        x, y = self.path.start
        return {"size": self.size, **self.onset.to_dict(), "x": x, "y": y, "angle": self.angle}


def _peaks(work: _Mesh, materials, plane: str, loads: dict, count: int, apart: float):
    """The points of the boundary where the largest tension peaks (:func:`hot_spots`), at the
    vertices of a mesh."""
    mesh, master, _ = work.opened()
    body = _Body(mesh, master, materials, plane, loads)
    s = body.stress_at_nodes()
    mean, half = 0.5 * (s[:, 0] + s[:, 1]), 0.5 * (s[:, 0] - s[:, 1])
    tension = mean + np.hypot(half, s[:, 2])
    angle = 0.5 * np.arctan2(s[:, 2], half)  # that of the largest tension
    element, k = np.nonzero(work.boundary()[work.index])
    edges = mesh.elements[element[:, None], _EDGES[k]]  # (the material on their left)
    if not loads["periodic"]:  # the sides of a specimen are where its loads are
        side = np.zeros(mesh.n_nodes, dtype=bool)
        for axis, end in _SIDES.values():
            side[mesh.side_nodes(axis, end)] = True
        edges = edges[~side[edges].any(axis=1)]
    v = mesh.nodes[edges[:, 1]] - mesh.nodes[edges[:, 0]]
    normal = np.column_stack([-v[:, 1], v[:, 0]]) / np.linalg.norm(v, axis=1)[:, None]
    inwards = np.zeros((body.master.max() + 1, 2))
    for c in (0, 1):
        np.add.at(inwards, body.master[edges[:, c]], normal)
    nodes = np.unique(edges)
    points, directions, values = [], [], []
    for node in nodes[np.argsort(-tension[nodes], kind="stable")]:
        if tension[node] <= 0 or len(points) == count:
            break
        at = mesh.nodes[node]
        gap = np.array(points).reshape(-1, 2) - at
        if loads["periodic"]:
            gap = gap - work.size * np.round(gap / work.size)
        if len(points) and np.linalg.norm(gap, axis=1).min() < apart:
            continue
        way = np.array([-math.sin(angle[node]), math.cos(angle[node])])
        points.append(at)
        directions.append(way if way @ inwards[body.master[node]] >= 0 else -way)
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
    work = _Mesh(mesh)
    points, *_ = _peaks(work, materials, plane, loads, 2 * int(count), apart)
    if not len(points):
        return np.zeros((0, 2)), np.zeros((0, 2)), np.zeros(0)

    def size(at):
        gap = at[:, None] - points
        if loads["periodic"]:
            gap = gap - work.size * np.round(gap / work.size)
        away = np.linalg.norm(gap, axis=2).min(axis=1)
        return 0.12 * apart + SPREAD * np.maximum(away - 0.5 * apart, 0.0)

    work.refine(size)
    return _peaks(work, materials, plane, loads, int(count), apart)


class CrackOnsetProblem:
    """Where, and at which load, the first crack of a body appears under a load that grows: the
    least load of the coupled criterion over the places where it may start, and its direction.

    ``mesh``, ``materials``, the unit load and ``plane``: as for :func:`body_path`. The places:
    the ``count`` first :func:`hot_spots`, or the ``starts`` given (pairs ``(point,
    direction)``). From the best of them the crack is turned by ``turn`` degrees to both sides,
    then to where a parabola through the three loads has its least (0: normal to the largest
    tension). ``length``: the longest crack, through the pores that it meets (default: a period of
    a cell, a quarter of the smaller side of the rectangle of a specimen).

    The paths (:attr:`paths`) are of the elastic body alone: once computed they serve all the
    strengths, the toughnesses and the sizes (:meth:`first`, :meth:`size_effect`). The weakest
    place of a body that a tough material or its small size protects from its peaks of stress is
    not always the most stressed: a larger ``count`` looks further."""

    def __init__(self, mesh: TriMesh, materials, *, stress=None, strain=None, forces=None,
                 supports=None, plane: str = "strain", starts: Iterable | None = None,
                 count: int = 4, turn: float = 15.0, length: float | None = None):  # fmt: skip
        self.mesh, self.materials = _solid(mesh, materials)
        self.unit = {"stress": stress, "strain": strain, "forces": forces, "supports": supports,
                     "plane": plane}  # fmt: skip
        if starts is None:
            points, directions, _ = hot_spots(self.mesh, self.materials, count=count, **self.unit)
            starts = zip(points, directions, strict=True)
        self.starts = [(np.asarray(at, dtype=float), np.asarray(way, dtype=float))
                       for at, way in starts]  # fmt: skip
        if not self.starts:
            raise ValueError("no tension on the edges of the pores: give the starts")
        self.turn = abs(float(turn))
        self.length = None if length is None else float(length)
        _positive(length=1.0 if length is None else self.length)
        #: The scale of the sizes of the first elements
        self.scale = float(self.mesh.size.min()) if length is None else self.length
        #: The paths computed: by the number of their start and their angle from its direction
        #: (in degrees), each with the size of its first elements
        self.paths: dict = {}

    def path(self, start: int, degrees: float = 0.0, smallest: float | None = None):
        """The path from the start number ``start``, turned by ``degrees`` from its direction,
        None if the body does not hold it; its first elements of the size ``smallest`` at most
        (default: a thousandth of :attr:`scale`)."""
        key = (int(start), round(float(degrees), 1))
        size = 1e-3 * self.scale if smallest is None else float(smallest)
        size = min(max(size, 1e-7 * self.scale), 0.02 * self.scale)
        known = self.paths.get(key)
        if known is None or known[1] > size * (1 + 1e-9):
            checkpoint()
            at, way = self.starts[key[0]]
            try:
                path = body_path(self.mesh, self.materials, at, _turned(way, key[1]),
                                 length=self.length, smallest=size, **self.unit)  # fmt: skip
            except ValueError as err:
                log.debug("a path is left out: %s", err)
                path = None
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

        best = [r for r in (tried(k, 0.0) for k in range(len(self.starts))) if r]
        if not best:
            raise ValueError("no path into the body from its hot spots")
        best.sort(key=lambda r: r[0].load)
        (found, _, start, _), others = best[0], tuple(r[0] for r in best[1:])
        if self.turn and math.isfinite(found.load):
            sides = [tried(start, a) for a in (-self.turn, self.turn)]
            best = [best[0], *(r for r in sides if r)]
            if len(best) == 3:
                low, high = sides[0][0].load, sides[1][0].load
                bend = low + high - 2 * found.load
                if bend > 0 and abs(high - low) < 2 * bend:
                    again = tried(start, round(-0.5 * self.turn * (high - low) / bend, 0))
                    best += [again] if again else []
            best.sort(key=lambda r: r[0].load)
        return FirstCrack(best[0][0], best[0][1], others, float(size))

    def size_effect(self, sizes, strength, toughness, *, stress: str = "mean") -> list:
        """The first cracks of the bodies ``sizes`` times as large."""
        return [self.first(strength, toughness, size=float(c), stress=stress)
                for c in np.atleast_1d(np.asarray(sizes, dtype=float))]  # fmt: skip


def first_crack(mesh: TriMesh, materials, strength, toughness, *, criterion: str = "mean",
                **options) -> FirstCrack:  # fmt: skip
    """The first crack of a body under a load that grows: that of a :class:`CrackOnsetProblem`,
    of which it takes the ``options``. ``strength`` and ``toughness``: those of the phases,
    numbers or maps; ``criterion``: how the stress is compared with the strength, by its ``mean``
    over the crack or at every ``point`` of it (:meth:`CrackOnsetProblem.first`)."""
    problem = CrackOnsetProblem(mesh, materials, **options)
    return problem.first(strength, toughness, stress=criterion)


def _turned(way: np.ndarray, degrees: float) -> np.ndarray:
    c, s = math.cos(math.radians(degrees)), math.sin(math.radians(degrees))
    return np.array([c * way[0] - s * way[1], s * way[0] + c * way[1]])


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
OPTIONS = ("strength", "toughness", "stresses", "sizes", "criterion", "plane", "places", "turn",
           "length")  # fmt: skip


def crack_onset_options(options) -> dict:
    """The options of the property ``crack_onset`` of the homogenization, checked: the ``strength``
    and the ``toughness`` of the solid phases (numbers, or maps of the phases: a stress, and an
    energy by unit area in the same units, a stress times a length); the unit macroscopic
    ``stresses``, by their names (``[xx, yy, xy]``; default ``x`` and ``y``, the two tensions); the
    ``sizes`` of the cell, in units of its own (default ``[1]``); the ``criterion``, how the stress
    over the crack is compared with the strength, by its ``mean`` (default) or at every ``point`` of
    it; ``plane``, ``strain`` (default) or ``stress``; the number of ``places`` tried (default 4),
    the angle ``turn`` by which the best crack is turned (default 15 degrees) and its longest
    ``length``, as :class:`CrackOnsetProblem` takes them."""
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
    places = options.get("places", 4)
    if isinstance(places, bool) or int(places) != places or places < 1:
        raise ValueError(f"crack_onset.places: a positive integer, got {places!r}")
    out["places"], out["turn"] = int(places), float(options.get("turn", 15.0))
    if not 0 <= out["turn"] <= 45:
        raise ValueError("crack_onset.turn: an angle between 0 and 45 degrees")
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
                                    count=chosen["places"], turn=chosen["turn"],
                                    length=chosen["length"])  # fmt: skip
        found = problem.size_effect(chosen["sizes"], chosen["strength"], chosen["toughness"],
                                    stress=chosen["criterion"])  # fmt: skip
        cracks[name] = found
        out[f"load_{name}"] = float(found[0].onset.load)
        out[f"length_{name}"] = float(found[0].onset.length)
    out["cracks"] = cracks
    return out
