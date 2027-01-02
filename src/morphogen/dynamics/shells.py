"""Thin walls as shells: the mesh of an explicit simulation (:func:`morphogen.io.
write_radioss`) whose elements are the mid-surfaces of the walls, each with its thickness.

A wall a hundredth of a cell thick asks for a hundred voxels per cell, and for a time step
that a wave takes to cross one of them; its mid-surface asks for a few elements along the
wall, whose bending is carried by points through the thickness, and for a time step as much
longer. :func:`shell_mesh` meshes the walls of a morphology that knows them: the ribs of a
plane lattice extruded along an axis (``auxetic_lattice`` and its re-entrant, arrowhead,
star... cells, by the graph of their beams), those of a ``folded`` one and the strips of a
``crossed`` one. :func:`sandwich_shells` adds the two face sheets of a panel, their
mid-planes half a thickness away from the edges of the core, which are tied to them.

What a mid-surface leaves out: the solid that the walls share at their junctions is counted
in each of them (the mass is that of the lengths times the widths), and the thickness has
to be small beside the wall (:attr:`ShellMesh.slenderness`)."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, field

import numpy as np

#: Walls whose median length is under this many thicknesses are no thin walls: the inputs of
#: OpenRadioss are written with a warning
THIN = 5.0


@dataclass
class ShellMesh:
    """A mesh of 4-node shells: ``nodes`` (n, 3), ``elements`` (m, 4) of their mid-surfaces,
    the ``thickness`` and ``phase`` of each, the box of the morphology (``lower``,
    ``upper``), the nodes of its faces (``node_sets``: ``x0``, ``x1``, ... ``z1``) and the
    ``ties`` of a sandwich: ``{nodes, phase, distance}``, nodes that follow the nearest point
    of the sheet of a phase at a distance."""

    nodes: np.ndarray
    elements: np.ndarray
    thickness: np.ndarray
    phase: np.ndarray
    lower: np.ndarray
    upper: np.ndarray
    node_sets: dict[str, np.ndarray] = field(default_factory=dict)
    ties: list[dict] = field(default_factory=list)
    slenderness: float = math.inf

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    def areas(self) -> np.ndarray:
        """The area of each element (half the cross product of its diagonals)."""
        return 0.5 * np.linalg.norm(self._cross(), axis=1)

    def normals(self) -> np.ndarray:
        """The unit normal of each element, by the right-hand rule on its nodes."""
        n = self._cross()
        return n / np.maximum(np.linalg.norm(n, axis=1, keepdims=True), 1e-300)

    def _cross(self) -> np.ndarray:
        x = self.nodes[self.elements]
        return np.cross(x[:, 2] - x[:, 0], x[:, 3] - x[:, 1])

    def volumes(self) -> np.ndarray:
        """The area of each element times its thickness."""
        return self.areas() * self.thickness

    def lengths(self) -> np.ndarray:
        """The characteristic length of each element: its area over its longest side."""
        x = self.nodes[self.elements]
        sides = np.linalg.norm(np.roll(x, -1, axis=1) - x, axis=2)
        return self.areas() / np.maximum(sides.max(axis=1), 1e-300)

    @property
    def solid_fraction(self) -> float:
        """The volume of the walls over that of the box."""
        return float(self.volumes().sum() / np.prod(self.upper - self.lower))


# -- the walls of a plane lattice ----------------------------------------------------------


def _pieces(graph) -> tuple[np.ndarray, np.ndarray]:
    """The walls of a cell (ends, widths), cut where they meet one another (the nodes of the
    graph, the walls that end on the side of another, those that cross)."""
    from morphogen.models.shapes import RIB

    if graph.dimension != 2:
        raise ValueError("shells: the walls of a plane lattice extruded along an axis, not the "
                         "struts of space (solid elements mesh them)")  # fmt: skip
    if np.any(graph.roles != RIB):
        raise ValueError("shells: a lattice of walls alone, without rigid nodes nor units "
                         "(solid elements mesh them)")  # fmt: skip
    a = graph.nodes[graph.edges[:, 0]]
    d = graph.vectors()
    tol = 1e-7 * float(graph.period.min())
    images = np.array([(i, j) for i in (-1, 0, 1) for j in (-1, 0, 1)]) * graph.period
    others_a = (a[None] + images[:, None]).reshape(-1, 2)
    others_d = np.tile(d, (len(images), 1))
    ends, widths = [], []
    for p, v, w in zip(a, d, graph.widths, strict=True):
        length = float(np.hypot(*v))
        cross = v[0] * others_d[:, 1] - v[1] * others_d[:, 0]
        gap = others_a - p
        skew = np.abs(cross) > 1e-9 * length * np.hypot(*others_d.T)
        with np.errstate(divide="ignore", invalid="ignore"):
            s = (gap[:, 0] * others_d[:, 1] - gap[:, 1] * others_d[:, 0]) / cross
            t = (gap[:, 0] * v[1] - gap[:, 1] * v[0]) / cross
        slack = tol / np.hypot(*others_d.T)
        met = skew & (s * length > tol) & ((1 - s) * length > tol) & (t > -slack) & (t < 1 + slack)
        cuts = np.sort(np.concatenate([[0.0], s[met], [1.0]]))
        cuts = cuts[np.concatenate([[True], np.diff(cuts) * length > tol])]
        cuts[-1] = 1.0
        for s0, s1 in itertools.pairwise(cuts):
            ends.append((p + s0 * v, p + s1 * v))
            widths.append(w)
    return np.array(ends), np.array(widths, dtype=float)


def _clip(ends, widths, lower, upper):
    """Segments of the plane cut by a box, those on its sides half as wide (the other half is
    outside)."""
    a, d = ends[:, 0], ends[:, 1] - ends[:, 0]
    tol = 1e-9 * float(np.max(upper - lower))
    t0, t1 = np.zeros(len(a)), np.ones(len(a))
    for k in range(2):
        moving = np.abs(d[:, k]) > tol
        with np.errstate(divide="ignore", invalid="ignore"):
            enter = np.where(d[:, k] > 0, lower[k] - a[:, k], upper[k] - a[:, k]) / d[:, k]
            leave = np.where(d[:, k] > 0, upper[k] - a[:, k], lower[k] - a[:, k]) / d[:, k]
        t0 = np.where(moving, np.maximum(t0, enter), t0)
        t1 = np.where(moving, np.minimum(t1, leave), t1)
        out = ~moving & ((a[:, k] < lower[k] - tol) | (a[:, k] > upper[k] + tol))
        t1 = np.where(out, -1.0, t1)
    keep = (t1 - t0) * np.hypot(*d.T) > 1e3 * tol
    ends = np.stack([a + t0[:, None] * d, a + t1[:, None] * d], axis=1)[keep]
    widths = np.array(widths)[keep]
    for k in range(2):
        for side in (lower[k], upper[k]):
            on = np.all(np.abs(ends[:, :, k] - side) <= 1e2 * tol, axis=1)
            ends[on, :, k] = side
            widths[on] *= 0.5
    return ends, widths


def _profile(structure, lower, upper) -> tuple[np.ndarray, np.ndarray]:
    """The walls of a plane lattice within a rectangle of its plane (ends, widths)."""
    graph = structure.cell_graph
    if graph is None:
        raise ValueError("shells: a lattice of walls (auxetic_lattice...), not a continuum")
    ends, widths = _pieces(graph)
    origin = structure.origin[list(structure._axes)]
    first = np.floor((lower - origin) / graph.period).astype(int) - 2
    last = np.ceil((upper - origin) / graph.period).astype(int) + 2
    i, j = np.meshgrid(np.arange(first[0], last[0]), np.arange(first[1], last[1]), indexing="ij")
    moves = origin + np.column_stack([i.ravel(), j.ravel()]) * graph.period
    tiled = (ends[None] + moves[:, None, None]).reshape(-1, 2, 2)
    ends, widths = _clip(tiled, np.tile(widths, len(moves)), lower, upper)
    if not len(ends):
        raise ValueError("shells: no wall in the box")
    return ends, widths


def _cut(ends, widths, axis: int, at) -> tuple[np.ndarray, np.ndarray]:
    """Segments cut at the coordinates ``at`` along ``axis``."""
    for c in np.atleast_1d(at):
        a, b = ends[:, 0, axis], ends[:, 1, axis]
        tol = 1e-9 * float(np.max(np.abs(ends)) + 1.0)
        across = (np.minimum(a, b) < c - tol) & (np.maximum(a, b) > c + tol)
        if not across.any():
            continue
        t = (c - a[across]) / (b[across] - a[across])
        middle = ends[across, 0] + t[:, None] * (ends[across, 1] - ends[across, 0])
        middle[:, axis] = c
        ends = np.concatenate([ends[~across], np.stack([ends[across, 0], middle], axis=1),
                               np.stack([middle, ends[across, 1]], axis=1)])  # fmt: skip
        widths = np.concatenate([widths[~across], widths[across], widths[across]])
    return ends, widths


def _levels(breaks, size: float) -> np.ndarray:
    """Coordinates from the first break to the last, through each, ``size`` apart at most."""
    breaks = np.unique(np.asarray(breaks, dtype=float))
    out = [breaks[:1]]
    for a, b in itertools.pairwise(breaks):
        n = max(1, math.ceil((b - a) / size - 1e-9))
        out.append(np.linspace(a, b, n + 1)[1:])
    return np.concatenate(out)


def _merged(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """The distinct points (within ``tol``) and the rank of each point among them."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree

    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    n = len(points)
    graph = coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    _, first, rank = np.unique(label, return_index=True, return_inverse=True)
    return points[first], rank.reshape(-1)


def _extruded(ends, widths, levels, size: float, axes, axis: int):
    """Quadrangles of segments of the plane ``axes`` extruded between the ``levels`` along
    ``axis``: nodes, elements, widths."""
    lengths = np.hypot(*(ends[:, 1] - ends[:, 0]).T)
    points, lines, owner = [], [], []
    count = 0
    for k, (a, b) in enumerate(ends):
        n = max(1, math.ceil(lengths[k] / size - 1e-9))
        points.append(a + np.linspace(0.0, 1.0, n + 1)[:, None] * (b - a))
        ids = count + np.arange(n + 1)
        lines.append(np.column_stack([ids[:-1], ids[1:]]))
        owner.append(np.full(n, k))
        count += n + 1
    plane, rank = _merged(np.concatenate(points), 1e-6 * size)
    lines, owner = rank[np.concatenate(lines)], np.concatenate(owner)
    n, m = len(plane), len(levels)
    nodes = np.empty((n * m, 3))
    nodes[:, axes[0]] = np.tile(plane[:, 0], m)
    nodes[:, axes[1]] = np.tile(plane[:, 1], m)
    nodes[:, axis] = np.repeat(levels, n)
    low = (np.arange(m - 1)[:, None] * n)[:, :, None]
    i, j = lines[:, 0][None, :, None], lines[:, 1][None, :, None]
    elements = np.concatenate([low + i, low + j, low + n + j, low + n + i], axis=2).reshape(-1, 4)
    return nodes, elements, np.tile(widths[owner], m - 1)


def _box_sets(nodes, lower, upper) -> dict[str, np.ndarray]:
    tol = 1e-7 * float(np.max(upper - lower))
    return {f"{'xyz'[k]}{side}": np.flatnonzero(np.abs(nodes[:, k] - face[k]) <= tol)
            for k in range(3) for side, face in enumerate((lower, upper))}  # fmt: skip


def _default_size(ends, widths) -> float:
    """A quarter of the median wall, at least the thickness of the thickest."""
    lengths = np.hypot(*(ends[:, 1] - ends[:, 0]).T)
    return max(0.25 * float(np.median(lengths)), float(widths.max()))


def _slenderness(ends, widths) -> float:
    """The median of the length of the walls over their thickness."""
    return float(np.median(np.hypot(*(ends[:, 1] - ends[:, 0]).T) / widths))


def shell_mesh(micro, element_size: float | None = None, *, phase: int = 1) -> ShellMesh:
    """The mid-surfaces of the walls of a morphology, meshed by quadrangles of
    ``element_size`` at most (by default a quarter of the median wall, or the thickness of
    the walls where that is larger), in its box: the walls on its faces keep the half of their
    thickness that is inside, those that leave it are cut.

    The morphology: a plane lattice of walls extruded along its axis (``auxetic_lattice``
    without rigid nodes), a ``folded`` one (its walls followed from fold to fold, whole: they
    leave the box where they zigzag across its sides, and the nodes of a face are those of the
    lattice before it was folded) or a ``crossed`` one (whose strips cross where their walls
    lie flat in the plane of the strips: the walls are then the same there; strips crossing at
    inclined walls need solid elements); or a ``sandwich`` of one of them between two plates
    (:func:`sandwich_shells`, in the phases of its layers)."""
    kind = getattr(micro, "kind", None)
    if kind == "sandwich":
        return _layered(micro, element_size)
    lower = np.asarray(micro.domain.lower, dtype=float)
    upper = np.asarray(micro.domain.upper, dtype=float)
    lattice = micro.inner if kind in ("folded", "crossed") else micro
    if not hasattr(lattice, "cell_graph"):
        raise ValueError("shells: a lattice of walls extruded along an axis (auxetic_lattice, "
                         f"folded or crossed), got {kind or type(micro).__name__}")  # fmt: skip
    if element_size is not None and not (math.isfinite(element_size) and element_size > 0):
        raise ValueError(f"element_size: > 0, got {element_size!r}")
    if lattice.cell_graph is None or lattice.dimension != 2:
        _profile(lattice, lower[:2], upper[:2])  # (says why)
    axis, axes = lattice.axis, lattice._axes
    if kind == "crossed":
        return _crossed(micro, element_size, phase)
    plane = list(axes)
    ends, widths = _profile(lattice, lower[plane], upper[plane])
    size = float(element_size or _default_size(ends, widths))
    breaks = [lower[axis], upper[axis]]
    if kind == "folded":
        breaks += list(micro.folds())
    nodes, elements, width = _extruded(ends, widths, _levels(breaks, size), size, axes, axis)
    sets = _box_sets(nodes, lower, upper)
    flat = ShellMesh(nodes, elements, width, np.full(len(elements), phase), lower, upper, sets,
                     slenderness=_slenderness(ends, widths))  # fmt: skip
    if kind == "folded":  # the sections keep their widths: the walls are thinner across
        volumes = flat.volumes()
        flat.nodes = micro.fold(nodes)
        flat.thickness = volumes / flat.areas()
    return flat


def _crossed(micro, element_size, phase: int) -> ShellMesh:
    """The mid-surfaces of the strips of a crossed lattice (see :func:`shell_mesh`)."""
    lattice = micro.inner
    lower, upper = np.asarray(micro.domain.lower), np.asarray(micro.domain.upper)
    along, across = micro.axis, micro.across
    plane = list(lattice._axes)
    where = plane.index(across)
    made, slim = [], []
    for axis, side in ((along, across), (across, along)):
        # the walls of the family in its plane (``side``, normal): for the turned one, those
        # of the lattice with the axis and the direction across exchanged
        low, high = lower[plane].copy(), upper[plane].copy()
        high[where] = low[where] + (upper - lower)[side]
        ends, widths = _profile(lattice, low, high)
        ends[:, :, where] += lower[side] - low[where]
        others = micro.strips(side)  # the strips of the other family
        ends, widths = _cut(ends, widths, where, others.ravel())
        middle = ends[:, :, where].mean(axis=1)[:, None]
        inside = np.any((middle > others[:, 0]) & (middle < others[:, 1]), axis=1)
        rise = np.abs(ends[:, 1, 1 - where] - ends[:, 0, 1 - where])
        if np.any(inside & (rise > 1e-6 * float(np.max(upper - lower)))):
            raise ValueError("shells: the strips cross at walls inclined to the plane of "
                             f"{'xyz'[along]} and {'xyz'[across]}: solid elements mesh them, or "
                             "narrower strips, or another offset")  # fmt: skip
        size = float(element_size or _default_size(ends, widths))
        slim.append(_slenderness(ends, widths))
        axes = tuple(side if a == across else a for a in plane)
        for a, b in micro.strips(axis):
            made.append(_extruded(ends, widths, _levels([a, b], size), size, axes, axis))
    counts = np.cumsum([0, *(len(n) for n, _, _ in made)])
    nodes = np.concatenate([n for n, _, _ in made])
    elements = np.concatenate([e + c for (_, e, _), c in zip(made, counts, strict=False)])
    width = np.concatenate([w for _, _, w in made])
    nodes, rank = _merged(nodes, 1e-6 * size)
    elements = rank[elements]
    _, first = np.unique(np.sort(elements, axis=1), axis=0, return_index=True)
    first.sort()  # a wall of both families counts once
    return ShellMesh(nodes, elements[first], width[first], np.full(len(first), phase), lower,
                     upper, _box_sets(nodes, lower, upper),
                     slenderness=float(min(slim)))  # fmt: skip


# -- sandwich panels -----------------------------------------------------------------------


def _layered(micro, element_size) -> ShellMesh:
    """The shells of a sandwich: a lattice of walls between two plates."""
    layers = micro.layers
    if [layer["kind"] for layer in layers] != ["plate", "model", "plate"]:
        raise ValueError("shells: a sandwich of a plate, a lattice of walls and a plate, got "
                         + ", ".join(layer["kind"] for layer in layers))  # fmt: skip
    below, layer, above = layers
    part, axis = micro.parts[1], micro.axis
    for side, face in (("lower", part.domain.lower), ("upper", part.domain.upper)):
        if abs(float(face[axis]) - layer[side]) > 1e-9 * float(np.max(micro.domain.lengths)):
            raise ValueError("shells: a sandwich whose lattice fills the thickness of its layer "
                             "(no box of another thickness)")  # fmt: skip
    core = shell_mesh(part, element_size, phase=int(layer["phase"]))
    return sandwich_shells(core, [above["upper"] - above["lower"], below["upper"] - below["lower"]],
                           axis=axis, element_size=element_size,
                           phases=(int(above["phase"]), int(below["phase"])))  # fmt: skip


def sandwich_shells(core: ShellMesh, faces, *, axis: int = 2, element_size: float | None = None,
                    phases=(2, 3)) -> ShellMesh:  # fmt: skip
    """A sandwich panel: a ``core`` of shells between two face sheets of the thicknesses
    ``faces`` (the upper, loaded one, then the lower one; one number for both), normal to
    ``axis``, meshed by quadrangles of ``element_size`` (by default that of the core, the
    square root of the mean area of its elements). The sheets cover the core, are of the
    ``phases`` (upper, lower), and the edges of the core are tied to them at half their
    thickness from their mid-planes (:attr:`ShellMesh.ties`)."""
    faces = np.broadcast_to(np.asarray(faces, dtype=float), (2,))
    if not np.all(np.isfinite(faces) & (faces > 0.0)):
        raise ValueError(f"faces: two thicknesses > 0, got {faces.tolist()}")
    letter = "xyz"[axis]
    size = float(element_size or math.sqrt(float(core.areas().mean())))
    lower, upper = np.array(core.lower, dtype=float), np.array(core.upper, dtype=float)
    tol = 1e-6 * float(np.max(upper - lower))
    plane = [k for k in range(3) if k != axis]
    start, stop = np.minimum(lower, core.nodes.min(0)), np.maximum(upper, core.nodes.max(0))
    nodes, elements = [core.nodes], [core.elements]
    thickness, phase = [core.thickness], [core.phase]
    sets, ties = {}, [dict(t) for t in core.ties]
    count = len(core.nodes)
    sides = {f"{'xyz'[k]}{s}": [core.node_sets[f"{'xyz'[k]}{s}"]] for k in plane for s in (0, 1)}
    for which, (t, q) in enumerate(zip(faces, phases, strict=True)):
        side = 1 - which  # the upper sheet first
        held = np.asarray(core.node_sets[f"{letter}{side}"])
        level = (lower, upper)[side][axis]
        if not len(held) or np.any(np.abs(core.nodes[held, axis] - level) > tol):
            raise ValueError(f"sandwich: a core that reaches its {('lower', 'upper')[side]} face "
                             f"normal to {letter} by flat edges, to tie it to its "
                             "sheet")  # fmt: skip
        u, v = (_levels([start[k], stop[k]], size) for k in plane)
        uu, vv = np.meshgrid(u, v, indexing="ij")
        sheet = np.empty((uu.size, 3))
        sheet[:, plane[0]], sheet[:, plane[1]] = uu.ravel(), vv.ravel()
        sheet[:, axis] = level + (0.5 if side else -0.5) * t
        ids = count + np.arange(uu.size).reshape(uu.shape)
        quads = np.stack([ids[:-1, :-1], ids[1:, :-1], ids[1:, 1:], ids[:-1, 1:]], axis=-1)
        nodes.append(sheet)
        elements.append(quads.reshape(-1, 4))
        thickness.append(np.full(quads.shape[0] * quads.shape[1], t))
        phase.append(np.full(quads.shape[0] * quads.shape[1], int(q)))
        sets[f"{letter}{side}"] = ids.ravel()
        for k, edges in zip(plane, ((ids[0], ids[-1]), (ids[:, 0], ids[:, -1])), strict=True):
            for s in (0, 1):
                sides[f"{'xyz'[k]}{s}"].append(edges[s])
        ties.append({"nodes": held, "phase": int(q), "distance": 0.5 * float(t)})
        count += uu.size
    lower[plane], upper[plane] = start[plane], stop[plane]
    lower[axis] -= faces[1]
    upper[axis] += faces[0]
    sets.update({k: np.unique(np.concatenate(v)) for k, v in sides.items()})
    return ShellMesh(np.concatenate(nodes), np.concatenate(elements), np.concatenate(thickness),
                     np.concatenate(phase).astype(np.int64), lower, upper, sets, ties,
                     core.slenderness)  # fmt: skip
