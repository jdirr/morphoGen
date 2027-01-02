"""Walls and struts in one model: tubes filled with a lattice, lattices with skins, their
stiffness and their buckling (theory notes, §461).

*Walls.* A :class:`Wall` is a parallelogram of a laminate or of any plate
(:func:`~morphogen.shells.elements.plate_section`), cut into the flat shells of
:class:`~morphogen.shells.elements.FlatShells`. Walls that share nodes along their edges make
tubes and boxes (:func:`prism_tube`, :func:`square_tube`), two on the faces of a lattice its
:func:`skins`.

*Struts.* They are the beams of :mod:`morphogen.lattices.buckling`: a
:class:`~morphogen.lattices.buckling.StrutFrame`, its struts cut into Timoshenko beams after
their stiffened ends. :func:`strut_filler` cuts one out of a periodic lattice, to the size of a
box.

*Ties.* A node of the frame that lies on a wall, within half the thickness and the radius of
its struts, is bonded to it: it follows the rigid motion nearest, in least squares, to the
displacements ``u_i`` of the wall at points ``p_i`` of the contour of the strut,

    ``min Σ |u + θ × (p_i - x) - u_i|²`` over the motion ``(u, θ)`` of the node at ``x``,

so that the strut pushes on the wall along its contour, and its moments enter it as couples of
forces: a moment at one point of a plate would turn it without bound as its elements shrink.
The points are anywhere in the elements: the meshes of the walls need not follow the struts.

*Stiffness and buckling.* :meth:`WallStrutModel.static` gives the displacements under the
conditions of :mod:`morphogen.lattices.conditions`, the resultants of the walls and the axial
forces of the struts; :meth:`WallStrutModel.buckling` the critical factors of that state, the
eigenvalues of ``(K + λ K_g) φ = 0``, ``K_g`` from the membrane forces of the walls and the
axial forces of the struts, and for each mode the share of its elastic energy in each part and
the share of each in the work that drives it.

*Limits.* Small displacements before buckling, elastic materials, a perfect bond; the thickness
of the walls where they meet and where the struts end is counted in both."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import scipy.sparse as sp
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from morphogen.lattices.buckling import BucklingModel, StrutFrame, _eigen, factorize
from morphogen.lattices.conditions import Load, NodeSelection, _axis, components_of, loads_of
from morphogen.lattices.joints import END_FRACTION, PENALTY_FACTOR
from morphogen.shells.elements import FlatShells, PlateSection, plate_section

__all__ = [
    "Wall",
    "WallBuckling",
    "WallStrutModel",
    "WallStrutState",
    "prism_tube",
    "skins",
    "square_tube",
    "strut_filler",
]

#: The distance under which two nodes of walls are one, over the size of the walls
MERGE = 1e-6
#: The number of points of the contour of a strut on a wall whose motion it follows
CONTOUR = 12
#: The name of the struts among the parts of a model
STRUTS = "struts"


# -- the walls ---------------------------------------------------------------------------------


@dataclass(frozen=True)
class Wall:
    """A flat wall: the parallelogram of the vectors ``side_1`` and ``side_2`` from its
    ``corner``, at the middle of its thickness; its ``section``
    (:func:`~morphogen.shells.elements.plate_section`: a laminate, whose angles are counted
    from ``side_1`` and whose plies go from the bottom to the top along the normal ``side_1 ×
    side_2``, or a plate); its ``divisions`` into elements along the two sides; its ``name``; its
    round ``holes``, each ``(s, t, diameter)``: its centre ``corner + s side_1 + t side_2`` and its
    diameter. Around a hole, a block of the grid is cut into rings that close on the circle; the
    edges of the wall keep their divisions."""

    corner: np.ndarray
    side_1: np.ndarray
    side_2: np.ndarray
    section: PlateSection
    divisions: tuple[int, int]
    name: str = ""
    holes: tuple[tuple[float, float, float], ...] = ()

    def __post_init__(self) -> None:
        for key in ("corner", "side_1", "side_2"):
            object.__setattr__(self, key, np.asarray(getattr(self, key), dtype=float).reshape(3))
        if not np.linalg.norm(np.cross(self.side_1, self.side_2)) > 0:
            raise ValueError("wall: two sides that are not parallel")
        object.__setattr__(self, "section", plate_section(self.section))
        divisions = tuple(int(n) for n in self.divisions)
        if len(divisions) != 2 or min(divisions) < 1:
            raise ValueError("wall: divisions along its two sides, one element at least")
        object.__setattr__(self, "divisions", divisions)
        object.__setattr__(self, "holes", tuple(tuple(map(float, h)) for h in self.holes))
        if self.holes:
            self._blocks()

    @property
    def normal(self) -> np.ndarray:
        """The unit normal ``side_1 × side_2``."""
        n = np.cross(self.side_1, self.side_2)
        return n / np.linalg.norm(n)

    @property
    def area(self) -> float:
        """The area of the wall, less that of its holes."""
        full = float(np.linalg.norm(np.cross(self.side_1, self.side_2)))
        return full - 0.25 * math.pi * sum(d * d for _, _, d in self.holes)

    def points(self, s, t) -> np.ndarray:
        """The points ``corner + s side_1 + t side_2``."""
        s, t = np.asarray(s, dtype=float)[..., None], np.asarray(t, dtype=float)[..., None]
        return self.corner + s * self.side_1 + t * self.side_2

    def coordinates(self, points) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The coordinates ``s`` and ``t`` of the feet of points on the plane of the wall, and
        their heights over it along the normal."""
        r = np.asarray(points, dtype=float).reshape(-1, 3) - self.corner
        basis = np.column_stack([self.side_1, self.side_2, self.normal])
        s, t, z = np.linalg.solve(basis, r.T)
        return s, t, z

    def mesh(self) -> tuple[np.ndarray, np.ndarray]:
        """The nodes of the wall and its elements (four nodes, turning about the normal)."""
        n1, n2 = self.divisions
        t, s = np.meshgrid(np.linspace(0, 1, n2 + 1), np.linspace(0, 1, n1 + 1), indexing="ij")
        first = (np.arange(n2)[:, None] * (n1 + 1) + np.arange(n1)).ravel()
        quads = np.column_stack([first, first + 1, first + n1 + 2, first + n1 + 1])
        points = self.points(s.ravel(), t.ravel())
        if not self.holes:
            return points, quads
        kept = np.ones((n2, n1), dtype=bool)
        points, rings = [points], []
        count = len(points[0])
        for (s0, t0, diameter), (i0, i1, j0, j1) in zip(self.holes, self._blocks(), strict=True):
            kept[j0:j1, i0:i1] = False
            i = np.r_[np.arange(i0, i1), np.full(j1 - j0, i1), np.arange(i1, i0, -1),
                      np.full(j1 - j0, i0)]  # fmt: skip
            j = np.r_[np.full(i1 - i0, j0), np.arange(j0, j1), np.full(i1 - i0, j1),
                      np.arange(j1, j0, -1)]  # fmt: skip
            border = j * (n1 + 1) + i
            centre = self.points(s0, t0)
            arm = points[0][border] - centre
            reach = np.linalg.norm(arm, axis=1)
            radius = 0.5 * diameter
            # rings of about square elements: the steps along a ray grow with the radius
            layers = max(2, round(len(border) * math.log(np.median(reach) / radius) / math.tau))
            share = np.arange(1, layers + 1) / layers
            inner = centre + arm / reach[:, None] * (reach * (radius / reach) ** share[:, None])[
                :, :, None]  # fmt: skip
            points.append(inner.reshape(-1, 3))
            m = len(border)
            ring = np.vstack([border, count + np.arange(layers * m).reshape(layers, m)])
            after = np.roll(ring, -1, axis=1)
            rings.append(np.stack([ring[:-1], after[:-1], after[1:], ring[1:]], axis=-1)
                         .reshape(-1, 4))  # fmt: skip
            count += layers * m
        points = np.vstack(points)
        quads = np.vstack([quads[kept.ravel()], *rings])
        used, index = np.unique(quads, return_inverse=True)  # the nodes inside the holes go
        return points[used], index.reshape(-1, 4)

    def _blocks(self) -> list[tuple[int, int, int, int]]:
        """The lines ``(i0, i1, j0, j1)`` of the grid that bound the rings of each hole: about
        twice its diameter, within the wall and apart from one another."""
        out = []
        n = self.divisions
        e1, e2 = self.side_1, self.side_2
        # the distance between the lines of the grid, across them
        pitch = [float(np.linalg.norm(np.cross(e1, e2)) / np.linalg.norm(e)) / k
                 for e, k in ((e2, n[0]), (e1, n[1]))]  # fmt: skip
        for s0, t0, diameter in self.holes:
            radius = 0.5 * diameter
            if not radius > 0:
                raise ValueError("wall: a hole of positive diameter")
            block = []
            for x, k, step in ((s0, n[0], pitch[0]), (t0, n[1], pitch[1])):
                away = max(2.0 * radius, radius + step) / step
                lo = max(0, round(x * k - away))
                hi = min(k, round(x * k + away))
                while lo > 0 and (x * k - lo) * step < 1.1 * radius:
                    lo -= 1
                while hi < k and (hi - x * k) * step < 1.1 * radius:
                    hi += 1
                if min(x * k - lo, hi - x * k) * step < 1.02 * radius:
                    raise ValueError(f"wall {self.name!r}: a hole that leaves no edge")
                block += [lo, hi]
            for a0, a1, b0, b1 in out:
                if block[0] < a1 and a0 < block[1] and block[2] < b1 and b0 < block[3]:
                    raise ValueError(f"wall {self.name!r}: holes too near for its divisions")
            out.append(tuple(block))
        return out


def _cuts(length: float, size: float) -> int:
    return max(1, round(length / size))


def prism_tube(corners, height: float, section, size: float, *, base: float = 0.0) -> list[Wall]:
    """The walls of a tube along z from ``base`` to ``base + height``, one on each side of
    the polygon ``corners`` (k x 2, counterclockwise, the middle line of its walls), cut into
    elements of about ``size``. The angles of a laminate are counted from the axis of the tube,
    its plies go from the inside to the outside."""
    p = np.asarray(corners, dtype=float).reshape(-1, 2)
    if len(p) < 3:
        raise ValueError("prism_tube: three corners at least")
    q = np.roll(p, -1, axis=0)
    if not np.sum(p[:, 0] * q[:, 1] - q[:, 0] * p[:, 1]) > 0:
        raise ValueError("prism_tube: the corners counterclockwise")
    if not (height > 0 and size > 0):
        raise ValueError("prism_tube: a positive height and a positive size of elements")
    along = np.array([0.0, 0.0, float(height)])
    walls = []
    for k in range(len(p)):  # from the next corner back: the normal z × (p - q) is outward
        side = np.append(p[k] - q[k], 0.0)
        cuts = (_cuts(height, size), _cuts(float(np.linalg.norm(side)), size))
        walls.append(Wall([*q[k], base], along, side, section, cuts, f"side {k + 1}"))
    return walls


def square_tube(width: float, height: float, section, size: float, *,
                base: float = 0.0) -> list[Wall]:  # fmt: skip
    """The four walls of a square tube along z, its middle line from 0 to ``width`` along x and
    y (:func:`prism_tube`)."""
    w = float(width)
    return prism_tube([[0, 0], [w, 0], [w, w], [0, w]], height, section, size, base=base)


def skins(frame: StrutFrame, section, size: float, *, axis="z") -> list[Wall]:
    """Two walls on the lowest and the highest faces of a frame along ``axis``, over the box
    of its nodes, their inner faces on the nodes: the plies go from the lattice outwards, the
    angles are counted from the next axis (x for z)."""
    k = _axis(axis)
    a, b = (k + 1) % 3, (k + 2) % 3
    used = np.unique(frame.struts)
    lo, hi = frame.nodes[used].min(axis=0), frame.nodes[used].max(axis=0)
    plate = plate_section(section)
    half = 0.5 * plate.thickness
    e = np.eye(3)
    length = hi - lo
    cuts = (_cuts(length[a], size), _cuts(length[b], size))
    top = np.where(np.arange(3) == k, hi + half, lo)
    low = lo - half * e[k] + length[b] * e[b]
    return [Wall(low, length[a] * e[a], -length[b] * e[b], plate, cuts, "lower skin"),
            Wall(top, length[a] * e[a], length[b] * e[b], plate, cuts, "upper skin")]  # fmt: skip


def strut_filler(lattice, lower, upper, *, young: float, poisson: float, density: float = 0.0,
                 origin=None, cut: str = "xyz", keep=None) -> StrutFrame:  # fmt: skip
    """The struts of a periodic ``lattice`` of space inside the box from ``lower`` to
    ``upper``: those that cross its faces normal to the axes ``cut`` are cut there, those that
    cross the others left out. ``lattice``: a model whose realizations
    keep the graph of their cell (an ``auxetic_lattice`` of space), a realization, this
    :class:`~morphogen.models.shapes.CellGraph`, or a
    :class:`~morphogen.homogenization.frames.SpaceFrame`; ``origin``: where the corner of a
    cell is (None: at ``lower``); ``keep``: a function of the ends of the struts (k x 2 x 3)
    that tells which ones stay. Young's modulus, Poisson's ratio and the density are those of
    their solid."""
    first, vectors, radii, periods = _periodic_struts(lattice)
    lo, hi = np.asarray(lower, dtype=float), np.asarray(upper, dtype=float)
    if not np.all(hi > lo):
        raise ValueError("strut_filler: lower and upper, the corners of a box")
    if set(cut) - set("xyz"):
        raise ValueError("strut_filler: cut, some of the axes x, y and z")
    first = first + (lo if origin is None else np.asarray(origin, dtype=float))
    tol = 1e-7 * float(np.linalg.norm(hi - lo))
    corners = np.stack(np.meshgrid(*zip(lo, hi, strict=True), indexing="ij"), axis=-1)
    corners = np.linalg.solve(periods, corners.reshape(-1, 3).T)  # in periods (3 x 8)
    ends, sizes = [], []
    for a, v, radius in zip(first, vectors, radii, strict=True):
        own = np.linalg.solve(periods, np.column_stack([a, a + v]))
        low = np.ceil(corners.min(axis=1) - own.max(axis=1) - 1e-9)
        high = np.floor(corners.max(axis=1) - own.min(axis=1) + 1e-9)
        cells = [np.arange(p, q + 1) for p, q in zip(low, high, strict=True)]
        shift = np.stack(np.meshgrid(*cells, indexing="ij"), axis=-1).reshape(-1, 3)
        p = a + shift @ periods.T
        enter, leave = np.zeros(len(p)), np.ones(len(p))
        for c in range(3):
            if abs(v[c]) < tol:
                leave[(p[:, c] < lo[c] - tol) | (p[:, c] > hi[c] + tol)] = -1.0
            else:
                t = np.sort(np.stack([(lo[c] - p[:, c]) / v[c], (hi[c] - p[:, c]) / v[c]]), axis=0)
                if "xyz"[c] not in cut:
                    leave[(t[0] > tol / abs(v[c])) | (t[1] < 1.0 - tol / abs(v[c]))] = -1.0
                enter, leave = np.maximum(enter, t[0]), np.minimum(leave, t[1])
        inside = (leave - enter) * np.linalg.norm(v) > tol
        ends.append(np.stack([p + enter[:, None] * v, p + leave[:, None] * v], axis=1)[inside])
        sizes.append(np.full(int(inside.sum()), radius))
    ends, sizes = np.concatenate(ends), np.concatenate(sizes)
    if keep is not None and len(ends):
        chosen = np.asarray(keep(ends), dtype=bool)
        ends, sizes = ends[chosen], sizes[chosen]
    if not len(ends):
        raise ValueError("strut_filler: no strut in the box")
    nodes, ids = _merged(ends.reshape(-1, 3), tol)
    return StrutFrame(nodes, ids.reshape(-1, 2), sizes, young, poisson, density)


def _periodic_struts(lattice) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """The first end, the vector and the radius of each strut of a cell, and the periods (in
    the columns of a matrix)."""
    if hasattr(lattice, "cell_domain"):
        lattice = lattice.generate(lattice.cell_domain(1), seed=0)
    graph = getattr(lattice, "cell_graph", lattice)
    if hasattr(graph, "widths") and graph.dimension == 3 and not np.any(graph.roles):
        return (graph.nodes[graph.edges[:, 0]], graph.vectors(), 0.5 * graph.widths,
                np.diag(graph.period))  # fmt: skip
    if hasattr(graph, "torsion") and graph.area is not None:  # a SpaceFrame
        first = graph.nodes[graph.beams[:, 0]]
        vectors = graph.nodes[graph.beams[:, 1]] + graph.shifts @ graph.lattice.T - first
        return first, vectors, np.sqrt(graph.area / math.pi), np.asarray(graph.lattice)
    raise ValueError("strut_filler: a lattice of struts of space, without rigid nodes")


def _merged(points: np.ndarray, tol: float) -> tuple[np.ndarray, np.ndarray]:
    """The points without those within ``tol`` of another, and the index of each in them."""
    pairs = cKDTree(points).query_pairs(tol, output_type="ndarray")
    n = len(points)
    links = sp.coo_matrix((np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n))
    _, label = connected_components(links, directed=False)
    _, first, index = np.unique(label, return_index=True, return_inverse=True)
    order = np.argsort(np.argsort(first))  # the nodes in the order in which they came
    return points[np.sort(first)], order[index.ravel()]


# -- the results -------------------------------------------------------------------------------


@dataclass
class WallStrutState:
    """A static state of a model: the ``displacements`` of its nodes (n x 6), the
    ``reactions`` of the nodes of the walls and of the frame (forces and moments; zero where
    nothing is held), the ``resultants`` of the elements of the walls (m x 4 x 6, in the axes of
    each wall), the ``axial`` forces of the beams (positive in tension), the elastic ``energy``
    of each part and the ``load``: under prescribed displacements, the force that works in the
    largest of them, else the force applied."""

    model: WallStrutModel = field(repr=False)
    displacements: np.ndarray = field(repr=False)
    reactions: np.ndarray = field(repr=False)
    resultants: np.ndarray = field(repr=False)
    axial: np.ndarray = field(repr=False)
    energy: dict[str, float]
    load: float
    shift: float | None = None

    @property
    def stiffness(self) -> float | None:
        """The load over the largest prescribed displacement (None without one)."""
        return None if self.shift is None else self.load / self.shift

    def shares(self) -> dict[str, float]:
        """The share of each part in the elastic energy: under one prescribed displacement, its
        share of the load."""
        total = sum(self.energy.values())
        return {k: v / total for k, v in self.energy.items()}

    def wall_resultants(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """The centres of the elements of a wall and their mean resultants ``(N11, N22, N12,
        M11, M22, M12)`` in its axes (for :meth:`~morphogen.laminates.clt.Laminate.
        first_ply_failure`)."""
        chosen = self.model.elements_of(name)
        return self.model.shells.centres[chosen], self.resultants[chosen].mean(axis=1)


@dataclass
class WallBuckling:
    """The buckling of a state: the critical ``factors`` of its loads, ascending, the
    ``modes`` (k x n x 6, their largest translation 1), the share of each part in their elastic
    ``energy`` and in the work of the loads that ``drives`` them (k values for each part;
    negative for a part that holds the mode back)."""

    state: WallStrutState = field(repr=False)
    factors: np.ndarray
    modes: np.ndarray = field(repr=False)
    energy: dict[str, np.ndarray]
    drives: dict[str, np.ndarray]

    @property
    def loads(self) -> np.ndarray:
        """The critical loads: the factors times the load of the state."""
        return self.factors * self.state.load

    def rows(self) -> list[dict]:
        """One row per mode: its factor, its load, the share of each part in its energy and in
        what drives it."""
        return [
            {"mode": k + 1, "factor": float(f), "load": float(load),
             **{f"energy in {p}": float(v[k]) for p, v in self.energy.items()},
             **{f"driven by {p}": float(v[k]) for p, v in self.drives.items()}}
            for k, (f, load) in enumerate(zip(self.factors, self.loads, strict=True))
        ]  # fmt: skip


# -- the model ---------------------------------------------------------------------------------


@dataclass
class _Base:
    """The nodes and the links that the selections of the conditions read."""

    nodes: np.ndarray
    struts: np.ndarray


class WallStrutModel:
    """The ``walls`` and the strut ``frame`` of one structure (see the module); either may be
    left out. ``elements``, ``joints``, ``rule``, ``factor``, ``fraction`` and ``shear``: the
    beams of the struts (:class:`~morphogen.lattices.buckling.BucklingModel`). ``tie``: whether
    the nodes of the frame that lie on a wall are bonded to it; ``reach``: how far from the
    middle of the wall they may be (None: half its thickness and the radius of the struts).

    The nodes are those of the walls, then those of the frame (their indices in a selection of
    nodes: :attr:`n_wall_nodes` and on), then the inner nodes of the struts."""

    def __init__(self, walls=(), frame: StrutFrame | None = None, *, elements: int = 4,
                 joints: str = "penalized", rule="angle", factor: float = PENALTY_FACTOR,
                 fraction: float = END_FRACTION, shear="cowper", tie: bool = True,
                 reach: float | None = None):  # fmt: skip
        self.walls = tuple(walls)
        if not self.walls:
            raise ValueError("a model of walls: one wall at least (struts alone: BucklingModel)")
        names = [w.name or f"wall {k + 1}" for k, w in enumerate(self.walls)]
        if len(set(names)) != len(names) or STRUTS in names:
            raise ValueError(f"walls: distinct names, none of them {STRUTS!r}")
        self.names = names
        self._mesh_walls()
        self.frame = frame
        self.beams = None
        if frame is not None:
            self.beams = BucklingModel(frame, elements, joints=joints, rule=rule, factor=factor,
                                       fraction=fraction, shear=shear)  # fmt: skip
        #: the nodes of the frame bonded to a wall, and the index of that wall
        self.tied: dict[int, int] = {}
        self._transformed(tie, reach)

    # -- the meshes ------------------------------------------------------------------------

    def _mesh_walls(self) -> None:
        points, quads, owner, sections, directions = [], [], [], [], []
        count = 0
        for k, wall in enumerate(self.walls):
            p, q = wall.mesh()
            points.append(p)
            quads.append(q + count)
            count += len(p)
            owner.append(np.full(len(q), k))
            sections += [wall.section] * len(q)
            directions.append(np.broadcast_to(wall.side_1, (len(q), 3)))
        every = np.vstack(points)
        self._tol = MERGE * float(np.linalg.norm(every.max(axis=0) - every.min(axis=0)))
        nodes, index = _merged(every, self._tol)
        #: the wall of each element
        self.owner = np.concatenate(owner)
        self._wall_nodes = np.split(index, np.cumsum([len(p) for p in points])[:-1])
        self._matching(nodes)
        self.shells = FlatShells(
            nodes,
            index[np.vstack(quads)],
            np.array([s.abd for s in sections]),
            np.array([s.shear for s in sections]),
            np.vstack(directions),
        )
        self.n_wall_nodes = len(nodes)

    def _matching(self, nodes: np.ndarray) -> None:
        """Refuses walls that touch along a line without the same nodes there."""
        for k, wall in enumerate(self.walls):
            own = np.unique(self._wall_nodes[k])
            others = np.setdiff1d(np.arange(len(nodes)), own)
            s, t, z = wall.coordinates(nodes[others])
            e1, e2 = (self._tol / np.linalg.norm(v) for v in (wall.side_1, wall.side_2))
            on = (np.abs(z) < self._tol) & (s > -e1) & (s < 1 + e1) & (t > -e2) & (t < 1 + e2)
            for j, other in enumerate(self.names):
                if j != k and np.any(np.isin(others[on], self._wall_nodes[j])):
                    raise ValueError(
                        f"walls {self.names[k]!r} and {other!r} touch where they do not share "
                        "their nodes: the same divisions along their common line"
                    )

    def elements_of(self, name: str) -> np.ndarray:
        """The elements of a wall, by its name."""
        if name not in self.names:
            raise KeyError(f"{name!r}: one of the walls {', '.join(self.names)}")
        return np.flatnonzero(self.owner == self.names.index(name))

    @property
    def masses(self) -> dict[str, float]:
        """The mass of each wall, and that of the struts."""
        out = {name: wall.section.mass * wall.area
               for name, wall in zip(self.names, self.walls, strict=True)}  # fmt: skip
        if self.beams is not None:
            out[STRUTS] = float(self.beams.masses().sum())
        return out

    def _bond(self, node: np.ndarray, radius: float, reach: float | None):
        """The wall nearest to a node of the frame, if within reach: its index and the rows of
        the motion of the node over the degrees of freedom of the walls."""
        best, where = math.inf, None
        for k, wall in enumerate(self.walls):
            s, t, _ = wall.coordinates(node)
            foot = wall.points(np.clip(s, 0, 1), np.clip(t, 0, 1))[0]
            gap = float(np.linalg.norm(node - foot))
            limit = 0.5 * wall.section.thickness + radius if reach is None else float(reach)
            if gap <= limit * (1.0 + 1e-9) + self._tol and gap < best - self._tol:
                best, where = gap, (k, foot)
        if where is None:
            return None
        k, foot = where
        wall = self.walls[k]
        if wall.holes:
            raise ValueError(f"wall {self.names[k]!r}: struts on a wall with holes")
        e1 = wall.side_1 / np.linalg.norm(wall.side_1)
        e2 = np.cross(wall.normal, e1)
        turn = 2.0 * math.pi * np.arange(CONTOUR)[:, None] / CONTOUR
        s, t, _ = wall.coordinates(foot + radius * (np.cos(turn) * e1 + np.sin(turn) * e2))
        s, t = np.clip(s, 0.0, 1.0), np.clip(t, 0.0, 1.0)  # a strut on the edge of a wall
        n1, n2 = wall.divisions
        i = np.minimum((s * n1).astype(int), n1 - 1)
        j = np.minimum((t * n2).astype(int), n2 - 1)
        element = int(np.flatnonzero(self.owner == k)[0]) + j * n1 + i
        motion = self.shells.motion(element, 2 * (s * n1 - i) - 1, 2 * (t * n2 - j) - 1)
        arm = wall.points(s, t) - node
        rigid = np.zeros((CONTOUR, 3, 6))  # u + θ × arm, the arms over the radius
        rigid[:, :, :3] = np.eye(3)
        rigid[:, 0, 4], rigid[:, 0, 5] = arm[:, 2], -arm[:, 1]
        rigid[:, 1, 3], rigid[:, 1, 5] = -arm[:, 2], arm[:, 0]
        rigid[:, 2, 3], rigid[:, 2, 4] = arm[:, 1], -arm[:, 0]
        rigid[:, :, 3:] /= radius
        nearest = np.linalg.pinv(rigid.reshape(-1, 6)).reshape(6, CONTOUR, 3)
        nearest[3:] /= radius
        rows = np.einsum("akj,kjd->kad", nearest, motion)
        return k, self.shells.dofs[element], rows

    def _transformed(self, tie: bool, reach: float | None) -> None:
        """``T``: the degrees of freedom of all the nodes from the independent ones, those of
        the walls, then those of the nodes of the frame that are free."""
        ns = self.n_wall_nodes
        if self.beams is None:
            self.nodes = self.shells.nodes
            self.transform = sp.identity(6 * ns, format="csr")
            self._reduced = np.arange(ns)
            self._base = _Base(self.nodes, self._links())
            return
        beams, frame = self.beams, self.frame
        self.nodes = np.vstack([self.shells.nodes, beams.mesh.nodes])
        radius = np.zeros(frame.n_nodes)
        np.maximum.at(radius, frame.struts.ravel(), np.repeat(frame.radii, 2))
        rows, cols, vals = [], [], []
        if tie:
            for n in np.flatnonzero(beams.independent[: frame.n_nodes]):
                bond = self._bond(frame.nodes[n], radius[n], reach)
                if bond is None:
                    continue
                k, dofs, blocks = bond
                self.tied[int(n)] = k
                at = 6 * beams.index[n] + np.arange(6)
                rows.append(np.broadcast_to(at[None, :, None], blocks.shape).ravel())
                cols.append(np.broadcast_to(dofs[:, None, :], blocks.shape).ravel())
                vals.append(blocks.ravel())
        reduced = beams.n_reduced // 6
        bound = np.zeros(reduced, dtype=bool)
        bound[beams.index[list(self.tied)]] = True
        free = np.flatnonzero(~bound)
        columns = (6 * free[:, None] + np.arange(6)).ravel()
        own = sp.csr_matrix((np.ones(len(columns)), (columns, np.arange(len(columns)))),
                            shape=(6 * reduced, len(columns)))  # fmt: skip
        held = sp.csr_matrix(
            (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols)))
            if vals else (6 * reduced, 6 * ns), shape=(6 * reduced, 6 * ns))  # fmt: skip
        self.transform = sp.vstack([
            sp.hstack([sp.identity(6 * ns), sp.csr_matrix((6 * ns, len(columns)))]),
            beams.transform @ sp.hstack([held, own]),
        ]).tocsr()  # fmt: skip
        # the independent node of each node of the walls and of the frame (-1: it follows others)
        place = np.full(reduced, -1, dtype=np.int64)
        place[free] = ns + np.arange(len(free))
        of_frame = np.full(frame.n_nodes, -1, dtype=np.int64)
        known = beams.index[: frame.n_nodes] >= 0
        of_frame[known] = place[beams.index[: frame.n_nodes][known]]
        self._reduced = np.concatenate([np.arange(ns), of_frame])
        self._base = _Base(self.nodes[: ns + frame.n_nodes],
                           np.vstack([self._links(), frame.struts + ns]))  # fmt: skip

    def _links(self) -> np.ndarray:
        q = self.shells.quads
        return np.vstack([q[:, [0, 1]], q[:, [2, 3]]])

    # -- stiffness -------------------------------------------------------------------------

    def _assembled(self, shells=None, beams=None) -> sp.csr_matrix:
        """The matrix of all the nodes from the blocks of the elements and of the beams."""
        n = 6 * len(self.nodes)
        out = sp.csr_matrix((n, n))
        ns = 6 * self.n_wall_nodes
        for blocks, dofs in ((shells, self.shells.dofs),
                             (beams, None if beams is None else self.beams.dofs + ns)):  # fmt: skip
            if blocks is None:
                continue
            size = dofs.shape[1]
            rows = np.repeat(dofs, size, axis=1).ravel()
            cols = np.tile(dofs, (1, size)).ravel()
            out = out + sp.csr_matrix((blocks.ravel(), (rows, cols)), shape=(n, n))
        return out

    def _project(self, matrix) -> sp.csr_matrix:
        return (self.transform.T @ matrix @ self.transform).tocsr()

    def _conditions(self, conditions) -> tuple[np.ndarray, dict[int, float]]:
        """The forces on all the nodes and the prescribed independent degrees of freedom."""
        f = np.zeros(6 * len(self.nodes))
        values: dict[int, float] = {}
        for load in loads_of(conditions):
            if load.kind == "gravity":
                f += self._weight(np.asarray(load.value, dtype=float))
                continue
            nodes = load.where.select(self._base)
            if load.kind in ("fixed", "displacement"):
                own = self._reduced[nodes]
                own = own[own >= 0]  # the others follow a wall or a rigid node
                if not len(own):
                    raise ValueError(
                        f"{load.label}: selects no node that is free to be held "
                        f"({load.where.describe()}); a node bonded to a wall follows it"
                    )
                for c, v in load.prescribed().items():
                    values.update(dict.fromkeys((6 * own + c).tolist(), float(v)))
                continue
            if not len(nodes):
                raise ValueError(f"{load.label}: selects no node ({load.where.describe()})")
            share = 1.0 if load.per_node else 1.0 / len(nodes)
            offset = 0 if load.kind == "force" else 3
            # of the shape of the indices: np.add.at reads past a vector that it must repeat
            each = np.broadcast_to(share * np.asarray(load.value, dtype=float), (len(nodes), 3))
            np.add.at(f, 6 * nodes[:, None] + offset + np.arange(3), each)
        if not values:
            raise ValueError("conditions: at least one fixed or prescribed displacement")
        return f, values

    def _weight(self, g: np.ndarray) -> np.ndarray:
        f = np.zeros(6 * len(self.nodes))
        mass = np.array([w.section.mass for w in self.walls])[self.owner] * self.shells.areas
        for a in range(4):
            np.add.at(f, 6 * self.shells.quads[:, a, None] + np.arange(3),
                      0.25 * mass[:, None] * g)  # fmt: skip
        if self.beams is not None:
            weight = 0.5 * self.beams.masses()[:, None] * g
            for end in (0, 1):
                at = 6 * (self.n_wall_nodes + self.beams.mesh.elements[:, end])
                np.add.at(f, at[:, None] + np.arange(3), weight)
        return f

    def compression(self, axis="z", shortening: float = 1.0, *, ends: str = "clamped",
                    within: float = 0.0) -> list[Load]:  # fmt: skip
        """The conditions of a crush between two platens normal to ``axis``: the nodes on the
        lowest and on the highest planes (the ends of the walls and of the struts), and those
        at a distance ``within`` of them, held across the axis and brought together by
        ``shortening``; their rotations held (``clamped``) or free (``hinged``)."""
        if ends not in ("clamped", "hinged"):
            raise ValueError("ends: clamped or hinged")
        k = _axis(axis)
        height = self._base.nodes[np.unique(self._base.struts), k]
        lo, hi = float(height.min()), float(height.max())
        tol = float(within) + self._tol
        every = self._base.nodes[:, k]
        used = np.zeros(len(every), dtype=bool)
        used[self._base.struts] = True
        bottom = np.flatnonzero(used & (every <= lo + tol))
        top = np.flatnonzero(used & (every >= hi - tol))
        held = {"xyz"[c]: 0.0 for c in range(3)}
        if ends == "clamped":
            held |= dict.fromkeys(("rx", "ry", "rz"), 0.0)
        return [
            Load("fixed", NodeSelection(nodes=tuple(bottom.tolist())),
                 components=components_of("all" if ends == "clamped" else "xyz"), name="bottom"),
            Load("displacement", NodeSelection(nodes=tuple(top.tolist())),
                 value=held | {"xyz"[k]: -float(shortening)}, name="top"),
        ]  # fmt: skip

    def _solve(self, conditions):
        f, values = self._conditions(conditions)
        k = self._project(self._assembled(self.shells.ke, self.beams and self.beams.ke))
        fr = self.transform.T @ f
        held = np.fromiter(values, dtype=np.int64, count=len(values))
        given = np.zeros(k.shape[0])
        given[held] = list(values.values())
        free = np.setdiff1d(np.arange(k.shape[0]), held)
        kff = k[free][:, free].tocsc()
        try:
            lu = factorize(kff)
        except ValueError as exc:
            raise ValueError("a part is free to move under these conditions") from exc
        q = given.copy()
        q[free] = lu.solve(fr[free] - k[free] @ given)
        if not np.all(np.isfinite(q)):
            raise ValueError("a part is free to move under these conditions")
        return f, fr, k, kff, lu, q, given, free

    def static(self, conditions) -> WallStrutState:
        """The linear response to conditions (see the module)."""
        return self._state(*self._solve(conditions))

    def _state(self, f, fr, k, _kff, _lu, q, given, _free) -> WallStrutState:
        u = (self.transform @ q).reshape(-1, 6)
        r = k @ q - fr
        count = len(self._base.nodes)
        reactions = np.zeros((count, 6))
        own = self._reduced >= 0
        reactions[own] = r.reshape(-1, 6)[self._reduced[own]]
        reactions[np.abs(reactions) < 1e-9 * max(np.abs(r).max(initial=0.0), 1e-300)] = 0.0
        shells = u[: self.n_wall_nodes]
        axial = np.zeros(0)
        if self.beams is not None:
            axial = self.beams.axial_forces(u[self.n_wall_nodes :])
        largest = float(np.abs(given.reshape(-1, 6)[:, :3]).max(initial=0.0))
        if largest > 0:
            load, shift = float(r @ given) / largest, largest
        else:
            load, shift = float(np.linalg.norm(f.reshape(-1, 6)[:, :3].sum(axis=0))), None
        return WallStrutState(self, u, reactions, self.shells.resultants(shells), axial,
                              self._parts(u, self.shells.ke, self.beams and self.beams.ke, 0.5),
                              load, shift)  # fmt: skip

    def _parts(self, u, shells, beams, scale: float) -> dict[str, float]:
        """The quadratic form of the blocks of the elements in ``u``, by part."""
        v = u[self.shells.quads].reshape(-1, 24)
        each = np.bincount(self.owner, np.einsum("md,mde,me->m", v, shells, v, optimize=True),
                           minlength=len(self.walls))  # fmt: skip
        out = {name: float(scale * e) for name, e in zip(self.names, each, strict=True)}
        if beams is not None:
            b = u[self.n_wall_nodes :].ravel()[self.beams.dofs]
            out[STRUTS] = float(scale * np.einsum("md,mde,me->", b, beams, b, optimize=True))
        return out

    def buckling(self, conditions, modes: int = 4) -> WallBuckling:
        """The critical factors of the loads and displacements of ``conditions`` (see the
        module), the lowest positive ones."""
        solved = self._solve(conditions)
        state = self._state(*solved)
        kff, lu, free = solved[3], solved[4], solved[7]
        shells = self.shells.geometric(state.resultants[:, :, :3])
        beams = None if self.beams is None else self.beams.geometric(state.axial)
        kg = self._project(self._assembled(shells, beams))[free][:, free].tocsc()
        factors, phi = _eigen(kff, kg, int(modes), lu)
        shapes = np.zeros((len(factors), len(self.nodes), 6))
        energy: dict[str, list[float]] = {}
        drives: dict[str, list[float]] = {}
        q = np.zeros(self.transform.shape[1])
        for i in range(len(factors)):
            q[free] = phi[:, i]
            u = (self.transform @ q).reshape(-1, 6)
            u /= np.abs(u[:, :3]).max()
            shapes[i] = u
            for out, parts in (
                (energy, self._parts(u, self.shells.ke, self.beams and self.beams.ke, 1.0)),
                (drives, self._parts(u, shells, beams, -1.0)),
            ):
                total = sum(parts.values())
                for name, value in parts.items():
                    out.setdefault(name, []).append(value / total)
        return WallBuckling(
            state,
            factors,
            shapes,
            {name: np.array(v) for name, v in energy.items()},
            {name: np.array(v) for name, v in drives.items()},
        )
