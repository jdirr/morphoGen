"""Meshes that follow the walls of folded structures: hexahedra drawn along the facets of the
honeycombs and sheets of :mod:`morphogen.models.miura`, and the tetrahedra they split into.

The walls of a folded structure are thin, and its stiffness is that of their bending near the
creases and the joints. A mesh that follows them puts its elements where they are needed:
long ones along the facets, short ones at the creases, a given number through the walls.
Every section of the pattern normal to the axis of its tubes is the same zigzag of walls,
shifted: the mesh is drawn once in the coordinates of that section (the two directions of the
walls) and carried along the axis, so that it is exact, periodic and without any generator.

* :func:`folded_walls`: the hexahedra (:class:`WallMesh`) of whole cells, or of a finite
  array of cells between two planes, whose lateral faces end on joints;
* :func:`folded_mesh`: the tetrahedra (:class:`~morphogen.mesh.tetra.TetMesh`) of a
  realization, for the finite elements of :mod:`morphogen.homogenization` (docs/theory.md,
  §515).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from morphogen.mesh.tetra import TET_FACES, TetMesh, tet_volumes
from morphogen.models.miura import MiuraFold, MiuraOrigami, MiuraStructure

#: The corners of a hexahedron of the mesh in its three directions
_CORNERS = np.array(
    [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]
)
#: The six tetrahedra about the long diagonal of a hexahedron (the same split on the faces
#: that two hexahedra share)
_SPLIT = np.array(
    [(0, 1, 2, 6), (0, 2, 3, 6), (0, 3, 7, 6), (0, 7, 4, 6), (0, 4, 5, 6), (0, 5, 1, 6)]
)
#: The corners of a hexahedron as a shell, its first four on one face of the wall and the last
#: four facing them on the other, for a wall thick along its first or its second direction
_SHELL = np.array([(0, 3, 7, 4, 1, 2, 6, 5), (0, 4, 5, 1, 3, 7, 6, 2)])


def graded(start: float, stop: float, n: int, grading: float = 1.5) -> np.ndarray:
    """``n`` intervals from ``start`` to ``stop``, shorter at both ends (``grading`` ``g``:
    the points ``tanh(g s) / tanh(g)``, ``s`` uniform in [-1, 1]; 0: equal intervals)."""
    s = np.linspace(-1.0, 1.0, int(n) + 1)
    if grading > 0.0:
        s = np.tanh(grading * s) / math.tanh(grading)
    return start + (stop - start) * 0.5 * (s + 1.0)


@dataclass
class WallMesh:
    """The hexahedra of the walls of a folded structure, in the axes of its pattern.

    ``nodes``; ``elements`` (8 nodes each, in the order of the three directions of the mesh:
    those of the section, then the axis of the tubes); ``thick``: which of its first two
    directions goes through the wall (0 or 1); ``joint``: whether it is a joint of two walls;
    ``grid``: the integer coordinates of each node in the three directions; ``divisions``:
    the intervals of a wall, joint included, and of half a period along the axis; ``through``:
    those through a wall; ``cells``: the cells meshed; ``fold`` and ``thickness``: the
    structure."""

    nodes: np.ndarray
    elements: np.ndarray
    thick: np.ndarray
    joint: np.ndarray
    grid: np.ndarray
    divisions: tuple[int, int]
    through: int
    cells: tuple[int, int, int]
    fold: MiuraFold
    thickness: float
    form: str = "honeycomb"
    _cache: dict = field(default_factory=dict, init=False, repr=False, compare=False)

    @property
    def n_nodes(self) -> int:
        return len(self.nodes)

    @property
    def n_elements(self) -> int:
        return len(self.elements)

    @property
    def shells(self) -> np.ndarray:
        """The elements as solid shells: four nodes on one face of the wall, then the four
        that face them on the other."""
        return np.take_along_axis(self.elements, _SHELL[self.thick], axis=1)

    def volumes(self) -> np.ndarray:
        """The volume of each hexahedron (its six tetrahedra)."""
        split = self.elements[:, _SPLIT].reshape(-1, 4)
        return tet_volumes(self.nodes, split).reshape(-1, 6).sum(axis=1)

    def columns(self) -> np.ndarray:
        """The joints of the honeycomb, lines of nodes along the axis of the tubes: the
        integer places ``(p, q)`` of their centres, at ``x = (p + q) L`` and ``y = (q - p)
        W`` of the shifted section."""
        n = self.divisions[0]
        on = self.grid[:, 2] == 0
        place = self.grid[on, :2]
        rest = np.mod(place, n)
        at = np.all(rest == 0, axis=1)
        return np.unique(place[at] // n, axis=0)

    def joint_nodes(self, place) -> np.ndarray:
        """The nodes of the joint ``place = (p, q)`` at each level of the mesh (levels x
        nodes of its section)."""
        n, m = self.divisions[0], self.through
        local = self.grid[:, :2] - n * np.asarray(place, dtype=np.int64)
        inside = np.flatnonzero(np.all((local >= 0) & (local <= m), axis=1))
        order = np.lexsort((local[inside, 1], local[inside, 0], self.grid[inside, 2]))
        return inside[order].reshape(-1, (m + 1) ** 2)

    def classes(self) -> np.ndarray:
        """The class of each node under the periods of the cells meshed (nodes that are
        translates of one another share it)."""
        n, h = self.divisions
        nx, ny, nz = self.cells
        i, j, k = self.grid.T
        if self.form == "sheet":
            key = np.stack([np.mod(i, 2 * nx * n), j, np.mod(k, 2 * nz * h)], axis=1)
        else:
            key = np.stack([np.mod(i + j, 2 * nx * n), np.mod(j - i, 2 * ny * n),
                            np.mod(k, 2 * nz * h)], axis=1)  # fmt: skip
        _, label = np.unique(key, axis=0, return_inverse=True)
        return label.ravel()

    def tetrahedra(self) -> tuple[np.ndarray, np.ndarray]:
        """The hexahedra split into six tetrahedra each (the same diagonals on the faces that
        two of them share), and, for each face of each tetrahedron
        (:data:`~morphogen.mesh.tetra.TET_FACES`), whether it is one of two free faces that
        are translates of each other: where the cells meet their images."""
        tets = self.elements[:, _SPLIT].reshape(-1, 4)
        faces = tets[:, TET_FACES].reshape(-1, 3)
        _, inverse, counts = np.unique(
            np.sort(faces, axis=1), axis=0, return_inverse=True, return_counts=True
        )
        free = counts[inverse.ravel()] == 1
        outer = np.zeros(len(faces), dtype=bool)
        label = np.sort(self.classes()[faces[free]], axis=1)
        _, inverse, counts = np.unique(label, axis=0, return_inverse=True, return_counts=True)
        outer[np.flatnonzero(free)[counts[inverse.ravel()] == 2]] = True
        return tets, outer.reshape(-1, 4)


def _axis_points(fold: MiuraFold, share: float, n: int, through: int, grading: float):
    """The places along a wall, in the unit of its length: the joint (``through`` intervals
    about 0, ``share`` long), then the wall up to the next one."""
    half = 0.5 * share
    return np.concatenate([np.linspace(-half, half, through + 1),
                           graded(half, 1.0 - half, n, grading)[1:-1]])  # fmt: skip


def folded_walls(
    model: MiuraOrigami | MiuraStructure,
    cells=1,
    *,
    size: float | None = None,
    divisions: tuple[int, int] | None = None,
    through: int = 1,
    grading: float = 1.5,
    array: bool = False,
) -> WallMesh:
    """The hexahedra of the walls of a folded structure, in the axes of its pattern (``x``
    along the corrugation, ``y`` normal to the sheets, ``z`` along the tubes).

    ``cells``: whole cells along ``x``, ``y`` and ``z`` (one number or three; a single sheet
    has one along ``y``). ``size``: about the length of the elements along the walls, or
    ``divisions``: the elements along a wall between two joints (or creases) and along half a
    period of ``z``; ``through``: the elements through the thickness; ``grading``: how much
    shorter they are at the joints and creases (:func:`graded`).

    ``array`` false: the periodic cells, whose walls stop where their images start. True: a
    finite array of the honeycomb, as it is cut for a test: the cells between the planes
    ``z = 0`` and ``z = 2 H n_z`` through creases, whole rhombic tubes that end along ``y``
    on two rows of joints, ``2 W n_y`` apart, and along ``x`` on joints as well."""
    fold, form = model.fold, model.form
    thickness = model.wall_thickness if isinstance(model, MiuraOrigami) else model.thickness
    nx, ny, nz = (int(v) for v in np.broadcast_to(np.asarray(cells, dtype=int), (3,)))
    if form == "sheet":
        ny = 1
        if array:
            raise ValueError("array: a finite array of the honeycomb (form 'honeycomb')")
    if min(nx, ny, nz) < 1 or through < 1:
        raise ValueError("cells, through: at least one")
    if (size is None) == (divisions is None):
        raise ValueError("give exactly one of 'size' and 'divisions'")
    if divisions is None:
        divisions = (max(2, math.ceil(fold.side / size)), max(2, math.ceil(fold.crease / size)))
    along, height = (int(v) for v in divisions)
    if along < 1 or height < 1:
        raise ValueError("divisions: at least one element along a wall and along its height")
    m = int(through)
    half = graded(0.0, fold.half_depth, height, grading)[:-1]
    z = np.concatenate([half + k * fold.half_depth for k in range(2 * nz)]
                       + [[2 * nz * fold.half_depth]])  # fmt: skip
    layers = len(z) - 1
    shift = fold.shift * (1.0 - np.abs(np.mod(z / fold.half_depth, 2.0) - 1.0))
    c = 0.5 * thickness * float(np.linalg.norm(fold.slopes))
    l, w = fold.half_length, fold.height
    blocks = []  # the elements of the section: their place (i, j), their thickness, a joint
    if form == "sheet":
        n = along
        for i in range(2 * nx * n):
            blocks += [(i, j, 1, False) for j in range(m)]
    else:
        n = along + m
        reach = range(-2 * (nx + ny) - 2, 2 * (nx + ny) + 3)
        if array:
            places = [(p, q) for p in reach for q in reach
                      if 0 <= p + q <= 2 * nx and -1 <= q - p <= 2 * ny - 1]  # fmt: skip
        else:
            places = [(p, q) for p in reach for q in reach
                      if 0 <= p + q < 2 * nx and 0 <= q - p < 2 * ny]  # fmt: skip
        there = set(places)
        for p, q in places:
            blocks += [(p * n + i, q * n + j, 0, True) for i in range(m) for j in range(m)]
            if not array or (p + 1, q) in there:
                blocks += [(p * n + i, q * n + j, 1, False) for i in range(m, n) for j in range(m)]
            if not array or (p, q + 1) in there:
                blocks += [(p * n + i, q * n + j, 0, False) for i in range(m) for j in range(m, n)]
    block = np.array([(i, j) for i, j, _, _ in blocks], dtype=np.int64)
    thick = np.array([k for *_, k, _ in blocks], dtype=np.int64)
    joint = np.array([v for *_, v in blocks], dtype=bool)
    base = np.repeat(np.concatenate([block, np.zeros((len(block), 1), dtype=np.int64)], axis=1),
                     layers, axis=0)  # fmt: skip
    base[:, 2] = np.tile(np.arange(layers), len(block))
    corners = (base[:, None, :] + _CORNERS[None]).reshape(-1, 3)
    grid, inverse = np.unique(corners, axis=0, return_inverse=True)
    elements = inverse.reshape(-1, 8)
    if form == "sheet":
        step = graded(0.0, 1.0, along, grading)[:-1]
        u = grid[:, 0] // n + step[np.mod(grid[:, 0], n)]  # in half-periods L
        x = u * l
        y = w * (np.abs(np.mod(u + 1.0, 2.0) - 1.0) - 0.5) + c * (2.0 * grid[:, 1] / m - 1.0)
    else:
        share = c / w  # of the length of a wall that the one it meets covers
        step = _axis_points(fold, share, along, m, grading)
        u, v = (grid[:, k] // n + step[np.mod(grid[:, k], n)] for k in (0, 1))
        x, y = (u + v) * l, (v - u) * w
    nodes = np.stack([x + shift[grid[:, 2]], y, z[grid[:, 2]]], axis=1)
    return WallMesh(nodes, elements, np.repeat(thick, layers), np.repeat(joint, layers), grid,
                    (n, height), m, (nx, ny, nz), fold, float(thickness), form)  # fmt: skip


def folded_mesh(
    micro: MiuraStructure,
    *,
    size: float | None = None,
    divisions: tuple[int, int] | None = None,
    through: int = 2,
    grading: float = 1.5,
    order: int = 2,
) -> TetMesh:
    """The tetrahedra of the walls of a realization of ``miura_origami`` in a box of whole
    cells: the hexahedra of :func:`folded_walls`, which see for ``size``, ``divisions``,
    ``through`` and ``grading``, split into six. The mesh is made of whole cells: its outer
    faces, where the walls meet their images, are not those of the box but match exactly
    (``whole``), and the phase of its elements is 1 (the voids are not meshed). ``order``
    2: tetrahedra of 10 nodes, which thin walls in bending need."""
    if not isinstance(micro, MiuraStructure):
        raise TypeError("folded_mesh: a realization of miura_origami (MiuraStructure)")
    if order not in (1, 2):
        raise ValueError("order: 1 or 2")
    axes, domain = micro.axes, micro.domain
    ratio = domain.lengths[axes] / micro.fold.period
    if micro.form == "sheet":
        ratio[1] = 1.0
    cells = np.rint(ratio).astype(int)
    if np.any(np.abs(ratio - cells) > 1e-6 * np.maximum(ratio, 1.0)) or cells.min() < 1:
        raise ValueError(
            "folded_mesh: a box of whole cells (MiuraOrigami.cell_domain); "
            "morphogen.mesh.exact.polyhedral_mesh meshes the others"
        )
    walls = folded_walls(micro, cells, size=size, divisions=divisions, through=through,
                         grading=grading)  # fmt: skip
    tets, outer = walls.tetrahedra()
    nodes = np.empty_like(walls.nodes)
    nodes[:, axes] = walls.nodes
    mesh = TetMesh(nodes + micro.origin, tets, np.ones(len(tets), dtype=np.int64), domain.lower,
                   domain.upper, periodic=domain.periodic, whole=True, outer=outer,
                   metadata={"mesher": "folded_mesh", "divisions": list(walls.divisions),
                             "through": int(through)})  # fmt: skip
    return mesh.quadratic() if order == 2 else mesh
