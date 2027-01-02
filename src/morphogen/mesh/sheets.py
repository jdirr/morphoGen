"""Meshes of thin periodic walls: a triply periodic surface thickened along its normals.

A mesher of volumes needs elements smaller than the wall everywhere, so that the cell of a
thin sheet costs more the thinner it is. Here the surface is meshed first and thickened next:
the elements are as long as its curvature asks for, and one quadratic tetrahedron through the
thickness carries the bending of the wall.

**The surface.** The cell is a torus, cut into a grid of boxes. Each box that the surface
``f = 0`` crosses holds one vertex, and each edge of the grid whose ends lie on either side of
it gives a quadrangle of the four boxes around that edge (the dual of marching cubes; Gibson
1998): a closed mesh of the torus, whose Euler characteristic is that of the surface, without
the slivers of marching cubes. Its vertices then move, in turn, to the mean of their
neighbours and back onto the surface along the gradient of ``f``; each quadrangle is cut by its
shorter diagonal.

**The wall.** A vertex ``x`` of unit normal ``n`` gives the nodes ``x + z n``, ``z`` from
``-t/2`` to ``t/2``: each triangle becomes ``layers`` prisms, each prism three tetrahedra, cut
along the diagonals that start from the lower of two vertices, so that neighbours agree. The
nodes of the middles of the edges are thickened from the middles of the edges of the surface,
put back on it, and the elements are curved. The volume of the wall is then Steiner's,

    V = A t + (2 pi chi / 12) t^3      (a minimal surface of area A),

as long as the wall is thinner than its radii of curvature and does not touch the next one,
which the mesher checks. The elements stick out of the box rather than being cut by its faces:
the mesh is that of a whole periodic cell (``TetMesh.whole``), its nodes linked to their
translates, as the meshes of whole grains.
"""

from __future__ import annotations

from itertools import product

import numpy as np
from numba import njit
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from morphogen._utils import as_triplet
from morphogen.kernels import implicit
from morphogen.mesh.tetra import TET_EDGES, TET_FACES, TetMesh, element_volumes

#: The three tetrahedra of a prism, its vertices sorted by their numbers: (vertex, level)
_PRISM = np.array(
    [[[0, 0], [1, 0], [2, 0], [2, 1]], [[0, 0], [1, 1], [1, 0], [2, 1]],
     [[0, 0], [0, 1], [1, 1], [2, 1]]]
)  # fmt: skip


@njit(cache=True)
def _tpms(code, k, points):
    """The function of a TPMS and its gradient at points."""
    values, gradients = np.empty(len(points)), np.empty((len(points), 3))
    for i in range(len(points)):
        x, y, z = k[0] * points[i, 0], k[1] * points[i, 1], k[2] * points[i, 2]
        value, gx, gy, gz = implicit.tpms_value_gradient(code, x, y, z)
        values[i] = value
        gradients[i, 0], gradients[i, 1], gradients[i, 2] = k[0] * gx, k[1] * gy, k[2] * gz
    return values, gradients


def _function(surface, size):
    """``f(points) -> (values, gradients)`` of a surface given by its name or as such."""
    if callable(surface):
        return surface
    if surface not in implicit.SURFACES:
        raise ValueError(f"surface: a function, or one of {sorted(implicit.SURFACES)}")
    code, k = implicit.SURFACES[surface], 2.0 * np.pi / size

    def level(points):
        return _tpms(code, k, np.ascontiguousarray(points, dtype=float))

    return level


#: The places of the grid tried, in boxes: first a hair off the planes of symmetry, where a
#: surface may run through the nodes
_PLACES = ((0.0037, 0.0061, 0.0013), (0.31, 0.17, 0.43), (0.13, 0.37, 0.23), (0.43, 0.29, 0.11))
#: The thickness of a wall, in edges of the cell, above which two layers of elements are laid
_THICK = 0.1


def _nets(level, size, counts, place):
    """The dual mesh of ``f = 0`` on a periodic grid whose first node is at ``place`` (in
    boxes): a vertex per box crossed, the quadrangles around the edges crossed and the periods
    of each of their corners."""
    grid = np.indices(counts).reshape(3, -1).T
    at = (grid + np.array(place)) / counts * size
    inside = (level(at)[0] > 0.0).reshape(counts)
    corners = [np.roll(inside, tuple(-a for a in c), (0, 1, 2)) for c in product((0, 1), repeat=3)]
    crossed = np.any(corners, axis=0) & ~np.all(corners, axis=0)
    boxes = np.argwhere(crossed)
    number = np.full(counts, -1)
    number[crossed] = np.arange(len(boxes))
    quads, shifts = [], []
    for axis in range(3):
        b, c = np.eye(3, dtype=int)[(axis + 1) % 3], np.eye(3, dtype=int)[(axis + 2) % 3]
        edges = np.argwhere(inside != np.roll(inside, -1, axis))
        loop = np.stack([edges - b - c, edges - c, edges, edges - b], axis=1)
        out = inside[tuple(edges.T)]  # counter-clockwise seen from f > 0
        loop = np.where(out[:, None, None], loop[:, ::-1], loop)
        wrapped = np.mod(loop, counts)
        quads.append(number[tuple(np.moveaxis(wrapped, -1, 0))])
        shifts.append((loop - wrapped) // counts)
    middles = (boxes + 0.5 + np.array(place)) / counts * size
    return middles, np.concatenate(quads), np.concatenate(shifts)


def _is_surface(n: int, start, end, jump) -> bool:
    """Whether quadrangles, given by their sides one after the other (from ``start`` to
    ``end``, through ``jump`` periods), make a closed surface: each side once in each
    direction, and one ring of quadrangles around each of the ``n`` vertices."""
    there = np.column_stack([start, end, jump])
    back = np.column_stack([end, start, -jump])
    _, index = np.unique(np.concatenate([there, back]), axis=0, return_inverse=True)
    index = index.reshape(-1)
    m = len(start)
    if len(np.unique(index[:m])) != m or not np.array_equal(np.sort(index[:m]), np.arange(m)):
        return False
    owner = np.empty(m, dtype=int)
    owner[index[:m]] = np.arange(m)
    # the corner at the start of a side, and the one of the quadrangle across this side
    across = owner[index[m:]]
    after = np.arange(m) + np.where(np.arange(m) % 4 == 3, -3, 1)
    links = sparse.csr_matrix((np.ones(m), (np.arange(m), after[across])), shape=(m, m))
    return connected_components(links, directed=False)[0] == n


def _projected(level, points, rounds: int = 5):
    for _ in range(rounds):
        value, gradient = level(points)
        square = np.maximum(np.einsum("ij,ij->i", gradient, gradient), 1e-300)
        points = points - (value / square)[:, None] * gradient
    return points


def sheet_surface(surface="gyroid", *, cells: int = 12, cell_size=1.0, smoothing: int = 30):
    """The triangulation of a cell of a triply periodic surface (see the module): its
    vertices, its triangles and the periods (integers) of each of their corners, ``x =
    vertices[triangles] + periods * cell_size``, counter-clockwise seen from ``f > 0``.

    ``surface``: a name of the TPMS or a function of points ``(n, 3)``, periodic over the
    cell, that returns its values ``(n,)`` and its gradients ``(n, 3)``; ``cells``: the boxes
    of the grid along the shortest edge of the cell, about one edge of a triangle each;
    ``smoothing``: the number of passes that even the triangles out."""
    size = np.asarray(as_triplet(cell_size, "cell_size", positive=True), dtype=float)
    if int(cells) != cells or cells < 4:
        raise ValueError("sheet_surface: 4 boxes at least along the cell")
    counts = tuple(np.rint(size / (size.min() / int(cells))).astype(int))
    level = _function(surface, size)
    for place in _PLACES:
        points, quads, shifts = _nets(level, size, counts, place)
        if len(quads) == 0:
            raise ValueError("sheet_surface: the function does not change sign in the cell")
        n = len(points)
        start, end = quads.ravel(), np.roll(quads, -1, axis=1).ravel()
        jump = (np.roll(shifts, -1, axis=1) - shifts).reshape(-1, 3)
        if _is_surface(n, start, end, jump):
            break
    else:
        raise ValueError("sheet_surface: the grid does not tell parts of the surface apart: "
                         "more cells")  # fmt: skip
    rows, cols, jump = np.r_[start, end], np.r_[end, start], np.r_[jump, -jump]
    degree = np.bincount(rows, minlength=n).astype(float)[:, None]
    ring = sparse.csr_matrix((np.ones(len(rows)), (rows, cols)), shape=(n, n))
    offset = np.stack([np.bincount(rows, jump[:, a], n) for a in range(3)], axis=1) * size
    points = _projected(level, points)
    for _ in range(int(smoothing)):
        points = _projected(level, (ring @ points + offset) / degree, 3)
    points = _projected(level, points)
    x = points[quads] + shifts * size
    first = np.linalg.norm(x[:, 0] - x[:, 2], axis=1) <= np.linalg.norm(x[:, 1] - x[:, 3], axis=1)
    cut = np.where(first[:, None, None], [[0, 1, 2], [0, 2, 3]], [[0, 1, 3], [1, 2, 3]])
    row = np.arange(len(quads))[:, None, None]
    return points, quads[row, cut].reshape(-1, 3), shifts[row, cut].reshape(-1, 3, 3)


def sheet_mesh(surface="gyroid", thickness: float | None = None, *, cells: int = 12,
               cell_size=1.0, order: int = 2, layers: int | None = None, phase: int = 1,
               smoothing: int = 30) -> TetMesh:  # fmt: skip
    """The periodic mesh of a wall of uniform ``thickness`` around a triply periodic
    surface (see the module), for finite elements (:func:`~morphogen.homogenization.
    homogenize`), buckling and limit analysis.

    ``surface``, ``cells``, ``cell_size`` and ``smoothing``: those of :func:`sheet_surface`,
    or one cell of a TPMS of constant ``wall_thickness``
    (:class:`~morphogen.models.tpms.TPMS`), which gives its thickness too; ``order``: 1, or 2
    (curved quadratic elements, one of which bends); ``layers`` of elements through the
    thickness, by default as many as keep each at most about as thick as its triangles are
    wide, and two above a tenth of the cell (one overrates the buckling stress of such a wall
    by 5 %); ``phase``: that of the wall (the rest is not meshed)."""
    if getattr(surface, "kind", None) == "tpms":
        if surface.wall_thickness is None or surface.cells_around is not None:
            raise ValueError("sheet_mesh: a TPMS of constant wall_thickness in a box")
        thickness = surface.wall_thickness if thickness is None else thickness
        surface, cell_size = surface.surface, surface.cell_size
    size = np.asarray(as_triplet(cell_size, "cell_size", positive=True), dtype=float)
    if thickness is None or not float(thickness) > 0.0:
        raise ValueError("sheet_mesh: a positive thickness")
    if layers is None:
        slender = 0.75 * float(thickness) * int(cells) / size.min()
        layers = max(1 if float(thickness) <= _THICK * size.min() else 2, int(np.ceil(slender)))
    if int(order) not in (1, 2) or int(layers) < 1:
        raise ValueError("sheet_mesh: order 1 or 2, one layer at least")
    level = _function(surface, size)
    points, triangles, shifts = sheet_surface(
        surface, cells=cells, cell_size=size, smoothing=smoothing
    )
    # each triangle with its centroid in the box, its vertices sorted by their numbers
    centroid = points[triangles].mean(axis=1) + shifts.mean(axis=1) * size
    shifts = shifts - np.floor(centroid / size).astype(int)[:, None, :]
    row, rank = np.arange(len(triangles))[:, None], np.argsort(triangles, axis=1, kind="stable")
    triangles, shifts = triangles[row, rank], shifts[row, rank]
    if (np.diff(triangles, axis=1) == 0).any():
        raise ValueError("sheet_mesh: more cells (a triangle goes round the cell)")
    # the corners of the tetrahedra: a vertex of the surface, its periods, a height in halves of
    # a layer; those of a prism whose triangle is turned over in the other order
    layers = int(layers)
    of, up = _PRISM[:, :, 0], _PRISM[:, :, 1]
    vertex = np.tile(triangles[:, of], (layers, 1, 1)).reshape(-1, 4)
    period = np.tile(shifts[:, of], (layers, 1, 1, 1)).reshape(-1, 4, 3)
    height = 2 * (np.repeat(np.arange(layers), 3 * len(triangles))[:, None]
                  + np.tile(up, (layers * len(triangles), 1)))  # fmt: skip
    x = points[triangles] + shifts * size
    side = np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0])
    turned = np.einsum("ij,ij->i", side, _normals(level, x[:, 0])) < 0.0
    turned = np.tile(np.repeat(turned, 3), layers)
    flip = np.where(turned[:, None], [0, 2, 1, 3], [0, 1, 2, 3])
    row = np.arange(len(vertex))[:, None]
    vertex, period, height = vertex[row, flip], period[row, flip], height[row, flip]
    # a node: the edge of the surface that it stands on (a vertex: twice the same), from its
    # lower end, its height and the periods of that end
    ends = np.array([[k, k] for k in range(4)] + (TET_EDGES.tolist() if order == 2 else [])).T
    a, b = vertex[:, ends[0]], vertex[:, ends[1]]
    pa, pb = period[:, ends[0]], period[:, ends[1]]
    swap = a > b
    a, b = np.where(swap, b, a), np.where(swap, a, b)
    pa, pb = np.where(swap[..., None], pb, pa), np.where(swap[..., None], pa, pb)
    height = (height[:, ends[0]] + height[:, ends[1]]) // 2
    key = np.concatenate([a[..., None], b[..., None], pb - pa, height[..., None], pa], axis=-1)
    nodes, elements = np.unique(key.reshape(-1, 9), axis=0, return_inverse=True)
    elements = elements.reshape(len(vertex), -1)
    place, where = np.unique(nodes[:, :5], axis=0, return_inverse=True)
    middle = 0.5 * (points[place[:, 0]] + points[place[:, 1]] + place[:, 2:5] * size)
    middle = _projected(level, middle)
    z = (nodes[:, 5] / (2.0 * layers) - 0.5) * float(thickness)
    where = where.reshape(-1)
    wall = middle[where] + z[:, None] * _normals(level, middle)[where]
    _check_room(wall[np.abs(z) > 0.49 * thickness], middle, size, float(thickness))
    # the faces that bound the cell: free, with a translate
    _, same = np.unique(nodes[:, :6], axis=0, return_inverse=True)
    corners = np.sort(elements[:, :4][:, TET_FACES], axis=2).reshape(-1, 3)
    _, own, free = np.unique(corners, axis=0, return_inverse=True, return_counts=True)
    _, own2, twice = np.unique(np.sort(same.reshape(-1)[corners], axis=1), axis=0,
                               return_inverse=True, return_counts=True)  # fmt: skip
    outer = (free[own.reshape(-1)] == 1) & (twice[own2.reshape(-1)] == 2)
    mesh = TetMesh(wall + nodes[:, 6:9] * size, elements, np.full(len(elements), int(phase)),
                   np.zeros(3), size, periodic=True, whole=True, outer=outer.reshape(-1, 4),
                   metadata={"thickness": float(thickness)})  # fmt: skip
    if element_volumes(mesh.nodes, mesh.elements).min() <= 0.0:
        raise ValueError("sheet_mesh: elements turned inside out: more cells, or a thinner wall")
    return mesh


def _normals(level, points):
    gradient = level(points)[1]
    return gradient / np.linalg.norm(gradient, axis=1, keepdims=True)


def _check_room(faces, middle, size, thickness: float) -> None:
    """Whether the points of the faces of the wall are as far from its surface as half its
    thickness: else it meets itself, or is thicker than its radii of curvature allow."""
    middle, faces = (np.mod(x / size, 1.0) % 1.0 * size for x in (middle, faces))
    near = cKDTree(middle, boxsize=size).query(faces)[0].min()
    if near < 0.499 * thickness:
        raise ValueError(
            f"sheet_mesh: the wall of thickness {thickness:g} meets itself or folds (a point of "
            f"its faces at {near:g} from its middle): a thinner wall, or the mesh of its volume "
            "(conforming_mesh)"
        )
