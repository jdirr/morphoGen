"""Strut (beam) lattices: periodic arrangements of cylindrical struts."""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass
from functools import lru_cache
from typing import ClassVar

import numpy as np
from scipy import optimize

from morphogen._utils import as_triplet, check_fraction, check_positive
from morphogen.distributions import Distribution
from morphogen.domain import Domain, Grid
from morphogen.kernels.union import UnionAccelerator
from morphogen.models import _sizes as sizes
from morphogen.models.affine import ANISOTROPY, Anisotropy, anisotropic
from morphogen.models.base import Model, param, register
from morphogen.models.union import PrimitiveUnion
from morphogen.primitives import Segments, with_periodic_images
from morphogen.seeding import SeedLike, make_rng

_CORNERS = np.array(list(itertools.product((0.0, 1.0), repeat=3)))
_FACE_CENTERS = np.array(
    [
        [0.5, 0.5, 0.0],
        [0.5, 0.5, 1.0],
        [0.5, 0.0, 0.5],
        [0.5, 1.0, 0.5],
        [0.0, 0.5, 0.5],
        [1.0, 0.5, 0.5],
    ]
)
_BODY_CENTER = np.array([[0.5, 0.5, 0.5]])


def _pairs_at(nodes_a, nodes_b, distance, same: bool):
    """Pairs of nodes (one from each set) at the given distance, in the unit cell."""
    out = []
    for i, p in enumerate(nodes_a):
        for j, q in enumerate(nodes_b):
            if same and j <= i:
                continue
            if abs(np.linalg.norm(p - q) - distance) < 1e-9:
                out.append((p, q))
    return out


def unit_cell_struts(cell, whole: bool = False) -> np.ndarray:
    """Struts of a unit cell (a name of :data:`CELLS` or a :class:`CellSpec`) in
    fractional coordinates, shape (n, 2, 3). The struts of the cells of
    :data:`CROSSING_CELLS` that cross the faces of the cube are cut there (the other part
    is that of the neighbouring cell), or left ``whole``, their middles on the faces."""
    if isinstance(cell, CellSpec):
        if cell.cell == "custom":
            base = np.asarray(cell.struts, dtype=float).reshape(-1, 2, 3)
        else:
            base = _named_struts(cell.cell)
        if cell.reinforcement is not None:
            base = np.concatenate([base, _reinforcement(cell.reinforcement, cell.axis)])
        if cell.curvature != 0.0:  # (the struts across the faces stay straight)
            base = _arcs(base, cell.curvature, cell.segments)
        name = cell.cell
    else:
        base, name = _named_struts(cell), cell
    return _cut_at_faces(base) if name in CROSSING_CELLS and not whole else base


def _cut_at_faces(struts: np.ndarray) -> np.ndarray:
    """The struts whose middle lies on a face of the cube and that cross it, each cut
    there to its half inside; the others as they are."""
    out = struts.copy()
    middle = struts.mean(axis=1)
    for axis in range(3):
        for face, sign in ((0.0, 1.0), (1.0, -1.0)):
            on = np.abs(middle[:, axis] - face) < 1e-9
            for end in (0, 1):
                beyond = on & (sign * (struts[:, end, axis] - face) < -1e-9)
                out[beyond, end] = middle[beyond]
    return out


def _named_struts(cell: str) -> np.ndarray:
    """Struts of a named unit cell in fractional coordinates, shape (n, 2, 3)."""
    h = math.sqrt(0.5)
    if cell == "cubic":
        pairs = _pairs_at(_CORNERS, _CORNERS, 1.0, True)
    elif cell == "bcc":
        pairs = _pairs_at(_BODY_CENTER, _CORNERS, math.sqrt(3.0) / 2.0, False)
    elif cell == "fcc":
        pairs = _pairs_at(_CORNERS, _FACE_CENTERS, h, False)
    elif cell == "octet":
        pairs = _pairs_at(_CORNERS, _FACE_CENTERS, h, False)
        pairs += _pairs_at(_FACE_CENTERS, _FACE_CENTERS, h, True)
    elif cell == "kelvin":
        # edges of the truncated octahedron around the body centre (Voronoi cell of the
        # bcc lattice): its vertices are the permutations of (0, +-1/4, +-1/2), its
        # square faces lie on the faces of the cell
        signs = itertools.product((-1.0, 1.0), repeat=2)
        base = {p for a, b in signs for p in itertools.permutations((0.0, 0.25 * a, 0.5 * b))}
        vertices = 0.5 + np.array(sorted(base))
        pairs = _pairs_at(vertices, vertices, 0.25 * math.sqrt(2.0), True)
    elif cell == "diamond":
        # two face-centred lattices a quarter of the diagonal apart: each node of one
        # joined to its four neighbours of the other, at the corners of a tetrahedron
        # (coordination 4, bending-dominated: the honeycomb of space)
        sites = np.vstack([_CORNERS, _FACE_CENTERS])
        inner = np.array([[0.25, 0.25, 0.25], [0.75, 0.75, 0.25], [0.75, 0.25, 0.75],
                          [0.25, 0.75, 0.75]])  # fmt: skip
        pairs = _pairs_at(inner, sites, 0.25 * math.sqrt(3.0), False)
    elif cell == "pyrochlore":
        # tetrahedra joined by their corners (the middles of the bonds of the diamond
        # lattice): six struts per node along three straight lines, coordination 6,
        # stretching-dominated with half the struts of the octet truss: the kagome of
        # space. The origin is at an eighth of the diagonal: every tetrahedron in the cell
        pairs = []
        centres = np.array([[0.0, 0.0, 0.0], [0.5, 0.5, 0.0], [0.5, 0.0, 0.5], [0.0, 0.5, 0.5]])
        even = np.array([[1, 1, 1], [1, -1, -1], [-1, 1, -1], [-1, -1, 1]]) / 8.0
        for centre in centres:
            for origin, corners in ((0.125, even), (0.375, -even)):
                vertices = centre + origin + corners
                pairs += _pairs_at(vertices, vertices, 0.25 * math.sqrt(2.0), True)
    elif cell == "octahedral":
        # the octahedron of the face centres (the inner octahedron of the octet),
        # octahedra joined by their vertices (coordination 8)
        pairs = _pairs_at(_FACE_CENTERS, _FACE_CENTERS, h, True)
    elif cell == "rhombic_dodecahedron":
        # the edges of the Voronoi cells of the fcc lattice: each tetrahedral site
        # (coordinates 1/4 or 3/4) joined to its four octahedral sites (the body centre
        # and the middles of the edges), coordination 4 and 8, bending-dominated
        tetrahedral = np.array(list(itertools.product((0.25, 0.75), repeat=3)))
        middles = [p for p in itertools.product((0.0, 0.5, 1.0), repeat=3)
                   if sorted(p).count(0.5) == 1 or p == (0.5, 0.5, 0.5)]  # fmt: skip
        pairs = _pairs_at(tetrahedral, np.array(middles), 0.25 * math.sqrt(3.0), False)
    elif cell == "fluorite":
        # the bonds of the fluorite structure: each tetrahedral site joined to the four
        # nearest nodes of the fcc lattice (the struts of the rhombic dodecahedron, moved
        # by half an edge: another cell of the same lattice)
        tetrahedral = np.array(list(itertools.product((0.25, 0.75), repeat=3)))
        sites = np.vstack([_CORNERS, _FACE_CENTERS])
        pairs = _pairs_at(tetrahedral, sites, 0.25 * math.sqrt(3.0), False)
    elif cell == "truncated_cube":
        # the edges of the regular truncated cube, whose corners leave regular octahedra
        # (the truncated cubic honeycomb): edges sqrt(2) - 1, coordination 5
        c = 1.0 - math.sqrt(0.5)
        base = {p for a, b in itertools.product((0.0, 1.0), repeat=2) for d in (c, 1.0 - c)
                for p in set(itertools.permutations((d, a, b)))}  # fmt: skip
        vertices = np.array(sorted(base))
        pairs = _pairs_at(vertices, vertices, math.sqrt(2.0) - 1.0, True)
    elif cell == "isotruss":
        # each node of the bcc lattice joined to its 8 first and 6 second neighbours
        # (Messner 2016): the half diagonals, the edges and the axes from centre to centre
        pairs = _pairs_at(_BODY_CENTER, _CORNERS, math.sqrt(3.0) / 2.0, False)
        pairs += _pairs_at(_CORNERS, _CORNERS, 1.0, True)
        neighbours = 2.0 * _FACE_CENTERS - 0.5
        pairs += _pairs_at(_BODY_CENTER, neighbours, 1.0, False)
    elif cell == "weaire_phelan":
        pairs = _weaire_phelan()
    else:
        raise ValueError(f"cell: expected one of {sorted(CELLS)}, got {cell!r}")
    return np.array([[p, q] for p, q in pairs], dtype=float)


def _weaire_phelan() -> list:
    """The edges of the Weaire-Phelan structure (Weaire & Phelan 1994) with flat faces: the
    partition of space into cells of equal volumes (1/8) around the sites of the A15
    structure, two dodecahedra (at the corners and the centre of the cube) and six
    tetrakaidecahedra. The faces between the two kinds are moved from the middles of their
    sites (power diagram) until the volumes are equal: the dodecahedron, of volume 125/1024
    in the Voronoi partition, grows by ``2^(7/3)/5``, which gives its vertices ``s/24 (1, 1,
    1)`` and ``s/32 (0, 2, 1)``, ``s = 2^(7/3)``, their signs and cyclic permutations; the
    other six are held by the symmetry. The struts whose middles are in the cube, whole."""
    s = 2.0 ** (7.0 / 3.0)
    signs = np.array(list(itertools.product((-1.0, 1.0), repeat=3)))

    def cyclic(p):  # a point with its signs and its cyclic permutations
        points = np.vstack([signs * np.roll(p, k) for k in range(3)])
        return np.unique(points + 0.0, axis=0)

    corner = np.vstack([signs * s / 24.0, cyclic((0.0, s / 16.0, s / 32.0))])
    centre = np.vstack([signs * s / 24.0, cyclic((0.0, s / 32.0, s / 16.0))])
    held = [np.roll((0.25 * k, 0.0, 0.5), j) for k in (1, 3) for j in range(3)]
    cell = np.vstack([corner, centre + 0.5, np.array(held)])
    shifts = np.array(list(itertools.product((-1.0, 0.0, 1.0), repeat=3)))
    nodes = np.unique(np.round((cell[None] + shifts[:, None]).reshape(-1, 3), 12), axis=0)
    nodes = nodes[np.all((nodes > -0.4) & (nodes < 1.4), axis=1)]
    third = math.sqrt(3.0) * (0.5 - s / 12.0)  # between the dodecahedra, along a diagonal
    held_to = math.sqrt((0.5 - s / 16.0) ** 2 + (0.25 - s / 32.0) ** 2)
    pairs = []
    for length in (s / 16.0, s * math.sqrt(21.0) / 96.0, third, held_to):
        pairs += _pairs_at(nodes, nodes, length, True)
    return [(p, q) for p, q in pairs
            if np.all((0.5 * (p + q) > -1e-9) & (0.5 * (p + q) < 1.0 + 1e-9))]  # fmt: skip


#: The unit cells of struts known by a name (:func:`unit_cell_struts`).
CELLS = (
    "cubic", "bcc", "fcc", "octet", "kelvin", "diamond", "pyrochlore", "octahedral",
    "rhombic_dodecahedron", "fluorite", "truncated_cube", "isotruss", "weaire_phelan",
)  # fmt: skip
#: The cells some of whose struts cross the faces of the cube, their middles on them.
CROSSING_CELLS = ("isotruss", "weaire_phelan")
#: Struts added to a cell along an axis: the four edges of the cube along it, or the strut
#: through its centre from face to face.
REINFORCEMENTS = ("edges", "axis")


@dataclass(frozen=True)
class CellSpec:
    """A unit cell of struts: a named cell (:data:`CELLS`) or ``custom`` struts (each six
    fractional coordinates), with struts added along an axis (``reinforcement``: the
    ``edges`` of the cube, or its ``axis`` from face to face) and the struts inside the
    cell curved into circular arcs (``curvature``: the sagitta over the length, outward
    from the centre of the cell when positive) of ``segments`` straight pieces.

    In a lattice structure (:func:`morphogen.lattices.lattice_structure`), the cells of odd
    rank along each of the axes ``mirrored`` are mirror images of the cell across it: a cell
    whose opposite faces do not match joins its neighbours so, and repeats every two cells.
    ``label`` names the family there (by default, its cell)."""

    cell: str = "octet"
    struts: tuple = ()
    reinforcement: str | None = None
    axis: int = 2
    curvature: float = 0.0
    segments: int = 8
    mirrored: tuple = ()
    label: str = ""

    @property
    def plain(self) -> bool:
        """A named cell as it is."""
        return (self.cell != "custom" and self.reinforcement is None and self.curvature == 0.0
                and not self.mirrored and not self.label)  # fmt: skip


def as_spec(cell) -> CellSpec:
    """The specification of a cell given by its name or by a :class:`CellSpec`."""
    return cell if isinstance(cell, CellSpec) else CellSpec(str(cell))


def _reinforcement(kind: str, axis: int) -> np.ndarray:
    b, c = (axis + 1) % 3, (axis + 2) % 3
    feet = [(0.0, 0.0), (1.0, 0.0), (0.0, 1.0), (1.0, 1.0)] if kind == "edges" else [(0.5, 0.5)]
    out = []
    for u, v in feet:
        p, q = np.zeros(3), np.zeros(3)
        p[b], p[c], q[b], q[c], q[axis] = u, v, u, v, 1.0
        out.append([p, q])
    return np.array(out)


def _arcs(struts: np.ndarray, curvature: float, segments: int) -> np.ndarray:
    """The struts whose middle lies inside the cell (not through its centre) as circular
    arcs of sagitta ``curvature`` times their length, bulging away from the centre of the
    cell (toward it for a negative curvature), in ``segments`` pieces; the others as they
    are."""
    out = []
    centre = np.full(3, 0.5)
    for p, q in struts:
        m = 0.5 * (p + q)
        length = float(np.linalg.norm(q - p))
        u = (q - p) / length
        d = (m - centre) - ((m - centre) @ u) * u
        inside = np.all((m > 1e-9) & (m < 1.0 - 1e-9))
        if not inside or np.linalg.norm(d) < 1e-9:
            out.append([p, q])
            continue
        n = np.sign(curvature) * d / np.linalg.norm(d)
        h = abs(curvature) * length
        radius = (0.25 * length * length + h * h) / (2.0 * h)
        half = math.asin(min(1.0, 0.5 * length / radius))
        c = m - n * (radius - h)
        t = np.linspace(-half, half, segments + 1)
        points = c + radius * (np.cos(t)[:, None] * n + np.sin(t)[:, None] * u)
        points[0], points[-1] = p, q
        out.extend([points[k], points[k + 1]] for k in range(segments))
    return np.array(out, dtype=float)


def _unique_segments(start: np.ndarray, end: np.ndarray, scale):
    """Remove duplicated struts (shared by neighbouring cells)."""
    a = np.round(start / scale, 9)
    b = np.round(end / scale, 9)
    # orient each strut so that its first endpoint is the lexicographically smaller one
    diff = b - a
    first = np.argmax(diff != 0, axis=1)
    swap = diff[np.arange(len(diff)), first] < 0
    lo = np.where(swap[:, None], b, a)
    hi = np.where(swap[:, None], a, b)
    _, idx = np.unique(np.hstack([lo, hi]), axis=0, return_index=True)
    idx.sort()
    return start[idx], end[idx]


def periodic_struts(start, end, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
    """The struts of a periodic box, each once: those that are periodic images of one
    another (the struts of opposite faces of the box) kept once, the middle of each moved
    into the box."""
    start, end = np.asarray(start, dtype=float), np.asarray(end, dtype=float)
    period = np.asarray(domain.lengths, dtype=float)
    tol = 1e-9 * float(period.max())
    middle = 0.5 * (start + end)
    wrapped = np.mod(middle - domain.lower, period)
    wrapped = np.where(np.abs(wrapped - period) <= tol, 0.0, wrapped)
    shift = domain.lower + wrapped - middle
    a, b = start + shift, end + shift
    d = b - a
    first = np.argmax(np.abs(d) > tol, axis=1)
    flip = d[np.arange(len(d)), first] < 0  # each strut with its direction one way
    d = np.where(flip[:, None], -d, d)
    keys = np.round(np.hstack([wrapped, d]) / tol)
    _, keep = np.unique(keys, axis=0, return_index=True)
    keep.sort()
    return a[keep], b[keep]


def lattice_struts(cell: str, cell_size, lower, upper) -> tuple[np.ndarray, np.ndarray]:
    """All struts of the lattice anchored at the origin whose cells (of edges
    ``cell_size``: one value or three) meet [lower, upper]."""
    cell_size = np.asarray(cell_size, dtype=float)
    unit = unit_cell_struts(cell, whole=True) * cell_size
    lo_idx = np.floor(np.asarray(lower) / cell_size).astype(int)
    hi_idx = np.ceil(np.asarray(upper) / cell_size).astype(int) - 1
    ranges = [range(lo_idx[a], max(hi_idx[a], lo_idx[a]) + 1) for a in range(3)]
    shifts = np.array(list(itertools.product(*ranges)), dtype=float) * cell_size
    start = (shifts[:, None, :] + unit[None, :, 0, :]).reshape(-1, 3)
    end = (shifts[:, None, :] + unit[None, :, 1, :]).reshape(-1, 3)
    return _unique_segments(start, end, cell_size)


#: Offset of the lattice from the voxels of the fraction estimates, in voxels: off the
#: symmetries of the cells, so that the voxels sample the struts as if at random.
_JITTER = np.array([math.sqrt(2.0) - 1.0, math.sqrt(3.0) - 1.0, math.sqrt(5.0) - 2.0]) / 2.0


def _shape(cell_size) -> tuple[float, tuple | None]:
    """The size of a cell of edges ``cell_size`` (one value or three) and its edges over
    it: the edge of a cube and None, or the cube root of the volume and three ratios of
    product 1."""
    edges = as_triplet(cell_size, "cell_size", positive=True)
    if edges[0] == edges[1] == edges[2]:
        return edges[0], None
    size = math.prod(edges) ** (1.0 / 3.0)
    return size, tuple(e / size for e in edges)


def lattice_fraction(
    cell: str, radius: float, n: int | None = None, edges: tuple | None = None
) -> float:
    """Solid volume fraction of a lattice of unit cell size 1 (voxel estimate, on about
    ``n^3`` voxels), or of the unit cell of three ``edges`` of product 1."""
    if n is None:
        n = int(np.clip(math.ceil(10.0 / radius), 48, 256))
    unit = Domain((1.0, 1.0, 1.0) if edges is None else edges, periodic=True)
    counts = (n, n, n) if edges is None else tuple(max(1, math.ceil(n * e)) for e in edges)
    step = unit.lengths / counts
    start, end = lattice_struts(cell, unit.lengths, unit.lower, unit.upper)
    shift = _JITTER * step  # voxels aligned with the struts would count them in batches
    seg = Segments(start - shift, end - shift, np.full(len(start), radius), round_caps=True)
    seg = with_periodic_images(seg, unit)
    acc = UnionAccelerator(None, seg, unit.lower, unit.upper, min_cell=2.0 / n)
    return float(acc.count(unit.lower, step, counts, 1).mean())


def _key(cell):
    """A named cell by its name (the closed forms and the caches of the names), any other
    by its specification."""
    spec = as_spec(cell)
    return spec.cell if spec.plain else spec


@lru_cache(maxsize=512)
def strut_fraction(
    cell, r: float, t: float = 0.0, n: int | None = None, edges: tuple | None = None
) -> float:
    """Solid fraction of a lattice of unit cell size 1 (or of three ``edges`` of product
    1), struts of radius ``r`` hollow with walls ``t`` (0: solid): the union of the struts
    minus that of their bores. Exact for the cubic cell, a voxel estimate on ``n^3`` voxels
    otherwise (default: 8 voxels across the walls of hollow struts, 10 across the radius of
    solid ones)."""
    hollow = 0 < t < r
    cell = _key(cell)
    if cell == "cubic":  # three orthogonal cylinders per node, minus their overlaps
        length = 3.0 if edges is None else math.fsum(edges)

        def union(x):
            return length * math.pi * x * x - 8.0 * math.sqrt(2.0) * x**3

    else:
        if n is None:
            n = int(np.clip(math.ceil(8.0 / t if hollow else 10.0 / r), 48, 256))

        def union(x):
            return lattice_fraction(cell, x, n, edges)

    return union(r) - (union(r - t) if hollow else 0.0)


@lru_cache(maxsize=128)
def strut_radius(cell: str, target: float, t: float = 0.0, edges: tuple | None = None) -> float:
    """Radius of the struts (unit cell size, or three ``edges`` of product 1) of a lattice
    of solid fraction ``target``, hollow with walls ``t``. The fraction of solid struts
    grows with their radius; that of hollow struts peaks once their bores start to fill the
    cell: the radius is taken below the peak."""
    lo, hi = max(1e-4, 1.0001 * t), 0.499 * (1.0 if edges is None else min(edges))
    if t > 0:
        radii = np.linspace(lo, hi, 25)
        k = int(np.argmax([strut_fraction(cell, r, t, 64, edges) for r in radii]))
        hi = float(radii[max(k, 1)])
    top = strut_fraction(cell, hi, t, None, edges)
    if top <= target:
        reach = f"hollow struts with walls of {t:.3g} cell" if t > 0 else "this lattice"
        raise ValueError(f"volume_fraction: at most {top:.3g} for {reach}")

    def excess(r):
        return strut_fraction(cell, r, t, None, edges) - target

    return float(optimize.brentq(excess, lo, hi, xtol=1e-5))


@register
@anisotropic
@dataclass(frozen=True)
class StrutLattice(Model):
    """Lattice of cylindrical struts with spherical nodes (spherocylinders).

    Cells: ``cubic`` (cube edges), ``bcc`` (body diagonals), ``fcc`` (face diagonals),
    ``octet`` (face diagonals and inner octahedron), ``kelvin`` (edges of the Kelvin
    foam: truncated octahedra on a bcc lattice, 24 struts per cell), ``diamond``,
    ``pyrochlore``, ``octahedral`` (the octahedron of the face centres),
    ``rhombic_dodecahedron`` (the edges of the Voronoi cells of the fcc lattice),
    ``fluorite`` (the same lattice from its fcc nodes), ``truncated_cube``, ``isotruss``
    (the bcc lattice with its second neighbours, isotropic only when its struts along the
    axes are thinner, which this model does not do) and ``weaire_phelan`` (the edges of
    the foam of Weaire and Phelan, its faces flat), or
    ``custom`` struts (``struts``: six fractional coordinates each). ``cell_size`` takes
    one edge or three: the cell is then stretched along its axes, its struts still round,
    of the radius given. ``reinforcement``
    adds the four ``edges`` of the cube along ``reinforcement_axis``, or its ``axis``
    from face to face (bcc-z, fcc-z, reinforced octet and octahedral cells), and
    ``curvature`` bends the struts inside the cell into circular arcs (the sagitta over
    the length; a curved octahedron); ``fillet`` rounds the creases where the struts meet
    (the smooth union of :mod:`morphogen.models.fillets`, of that width over the radius).
    Give the strut
    radius or the target relative density (solid volume fraction). With
    ``wall_thickness``, the struts are hollow tubes: their union minus the union of their
    bores (which join at the nodes).

    In non-periodic domains, the lattice may be turned (``rotation``: Bunge angles of its
    axes in those of the sample; it is then anchored at the centre of the domain) and
    graded: with ``radius_gradient`` (the radii at the lower and upper faces of the
    domain along ``gradient_axis``), each strut takes the radius interpolated linearly at
    its midpoint, a functionally graded lattice.

    A distribution of the strut radius draws a radius for each strut (the scatter of the
    struts of printed lattices; in a periodic box, each strut once, its periodic images
    alike); with a ``volume_fraction``, its law keeps its shape and its scale is solved on
    each realization (voxels a quarter of the mean radius wide). The theory then gives
    the mean radius and the fraction to first order, ``pi E[R^2] L_V`` (``L_V`` the length
    of the struts per unit volume; the nodes, where they overlap, left out).
    """

    name = "strut_lattice"
    phases: ClassVar[dict[int, str]] = {0: "void", 1: "struts"}
    count_label = "unit cells"

    cell: str = param(
        "octet",
        doc="Unit cell: cubic, bcc, fcc, octet, kelvin, diamond, pyrochlore, octahedral, "
        "rhombic_dodecahedron, fluorite, truncated_cube, isotruss, weaire_phelan or custom",
        kind="str",
    )
    cell_size: float | tuple = param(
        1.0, doc="Edge of the unit cell (one value or three)", kind="vector", unit="length"
    )
    strut_radius: Distribution | None = param(
        None,
        doc="Strut radius: a number (monodisperse) or a distribution (polydisperse, one "
        "radius per strut; with volume_fraction, the shape of the law whose scale is solved)",
        kind="distribution",
        unit="length",
    )
    volume_fraction: float | None = param(None, doc="Target relative density", kind="fraction")
    wall_thickness: float | None = param(
        None, doc="Wall thickness of hollow struts (default: solid)", unit="length"
    )
    rotation: tuple[float, ...] | None = param(
        None,
        doc="Bunge angles (degrees) of the axes of the lattice in those of the sample "
        "(non-periodic domains)",
        kind="floats",
    )
    radius_gradient: tuple[float, ...] | None = param(
        None,
        doc="Strut radii at the lower and upper faces of the domain along gradient_axis: a "
        "graded lattice (non-periodic domains)",
        kind="floats",
        unit="length",
    )
    gradient_axis: int = param(
        0, doc="Axis of the gradient of the strut radius: 0, 1 or 2", kind="int"
    )
    struts: tuple | None = param(
        None,
        doc="Custom cell: its struts, each the fractional coordinates of its two ends "
        "[x1, y1, z1, x2, y2, z2]",
        kind="json",
    )
    reinforcement: str | None = param(
        None,
        doc="Struts added along reinforcement_axis: 'edges' (the four edges of the cube) or "
        "'axis' (through its centre, from face to face)",
        kind="str",
    )
    reinforcement_axis: int = param(2, doc="Axis of the reinforcement: 0, 1 or 2", kind="int")
    curvature: float = param(
        0.0,
        doc="Struts inside the cell bent into circular arcs: the sagitta over the length "
        "(outward from the centre of the cell; inward if negative)",
    )
    arc_segments: int = param(8, doc="Straight pieces of each curved strut", kind="int")
    fillet: float = param(
        0.0,
        doc="Fillets at the nodes: the width of the smooth union of the struts over their "
        "(mean) radius (0: sharp creases where they meet)",
    )
    anisotropy: Anisotropy | None = param(None, doc=ANISOTROPY, kind="anisotropy", kw_only=True)

    @property
    def spec(self) -> CellSpec:
        """The specification of the cell (named or custom, reinforced, curved)."""
        struts = () if self.struts is None else tuple(tuple(float(v) for v in s)
                                                      for s in self.struts)  # fmt: skip
        return CellSpec(self.cell, struts, self.reinforcement, self.reinforcement_axis,
                        float(self.curvature), int(self.arc_segments))  # fmt: skip

    def _validate(self) -> None:
        if self.cell not in (*CELLS, "custom"):
            raise ValueError(f"cell: expected one of {[*CELLS, 'custom']}, got {self.cell!r}")
        if self.cell == "custom":
            if not self.struts:
                raise ValueError("struts: the struts of the custom cell")
            for strut in self.struts:
                if len(strut) != 6:
                    raise ValueError("struts: six fractional coordinates per strut")
        elif self.struts is not None:
            raise ValueError("struts: only for a custom cell (cell: custom)")
        if self.reinforcement is not None and self.reinforcement not in REINFORCEMENTS:
            raise ValueError(f"reinforcement: one of {list(REINFORCEMENTS)}")
        if self.reinforcement_axis not in (0, 1, 2):
            raise ValueError("reinforcement_axis: 0, 1 or 2")
        if not -0.5 < self.curvature < 0.5:
            raise ValueError("curvature: the sagitta over the length, within (-0.5, 0.5)")
        if self.arc_segments < 2:
            raise ValueError("arc_segments: at least 2")
        if not self.fillet >= 0.0:
            raise ValueError("fillet: the width of the smooth union over the radius, at least 0")
        if self.fillet > 0.0 and self.wall_thickness is not None:
            raise ValueError("fillet: solid struts only (no wall_thickness)")
        if self.cell == "isotruss" and self.reinforcement is not None:
            raise ValueError("reinforcement: the isotruss has its edges and its axes already")
        smallest = min(as_triplet(self.cell_size, "cell_size", positive=True))
        if self.rotation is not None and len(self.rotation) != 3:
            raise ValueError("rotation: three Bunge angles (degrees)")
        if self.gradient_axis not in (0, 1, 2):
            raise ValueError("gradient_axis: 0, 1 or 2")
        if self.radius_gradient is not None:
            if len(self.radius_gradient) != 2:
                raise ValueError("radius_gradient: the radii at the lower and upper faces")
            if self.strut_radius is not None or self.volume_fraction is not None:
                raise ValueError("give the radius_gradient, or the strut_radius or volume_fraction")
            if self.wall_thickness is not None:
                raise ValueError("radius_gradient: solid struts only (no wall_thickness)")
            for r in self.radius_gradient:
                check_positive(r, "radius_gradient")
                if r >= 0.5 * smallest:
                    raise ValueError("radius_gradient: radii smaller than half the cell size")
            return
        sizes.check_scale(self.strut_radius, self.volume_fraction, "strut_radius")
        law = self.strut_radius
        if self.volume_fraction is not None:
            check_fraction(self.volume_fraction, "volume_fraction")
        elif law.upper() >= 0.5 * smallest:
            raise ValueError("strut_radius: must be smaller than half the cell size")
        if self.wall_thickness is not None:
            check_positive(self.wall_thickness, "wall_thickness")
            if law is not None and self.volume_fraction is not None:
                raise ValueError(
                    "wall_thickness: hollow struts of several radii take their strut_radius, "
                    "not a volume_fraction"
                )
            if law is not None and self.wall_thickness >= law.moment(1):
                raise ValueError("wall_thickness: smaller than the strut radius")

    @property
    def radius(self) -> float:
        """Strut radius (solved numerically from the volume fraction if needed; the mean
        of the gradient of a graded lattice; the mean of the law of polydisperse struts,
        that of uniform struts of the volume fraction when the fraction sets its scale)."""
        if self.radius_gradient is not None:
            return 0.5 * (self.radius_gradient[0] + self.radius_gradient[1])
        if self.strut_radius is not None and self.volume_fraction is None:
            return self.strut_radius.moment(1)
        size, edges = _shape(self.cell_size)
        t = 0.0 if self.wall_thickness is None else self.wall_thickness / size
        return strut_radius(_key(self.spec), float(self.volume_fraction), t, edges) * size

    @property
    def length_density(self) -> float:
        """Length of the struts per unit volume, each strut of the periodic lattice once."""
        size, edges = _shape(self.cell_size)
        unit = Domain((1.0, 1.0, 1.0) if edges is None else edges, periodic=True)
        start, end = lattice_struts(_key(self.spec), unit.lengths, unit.lower, unit.upper)
        start, end = periodic_struts(start, end, unit)
        return float(np.linalg.norm(end - start, axis=1).sum()) / size**2

    def _struts(self, domain: Domain) -> tuple[np.ndarray, np.ndarray]:
        """Ends of the struts that may meet the domain (turned by ``rotation``)."""
        a = np.asarray(self.cell_size, dtype=float)
        margin = 0.0 if domain.periodic else float(np.max(a))
        if self.rotation is None:
            return lattice_struts(_key(self.spec), a, domain.lower - margin,
                                  domain.upper + margin)  # fmt: skip
        from morphogen.orientations import euler_to_matrix

        g = euler_to_matrix(np.asarray(self.rotation, dtype=float))[0]  # lattice = g sample
        box = domain.dilated(margin)
        corners = np.array([[box.lower[i] if c[i] == 0 else box.upper[i] for i in range(3)]
                            for c in itertools.product((0, 1), repeat=3)])  # fmt: skip
        local = (corners - domain.center) @ g.T
        start, end = lattice_struts(_key(self.spec), a, local.min(axis=0), local.max(axis=0))
        return domain.center + start @ g, domain.center + end @ g

    def _radii(self, domain: Domain, start, end) -> np.ndarray:
        if self.radius_gradient is None:
            return np.full(len(start), self.radius)
        axis = self.gradient_axis
        s = (0.5 * (start + end)[:, axis] - domain.lower[axis]) / domain.lengths[axis]
        r0, r1 = self.radius_gradient
        return r0 + (r1 - r0) * np.clip(s, 0.0, 1.0)

    def _scaled(self, domain: Domain, start, end, unit) -> float:
        """The scale ``s`` of the radii ``s unit`` (one per strut) of a realization at its
        volume fraction, from that of uniform struts of the same fraction."""
        guess = self.radius / float(np.mean(unit))
        h = self.radius / 4.0
        shape = np.clip(np.ceil(domain.lengths / h), 16, 256).astype(int)
        grid = Grid(domain, tuple(int(n) for n in shape))

        def fraction(s):
            union = PrimitiveUnion(domain, segments=Segments(start, end, s * unit, True))
            return float(union.voxelize(grid=grid).data.mean())

        limit = 0.5 * float(np.min(self.cell_size)) / float(np.max(unit))
        return sizes.solve_scale(fraction, float(self.volume_fraction), guess, limit,
                                 1e-3 * guess)  # fmt: skip

    def _filleted(self, domain: Domain, start, end, radii, metadata, seed_info):
        """The struts joined by fillets (:mod:`morphogen.models.fillets`): with a volume
        fraction, the radii (and the fillets with them) scaled so that the rounded union
        has it, counted at 2¹⁷ scrambled Sobol points of the box (the centres of voxels,
        aligned with the struts, are off by percents)."""
        from morphogen.models.fillets import FilletedUnion

        def union(s):
            segments = Segments(start, end, s * radii, round_caps=True)
            if not domain.periodic:
                lo, hi = segments.bounds()
                segments = segments.subset(np.all((hi >= domain.lower) & (lo <= domain.upper),
                                                  axis=1))  # fmt: skip
            width = self.fillet * s * float(np.mean(radii))
            return FilletedUnion(domain, segments=segments, width=width, model=self,
                                 seed=seed_info)  # fmt: skip

        if self.volume_fraction is not None:
            from scipy.stats import qmc

            unit = qmc.Sobol(3, scramble=True, seed=0).random_base2(17)
            points = domain.lower + unit * domain.lengths
            band = float(np.mean(radii))

            def fraction(s):
                return float(np.mean(union(s).signed_distance(points, band) <= 0.0))

            limit = 0.5 * float(np.min(self.cell_size)) / float(np.max(radii))
            scale = sizes.solve_scale(fraction, float(self.volume_fraction), 1.0, limit, 1e-3)
            metadata = {**metadata, "fillet_scale": scale}
        else:
            scale = 1.0
        out = union(scale)
        if metadata:
            out.metadata["summary"] = metadata
        return out

    def generate(self, domain: Domain, seed: SeedLike = None) -> PrimitiveUnion:
        rng, seed_info = make_rng(seed)
        if domain.periodic:
            if self.rotation is not None or self.radius_gradient is not None:
                raise ValueError(
                    "strut_lattice: rotated and graded lattices need a non-periodic domain"
                )
            ratio = domain.lengths / np.asarray(self.cell_size, dtype=float)
            if np.any(np.abs(ratio - np.rint(ratio)) > 1e-6 * np.maximum(ratio, 1.0)):
                raise ValueError(
                    "strut_lattice: a periodic domain must contain a whole number of cells"
                )
        start, end = self._struts(domain)
        law, metadata = self.strut_radius, {}
        if sizes.polydisperse(law):  # a radius per strut, each strut of the box once
            if domain.periodic:
                start, end = periodic_struts(start, end, domain)
            radii = sizes.draw(law, rng, len(start))
            if self.volume_fraction is not None:
                s = self._scaled(domain, start, end, radii)
                radii, metadata = s * radii, {"radius_scale": s}
            metadata.update(sizes.size_summary("strut_radius", radii, law))
            if self.wall_thickness is not None and np.any(radii <= self.wall_thickness):
                raise ValueError(
                    f"wall_thickness: smaller than every strut radius (the smallest drawn: "
                    f"{float(radii.min()):.4g})"
                )
        else:
            radii = self._radii(domain, start, end)
        if self.fillet > 0.0:
            return self._filleted(domain, start, end, radii, metadata, seed_info)
        segments = Segments(start, end, radii, round_caps=True)
        if not domain.periodic:
            lo, hi = segments.bounds()
            keep = np.all((hi >= domain.lower) & (lo <= domain.upper), axis=1)
            segments = segments.subset(keep)
        struts = PrimitiveUnion(domain, segments=segments, model=self, seed=seed_info)
        if metadata:
            struts.metadata["summary"] = metadata
        if self.wall_thickness is None:
            return struts
        from morphogen.models.combination import Combined
        from morphogen.models.nested import bores_of

        bores = bores_of(struts, self.wall_thickness)
        return Combined(domain, "difference", [struts, bores], model=self, seed=seed_info)

    def expected_count(self, domain: Domain) -> float:
        """Number of unit cells in the domain."""
        size, _ = _shape(self.cell_size)
        return domain.volume / size**3

    def theory(self, domain: Domain | None = None) -> dict[str, float]:
        size, edges = _shape(self.cell_size)
        if self.radius_gradient is not None:
            # the local density along the gradient, averaged (Gauss-Legendre)
            x, w = np.polynomial.legendre.leggauss(6)
            r0, r1 = (float(r / size) for r in self.radius_gradient)

            def fraction(r):
                return strut_fraction(_key(self.spec), r, 0.0, None, edges)

            local = [fraction(float(r0 + (r1 - r0) * (1 + xi) / 2)) for xi in x]
            return {
                "volume_fraction": float(np.dot(w, local) / 2.0),
                "volume_fraction_lower": fraction(r0),
                "volume_fraction_upper": fraction(r1),
            }
        if sizes.polydisperse(self.strut_radius):  # the mean radius; thin struts
            if self.volume_fraction is not None:
                return {"volume_fraction": float(self.volume_fraction)}
            law, lv = self.strut_radius, self.length_density
            return {
                "strut_radius": law.moment(1),
                "length_density": lv,
                "volume_fraction_first_order": sizes.first_order_fraction(law, lv),
            }
        r = self.radius / size
        t = 0.0 if self.wall_thickness is None else self.wall_thickness / size
        # solid struts on fine voxels, hollow ones on the voxels of the radius solve
        fraction = strut_fraction(_key(self.spec), r, t, None if t else 256, edges)
        return {"strut_radius": self.radius, "volume_fraction": fraction}
