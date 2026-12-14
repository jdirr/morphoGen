"""The order of point patterns: the bond-orientational order of points of the plane and of
space, the areas of their Voronoi cells, the peaks of their radial distribution, and the
tilings they are nearest to (Lin et al. 2026).

**Bonds** (:func:`bonds`). The neighbours of each point, in a periodic box (a rectangle of
edges ``box``) or free (``box=None``): its ``count`` nearest (``nearest``), those within
``r_max`` (``cutoff``), or those whose Voronoi cells share an edge (a facet in 3D) with its
own (``voronoi``), each bond weighted by the length (area) of that edge, in a periodic box
from the Voronoi diagram of the points and of their images in a band around the box, wide
enough that the empty circle of every vertex of every cell lies in it (checked, the band
doubled until it does). Every bond has the vector from the point to its neighbour (the
nearest image in a periodic box).

**Bond-orientational order of the plane** (:func:`bond_order`; Nelson & Halperin 1979). The
local order of symmetry ``k`` of the point ``i`` is ``ψ_k(i) = Σ_j w_ij e^{i k θ_ij} / Σ_j
w_ij`` over its bonds, ``θ_ij`` the angle of the bond to the x axis (``w = 1``, or the
lengths of the Voronoi edges: ``weighted``). With the ``k`` nearest neighbours (the default,
and that of freud's ``Hexatic`` used by Lin et al.), ``|ψ_k| = 1`` on lattices whose ``k``
nearest neighbours lie at ``2π/k`` of each other (squares for ``k = 4``, triangles for 6,
the honeycomb for 3). For Poisson points the directions of the neighbours are independent
and uniform, so that ``E|ψ_k|² = 1/n`` over ``n`` neighbours. ``|ψ_k|`` is unchanged by
rotations, reflections and changes of scale.

:func:`bond_order_histograms` gives the laws of ``|ψ_k|`` for ``k = 2..8`` in 20 bins on
``[0, 1]`` (the 140 values of the descriptor BO of Lin et al.). On ideal tilings the ``k``
nearest neighbours are often tied (the 3rd and 4th neighbour of a kagome vertex lie at the
same distance): the choice among them is then arbitrary and changes ``|ψ_k|``. With
``ties="average"``, every choice of the tied neighbours counts with the same weight: the law
that the slightest disorder, breaking the ties at random, would give.

**Voronoi cells** (:func:`voronoi_areas`): the areas (volumes in 3D) of the cells of the
points in a periodic box, exact, as the sum over the bonds of the pyramids that each Voronoi
edge or facet makes with the point (the edge bisects the bond: the height is half its
length). :func:`voronoi_area_histogram` gives their law free of scale: the areas over the
disc of diameter ``m``, ``m`` the median distance to the nearest neighbour, in 35 bins on
``[1, 3]`` (the descriptor VC of Lin et al.), or over the mean area.

**Radial distribution** (:func:`rdf_peaks`): the peaks of ``g(r)`` above 1
(:func:`morphogen.analysis.correlation.radial_distribution`, in rings in the plane), the
positions of the 2nd to the ``peaks``-th over that of the first and their heights over its
height, zeros where there are fewer peaks (the descriptor RDF of Lin et al., whose positions
are further divided by ``peaks - 1``).

**Steinhardt's order of spheres** (:func:`steinhardt`; Steinhardt, Nelson & Ronchetti
1983). Over the bonds of a point, ``q_lm(i) = Σ_j w_ij Y_lm(r̂_ij) / Σ_j w_ij`` (``Y_lm`` the
spherical harmonics), ``q_l = (4π/(2l+1) Σ_m |q_lm|²)^½`` and ``ŵ_l = Σ (l l l; m1 m2 m3)
q_lm1 q_lm2 q_lm3 / (Σ_m |q_lm|²)^{3/2}`` over ``m1 + m2 + m3 = 0`` (:func:`wigner_3j`, by
Racah's formula); the averages ``q̄_l, w̄_l`` of Lechner & Dellago (2008), from ``q̄_lm(i)``
the mean of ``q_lm`` over the point and its neighbours, which separate the fcc, hcp, bcc
and liquid better; the global ``Q_l`` of Steinhardt et al. from ``q_lm`` averaged over all
the bonds. With the Voronoi facets as weights, these are the Minkowski structure metrics of
Mickel et al. (2013), continuous under small displacements. :func:`solid_particles` marks
the points in a crystal by the criterion of ten Wolde, Ruiz-Montero & Frenkel (1996): at
least 7 bonds whose normalized ``q_6`` vectors overlap by more than 0.7.

**Reference tilings** (:func:`reference_tiling`). The vertices of the eleven Archimedean
tilings (:func:`morphogen.kirigami.archimedean.archimedean_tiling`) and of the three tilings
that are not edge to edge among the targets of Lin et al., in periodic rectangles holding
whole cells, scaled so that the nearest vertices are ``edge`` apart:

``pythagorean``
    squares of two sides ``1`` and ``ratio`` (``ratio`` rational), each large square
    surrounded by four small ones: the corners of the small squares, four per period, on the
    square lattice of vectors ``(ratio, -1)`` and ``(1, ratio)``; a period ``(p² + q²) / q``
    square for ``ratio = p / q``.
``gyrated_truncated_hexagonal``
    pairs of unit equilateral triangles, one pointing up and one down, their bases on a
    line and one unit apart, on a triangular lattice of spacing ``√13``: six vertices per
    cell, each at a unit distance from two vertices of its triangle and from one of a
    triangle of the other kind.
``gyrated_hexagonal``
    the corners and the midpoints of the edges of equilateral triangles of side 2 (each
    split into four unit triangles), on a triangular lattice of spacing ``√7``: six vertices
    per cell. With the proportions of Lin et al. (triangles half the side of the hexagons
    between them) every vertex has four triangles and a hexagon around it: these are the
    vertices of the snub hexagonal tiling ``3.3.3.3.6`` (or of its mirror image), with the
    same descriptors.

These are the exact periodic targets of the descriptors, where Lin et al. took finite
patches of the tilings in a periodic box that does not fit them.

**The nearest tiling** (:func:`nearest_tiling`): the reference whose descriptors (BO and VC
by default: free of scale and of orientation) are nearest to those of the points
(:func:`descriptor_distance`: by default the sum of the Wasserstein distances between their
laws, which a slight disorder, spreading a law over the next bins, changes little; or the
Euclidean distance of the vectors, the loss of Lin et al.), the references with
``ties="average"``, among :data:`DISTINCT_TILINGS` (the references less
``gyrated_hexagonal``, which is ``3.3.3.3.6``). Two tilings whose vertices have cells of
equal areas (``3.3.4.3.4`` and ``3.3.3.4.4``: three triangles and two squares at each
vertex) differ only by their BO.

:func:`correlation_ratio` is the share of the variance of descriptors that a grouping of the
points of a data set explains, ``η² = 1 - Σ_i |y_i - ȳ_g(i)|² / Σ_i |y_i - ȳ|²`` (Lin et al.,
eq. 10).

Lin, P.-A., Ren, S., Piland, J., Collins, L. M., Zauscher, S., Ke, Y. & Arya, G. (2026).
Deep inverse design of patchy particles for mesoscale assembly of superlattices. npj
Computational Materials, doi:10.1038/s41524-026-02424-z.
"""

from __future__ import annotations

import functools
import itertools
import math
from dataclasses import dataclass, field
from fractions import Fraction

import numpy as np
from scipy.signal import find_peaks
from scipy.spatial import Voronoi, cKDTree

from morphogen.analysis.correlation import radial_distribution

#: How the neighbours of a point are chosen
NEIGHBOURS = ("nearest", "cutoff", "voronoi")
#: The orders of the bond-orientational descriptor of Lin et al. (2026)
ORDERS = (2, 3, 4, 5, 6, 7, 8)
#: The tilings of :func:`reference_tiling`
REFERENCE_TILINGS = (
    "3.3.3.3.3.3",
    "4.4.4.4",
    "6.6.6",
    "3.3.3.3.6",
    "3.3.3.4.4",
    "3.3.4.3.4",
    "3.4.6.4",
    "3.6.3.6",
    "3.12.12",
    "4.6.12",
    "4.8.8",
    "pythagorean",
    "gyrated_truncated_hexagonal",
    "gyrated_hexagonal",
)
#: The references that differ (``gyrated_hexagonal`` has the vertices of ``3.3.3.3.6``)
DISTINCT_TILINGS = tuple(t for t in REFERENCE_TILINGS if t != "gyrated_hexagonal")
#: The descriptors of :func:`order_descriptors`
DESCRIPTORS = ("bo", "vc", "rdf")
#: The distances between descriptors (:func:`descriptor_distance`)
METRICS = ("wasserstein", "euclidean")
#: The relative tolerance under which two distances are tied
TIE_TOLERANCE = 1e-6
#: The most choices of tied neighbours enumerated for one point (more are drawn at random)
MAX_CHOICES = 2000
#: The decimals kept of the values put in bins
ROUNDING = 10

_S3 = math.sqrt(3.0)


# -- points and boxes ---------------------------------------------------------------------


def _points(points, box):
    """The points as an ``(n, d)`` array (wrapped into a periodic box) and the box (or None)."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2:
        raise ValueError("points: an array of n points by their coordinates")
    if box is None:
        return pts.copy(), None
    box = np.asarray(box, dtype=float).ravel()
    if np.any(box <= 0.0):
        raise ValueError("box: positive edges")
    if pts.shape[1] < len(box):
        raise ValueError(f"points: {len(box)} coordinates for a box of {len(box)} edges")
    pts = np.mod(pts[:, : len(box)], box)
    pts[pts >= box] = 0.0
    return pts, box


def _nearest_image(d, box):
    if box is not None:
        d = d - box * np.round(d / box)
    return d


def nearest_distances(points, box=None) -> np.ndarray:
    """The distance from each point to its nearest neighbour."""
    pts, box = _points(points, box)
    if len(pts) < 2:
        raise ValueError("nearest distances: two points at least")
    d, _ = cKDTree(pts, boxsize=box).query(pts, k=2)
    return d[:, 1]


# -- bonds --------------------------------------------------------------------------------


@dataclass
class Bonds:
    """The bonds of ``n`` points: from the point ``i`` to its neighbour ``j``, the
    ``vectors`` from ``i`` to ``j`` (the nearest image in a periodic box) and their
    ``weights`` (1, or the length of the Voronoi edge in the plane and the area of the
    Voronoi facet in space)."""

    n: int
    i: np.ndarray
    j: np.ndarray
    vectors: np.ndarray
    weights: np.ndarray

    @property
    def lengths(self) -> np.ndarray:
        return np.linalg.norm(self.vectors, axis=1)

    def counts(self) -> np.ndarray:
        """The number of bonds of each point."""
        return np.bincount(self.i, minlength=self.n)

    def mean(self, values) -> np.ndarray:
        """The weighted mean over the bonds of each point of ``values`` (one row per bond;
        nan for a point without bonds)."""
        values = np.asarray(values)
        w = self.weights
        total = np.bincount(self.i, weights=w, minlength=self.n)
        shape = values.shape[1:]
        flat = values.reshape(len(values), -1)
        out = np.empty((self.n, flat.shape[1]), dtype=flat.dtype)
        for c in range(flat.shape[1]):
            col = flat[:, c] * w
            if np.iscomplexobj(col):
                out[:, c] = np.bincount(self.i, weights=col.real, minlength=self.n) + 1j * (
                    np.bincount(self.i, weights=col.imag, minlength=self.n)
                )
            else:
                out[:, c] = np.bincount(self.i, weights=col, minlength=self.n)
        with np.errstate(invalid="ignore", divide="ignore"):
            out = out / total[:, None]
        out[total <= 0.0] = np.nan
        return out.reshape((self.n, *shape))


def _query_nearest(pts, box, count: int):
    """The ``count`` nearest neighbours of every point, closest first: distances and
    indices (``n x count``)."""
    n = len(pts)
    if not 1 <= count <= n - 1:
        raise ValueError(f"nearest: 1 to {n - 1} neighbours for {n} points, got {count}")
    d, idx = cKDTree(pts, boxsize=box).query(pts, k=count + 1)
    d, idx = np.atleast_2d(d), np.atleast_2d(idx)
    others = idx != np.arange(n)[:, None]
    # the point itself first in its row (duplicates may come before it), then drop it
    order = np.argsort(others, axis=1, kind="stable")
    d = np.take_along_axis(d, order, axis=1)[:, 1:]
    idx = np.take_along_axis(idx, order, axis=1)[:, 1:]
    return d, idx


def _images(pts, box, width: float):
    """The points and their periodic images in the band of ``width`` around the box: the
    points first, then the images, with the index of the point of each."""
    n = len(pts)
    reach = np.ceil(width / box).astype(int)
    blocks, origin = [pts], [np.arange(n)]
    for shift in itertools.product(*[range(-r, r + 1) for r in reach]):
        if not any(shift):
            continue
        moved = pts + np.asarray(shift, dtype=float) * box
        keep = np.all((moved >= -width) & (moved <= box + width), axis=1)
        if keep.any():
            blocks.append(moved[keep])
            origin.append(np.flatnonzero(keep))
    return np.vstack(blocks), np.concatenate(origin)


def _polygon_area(corners: np.ndarray, normal: np.ndarray) -> float:
    """The area of a convex planar polygon of space from its corners in any order."""
    c = corners.mean(axis=0)
    u = corners[0] - c
    if np.linalg.norm(u) == 0.0:
        u = np.cross(normal, [1.0, 0.0, 0.0])
        if np.linalg.norm(u) < 1e-12:
            u = np.cross(normal, [0.0, 1.0, 0.0])
    u /= np.linalg.norm(u)
    v = np.cross(normal, u)
    x, y = (corners - c) @ u, (corners - c) @ v
    order = np.argsort(np.arctan2(y, x))
    x, y = x[order], y[order]
    return 0.5 * abs(float(np.dot(x, np.roll(y, -1)) - np.dot(y, np.roll(x, -1))))


def _voronoi_ridges(pts, box):
    """The Voronoi ridges of the points (with their periodic images in a box): the pairs
    of points (extended indices, the points first), the vectors between them, the
    measures of the ridges (lengths in 2D, areas in 3D) and the index of the point of each
    extended index."""
    n, dim = pts.shape
    if dim not in (2, 3):
        raise ValueError("voronoi: points of the plane or of space")
    if box is None:
        ext, origin = pts, np.arange(n)
        vor = Voronoi(ext)
    else:
        spacing = (float(np.prod(box)) / n) ** (1.0 / dim)
        width = min(3.0 * spacing, float(box.max()))
        while True:
            ext, origin = _images(pts, box, width)
            vor = Voronoi(ext)
            if _band_holds(vor, ext, n, box, width):
                break
            if width > 4.0 * float(box.max()):
                raise RuntimeError("voronoi: the cells of the points are not bounded")
            width *= 2.0
    pairs = np.asarray(vor.ridge_points)
    vectors = ext[pairs[:, 1]] - ext[pairs[:, 0]]
    measures = np.full(len(pairs), np.nan)
    verts = vor.vertices
    for r, ridge in enumerate(vor.ridge_vertices):
        if box is not None and pairs[r, 0] >= n and pairs[r, 1] >= n:
            continue
        if -1 in ridge:
            continue
        corners = verts[ridge]
        if dim == 2:
            measures[r] = float(np.linalg.norm(corners[1] - corners[0]))
        else:
            normal = vectors[r] / np.linalg.norm(vectors[r])
            measures[r] = _polygon_area(corners, normal)
    return pairs, vectors, measures, origin


def _band_holds(vor, ext, n, box, width) -> bool:
    """Whether the empty ball of every Voronoi vertex of the cells of the points lies in
    the band of images (then those cells are exact)."""
    pairs = np.asarray(vor.ridge_points)
    central = (pairs[:, 0] < n) | (pairs[:, 1] < n)
    for r in np.flatnonzero(central):
        ridge = vor.ridge_vertices[r]
        if -1 in ridge:
            return False
        v = vor.vertices[ridge]
        p = ext[pairs[r, 0]]
        radius = np.linalg.norm(v - p, axis=1)[:, None]
        if np.any(v - radius < -width) or np.any(v + radius > box + width):
            return False
    return True


def bonds(
    points,
    box=None,
    *,
    neighbours: str = "nearest",
    count: int | None = 6,
    r_max: float | None = None,
) -> Bonds:
    """The bonds of the points (see the module): their ``count`` nearest neighbours
    (``nearest``), those within ``r_max`` (``cutoff``) or their Voronoi neighbours
    (``voronoi``, weighted by the length or area of the Voronoi ridge; ridges of a length
    or area below a millionth of the median are degenerate and left out)."""
    pts, box = _points(points, box)
    n = len(pts)
    if neighbours == "nearest":
        if count is None:
            raise ValueError("nearest: give the number of neighbours (count)")
        _, idx = _query_nearest(pts, box, int(count))
        i = np.repeat(np.arange(n), idx.shape[1])
        j = idx.ravel()
        vec = _nearest_image(pts[j] - pts[i], box)
        return Bonds(n, i, j, vec, np.ones(len(i)))
    if neighbours == "cutoff":
        if r_max is None or r_max <= 0.0:
            raise ValueError("cutoff: give a positive r_max")
        pairs = cKDTree(pts, boxsize=box).query_pairs(float(r_max), output_type="ndarray")
        i = np.concatenate([pairs[:, 0], pairs[:, 1]])
        j = np.concatenate([pairs[:, 1], pairs[:, 0]])
        vec = _nearest_image(pts[j] - pts[i], box)
        order = np.argsort(i, kind="stable")
        return Bonds(n, i[order], j[order], vec[order], np.ones(len(i)))
    if neighbours == "voronoi":
        if n < 3:
            raise ValueError("voronoi: three points at least")
        pairs, vectors, measures, origin = _voronoi_ridges(pts, box)
        good = np.isfinite(measures)
        if good.any():
            good &= measures > 1e-6 * float(np.median(measures[good]))
        ii, jj, vv, ww = [], [], [], []
        for a, b, sign in ((0, 1, 1.0), (1, 0, -1.0)):
            take = good & (pairs[:, a] < n)
            ii.append(pairs[take, a])
            jj.append(origin[pairs[take, b]])
            vv.append(sign * vectors[take])
            ww.append(measures[take])
        if box is None:  # infinite ridges still make neighbours, of no weight
            inf = ~np.isfinite(measures)
            for a, b, sign in ((0, 1, 1.0), (1, 0, -1.0)):
                ii.append(pairs[inf, a])
                jj.append(pairs[inf, b])
                vv.append(sign * vectors[inf])
                ww.append(np.zeros(int(inf.sum())))
        i, j = np.concatenate(ii), np.concatenate(jj)
        order = np.argsort(i, kind="stable")
        return Bonds(n, i[order], j[order], np.vstack(vv)[order], np.concatenate(ww)[order])
    raise ValueError(f"neighbours: one of {NEIGHBOURS}, got {neighbours!r}")


# -- bond-orientational order of the plane ------------------------------------------------


def _plane(pts):
    if pts.shape[1] != 2:
        raise ValueError("bond order: points of the plane (two coordinates)")


def bond_order(
    points,
    box=None,
    k: int = 6,
    *,
    neighbours: str = "nearest",
    count: int | None = None,
    r_max: float | None = None,
    weighted: bool = False,
) -> np.ndarray:
    """The local bond-orientational order ``ψ_k`` of each point of the plane (complex; nan
    for a point without neighbours): over its ``k`` nearest neighbours by default
    (``count`` others), its neighbours within ``r_max`` or its Voronoi neighbours, weighted
    by the lengths of their Voronoi edges with ``weighted``."""
    pts, box = _points(points, box)
    _plane(pts)
    if neighbours == "nearest" and count is None:
        count = int(k)
    b = bonds(pts, box, neighbours=neighbours, count=count, r_max=r_max)
    if not weighted:
        b = Bonds(b.n, b.i, b.j, b.vectors, np.ones(len(b.i)))
    elif neighbours != "voronoi":
        raise ValueError("weighted: Voronoi neighbours only")
    theta = np.arctan2(b.vectors[:, 1], b.vectors[:, 0])
    return b.mean(np.exp(1j * k * theta))


def global_bond_order(points, box=None, k: int = 6, **options) -> dict:
    """The global order of symmetry ``k``: the modulus of the mean of ``ψ_k`` (``Psi``) and
    the mean of the moduli ``|ψ_k|`` (``mean_modulus``) over the points (``options`` as
    for :func:`bond_order`)."""
    psi = bond_order(points, box, k, **options)
    psi = psi[np.isfinite(psi)]
    return {"Psi": float(abs(psi.mean())), "mean_modulus": float(np.abs(psi).mean())}


def _tied_moduli(pts, box, k: int, count: int, rng) -> tuple[np.ndarray, np.ndarray]:
    """``|ψ_k|`` over the ``count`` nearest neighbours, every choice among tied neighbours
    with the same weight: the values and their weights (summing to one per point)."""
    n = len(pts)
    extra = 12
    while True:
        reach = min(count + extra, n - 1)
        d, idx = _query_nearest(pts, box, reach)
        dk = d[:, count - 1]
        tol = TIE_TOLERANCE * np.maximum(dk, 1e-300)
        tied = np.abs(d - dk[:, None]) <= tol[:, None]
        if reach == n - 1 or not tied[:, -1].any():
            break
        extra *= 2
    vec = _nearest_image(pts[idx] - pts[:, None, :], box)
    phase = np.exp(1j * k * np.arctan2(vec[..., 1], vec[..., 0]))
    closer = d < (dk - tol)[:, None]
    s, t = closer.sum(axis=1), tied.sum(axis=1)
    unique = s + t == count
    values = [np.abs(phase[unique, :count].mean(axis=1))]
    weights = [np.ones(int(unique.sum()))]
    for p in np.flatnonzero(~unique):
        base = phase[p, closer[p]].sum()
        pool = phase[p, tied[p]]
        r = count - int(s[p])
        total = math.comb(len(pool), r)
        if total <= MAX_CHOICES:
            choices = np.array(list(itertools.combinations(range(len(pool)), r)), dtype=int)
        else:
            choices = np.array(
                [rng.choice(len(pool), r, replace=False) for _ in range(MAX_CHOICES)]
            )
        vals = np.abs((base + pool[choices].sum(axis=1)) / count)
        values.append(vals)
        weights.append(np.full(len(vals), 1.0 / len(vals)))
    return np.concatenate(values), np.concatenate(weights)


def bond_order_histograms(
    points,
    box=None,
    orders=ORDERS,
    *,
    bins: int = 20,
    neighbours: str = "nearest",
    count: int | None = None,
    r_max: float | None = None,
    weighted: bool = False,
    ties: str = "first",
) -> np.ndarray:
    """The laws of ``|ψ_k|`` over the points for each ``k`` of ``orders`` (rows), in
    ``bins`` bins on ``[0, 1]``, each row summing to one (the descriptor BO of Lin et al.
    flattened: 7 orders of 20 bins). Over the ``k`` nearest neighbours by default;
    ``ties="average"`` weighs every choice among tied nearest neighbours equally (see the
    module), ``"first"`` takes those that the search returns first."""
    pts, box = _points(points, box)
    _plane(pts)
    if ties not in ("first", "average"):
        raise ValueError(f"ties: 'first' or 'average', got {ties!r}")
    rng = np.random.default_rng(0)
    out = np.zeros((len(orders), int(bins)))
    for row, k in enumerate(orders):
        if neighbours == "nearest" and ties == "average":
            values, w = _tied_moduli(pts, box, int(k), int(count or k), rng)
        else:
            psi = bond_order(
                pts, box, k, neighbours=neighbours, count=count, r_max=r_max, weighted=weighted
            )
            values = np.abs(psi[np.isfinite(psi)])
            w = np.ones(len(values))
        # exact values of ideal lattices (0.5, 0.25...) fall on the edges of the bins:
        # rounded, they fall on the same side whatever the rounding of their computation
        values = np.clip(np.round(values, ROUNDING), 0.0, 1.0)
        h = np.histogram(values, bins=int(bins), range=(0.0, 1.0), weights=w)[0]
        if h.sum() > 0:
            out[row] = h / h.sum()
    return out


# -- Voronoi cells ------------------------------------------------------------------------


def voronoi_areas(points, box) -> np.ndarray:
    """The areas (volumes in 3D) of the Voronoi cells of the points in a periodic box."""
    if box is None:
        raise ValueError("voronoi areas: a periodic box (the cells of free points are not bounded)")
    pts, box = _points(points, box)
    b = bonds(pts, box, neighbours="voronoi")
    dim = pts.shape[1]
    pyramids = b.weights * 0.5 * b.lengths / dim
    return np.bincount(b.i, weights=pyramids, minlength=b.n)


def _ball(diameter: float, dim: int) -> float:
    r = 0.5 * diameter
    return math.pi * r * r if dim == 2 else 4.0 / 3.0 * math.pi * r**3


def voronoi_area_histogram(
    points,
    box,
    *,
    scale: str = "nearest",
    bins: int = 35,
    range: tuple[float, float] | None = None,
    normalize: str = "inside",
) -> np.ndarray:
    """The law of the areas of the Voronoi cells free of scale: over the disc (ball in 3D)
    whose diameter is the median distance to the nearest neighbour (``scale="nearest"``,
    on ``[1, 3]`` by default: the descriptor VC of Lin et al.) or over the mean area
    (``"mean"``, on ``[0, 3]``), in ``bins`` bins; the counts over those inside the range
    (``normalize="inside"``, as Lin et al.) or over all the points (``"all"``)."""
    pts, box = _points(points, box)
    areas = voronoi_areas(pts, box)
    if scale == "nearest":
        m = float(np.median(nearest_distances(pts, box)))
        x = areas / _ball(m, pts.shape[1])
        lo_hi = (1.0, 3.0) if range is None else range
    elif scale == "mean":
        x = areas / areas.mean()
        lo_hi = (0.0, 3.0) if range is None else range
    else:
        raise ValueError(f"scale: 'nearest' or 'mean', got {scale!r}")
    h = np.histogram(np.round(x, ROUNDING), bins=int(bins), range=lo_hi)[0].astype(float)
    if normalize == "inside":
        total = h.sum()
    elif normalize == "all":
        total = float(len(x))
    else:
        raise ValueError(f"normalize: 'inside' or 'all', got {normalize!r}")
    return h / total if total > 0 else h


# -- radial distribution ------------------------------------------------------------------


def rdf_peaks(
    points,
    box,
    *,
    bin_width: float | None = None,
    r_max: float | None = None,
    height: float = 1.0,
    peaks: int = 10,
) -> np.ndarray:
    """The peaks of ``g(r)`` (see the module): the positions of the 2nd to the
    ``peaks``-th peak over that of the first, then their heights over its height, padded
    with zeros (``2 (peaks - 1)`` values; zeros when fewer than two peaks rise above
    ``height``). Bins of ``bin_width`` (a quarter of the median distance to the nearest
    neighbour by default) up to ``r_max`` (half the smallest edge of the box)."""
    pts, box = _points(points, box)
    if box is None:
        raise ValueError("rdf peaks: a periodic box")
    if bin_width is None:
        bin_width = 0.25 * float(np.median(nearest_distances(pts, box)))
    r_max = 0.5 * float(box.min()) if r_max is None else float(r_max)
    nbins = int(r_max // bin_width)
    if nbins < 3:
        raise ValueError("rdf peaks: bins narrower than a third of r_max")
    r, g = radial_distribution(pts, box, r_max=nbins * bin_width, bins=nbins)
    loc, props = find_peaks(g, height=height)
    out = np.zeros(2 * (peaks - 1))
    if len(loc) > 1:
        pos = r[loc[1:peaks]] / r[loc[0]]
        top = props["peak_heights"][1:peaks] / props["peak_heights"][0]
        out[: len(pos)] = pos
        out[peaks - 1 : peaks - 1 + len(top)] = top
    return out


# -- Steinhardt's order of spheres --------------------------------------------------------


def wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    """Wigner's 3j symbol ``(j1 j2 j3; m1 m2 m3)`` of integer arguments, by Racah's
    formula."""
    return _wigner_3j(*(int(x) for x in (j1, j2, j3, m1, m2, m3)))


@functools.cache
def _wigner_3j(j1: int, j2: int, j3: int, m1: int, m2: int, m3: int) -> float:
    if m1 + m2 + m3 != 0 or abs(m1) > j1 or abs(m2) > j2 or abs(m3) > j3:
        return 0.0
    if j3 < abs(j1 - j2) or j3 > j1 + j2:
        return 0.0
    f = math.factorial
    triangle = Fraction(f(j1 + j2 - j3) * f(j1 - j2 + j3) * f(-j1 + j2 + j3), f(j1 + j2 + j3 + 1))
    prod = f(j1 + m1) * f(j1 - m1) * f(j2 + m2) * f(j2 - m2) * f(j3 + m3) * f(j3 - m3)
    lo = max(0, j2 - j3 - m1, j1 - j3 + m2)
    hi = min(j1 + j2 - j3, j1 - m1, j2 + m2)
    total = Fraction(0)
    for k in range(lo, hi + 1):
        den = (
            f(k)
            * f(j1 + j2 - j3 - k)
            * f(j1 - m1 - k)
            * f(j2 + m2 - k)
            * f(j3 - j2 + m1 + k)
            * f(j3 - j1 - m2 + k)
        )
        total += Fraction((-1) ** k, den)
    sign = -1.0 if (j1 - j2 - m3) % 2 else 1.0
    return sign * math.sqrt(float(triangle * prod)) * float(total)


def _harmonics(l: int, vectors: np.ndarray) -> np.ndarray:
    """``Y_lm`` of the directions of the vectors (rows), for ``m = -l..l`` (columns)."""
    from scipy import special

    r = np.linalg.norm(vectors, axis=1)
    polar = np.arccos(np.clip(vectors[:, 2] / r, -1.0, 1.0))
    azimuth = np.arctan2(vectors[:, 1], vectors[:, 0])
    m = np.arange(-l, l + 1)[None, :]
    if hasattr(special, "sph_harm_y"):
        return special.sph_harm_y(l, m, polar[:, None], azimuth[:, None])
    return special.sph_harm(m, l, azimuth[:, None], polar[:, None])  # scipy < 1.15


@functools.cache
def _w_terms(l: int):
    terms = [
        (m1 + l, m2 + l, -m1 - m2 + l, wigner_3j(l, l, l, m1, m2, -m1 - m2))
        for m1 in range(-l, l + 1)
        for m2 in range(-l, l + 1)
        if abs(m1 + m2) <= l
    ]
    a, b, c, w = (np.array(x) for x in zip(*terms, strict=True))
    return a.astype(int), b.astype(int), c.astype(int), w


def _invariants(qlm: np.ndarray, l: int) -> tuple[np.ndarray, np.ndarray]:
    """``q_l`` and ``ŵ_l`` of the rows of ``q_lm``."""
    power = np.sum(np.abs(qlm) ** 2, axis=-1)
    q = np.sqrt(4.0 * math.pi / (2 * l + 1) * power)
    a, b, c, coef = _w_terms(l)
    w = np.real(np.sum(coef * qlm[..., a] * qlm[..., b] * qlm[..., c], axis=-1))
    with np.errstate(invalid="ignore", divide="ignore"):
        w_hat = w / power**1.5
    return q, w_hat


@dataclass
class Steinhardt:
    """Steinhardt's order of each point for the degrees ``l``: ``q[l]`` and ``w[l]`` (the
    normalized ``ŵ_l``), their averages ``q_bar[l]`` and ``w_bar[l]`` over the point and
    its neighbours (Lechner & Dellago 2008), the global ``Q[l]`` (the mean ``q_lm`` of all
    the bonds) and the vectors ``qlm[l]`` (``n x (2l + 1)``)."""

    degrees: tuple[int, ...]
    q: dict = field(default_factory=dict)
    w: dict = field(default_factory=dict)
    q_bar: dict = field(default_factory=dict)
    w_bar: dict = field(default_factory=dict)
    Q: dict = field(default_factory=dict)
    qlm: dict = field(default_factory=dict)


def steinhardt(
    points,
    box=None,
    degrees=(4, 6),
    *,
    neighbours: str = "nearest",
    count: int | None = 12,
    r_max: float | None = None,
    weighted: bool = False,
) -> Steinhardt:
    """Steinhardt's bond order of points of space (see the module): over the ``count``
    nearest neighbours (12 by default), those within ``r_max``, or the Voronoi neighbours
    (weighted by the areas of the facets with ``weighted``: the Minkowski structure
    metrics)."""
    pts, box = _points(points, box)
    if pts.shape[1] != 3:
        raise ValueError("steinhardt: points of space (three coordinates)")
    b = bonds(pts, box, neighbours=neighbours, count=count, r_max=r_max)
    if not weighted:
        b = Bonds(b.n, b.i, b.j, b.vectors, np.ones(len(b.i)))
    elif neighbours != "voronoi":
        raise ValueError("weighted: Voronoi neighbours only")
    out = Steinhardt(tuple(int(x) for x in degrees))
    counts = np.bincount(b.i, minlength=b.n).astype(float)
    for l in out.degrees:
        y = _harmonics(l, b.vectors)
        qlm = b.mean(y)
        out.qlm[l] = qlm
        out.q[l], out.w[l] = _invariants(qlm, l)
        # the mean over the point and its neighbours (Lechner & Dellago 2008)
        filled = np.nan_to_num(qlm)
        summed = filled.copy()
        np.add.at(summed, b.i, filled[b.j])
        qbar = summed / (counts + 1.0)[:, None]
        out.q_bar[l], out.w_bar[l] = _invariants(qbar, l)
        total = np.sum(b.weights[:, None] * y, axis=0) / np.sum(b.weights)
        out.Q[l] = float(_invariants(total[None, :], l)[0][0])
    return out


def solid_particles(
    points,
    box=None,
    *,
    degree: int = 6,
    neighbours: str = "nearest",
    count: int | None = 12,
    r_max: float | None = None,
    threshold: float = 0.7,
    connections: int = 7,
) -> np.ndarray:
    """The points in a crystal by the criterion of ten Wolde, Ruiz-Montero & Frenkel
    (1996): at least ``connections`` bonds whose normalized ``q_l`` vectors (``l =
    degree``) overlap by more than ``threshold``."""
    pts, box = _points(points, box)
    s = steinhardt(pts, box, (degree,), neighbours=neighbours, count=count, r_max=r_max)
    q = s.qlm[degree]
    norm = np.linalg.norm(q, axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        unit = q / norm[:, None]
    b = bonds(pts, box, neighbours=neighbours, count=count, r_max=r_max)
    overlap = np.real(np.sum(unit[b.i] * np.conj(unit[b.j]), axis=1))
    links = np.bincount(b.i, weights=(overlap > threshold).astype(float), minlength=b.n)
    return links >= connections


# -- reference tilings --------------------------------------------------------------------


def _lattice_points(a1, a2, motif, period, expected: int) -> np.ndarray:
    """The points ``motif + i a1 + j a2`` in the periodic rectangle ``period``."""
    a1, a2 = np.asarray(a1, dtype=float), np.asarray(a2, dtype=float)
    motif = np.asarray(motif, dtype=float).reshape(-1, 2)
    shortest = min(np.linalg.norm(a1), np.linalg.norm(a2))
    span = math.ceil(2.0 * (period[0] + period[1]) / shortest) + 2
    ij = np.array(list(itertools.product(range(-span, span + 1), repeat=2)), dtype=float)
    pts = (motif[None, :, :] + (ij @ np.vstack([a1, a2]))[:, None, :]).reshape(-1, 2)
    pts = np.mod(pts, period)
    scale = float(min(period))
    pts[np.abs(pts - period) < 1e-9 * scale] = 0.0
    keys = np.round(pts / (1e-7 * scale)).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    pts = pts[np.sort(first)]
    if len(pts) != expected:
        raise RuntimeError(f"reference tiling: {len(pts)} vertices in the cell, not {expected}")
    return pts


def _rotated(points, angle: float) -> np.ndarray:
    """The points turned by ``angle`` (radians, counterclockwise)."""
    c, s = math.cos(angle), math.sin(angle)
    return np.asarray(points, dtype=float) @ np.array([[c, s], [-s, c]])


def _hexagonal_cell(a1, a2, motif):
    """A motif on a triangular lattice of vectors ``a1, a2`` (60 degrees apart), turned so
    that ``a1`` lies along x, in the rectangle ``|a1| x √3 |a1|`` (two lattice cells)."""
    a1, a2 = np.asarray(a1, dtype=float), np.asarray(a2, dtype=float)
    angle = -math.atan2(a1[1], a1[0])
    a1r, a2r = _rotated([a1], angle)[0], _rotated([a2], angle)[0]
    motif = _rotated(motif, angle)
    side = float(np.linalg.norm(a1))
    period = np.array([side, _S3 * side])
    return _lattice_points(a1r, a2r, motif, period, 2 * len(motif)), period


def _cell(name: str, ratio: float):
    """The vertices of a tiling of nearest vertices one unit apart in its periodic
    rectangle."""
    if name == "pythagorean":
        f = Fraction(ratio).limit_denominator(64)
        if f <= 1 or abs(float(f) - float(ratio)) > 1e-9 * float(ratio):
            raise ValueError("pythagorean: a rational ratio of the sides above 1")
        p, q = f.numerator, f.denominator
        b = p / q
        side = (p * p + q * q) / q
        small = [(b, b - 1.0), (b + 1.0, b - 1.0), (b, b), (b + 1.0, b)]
        period = np.array([side, side])
        return _lattice_points((b, -1.0), (1.0, b), small, period, 4 * (p * p + q * q)), period
    if name == "gyrated_truncated_hexagonal":
        motif = [(0.0, 0.0), (1.0, 0.0), (0.5, _S3 / 2), (2.0, 0.0), (3.0, 0.0), (2.5, -_S3 / 2)]
        return _hexagonal_cell((3.5, _S3 / 2), (2.5, -1.5 * _S3), motif)
    if name == "gyrated_hexagonal":
        motif = [(0.0, 0.0), (1.0, 0.0), (2.0, 0.0), (0.5, _S3 / 2), (1.0, _S3), (1.5, _S3 / 2)]
        return _hexagonal_cell((2.0, _S3), (2.5, -_S3 / 2), motif)
    from morphogen.kirigami.archimedean import archimedean_tiling

    t = archimedean_tiling(name)
    return np.asarray(t.vertices, dtype=float), np.asarray(t.period, dtype=float)


def tiling_key(name: str) -> str:
    """The name of a reference tiling: a vertex configuration or name of an Archimedean
    tiling (:func:`morphogen.kirigami.archimedean.tiling_name`), ``pythagorean``,
    ``gyrated_truncated_hexagonal`` (GTH) or ``gyrated_hexagonal`` (GH)."""
    key = str(name).strip().lower().replace("-", "_").replace(" ", "_")
    aliases = {"gth": "gyrated_truncated_hexagonal", "gh": "gyrated_hexagonal"}
    key = aliases.get(key, key)
    if key in REFERENCE_TILINGS:
        return key
    from morphogen.kirigami.archimedean import tiling_name

    try:
        return tiling_name(name)
    except ValueError:
        raise ValueError(f"tiling: one of {list(REFERENCE_TILINGS)}, got {name!r}") from None


def reference_tiling(
    name: str,
    *,
    edge: float = 1.0,
    ratio: float = 2.0,
    cells=None,
    points: int = 400,
) -> tuple[np.ndarray, np.ndarray]:
    """The vertices of a reference tiling (see the module) and the periodic rectangle that
    holds them: ``cells`` copies of its rectangular cell along x and y, or as many as hold
    at least ``points`` vertices in a box near a square; the nearest vertices ``edge``
    apart. ``ratio``: the sides of the squares of the Pythagorean tiling."""
    key = tiling_key(name)
    base, period = _cell(key, ratio)
    if cells is None:
        nx = ny = 1
        while len(base) * nx * ny < points:
            if nx * period[0] <= ny * period[1]:
                nx += 1
            else:
                ny += 1
    else:
        nx, ny = (int(c) for c in cells)
    shifts = np.array([(i * period[0], j * period[1]) for i in range(nx) for j in range(ny)])
    pts = (base[None, :, :] + shifts[:, None, :]).reshape(-1, 2)
    return edge * pts, edge * period * np.array([nx, ny])


# -- descriptors and the nearest tiling ---------------------------------------------------


def order_descriptors(
    points,
    box,
    *,
    which=("bo", "vc"),
    orders=ORDERS,
    bins: int = 20,
    vc_bins: int = 35,
    vc_range: tuple[float, float] = (1.0, 3.0),
    rdf_bin_width: float | None = None,
    peaks: int = 10,
    ties: str = "first",
) -> dict:
    """The descriptors of Lin et al. of points of the plane in a periodic box, by name:
    ``bo`` (:func:`bond_order_histograms` flattened), ``vc``
    (:func:`voronoi_area_histogram`) and ``rdf`` (:func:`rdf_peaks`), and ``vector``, those
    of ``which`` end to end in that order."""
    pts, box = _points(points, box)
    _plane(pts)
    out = {}
    for name in which:
        if name == "bo":
            out["bo"] = bond_order_histograms(pts, box, orders, bins=bins, ties=ties).ravel()
        elif name == "vc":
            out["vc"] = voronoi_area_histogram(pts, box, bins=vc_bins, range=vc_range)
        elif name == "rdf":
            out["rdf"] = rdf_peaks(pts, box, bin_width=rdf_bin_width, peaks=peaks)
        else:
            raise ValueError(f"descriptors: among {DESCRIPTORS}, got {name!r}")
    out["vector"] = np.concatenate([out[name] for name in which])
    return out


@functools.cache
def _reference_vector(key: str, which: tuple, orders: tuple, bins: int, ratio: float) -> np.ndarray:
    pts, box = reference_tiling(key, ratio=ratio)
    d = order_descriptors(pts, box, which=which, orders=orders, bins=bins, ties="average")
    v = d["vector"]
    v.setflags(write=False)
    return v


def reference_descriptors(
    name: str, *, which=("bo", "vc"), orders=ORDERS, bins: int = 20, ratio: float = 2.0
) -> np.ndarray:
    """The descriptors (:func:`order_descriptors`, ``vector``) of a reference tiling, its
    tied neighbours averaged (``ties="average"``)."""
    key = tiling_key(name)
    return _reference_vector(
        key, tuple(which), tuple(int(k) for k in orders), int(bins), float(ratio)
    ).copy()


def descriptor_distance(
    a,
    b,
    *,
    which=("bo", "vc"),
    orders=ORDERS,
    bins: int = 20,
    vc_bins: int = 35,
    vc_range: tuple[float, float] = (1.0, 3.0),
    peaks: int = 10,
    metric: str = "wasserstein",
) -> float:
    """The distance between two descriptor vectors of :func:`order_descriptors` (the
    same ``which`` and bins): ``euclidean``, that of the vectors (the loss of Lin et al.);
    ``wasserstein``, the sum over the laws of the vectors (one per order of BO, and VC) of
    their distances of Wasserstein ``∫ |F_a - F_b|`` (``F`` the cumulative laws, in units
    of ``|ψ|`` and of the scaled areas), with the Euclidean distance of the RDF features:
    a law shifted by one bin is then near, not as far as a law elsewhere."""
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    if a.shape != b.shape:
        raise ValueError("descriptor distance: vectors of the same descriptors")
    if metric == "euclidean":
        return float(np.linalg.norm(a - b))
    if metric != "wasserstein":
        raise ValueError(f"metric: one of {METRICS}, got {metric!r}")
    blocks = []
    for name in which:
        if name == "bo":
            blocks += [(int(bins), 1.0 / bins)] * len(orders)
        elif name == "vc":
            blocks.append((int(vc_bins), (vc_range[1] - vc_range[0]) / vc_bins))
        elif name == "rdf":
            blocks.append((2 * (peaks - 1), None))
        else:
            raise ValueError(f"descriptors: among {DESCRIPTORS}, got {name!r}")
    if sum(n for n, _ in blocks) != len(a):
        raise ValueError("descriptor distance: the vectors do not hold these descriptors")
    total, start = 0.0, 0
    for n, width in blocks:
        gap = a[start : start + n] - b[start : start + n]
        total += (
            float(np.linalg.norm(gap))
            if width is None
            else float(np.abs(np.cumsum(gap)).sum() * width)
        )
        start += n
    return total


def nearest_tiling(
    points,
    box,
    *,
    tilings=DISTINCT_TILINGS,
    which=("bo", "vc"),
    orders=ORDERS,
    bins: int = 20,
    ratio: float = 2.0,
    metric: str = "wasserstein",
) -> dict:
    """The reference tiling whose descriptors are nearest to those of the points of the
    plane in a periodic box (see the module): the ``tiling``, the ``distances`` to each
    (:func:`descriptor_distance`, nearest first), the ``descriptors`` of the points and
    those of the ``references``."""
    own = order_descriptors(points, box, which=which, orders=orders, bins=bins)["vector"]
    keys = [tiling_key(t) for t in tilings]
    refs = {
        k: reference_descriptors(k, which=which, orders=orders, bins=bins, ratio=ratio)
        for k in keys
    }
    dist = {
        k: descriptor_distance(own, refs[k], which=which, orders=orders, bins=bins, metric=metric)
        for k in keys
    }
    order = sorted(keys, key=dist.__getitem__)
    return {
        "tiling": order[0],
        "distances": {k: dist[k] for k in order},
        "descriptors": own,
        "references": refs,
    }


def correlation_ratio(descriptors, groups) -> float:
    """The share of the variance of the ``descriptors`` (one row per sample) explained by
    the ``groups`` (one label per sample): ``η² = 1 - Σ_i |y_i - ȳ_g(i)|² / Σ_i |y_i -
    ȳ|²`` (Lin et al., eq. 10)."""
    y = np.asarray(descriptors, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    labels = np.asarray(groups)
    if len(labels) != len(y):
        raise ValueError("correlation ratio: one group per sample")
    _, g = np.unique(labels, return_inverse=True)
    means = np.zeros((g.max() + 1, y.shape[1]))
    np.add.at(means, g, y)
    means /= np.bincount(g)[:, None]
    within = float(np.sum((y - means[g]) ** 2))
    total = float(np.sum((y - y.mean(axis=0)) ** 2))
    if total <= 0.0:
        raise ValueError("correlation ratio: descriptors without variance")
    return 1.0 - within / total
