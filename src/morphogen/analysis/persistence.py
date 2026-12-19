"""Persistent homology of images: the components, tunnels and cavities of the sublevel
sets of a field, followed from its lowest values up, each born at the level where it
appears and dying at the level where it merges into an older one or is filled; the pairs
of levels make its persistence diagrams (Edelsbrunner, Letscher & Zomorodian 2002;
Zomorodian & Carlsson 2005).

**The complex** is that of morphoGen's Euler characteristic and Betti numbers
(:func:`~morphogen.analysis.morphology.euler_characteristic`,
:func:`~morphogen.analysis.topology.betti_numbers`): the voxels are its vertices, their
pairs of face neighbours its edges, their 2 x 2 and 2 x 2 x 2 blocks its squares and cubes,
so that a set of voxels is 6-connected and its complement 26-connected; each cell enters
at the largest value of its voxels (what Kaji, Sudo & Ahara 2020 call the V-construction;
cubical data: Wagner, Chen & Vuçini 2012), and the grid wraps around the periodic axes, a
torus. At every level ``t``, the Betti numbers of the sublevel set ``{f <= t}`` count the
pairs born at or below ``t`` that die above it, and their alternating sum is its Euler
characteristic.

**A phase** is filtered by its signed distance (:func:`signed_distance`): minus the
distance to the other phases inside it, the distance to it outside, so that the sublevel
sets below zero are its erosions and those above zero its dilations. A grain of the phase
is born at minus the radius of the largest ball inside it and dies at minus the radius of
the neck that joins it to a larger one, or at half the gap that separates them; a pore of
the other phases, a cavity, is born when the dilations close it and dies at the radius of
the largest ball inside it (Delgado-Friedrichs, Robins & Sheppard 2015; Herring, Robins &
Sheppard 2019).

**The algorithm** (:mod:`morphogen.kernels.persistence`): the components by a union-find
over the edges in increasing order (the elder rule); the cells of the top dimension
(cavities of a volume, tunnels of a plane) by the same union-find on the dual complex, the
facets in decreasing order, as a closed manifold and its dual have the same pairs in the
reversed order (de Silva, Morozov & Vejdemo-Johansson 2011), a box being closed by one
more cell outside it; the tunnels of a volume by the reduction of the boundaries of the
squares, those that the dual paired left out (clearing: Chen & Kerber 2011). Over Z/2.

**Vectors and distances.** Betti and Euler curves, persistence landscapes (Bubenik 2015),
persistence images (Adams et al. 2017), total persistence and persistent entropy
(Chintakunta et al. 2015) turn a diagram into numbers for statistics and learning; the
bottleneck and Wasserstein distances compare two diagrams, the bottleneck one stable: it
is at most the largest difference of the two fields (Cohen-Steiner, Edelsbrunner & Harer
2007).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
from scipy import ndimage
from scipy.special import erf

from morphogen.analysis.basic import as_array, indicator
from morphogen.image import VoxelImage

#: The features of each dimension of the diagrams
FEATURES = ("components", "tunnels", "cavities")


# -- the grid ------------------------------------------------------------------------------------


def _flags(image, periodic, planar: bool) -> tuple[bool, bool, bool]:
    if periodic is None:
        periodic = bool(image.periodic) if isinstance(image, VoxelImage) else False
    if np.ndim(periodic) == 0:
        flags = [bool(periodic)] * 3
    else:
        flags = [bool(p) for p in periodic] + [False] * (3 - len(periodic))
        if len(flags) != 3:
            raise ValueError("periodic: one flag, or one per axis")
    if planar:
        flags[2] = False
    return flags[0], flags[1], flags[2]


def _spacing(image, spacing, ndim: int) -> np.ndarray:
    if spacing is None:
        spacing = image.spacing if isinstance(image, VoxelImage) else 1.0
    h = np.broadcast_to(np.asarray(spacing, dtype=float), (ndim,)).copy()
    if not np.all(h > 0):
        raise ValueError("spacing: positive")
    return np.concatenate([h, np.ones(3 - ndim)]) if ndim < 3 else h


def _volume(data) -> np.ndarray:
    data = np.asarray(data)
    if data.ndim == 2:
        return data[:, :, None]
    if data.ndim != 3:
        raise ValueError("an image of two or three dimensions")
    return data


def signed_distance(image, phase: int = 1, *, periodic=None, spacing=None) -> np.ndarray:
    """The signed distance of ``phase`` in an image: minus the Euclidean distance from
    each of its voxels to the nearest voxel of the other phases, and the distance from
    each of theirs to the nearest voxel of ``phase``, between the centres of the voxels and
    in the units of ``spacing`` (by default that of the image), around the box along the
    periodic axes. Its sublevel sets below zero are the erosions of the phase by balls,
    those above zero its dilations; a float image of partial volumes is cut at one half."""
    x = np.asarray(indicator(image, phase))
    if x.dtype.kind == "f":
        x = x >= 0.5
    ndim = x.ndim
    x = _volume(x)
    if not x.any() or x.all():
        raise ValueError(f"phase {phase} is absent from the image or fills it: no distance")
    flags = _flags(image, periodic, x.shape[2] == 1)
    h = _spacing(image, spacing, ndim)
    # wrapped by half the box along the periodic axes: the nearest voxel then lies within
    widths = [(math.ceil(n / 2),) * 2 if p else (0, 0) for n, p in zip(x.shape, flags, strict=True)]
    big = np.pad(x, widths, mode="wrap")
    inside = ndimage.distance_transform_edt(big, sampling=h)
    outside = ndimage.distance_transform_edt(~big, sampling=h)
    core = tuple(slice(w[0], w[0] + n) for w, n in zip(widths, x.shape, strict=True))
    d = np.where(x, -inside[core], outside[core])
    return d[:, :, 0] if ndim == 2 else d


def _up(values: np.ndarray, axis: int, periodic: bool) -> np.ndarray:
    """The values at the next voxel along ``axis``, infinite where there is none."""
    out = np.roll(values, -1, axis=axis)
    if not periodic:
        index = [slice(None)] * values.ndim
        index[axis] = -1
        out[tuple(index)] = np.inf
    return out


def _cells(f: np.ndarray, flags, planar: bool):
    """The values of the edges, squares and cubes (infinite where a cell is absent)."""
    axes = (0, 1) if planar else (0, 1, 2)
    edges = np.full((*f.shape, 3), np.inf)
    for a in axes:
        edges[..., a] = np.maximum(f, _up(f, a, flags[a]))
    squares = np.full((*f.shape, 3), np.inf)
    for q in (2,) if planar else (0, 1, 2):
        a, b = [x for x in range(3) if x != q]
        squares[..., q] = np.maximum(edges[..., a], _up(edges[..., a], b, flags[b]))
    cubes = None if planar else np.maximum(squares[..., 2], _up(squares[..., 2], 2, flags[2]))
    return edges.ravel(), squares.ravel(), cubes if cubes is None else cubes.ravel()


def _order(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The cells present in increasing order (ties by their numbers), and the rank of each
    (-1 for the absent ones)."""
    order = np.argsort(values, kind="stable")
    order = order[: int(np.isfinite(values).sum())]
    rank = np.full(values.size, -1, dtype=np.int64)
    rank[order] = np.arange(order.size)
    return order.astype(np.int64), rank


# -- the diagrams ------------------------------------------------------------------------------


def _diagram(births, deaths, essential) -> np.ndarray:
    finite = np.column_stack([np.asarray(births, float), np.asarray(deaths, float)])
    infinite = np.column_stack([np.asarray(essential, float), np.full(len(essential), np.inf)])
    out = np.concatenate([finite.reshape(-1, 2), infinite.reshape(-1, 2)])
    return out[np.lexsort((out[:, 1], out[:, 0]))]


def persistence(field, *, phase: int | None = None, periodic=None,
                spacing=None) -> Persistence:  # fmt: skip
    """The persistence diagrams (:class:`Persistence`) of the sublevel sets of ``field``,
    an array of two or three dimensions or a :class:`~morphogen.image.VoxelImage`, on the
    cubical complex of its voxels (see the module); with ``phase``, those of the signed
    distance of that phase (:func:`signed_distance`). ``periodic``: whether the grid wraps
    around its faces, one flag or one per axis (by default that of the image);
    ``spacing``: the size of the voxels (by default that of the image, or 1), for the
    signed distance and the densities."""
    from morphogen.kernels import persistence as kernels

    if phase is not None:
        values = signed_distance(field, phase, periodic=periodic, spacing=spacing)
        filtration = f"signed distance of phase {phase}"
    else:
        values = np.asarray(as_array(field), dtype=float)
        filtration = "field"
    ndim = values.ndim
    f = np.ascontiguousarray(_volume(values), dtype=np.float64)
    if not np.all(np.isfinite(f)):
        raise ValueError("the field has values that are not finite")
    planar = f.shape[2] == 1
    flags = _flags(field, periodic, planar)
    h = _spacing(field, spacing, ndim)
    n0, n1, n2 = f.shape
    vertex = f.ravel()
    _, vertex_rank = _order(vertex)
    edges, squares, cubes = _cells(f, flags, planar)
    edge_order, edge_rank = _order(edges)
    b0, d0, negative, roots = kernels.components(vertex, vertex_rank, edge_order, edges, n0, n1,
                                                 n2)  # fmt: skip
    diagrams = {0: _diagram(b0, d0, vertex[roots])}
    if planar:
        top = squares[2::3]
        _, top_rank = _order(top)
        present = np.isfinite(edges)
        first, second = kernels.edge_cofaces(present, n0, n1, n2, flags[0], flags[1])
        b1, d1, paired, top_roots = kernels.dual_pairs(edge_order[::-1].copy(), first, second,
                                                       edges, top, top_rank)  # fmt: skip
        essential = present & ~negative & ~paired
        diagrams[1] = _diagram(b1, d1, edges[essential])
        diagrams[2] = _diagram([], [], top[top_roots])
    else:
        _, cube_rank = _order(cubes)
        square_order, _ = _order(squares)
        present = np.isfinite(squares)
        first, second = kernels.square_cofaces(present, n0, n1, n2, *flags)
        b2, d2, paired, cube_roots = kernels.dual_pairs(square_order[::-1].copy(), first, second,
                                                        squares, cubes, cube_rank)  # fmt: skip
        b1, d1, zero, pivot = kernels.reduce_squares(square_order, paired, squares, edge_rank,
                                                     edges[edge_order], n0, n1, n2)  # fmt: skip
        tunnels = np.isfinite(edges) & ~negative
        tunnels[edge_order] &= ~pivot
        diagrams[1] = _diagram(b1, d1, edges[tunnels])
        diagrams[2] = _diagram(b2, d2, squares[present & ~paired & zero])
        diagrams[3] = _diagram([], [], cubes[cube_roots])
    dimension = 2 if planar else 3
    if not any(flags):
        diagrams.pop(dimension)  # a box: nothing of the top dimension
    volume = float(f.size * np.prod(h[:dimension]))
    return Persistence(diagrams=diagrams, dimension=dimension, periodic=flags, volume=volume,
                       voxel=float(h[:dimension].min()), filtration=filtration)  # fmt: skip


@dataclass
class Persistence:
    """The persistence diagrams of a field (:func:`persistence`): ``diagrams[k]``, the
    births and deaths (n x 2, ``inf`` for the classes that never die) of the features of
    dimension ``k``, the components (0), tunnels (1) and cavities (2) of the sublevel sets,
    and of a periodic image the whole torus (its top dimension); the dimension of the
    image, its periodic axes, its volume (area in a plane), the size of its voxels and the
    filtration."""

    diagrams: dict
    dimension: int
    periodic: tuple
    volume: float
    voxel: float = 1.0
    filtration: str = "field"

    def __getitem__(self, k: int) -> np.ndarray:
        return self.diagrams.get(int(k), np.zeros((0, 2)))

    def finite(self, k: int) -> np.ndarray:
        """The pairs of dimension ``k`` that die."""
        d = self[k]
        return d[np.isfinite(d[:, 1])]

    def essential(self, k: int) -> np.ndarray:
        """The births of the classes of dimension ``k`` that never die."""
        d = self[k]
        return d[~np.isfinite(d[:, 1]), 0]

    def lifetimes(self, k: int) -> np.ndarray:
        """The lifetimes (death - birth) of the pairs of dimension ``k`` that die."""
        d = self.finite(k)
        return d[:, 1] - d[:, 0]

    def betti(self, level: float) -> np.ndarray:
        """The Betti numbers of the sublevel set at ``level``, dimension by dimension."""
        return np.array([self.betti_curve(k, [level])[0] for k in range(self.dimension + 1)])

    def betti_curve(self, k: int, levels) -> np.ndarray:
        """The Betti number of dimension ``k`` of the sublevel sets at ``levels``: the
        pairs born at or below a level that die above it."""
        t = np.asarray(levels, dtype=float)
        d = self[k]
        alive = (d[:, 0][None, :] <= t[..., None]) & (t[..., None] < d[:, 1][None, :])
        return alive.sum(axis=-1)

    def euler_curve(self, levels) -> np.ndarray:
        """The Euler characteristic of the sublevel sets at ``levels``: the alternating sum
        of their Betti numbers."""
        return sum((-1) ** k * self.betti_curve(k, levels) for k in range(self.dimension + 1))

    def landscape(self, k: int, levels, depth: int = 5) -> np.ndarray:
        """The persistence landscape of dimension ``k`` (Bubenik 2015): at each level, the
        ``depth`` largest tents ``max(0, min(t - birth, death - t))`` of the pairs that die
        (depth x len(levels))."""
        t = np.asarray(levels, dtype=float)
        d = self.finite(k)
        out = np.zeros((int(depth), t.size))
        if len(d):
            tents = np.maximum(0.0, np.minimum(t[None, :] - d[:, :1], d[:, 1:] - t[None, :]))
            top = -np.sort(-tents, axis=0)[: int(depth)]
            out[: top.shape[0]] = top
        return out

    def image(self, k: int, *, births=None, lifetimes=None, resolution=(20, 20),
              sigma: float | None = None) -> np.ndarray:  # fmt: skip
        """The persistence image of dimension ``k`` (Adams et al. 2017): the pairs that die,
        at (birth, lifetime), weighted by their lifetime over the largest one of the range
        (a ramp, 1 above it) and spread by a Gaussian of width ``sigma``, integrated over
        the pixels of the ranges ``births`` and ``lifetimes`` (by default those of the
        diagram; give fixed ranges to compare images). Lifetimes along the rows, births
        along the columns."""
        d = self.finite(k)
        life = d[:, 1] - d[:, 0]
        if births is None:
            births = (float(d[:, 0].min()), float(d[:, 0].max())) if len(d) else (0.0, 1.0)
        if lifetimes is None:
            lifetimes = (0.0, float(life.max())) if len(d) else (0.0, 1.0)
        nb, nl = (int(r) for r in np.broadcast_to(resolution, (2,)))
        lo_b, hi_b = float(births[0]), float(births[1])
        lo_l, hi_l = float(lifetimes[0]), float(lifetimes[1])
        if hi_b <= lo_b:
            lo_b, hi_b = lo_b - 0.5, hi_b + 0.5
        if hi_l <= lo_l:
            hi_l = lo_l + 1.0
        if sigma is None:
            sigma = 0.5 * max((hi_b - lo_b) / nb, (hi_l - lo_l) / nl)
        eb = np.linspace(lo_b, hi_b, nb + 1)
        el = np.linspace(lo_l, hi_l, nl + 1)
        weight = np.clip(life / hi_l, 0.0, 1.0)
        s = float(sigma) * math.sqrt(2.0)
        across_b = 0.5 * np.diff(erf((eb[None, :] - d[:, :1]) / s), axis=1)  # pairs x nb
        across_l = 0.5 * np.diff(erf((el[None, :] - life[:, None]) / s), axis=1)  # pairs x nl
        return np.einsum("p,pl,pb->lb", weight, across_l, across_b)

    def total_persistence(self, k: int, p: float = 1.0, *, threshold: float = 0.0) -> float:
        """The sum of the lifetimes to the power ``p`` of the pairs of dimension ``k`` that
        die, those longer than ``threshold``."""
        life = self.lifetimes(k)
        return float(np.sum(life[life > threshold] ** float(p)))

    def entropy(self, k: int, *, threshold: float = 0.0) -> float:
        """The persistent entropy of dimension ``k`` (Chintakunta et al. 2015): the Shannon
        entropy of the lifetimes (longer than ``threshold``) as shares of their sum."""
        life = self.lifetimes(k)
        life = life[life > threshold]
        if not len(life):
            return float("nan")
        share = life / life.sum()
        return float(-np.sum(share * np.log(share)))

    def summary(self, threshold: float | None = None) -> dict[str, float]:
        """Numbers of the diagrams of dimensions 0 to that of the image less one: the pairs
        that last longer than ``threshold`` (by default one voxel), their number per unit
        volume (``persistence_density_k``), their mean and longest lifetimes and their
        persistent entropy; classes that never die left out."""
        cut = self.voxel if threshold is None else float(threshold)
        out = {}
        for k in range(self.dimension):
            life = self.lifetimes(k)
            life = life[life > cut]
            out[f"persistence_density_{k}"] = len(life) / self.volume
            out[f"persistence_mean_{k}"] = float(life.mean()) if len(life) else float("nan")
            out[f"persistence_max_{k}"] = float(life.max()) if len(life) else float("nan")
            out[f"persistence_entropy_{k}"] = self.entropy(k, threshold=cut)
        return out

    def to_dict(self) -> dict:
        """The diagrams as lists of [birth, death] (``None`` for the classes that never
        die), with the dimension, periodic axes, volume and filtration."""

        def pairs(diagram):
            return [[float(b), float(d) if np.isfinite(d) else None] for b, d in diagram]

        return {
            "dimension": self.dimension,
            "periodic": list(self.periodic),
            "volume": self.volume,
            "voxel": self.voxel,
            "filtration": self.filtration,
            "diagrams": {str(k): pairs(v) for k, v in self.diagrams.items()},
        }


# -- distances ---------------------------------------------------------------------------------


def _split(diagram) -> tuple[np.ndarray, np.ndarray]:
    d = np.asarray(diagram, dtype=float).reshape(-1, 2)
    infinite = ~np.isfinite(d[:, 1])
    return d[~infinite], np.sort(d[infinite, 0])


def _costs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """The costs of the matching of two diagrams with the diagonal ((n + m) x (n + m)):
    between points the largest difference of their coordinates, from a point to the
    diagonal half its lifetime, between two copies of the diagonal nothing."""
    n, m = len(a), len(b)
    big = np.full((n + m, n + m), np.inf)
    if n and m:
        big[:n, :m] = np.maximum(np.abs(a[:, None, 0] - b[None, :, 0]),
                                 np.abs(a[:, None, 1] - b[None, :, 1]))  # fmt: skip
    big[np.arange(n), m + np.arange(n)] = 0.5 * (a[:, 1] - a[:, 0])
    big[n + np.arange(m), np.arange(m)] = 0.5 * (b[:, 1] - b[:, 0])
    big[n:, m:] = 0.0
    return big


def wasserstein(a, b, p: float = 2.0) -> float:
    """The ``p``-Wasserstein distance between two persistence diagrams (n x 2 arrays of
    births and deaths, ``inf`` for the classes that never die): the cheapest matching of
    their points with each other or with the diagonal, the cost of a pair the largest
    difference of their coordinates to the power ``p``; the classes that never die matched
    by their births in order (infinite when their numbers differ)."""
    from scipy.optimize import linear_sum_assignment

    (fa, ea), (fb, eb) = _split(a), _split(b)
    if len(ea) != len(eb):
        return float("inf")
    total = float(np.sum(np.abs(ea - eb) ** p))
    if len(fa) or len(fb):
        costs = _costs(fa, fb) ** float(p)
        costs[~np.isfinite(costs)] = 1e300
        rows, cols = linear_sum_assignment(costs)
        total += float(costs[rows, cols].sum())
    return total ** (1.0 / float(p))


def bottleneck(a, b) -> float:
    """The bottleneck distance between two persistence diagrams: the smallest largest
    cost of a matching of their points with each other or with the diagonal (the costs of
    :func:`wasserstein`), by a search over the costs, each tried by a maximum matching of
    the pairs no dearer (Hopcroft-Karp); the classes that never die matched by their
    births in order. It is at most the largest difference of the two fields (stability)."""
    from scipy.sparse import csr_matrix
    from scipy.sparse.csgraph import maximum_bipartite_matching

    (fa, ea), (fb, eb) = _split(a), _split(b)
    if len(ea) != len(eb):
        return float("inf")
    worst = float(np.max(np.abs(ea - eb))) if len(ea) else 0.0
    if not (len(fa) or len(fb)):
        return worst
    costs = _costs(fa, fb)
    candidates = np.unique(costs[np.isfinite(costs)])

    def matched(limit: float) -> bool:
        graph = csr_matrix(costs <= limit)
        return bool(np.all(maximum_bipartite_matching(graph, perm_type="column") >= 0))

    lo, hi = 0, len(candidates) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        if matched(candidates[mid]):
            hi = mid
        else:
            lo = mid + 1
    return max(worst, float(candidates[lo]))


__all__ = [
    "FEATURES",
    "Persistence",
    "bottleneck",
    "persistence",
    "signed_distance",
    "wasserstein",
]
